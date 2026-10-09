"""The optional MLflow mirror, driven through a stand-in for the mlflow module.

The dev environment has no mlflow installed, which is the arrangement the tracking extra
exists for, so the tests here inject a fake through the module's single import hook. That
keeps the whole file hermetic and lets both the tracked and the untracked path be pinned
without a server or a running experiment.
"""

from __future__ import annotations

import json
import types
from dataclasses import asdict, replace

import pytest

from src.config import CnnConfig, TrainConfig
from src.cnn import runs, tracking


class _FakeActiveRun:
    """The object ``start_run`` yields, ending the run when the block leaves."""

    def __init__(self, owner, run_id):
        self._owner = owner
        self.info = types.SimpleNamespace(run_id=run_id)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._owner.ended += 1
        return False


class _FakeMlflow:
    """Stands in for the mlflow module: records every call the tracking module makes."""

    def __init__(self, run_id="mlflow-run-1"):
        self.run_id = run_id
        self.uri = None
        self.experiment = None
        self.started = None
        self.ended = 0
        self.params = None
        self.tags = []
        self.metrics = []
        self.artifacts = []
        self.dicts = []

    def set_tracking_uri(self, uri):
        self.uri = uri

    def set_experiment(self, name):
        self.experiment = name

    def start_run(self, run_name=None):
        self.started = run_name
        return _FakeActiveRun(self, self.run_id)

    def log_params(self, params):
        self.params = dict(params)

    def set_tags(self, tags):
        self.tags.append(dict(tags))

    def log_metric(self, key, value, step=None):
        self.metrics.append((key, value, step))

    def log_metrics(self, metrics):
        self.metrics.append(("__final__", dict(metrics), None))

    def log_artifact(self, path):
        self.artifacts.append(path)

    def log_dict(self, dictionary, artifact_file):
        self.dicts.append((artifact_file, dict(dictionary)))


@pytest.fixture
def fake_mlflow(monkeypatch):
    """Puts a recording stand-in behind the module's import hook."""
    fake = _FakeMlflow()
    monkeypatch.setattr(tracking, "_mlflow", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def no_configured_server(monkeypatch):
    """A tracking server set in the environment must not decide where these tests write."""
    monkeypatch.delenv(tracking.TRACKING_URI_ENV, raising=False)


def test_the_store_defaults_under_the_artifacts_directory(isolated_artifacts):
    """Tracking needs no server: the store is a file store inside the ignored artifacts tree."""
    assert tracking.tracking_uri() == (isolated_artifacts / "artifacts" / "mlruns").as_uri()


def test_the_store_follows_the_environment_variable(monkeypatch):
    """The variable MLflow reads is the one this module reads, so the two cannot disagree."""
    monkeypatch.setenv(tracking.TRACKING_URI_ENV, "http://localhost:5000")

    assert tracking.tracking_uri() == "http://localhost:5000"


def test_a_run_without_mlflow_is_inert(monkeypatch, caplog):
    """Training without the extra still runs: every call does nothing rather than raising."""
    monkeypatch.setattr(tracking, "_mlflow", lambda: None)

    with tracking.run(TrainConfig(), "run_a") as tracked:
        assert tracked.tracked is False
        assert tracked.run_id is None
        tracked.log_history(types.SimpleNamespace(history={"loss": [1.0]}))
        tracked.log_metrics({"test_loss": 0.5})
        tracked.log_manifest(types.SimpleNamespace())
        tracked.log_files([])

    assert any("tracking" in record.message for record in caplog.records), (
        "the run should say why it went untracked, and name the extra that fixes it"
    )


def test_tracking_can_be_turned_off_for_a_run(fake_mlflow):
    """The flag is what a person reaches for when they do not want a run mirrored."""
    with tracking.run(TrainConfig(track=False), "run_a", enabled=False) as tracked:
        assert tracked.tracked is False
        assert tracked.run_id is None

    assert fake_mlflow.started is None, "an untracked run starts nothing in MLflow"


def test_a_tracked_run_logs_the_config_as_params(fake_mlflow):
    """Every setting the run was given is what the tracked copy reports it used."""
    cfg = replace(TrainConfig(), name="run_a", seed=7)

    with tracking.run(cfg, "run_a") as tracked:
        assert tracked.tracked is True
        assert tracked.run_id == "mlflow-run-1"

    assert fake_mlflow.started == "run_a", "the run directory's name names the tracked run"
    # the nested architecture is left out here: its settings are logged as their own fields,
    # which is what the test below is about
    assert fake_mlflow.params == {
        key: str(value)
        for key, value in asdict(cfg).items()
        if not isinstance(value, dict)
    }
    assert fake_mlflow.tags == [{"run_directory": "run_a"}]
    assert fake_mlflow.experiment == tracking.EXPERIMENT_NAME
    assert fake_mlflow.uri == tracking.tracking_uri()
    assert fake_mlflow.ended == 1


def test_the_architecture_is_logged_beside_the_training_settings(fake_mlflow):
    """Two runs over the same data are told apart by the network built, not by the run name."""
    cfg = replace(TrainConfig(), name="run_a")
    arch = replace(CnnConfig(), dense_units=256)

    with tracking.run(cfg, "run_a", arch=arch):
        pass

    assert fake_mlflow.params == {
        **{key: str(value) for key, value in asdict(cfg).items() if not isinstance(value, dict)},
        **{key: str(value) for key, value in asdict(arch).items()},
    }


def test_the_nested_architecture_is_logged_field_by_field(fake_mlflow):
    """The config holds the architecture, so the same settings must not arrive twice.

    A run's architecture is logged from the object the model was built from. Writing the
    nested config out as well would put the same settings in a second time, as one
    stringified blob that no search reads.
    """
    cfg = replace(TrainConfig(), name="run_a", architecture=replace(CnnConfig(), negative_slope=0.3))

    with tracking.run(cfg, "run_a", arch=cfg.architecture):
        pass

    assert fake_mlflow.params["negative_slope"] == "0.3"
    assert "architecture" not in fake_mlflow.params


def test_the_settings_and_the_architecture_share_no_parameter_name():
    """Both go into one param set, so a name they had in common would lose one of the two."""
    assert not set(asdict(TrainConfig())) & set(asdict(CnnConfig()))


def test_a_run_with_no_architecture_given_logs_its_settings_alone(fake_mlflow):
    """The architecture is optional, so a caller that has none still gets a tracked run."""
    with tracking.run(TrainConfig(), "run_a"):
        pass

    assert "dense_units" not in fake_mlflow.params
    assert "epochs" in fake_mlflow.params


def test_the_history_is_logged_one_epoch_at_a_time(fake_mlflow):
    """The tracked curve and training_curves.png are drawn from the same values."""
    history = types.SimpleNamespace(history={"loss": [1.0, 0.5], "accuracy": [0.2, 0.8]})

    with tracking.run(TrainConfig(), "run_a") as tracked:
        tracked.log_history(history)

    assert fake_mlflow.metrics == [
        ("loss", 1.0, 0),
        ("loss", 0.5, 1),
        ("accuracy", 0.2, 0),
        ("accuracy", 0.8, 1),
    ]


def test_the_score_and_the_manifest_digests_are_logged(fake_mlflow):
    """The numbers and the data digests come from the run's own record, not a second measurement."""
    manifest = runs.RunManifest(
        name="run_a",
        created="2026-10-09T12:00:00",
        input_size=7722,
        num_classes=483,
        x_min=26.288,
        x_max=1570.488,
        dataset_hash="sha256:aaa",
        dataset_order="sha256:bbb",
    )

    with tracking.run(TrainConfig(), "run_a") as tracked:
        tracked.log_metrics({"test_loss": 0.25, "test_accuracy": 0.75})
        tracked.log_manifest(manifest)

    assert ("__final__", {"test_loss": 0.25, "test_accuracy": 0.75}, None) in fake_mlflow.metrics
    tags = [tag for tag in fake_mlflow.tags if "dataset_hash" in tag][0]
    assert tags == {
        "num_classes": "483",
        "dataset_hash": "sha256:aaa",
        "dataset_order": "sha256:bbb",
        "created": "2026-10-09T12:00:00",
    }
    assert fake_mlflow.dicts == [], "a manifest with no architecture in it uploads none"


def test_the_architecture_of_the_built_model_is_uploaded_from_the_manifest(fake_mlflow):
    """It goes up as JSON: a layer list outgrows a param or a tag, which are capped in length."""
    architecture = {
        "model": "Raman_CNN_Liu",
        "total_params": 3,
        "layers": [
            {"name": "dense", "class": "Dense", "output_shape": [None, 3], "params": 3},
        ],
    }
    manifest = runs.RunManifest(
        name="run_a",
        created="2026-10-09T12:00:00",
        input_size=7722,
        num_classes=483,
        x_min=26.288,
        x_max=1570.488,
        architecture=architecture,
    )

    with tracking.run(TrainConfig(), "run_a") as tracked:
        tracked.log_manifest(manifest)

    assert fake_mlflow.dicts == [(tracking.ARCHITECTURE_ARTIFACT, architecture)]


def test_the_named_files_are_uploaded_and_a_missing_one_is_skipped(fake_mlflow, tmp_path):
    """The run directory's small files are copied; a file a run never wrote is not an error."""
    first = tmp_path / "run.json"
    first.write_text(json.dumps({"name": "run_a"}))
    second = tmp_path / "training_curves.png"
    second.write_bytes(b"png")
    missing = tmp_path / "model_plot.png"

    with tracking.run(TrainConfig(), "run_a") as tracked:
        tracked.log_files([first, second, missing])

    assert fake_mlflow.artifacts == [str(first), str(second)]


def test_the_tracked_run_is_ended_when_the_body_raises(fake_mlflow):
    """A failed run is closed rather than left open, so the block is what owns its lifetime."""
    with pytest.raises(RuntimeError):
        with tracking.run(TrainConfig(), "run_a"):
            raise RuntimeError("training failed")

    assert fake_mlflow.ended == 1
