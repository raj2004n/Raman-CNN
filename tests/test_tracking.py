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

from src.config import CNN_CONFIG, TRAIN_CONFIG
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
        self.params = {}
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
        # Merged rather than replaced: a run logs its config at the start and a few more
        # params later, once the data has been read and the model built.
        self.params.update(params)

    def set_tags(self, tags):
        self.tags.append(dict(tags))

    def log_metric(self, key, value, step=None):
        self.metrics.append((key, value, step))

    def log_metrics(self, metrics):
        self.metrics.append(("__final__", dict(metrics), None))

    def log_artifact(self, path):
        self.artifacts.append(path)

    def log_dict(self, dictionary, artifact_file):
        self.dicts.append((artifact_file, dictionary))


#: The revision the git stand-in reports, so a test asserting the tags is not reading the
#: commit this checkout happens to be on.
FAKE_REVISION = {"commit": "0" * 40, "dirty": False}


@pytest.fixture
def fake_mlflow(monkeypatch):
    """Puts a recording stand-in behind the module's import hook."""
    fake = _FakeMlflow()
    monkeypatch.setattr(tracking, "_mlflow", lambda: fake)
    monkeypatch.setattr(tracking, "git_revision", lambda *args, **kwargs: dict(FAKE_REVISION))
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

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        assert tracked.tracked is False
        assert tracked.run_id is None
        tracked.log_history([{"loss": [1.0]}])
        tracked.log_metrics({"test_loss": 0.5})
        tracked.log_manifest(types.SimpleNamespace())
        tracked.log_data({"n_folds": 2}, {"1": {"quartz": {}}})
        tracked.log_folds([{"fold": 1, "test_accuracy": 0.5}])
        tracked.log_class_scores({"macro": {}})
        tracked.log_held_out([{"substance": "quartz @ 532 nm"}])
        tracked.log_durations(1.0, [0.5])
        tracked.log_files([])

    assert any("tracking" in record.message for record in caplog.records), (
        "the run should say why it went untracked, and name the extra that fixes it"
    )


def test_tracking_can_be_turned_off_for_a_run(fake_mlflow):
    """The flag is what a person reaches for when they do not want a run mirrored."""
    with tracking.run(replace(TRAIN_CONFIG, track=False), "run_a", enabled=False) as tracked:
        assert tracked.tracked is False
        assert tracked.run_id is None

    assert fake_mlflow.started is None, "an untracked run starts nothing in MLflow"


def test_a_tracked_run_logs_the_config_as_params(fake_mlflow):
    """Every setting the run was given is what the tracked copy reports it used."""
    cfg = replace(TRAIN_CONFIG, name="run_a", seed=7)

    with tracking.run(cfg, "run_a") as tracked:
        assert tracked.tracked is True
        assert tracked.run_id == "mlflow-run-1"

    assert fake_mlflow.started == "run_a", "the run directory's name names the tracked run"
    # the nested architecture is left out here: its settings are logged as their own fields,
    # which is what the test below is about
    assert fake_mlflow.params == {
        key: str(value)
        for key, value in asdict(cfg).items()
        if key != "name" and not isinstance(value, dict)
    }
    assert fake_mlflow.tags == [{
        "run_directory": "run_a",
        "git_commit": FAKE_REVISION["commit"],
        "git_dirty": str(FAKE_REVISION["dirty"]),
    }]
    assert fake_mlflow.experiment == tracking.EXPERIMENT_NAME
    assert fake_mlflow.uri == tracking.tracking_uri()
    assert fake_mlflow.ended == 1


def test_the_run_name_is_not_logged_as_a_param(fake_mlflow):
    """An auto-named run leaves the config's name None, which as a param would read as 'None'.

    The run's real name is its MLflow run name and its ``run_directory`` tag, so the config
    field is skipped rather than logged as a string that names nothing.
    """
    with tracking.run(replace(TRAIN_CONFIG, name=None), "run_a"):
        pass

    assert "name" not in fake_mlflow.params
    assert fake_mlflow.tags[0]["run_directory"] == "run_a"


def test_the_code_revision_is_tagged_on_the_run(fake_mlflow):
    """The commit and whether the tree was dirty travel with the run, since the digests do not cover them."""
    with tracking.run(TRAIN_CONFIG, "run_a"):
        pass

    assert fake_mlflow.tags[0]["git_commit"] == FAKE_REVISION["commit"]
    assert fake_mlflow.tags[0]["git_dirty"] == "False"


def test_the_architecture_is_logged_beside_the_training_settings(fake_mlflow):
    """Two runs over the same data are told apart by the network built, not by the run name."""
    cfg = replace(TRAIN_CONFIG, name="run_a")
    arch = replace(CNN_CONFIG, dense_units=256)

    with tracking.run(cfg, "run_a", arch=arch):
        pass

    assert fake_mlflow.params == {
        **{
            key: str(value)
            for key, value in asdict(cfg).items()
            if key != "name" and not isinstance(value, dict)
        },
        **{key: str(value) for key, value in asdict(arch).items()},
    }


def test_the_nested_architecture_is_logged_field_by_field(fake_mlflow):
    """The config holds the architecture, so the same settings must not arrive twice.

    A run's architecture is logged from the object the model was built from. Writing the
    nested config out as well would put the same settings in a second time, as one
    stringified blob that no search reads.
    """
    cfg = replace(TRAIN_CONFIG, name="run_a", architecture=replace(CNN_CONFIG, negative_slope=0.3))

    with tracking.run(cfg, "run_a", arch=cfg.architecture):
        pass

    assert fake_mlflow.params["negative_slope"] == "0.3"
    assert "architecture" not in fake_mlflow.params


def test_the_settings_and_the_architecture_share_no_parameter_name():
    """Both go into one param set, so a name they had in common would lose one of the two."""
    assert not set(asdict(TRAIN_CONFIG)) & set(asdict(CNN_CONFIG))


def test_a_run_with_no_architecture_given_logs_its_settings_alone(fake_mlflow):
    """The architecture is optional, so a caller that has none still gets a tracked run."""
    with tracking.run(TRAIN_CONFIG, "run_a"):
        pass

    assert "dense_units" not in fake_mlflow.params
    assert "epochs" in fake_mlflow.params


def test_the_history_is_logged_one_epoch_at_a_time(fake_mlflow):
    """The tracked curve and training_curves.png are drawn from the same values.

    Each fold's epochs carry the fold's number in the metric name, because the folds stop after
    different numbers of epochs and one key would have the later fold overwrite the earlier one
    at every epoch the two share.
    """
    first = {"loss": [1.0, 0.5], "accuracy": [0.2, 0.8]}
    second = {"loss": [0.9], "accuracy": [0.3]}

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_history([first, second])

    assert fake_mlflow.metrics == [
        ("fold1_loss", 1.0, 0),
        ("fold1_loss", 0.5, 1),
        ("fold1_accuracy", 0.2, 0),
        ("fold1_accuracy", 0.8, 1),
        ("fold2_loss", 0.9, 0),
        ("fold2_accuracy", 0.3, 0),
    ]


def test_the_fold_scores_are_logged_beside_the_mean(fake_mlflow):
    """Folds that agree and folds that do not carry the same mean, so the fold rows travel too."""
    folds = [
        {"fold": 1, "test_accuracy": 0.8, "n_augmented": 900},
        {"fold": 2, "test_accuracy": 0.2, "n_augmented": 880},
    ]

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_folds(folds)

    assert (tracking.FOLD_SCORES_ARTIFACT, folds) in fake_mlflow.dicts


def test_the_scores_at_each_shifted_spectrum_are_logged(fake_mlflow):
    """A sweep is read as a curve, so it goes up row by row rather than as its value at zero."""
    shifts = [
        {"shift": -15, "n": 400, "top1": 0.55, "top3": 0.8, "confidence_gap": 0.3},
        {"shift": 0, "n": 400, "top1": 0.62, "top3": 0.85, "confidence_gap": 0.4},
    ]

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_shifts(shifts)

    assert (tracking.SHIFT_SCORES_ARTIFACT, shifts) in fake_mlflow.dicts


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

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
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

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_manifest(manifest)

    assert fake_mlflow.dicts == [(tracking.ARCHITECTURE_ARTIFACT, architecture)]
    assert fake_mlflow.params["total_params"] == "3", "the model's size is searchable as a param"


def test_the_package_versions_are_uploaded_from_the_manifest(fake_mlflow):
    """A version per package outgrows the tag budget, so the mapping goes up as one artifact."""
    versions = {"torch": "2.10.0", "numpy": "2.0.0"}
    manifest = runs.RunManifest(
        name="run_a",
        created="2026-10-09T12:00:00",
        input_size=7722,
        num_classes=483,
        x_min=26.288,
        x_max=1570.488,
        package_versions=versions,
    )

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_manifest(manifest)

    assert (tracking.PACKAGE_VERSIONS_ARTIFACT, versions) in fake_mlflow.dicts


def test_the_data_sizes_and_the_class_balance_are_logged(fake_mlflow):
    """How much data the run read, and how each fold balanced the classes, are facts no setting states."""
    counts = {"n_folds": 5, "n_spectra": 300, "n_classes": 40}
    balance = {"1": {"quartz": {"train_count": 150, "augmented_count": 450, "weight": 1.0}}}

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_data(counts, balance)

    assert fake_mlflow.params["n_folds"] == "5"
    assert fake_mlflow.params["n_spectra"] == "300"
    assert (tracking.CLASS_BALANCE_ARTIFACT, balance) in fake_mlflow.dicts


def test_the_per_class_scores_and_the_confusion_matrix_are_logged(fake_mlflow):
    """The macro averages are searchable metrics; the detail and the matrix go up together."""
    scores = {
        "per_class": {"quartz": {"recall": 0.5}},
        "macro": {"recall": 0.6, "f1_score": 0.55},
        "labels": ["quartz"],
        "confusion_matrix": [[1]],
    }

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_class_scores(scores)

    assert ("__final__", {"test_macro_recall": 0.6, "test_macro_f1": 0.55}, None) in fake_mlflow.metrics
    assert (tracking.CLASS_SCORES_ARTIFACT, scores) in fake_mlflow.dicts


def test_the_held_out_spectra_are_listed(fake_mlflow):
    """The digests pin the dataset, not the split, so the held-out spectra are named as data."""
    held_out = [
        {"substance": "quartz @ 532 nm", "rruff_id": "R000001"},
        {"substance": "calcite @ 532 nm", "rruff_id": "R000002"},
    ]

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_held_out(held_out)

    assert fake_mlflow.dicts == [(tracking.HELD_OUT_ARTIFACT, held_out)]


def test_the_fit_duration_is_logged_in_total_and_per_epoch(fake_mlflow):
    """Cost is measured beside the score: one number for the run, one series for the epochs."""
    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_durations(12.5, [1.0, 1.5])

    assert ("train_seconds", 12.5, None) in fake_mlflow.metrics
    assert ("epoch_seconds", 1.0, 0) in fake_mlflow.metrics
    assert ("epoch_seconds", 1.5, 1) in fake_mlflow.metrics


def test_git_revision_reads_this_checkout():
    """The real helper returns a commit hash and a dirty flag, and never raises outside a repo."""
    revision = tracking.git_revision()

    assert revision["dirty"] is None or isinstance(revision["dirty"], bool)
    assert revision["commit"] == "not recorded" or len(revision["commit"]) == 40


def test_git_revision_records_a_directory_that_is_not_a_checkout(tmp_path):
    """A run whose code is not in a checkout records that, rather than failing or guessing."""
    revision = tracking.git_revision(tmp_path)

    assert revision == {"commit": "not recorded", "dirty": None}


def test_the_named_files_are_uploaded_and_a_missing_one_is_skipped(fake_mlflow, tmp_path):
    """The run directory's small files are copied; a file a run never wrote is not an error."""
    first = tmp_path / "run.json"
    first.write_text(json.dumps({"name": "run_a"}))
    second = tmp_path / "training_curves.png"
    second.write_bytes(b"png")
    missing = tmp_path / "a_file_the_run_never_wrote.png"

    with tracking.run(TRAIN_CONFIG, "run_a") as tracked:
        tracked.log_files([first, second, missing])

    assert fake_mlflow.artifacts == [str(first), str(second)]


def test_the_tracked_run_is_ended_when_the_body_raises(fake_mlflow):
    """A failed run is closed rather than left open, so the block is what owns its lifetime."""
    with pytest.raises(RuntimeError):
        with tracking.run(TRAIN_CONFIG, "run_a"):
            raise RuntimeError("training failed")

    assert fake_mlflow.ended == 1
