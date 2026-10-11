"""Importing the training module must not train, and a run must follow its config.

The module used to be a script: four wildcard imports, a hardcoded dataset path and a
hardcoded wavenumber range, all at module level, so importing it started a training run
and nothing about it could be reused or tested. These tests pin both halves of the fix,
using a dataset path and a wavenumber range that are deliberately not the defaults.
"""

from __future__ import annotations

import argparse
import importlib
import types
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import ramanspy as rp

from src.config import CNN_CONFIG, TRAIN_CONFIG, CnnConfig, config_path
from src.cnn import runs
from src.cnn import train as train_module
from src.data import rruff

# not the defaults, so a value still being read from a literal is visible
OTHER_DATASET = "~/Code/Data_SH/another_cell"
OTHER_FOLDERS = ("excellent_unoriented",)
OTHER_RANGE = (100.0, 900.0)

#: The fixture holds eight spectra of each of two minerals, so two folds deal four of each
#: into every fold and no fold is short of a class. The shipped five would leave folds of
#: different sizes and every count below would have to be written per fold.
FIXTURE_FOLDS = 2


def _cfg(**overrides):
    """The shipped config with the fixture's dataset and fold count, and any test's own settings."""
    return replace(
        TRAIN_CONFIG, dataset=OTHER_DATASET, name="trial", folds=FIXTURE_FOLDS, **overrides
    )


def test_importing_the_module_does_not_train_anything(monkeypatch):
    """Re-executes the module body with the dataset loader and argparse booby-trapped.

    A reload runs everything at module level, so if any of it reached for the data or
    built a parser, this raises instead of starting a job.
    """
    def explosion(*args, **kwargs):
        raise AssertionError("importing the training module started work at module level")

    monkeypatch.setattr(rruff, "load_archive", explosion)
    monkeypatch.setattr(argparse, "ArgumentParser", explosion)

    reloaded = importlib.reload(train_module)

    assert callable(reloaded.train), "the module must expose the training flow as a function"
    assert callable(reloaded.main)


def test_the_command_line_defaults_are_the_config_defaults():
    """The help text and the code cannot disagree about the defaults, since both read them."""
    args = train_module.parse_args([])

    assert args.dataset == TRAIN_CONFIG.dataset
    assert args.folders == list(TRAIN_CONFIG.folders)
    assert args.input_size == TRAIN_CONFIG.input_size
    assert args.x_min == TRAIN_CONFIG.x_min
    assert args.x_max == TRAIN_CONFIG.x_max
    assert args.folds == TRAIN_CONFIG.folds
    assert args.epochs == TRAIN_CONFIG.epochs
    assert args.validation_fraction == TRAIN_CONFIG.validation_fraction
    assert args.lr_drop_factor == TRAIN_CONFIG.lr_drop_factor
    assert args.lr_patience == TRAIN_CONFIG.lr_patience
    assert args.early_stop_patience == TRAIN_CONFIG.early_stop_patience
    assert args.min_delta == TRAIN_CONFIG.min_delta
    assert args.n_shift == TRAIN_CONFIG.n_shift
    assert args.n_noise == TRAIN_CONFIG.n_noise
    assert args.shift_samples == TRAIN_CONFIG.shift_samples
    assert args.noise_fraction == TRAIN_CONFIG.noise_fraction
    assert args.seed == TRAIN_CONFIG.seed
    assert args.model == TRAIN_CONFIG.model
    assert args.negative_slope == CNN_CONFIG.negative_slope
    assert args.name is None
    assert args.track == TRAIN_CONFIG.track


def test_the_command_line_can_over_rule_every_default():
    """A second dataset and a different axis are arguments, which is the point of the config."""
    args = train_module.parse_args(
        ["--dataset", OTHER_DATASET, "--folders", "fair_unoriented",
         "--input-size", "1200", "--x-min", "100", "--x-max", "900", "--folds", "3",
         "--epochs", "5", "--validation-fraction", "0.3", "--lr-drop-factor", "0.6",
         "--lr-patience", "4", "--early-stop-patience", "8", "--min-delta", "0.01",
         "--n-shift", "0", "--n-noise", "0",
         "--shift-samples", "4", "--noise-fraction", "0.05", "--seed", "4",
         "--model", "liu", "--negative-slope", "0.3", "--name", "trial", "--no-track"]
    )

    assert args.dataset == OTHER_DATASET
    assert args.folders == ["fair_unoriented"]
    assert (args.input_size, args.x_min, args.x_max) == (1200, 100.0, 900.0)
    assert args.folds == 3
    assert args.epochs == 5
    assert args.validation_fraction == 0.3
    assert (args.lr_drop_factor, args.lr_patience) == (0.6, 4)
    assert (args.early_stop_patience, args.min_delta) == (8, 0.01)
    assert (args.n_shift, args.n_noise) == (0, 0)
    assert (args.shift_samples, args.noise_fraction) == (4, 0.05)
    assert args.seed == 4
    assert args.model == "liu"
    assert args.negative_slope == 0.3
    assert args.name == "trial"
    assert args.track is False


def test_the_command_line_reads_the_settings_file_it_is_given(tmp_path):
    """``--config`` is the base every flag overrides, so a setting no flag offers comes from it.

    The file names the same settings as the shipped one, with the epoch count changed, and
    the project file is copied beside it: a job file takes its seed from its own directory.
    """
    source = config_path("train")
    (tmp_path / "project.yaml").write_text(config_path("project").read_text())
    (tmp_path / "train.yaml").write_text(source.read_text().replace("epochs: 50", "epochs: 7"))

    args = train_module.parse_args(["--config", str(tmp_path / "train.yaml")])

    assert args.epochs == 7
    assert args.dataset == TRAIN_CONFIG.dataset, "a setting the file kept is unchanged"


class _FakeModel:
    """Stands in for the compiled model: records what it was fitted with."""

    def __init__(self):
        self.fitted = {}
        self.scored = []
        self.predicted = []

    def summary(self):
        return None

    def fit(self, x, y, **kwargs):
        self.fitted = {"x": x, "y": y, **kwargs}
        # Keras writes a validation curve only when the fit was handed a set to watch, so the
        # stand-in does the same: the run reads the two epoch counts off this history.
        history = {"loss": [1.0, 0.5]}
        if "validation_data" in kwargs:
            history["val_loss"] = [1.2, 0.6]
        return types.SimpleNamespace(history=history)

    def evaluate(self, x, y, **kwargs):
        self.scored.append({"x": x, "y": y, **kwargs})
        return [0.25, 0.75]

    def predict(self, x, **kwargs):
        self.predicted.append({"x": x, **kwargs})
        # The fixture holds two classes, so two columns of probabilities are enough for the
        # argmax the training flow takes; they all point at the first class.
        return np.tile([1.0, 0.0], (len(x), 1))


class _FakeRunDir:
    """Stands in for the run directory: records that it was created, and joins paths."""

    def __init__(self):
        self.created = []

    def mkdir(self, **kwargs):
        self.created.append(kwargs)

    def __truediv__(self, other):
        return other


@pytest.fixture
def training(monkeypatch):
    """Replaces every heavy step of a run and records what each one was given."""
    recorded = {"run_dir": _FakeRunDir()}

    def fake_archive(root, folders, pattern):
        recorded["archive"] = {"root": root, "folders": folders, "pattern": pattern}
        # Eight of each mineral, which is the fewest the class-size prune in the shipped
        # config keeps: a smaller fixture would have both classes dropped before the split
        # and nothing left to train on.
        spectra = [rp.Spectrum(np.linspace(0, 1, 50) + i, np.linspace(100, 900, 50)) for i in range(16)]
        headers = [
            {"NAMES": name, "RAMAN WAVELENGTH": "532"}
            for name in ("quartz", "calcite") * 8
        ]
        return spectra, headers

    monkeypatch.setattr(train_module, "load_archive", fake_archive)

    real_screen = train_module.select_for_training

    def fake_screen(spectra, headers, unconfirmed_status, max_wavenumber):
        recorded["screen"] = {
            "unconfirmed_status": unconfirmed_status, "max_wavenumber": max_wavenumber
        }
        recorded["screen_result"] = real_screen(spectra, headers, unconfirmed_status, max_wavenumber)
        return recorded["screen_result"]

    monkeypatch.setattr(train_module, "select_for_training", fake_screen)

    def fake_builder(name):
        """Stands in for one architecture, recording which name was asked for.

        One model per call, because a fold builds its own: a single stand-in handed back to
        every fold would record only the last fold's fit and would hide a fold that never ran.
        """

        def build(num_classes, input_size, cfg=None):
            recorded["model_args"] = {
                "num_classes": num_classes, "input_size": input_size, "model": name,
                "arch": cfg,
            }
            recorded.setdefault("models", []).append(_FakeModel())
            return recorded["models"][-1]

        return build

    for name in train_module.MODELS:
        monkeypatch.setitem(train_module.MODELS, name, fake_builder(name))

    def fake_standardise(spectra, target_length, x_min, x_max):
        recorded.setdefault("standardise", []).append(
            {"target_length": target_length, "x_min": x_min, "x_max": x_max, "n": len(spectra)}
        )
        return np.zeros((len(spectra), target_length, 1))

    monkeypatch.setattr(train_module, "standardise_data", fake_standardise)

    real_folds = train_module.stratified_folds

    def fake_folds(y_data, rng, n_folds):
        recorded["rng"] = rng
        recorded["folds"] = real_folds(y_data, rng, n_folds)
        return recorded["folds"]

    monkeypatch.setattr(train_module, "stratified_folds", fake_folds)

    def fake_augment(x, y, substances, **settings):
        recorded["augmentation_rng"] = settings.pop("rng")
        recorded["augment"] = {"substances": list(substances), **settings}
        return x, y

    monkeypatch.setattr(train_module, "build_augmented_dataset", fake_augment)
    monkeypatch.setattr(train_module, "set_random_seed", lambda seed: recorded.setdefault("seeds", []).append(seed))

    def fake_plot(model, **kwargs):
        recorded["plotted"] = model

    monkeypatch.setattr(train_module, "plot_model", fake_plot)

    def fake_show(histories, metrics, save_path):
        recorded["curves"] = {
            "histories": list(histories), "metrics": metrics, "path": save_path,
        }

    monkeypatch.setattr(train_module, "show_results", fake_show)

    def fake_save_run(directory, **kwargs):
        recorded["save_run"] = {"directory": directory, **kwargs}
        return type("Manifest", (), {"name": kwargs["config"].name or "run"})()

    monkeypatch.setattr(train_module.runs, "save_run", fake_save_run)
    monkeypatch.setattr(
        train_module.runs, "run_directory", lambda name, root=None: recorded["run_dir"]
    )

    class _FakeTracked:
        """Stands in for the tracked run: records what was logged to it."""

        def __init__(self):
            self.run_id = "mlflow-run-1"
            self.logged = {}

        def log_history(self, histories):
            self.logged["history"] = list(histories)

        def log_metrics(self, metrics):
            self.logged["metrics"] = metrics

        def log_manifest(self, manifest):
            self.logged["manifest"] = manifest

        def log_data(self, counts, class_balance):
            self.logged["counts"] = counts
            self.logged["class_balance"] = class_balance

        def log_folds(self, folds):
            self.logged["folds"] = list(folds)

        def log_class_scores(self, scores):
            self.logged["scores"] = scores

        def log_held_out(self, held_out):
            self.logged["held_out"] = list(held_out)

        def log_durations(self, total_seconds, per_epoch):
            self.logged["durations"] = (total_seconds, list(per_epoch))

        def log_files(self, paths):
            self.logged["files"] = list(paths)

    @contextmanager
    def fake_tracking_run(cfg, run_name, arch=None, enabled=True, root=None):
        recorded["tracking"] = {
            "cfg": cfg, "run_name": run_name, "arch": arch, "enabled": enabled
        }
        recorded["tracked"] = _FakeTracked()
        yield recorded["tracked"]

    monkeypatch.setattr(train_module.tracking, "run", fake_tracking_run)
    return recorded


def test_a_run_takes_its_dataset_and_axis_from_the_config(training):
    """The folders, the point count and the wavenumber range all come from the config."""
    cfg = _cfg(folders=OTHER_FOLDERS, input_size=1200, x_min=OTHER_RANGE[0], x_max=OTHER_RANGE[1],
               epochs=5, n_shift=2, n_noise=4, n_amplitude=1, n_gaussian=3, n_resample=5,
               shift_samples=7, noise_fraction=0.05, amplitude_scale=0.07, gaussian_sigma=0.03,
               min_resample_points=32)

    train_module.train(cfg)

    assert training["archive"]["root"] == OTHER_DATASET
    assert training["archive"]["folders"] == OTHER_FOLDERS
    assert training["archive"]["pattern"] == TRAIN_CONFIG.file_pattern
    assert training["screen"]["max_wavenumber"] == TRAIN_CONFIG.max_wavenumber
    assert [call["target_length"] for call in training["standardise"]] == [1200], (
        "the whole screened set goes onto the axis once, before it is dealt into folds"
    )
    assert {(call["x_min"], call["x_max"]) for call in training["standardise"]} == {OTHER_RANGE}
    assert training["augment"]["n_shift"] == 2 and training["augment"]["n_noise"] == 4
    assert training["augment"]["max_shift"] == 7
    assert training["augment"]["noise_fraction"] == 0.05
    assert training["augment"]["n_amplitude"] == 1
    assert training["augment"]["n_gaussian"] == 3
    assert training["augment"]["n_resample"] == 5
    assert training["augment"]["amplitude_scale"] == 0.07
    assert training["augment"]["gaussian_sigma"] == 0.03
    assert training["augment"]["min_resample_points"] == 32
    assert training["model_args"]["input_size"] == 1200, "the model is built for the configured axis"
    assert training["models"][-1].fitted["epochs"] == 5


def test_the_augmentation_is_grouped_by_substance(training):
    """Every spectrum of a mineral at one wavelength is a substance the mixtures are drawn from.

    The mixtures are drawn from a fold's fit half alone, so neither the spectra that fold holds
    out nor the two it watches are among them: a copy of a watched spectrum would leak it into
    what the fit trains on.
    """
    train_module.train(_cfg())

    substances = training["augment"]["substances"]
    assert set(substances) == {"quartz @ 532 nm", "calcite @ 532 nm"}
    assert len(substances) == 6, (
        "each fold deals four spectra of each mineral into the held-out part and watches one, "
        "leaving three of each to fit"
    )


def test_the_fit_watches_a_slice_of_the_training_half(training):
    """The monitors read the loss on a slice of the fold's training part, so the held-out spectra cannot pick the epoch count.

    Handing the fit the held-out spectra let the stop choose how long it trained from the very
    spectra the accuracy is then reported on. What it watches now comes out of the fold's own
    training part, so the two together are that whole part and the held-out spectra take no part
    in the fit at all.
    """
    cfg = _cfg(epochs=5, validation_fraction=0.2, lr_drop_factor=0.5, lr_patience=2,
               early_stop_patience=7, min_delta=0.01)
    train_module.train(cfg)

    for model, record in zip(training["models"], training["save_run"]["folds"]):
        fitted = model.fitted
        assert record["n_test"] == 8, "the fixture deals four spectra of each mineral into each fold"
        assert fitted["x"].shape[0] + fitted["validation_data"][0].shape[0] == record["n_train"], (
            "what the fit trains on and what it watches are the two parts of the fold's training set"
        )
        assert fitted["epochs"] == 5, "the epoch count stays a cap rather than the schedule"

        monitors = {type(callback).__name__: callback for callback in fitted["callbacks"]}
        assert set(monitors) == {"EpochTimer", "ReduceLROnPlateau", "EarlyStopping"}, (
            "the fit is stopped by the loss it watches and timed, and given nothing else"
        )
        assert monitors["ReduceLROnPlateau"].factor == 0.5
        assert monitors["ReduceLROnPlateau"].patience == 2
        assert monitors["EarlyStopping"].patience == 7
        assert monitors["EarlyStopping"].min_delta == 0.01


def test_a_fit_with_nothing_to_watch_runs_its_epoch_cap_in_full(training):
    """With no validation curve there is nothing for either monitor to read, so neither is given.

    Every class here has more than one spectrum, so an empty slice is asked for rather than
    forced by the fixture; the run is the one case where the epoch count is the schedule.
    """
    train_module.train(_cfg(validation_fraction=0.0, epochs=5))

    for model, record in zip(training["models"], training["save_run"]["folds"]):
        assert "validation_data" not in model.fitted
        assert all(
            isinstance(callback, train_module.EpochTimer) for callback in model.fitted["callbacks"]
        )
        assert model.fitted["epochs"] == 5
        assert record["best_epoch"] is None, "with no validation curve there is no best epoch on it to name"


def test_a_run_records_the_axis_and_length_it_trained_on(training):
    """The manifest has to carry the length and the range, since a prediction must reproduce both.

    Everything the record is built from is read out of the config the run was given, so
    these assertions are about the same object rather than about a list of arguments that
    could drift from it.
    """
    cfg = _cfg(input_size=1200, x_min=OTHER_RANGE[0], x_max=OTHER_RANGE[1])

    manifest = train_module.train(cfg)

    saved = training["save_run"]
    assert saved["config"] is cfg
    assert saved["config"].name == "trial"
    assert saved["config"].input_size == 1200
    assert (saved["config"].x_min, saved["config"].x_max) == OTHER_RANGE
    assert saved["metrics"]["test_loss"] == 0.25
    assert saved["metrics"]["test_accuracy"] == 0.75, (
        "the score has to be measured on the held-out spectra and travel with the run"
    )
    assert saved["metrics"]["n_folds"] == FIXTURE_FOLDS
    assert saved["metrics"]["test_accuracy_std"] == 0.0, (
        "the stand-in scores every fold the same, so the spread over them is nothing"
    )
    assert saved["metrics"]["epochs_run"] == 4, (
        "how long the fits ran cannot be recovered from the config, so the run totals it"
    )
    assert [record["best_epoch"] for record in saved["folds"]] == [1, 1], (
        "which epoch each fold kept is a fact of that fold and sits in its own record"
    )
    assert saved["mlflow_run_id"] == "mlflow-run-1", (
        "the record has to name the tracked run, so the two are findable from each other"
    )
    assert manifest is not None, "the manifest of the run is what train returns"


def test_the_run_keeps_the_fold_whose_score_is_nearest_the_mean(training):
    """One model travels with the run's number, so it is the one that number describes.

    The folds hold out different parts of the same set and are near copies of one another, so
    the directory keeps one rather than all of them, and it keeps the one whose own held-out
    score is nearest the mean: a run whose report says 0.75 should not carry the weights that
    scored 0.20.
    """
    train_module.train(_cfg())

    kept = training["plotted"]
    assert kept is training["models"][0], "the first fold's model is the one nearest the mean"
    assert training["save_run"]["model"] is kept
    assert training["save_run"]["metrics"]["saved_fold"] == 1, (
        "the record names which fold's weights it carries, counted from one"
    )


def test_the_run_directory_is_there_before_the_run_writes_into_it(training):
    """The model diagram is written into the run directory, so the directory has to exist first.

    A run under a name used for the first time is the ordinary case, and creating the
    directory only when the manifest was saved left that run failing on the diagram with no
    such file or directory.
    """
    train_module.train(_cfg())

    assert training["run_dir"].created == [{"parents": True, "exist_ok": True}]


def test_the_score_is_measured_on_the_held_out_spectra(training):
    """The accuracy a report quotes is the model's on the spectra it did not train on.

    Every fold's model is scored once, on the spectra that fold held out, and the folds between
    them hold out every spectrum exactly once: that is what makes the mean over the folds a
    score over the whole set rather than over a sample of it.
    """
    train_module.train(_cfg())

    scored = [model.scored[0] for model in training["models"]]
    assert len(scored) == FIXTURE_FOLDS, "one evaluation per fold, none of them scored twice"
    assert sum(entry["x"].shape[0] for entry in scored) == 16, (
        "the folds between them hold out all sixteen spectra of the fixture"
    )
    assert all(entry["verbose"] == 0 for entry in scored), (
        "the score is read, not printed a second time"
    )


def test_the_class_by_class_report_is_taken_over_every_fold_pooled(training):
    """One report over the whole set, not one per fold: the classes are what it is broken down by."""
    train_module.train(_cfg())

    assert len(training["models"]) == FIXTURE_FOLDS, "a model is built for each fold"
    scores = training["tracked"].logged["scores"]
    assert set(scores["per_class"]) == {"calcite", "quartz"}
    assert len(scores["confusion_matrix"]) == 2


def test_one_seeded_generator_carries_the_whole_data_side(training):
    """The folds and the augmentation draw from the same generator, built from the config.

    Two generators seeded the same way would give the same numbers here, but the run would
    then be dealing the folds and augmenting from separate streams while the record named one
    seed.
    """
    train_module.train(_cfg(seed=99))

    rng = training["rng"]
    assert isinstance(rng, np.random.Generator)
    assert training["augmentation_rng"] is rng, "one stream, not two that happen to agree"


def test_the_held_out_spectra_follow_the_config_seed(training):
    """The same config holds out the same spectra; a different seed holds out others.

    This is the draw that decides which spectra the reported accuracy was measured on, so
    it is the one a replay has to reproduce.
    """
    cfg = _cfg(seed=99)

    train_module.train(cfg)
    first = tuple(tuple(int(index) for index in test) for _, test in training["folds"])
    train_module.train(cfg)
    again = tuple(tuple(int(index) for index in test) for _, test in training["folds"])

    deals = set()
    for seed in range(1, 7):
        train_module.train(replace(cfg, seed=seed))
        deals.add(tuple(tuple(int(index) for index in test) for _, test in training["folds"]))

    assert first == again
    assert len(deals) > 1, "the fixture has more than one possible deal, so seeds must differ"


def test_every_fold_is_given_its_own_initial_weights(training):
    """Keras draws the initial weights from its own global state, so it is seeded too.

    Without this, two runs of the same config would share a dataset and a deal and still
    produce different models, which is the case the identity check exists to rule out. Each
    fold takes the run's seed and its own number, so the folds are independent fits of one
    recipe and the whole run still repeats from the one number.
    """
    train_module.train(_cfg(seed=4))

    assert training["seeds"] == [4, 5]


def test_the_run_is_mirrored_into_mlflow_under_its_own_name(training):
    """The tracked copy is named after the run directory, so one search finds the other."""
    train_module.train(_cfg())

    assert training["tracking"]["run_name"] == "trial"
    assert training["tracked"].logged["metrics"] == training["save_run"]["metrics"], (
        "the tracked copy carries the score the run directory recorded, not a second reading of it"
    )


def test_the_run_logs_the_split_sizes_and_the_class_balance(training):
    """The sizes the folds trained on and the per-class weights are facts of the run, not of the config.

    The class balance is keyed by fold, because what one fold trained on is not what another
    trained on and the weights that came off each are the ones that fold was fitted with.
    """
    train_module.train(_cfg())

    logged = training["tracked"].logged
    assert logged["counts"] == {"n_folds": FIXTURE_FOLDS, "n_spectra": 16, "n_classes": 2}, (
        "what the dataset held, which is the same whichever fold is looked at"
    )
    assert set(logged["class_balance"]) == {"1", "2"}, "one balance per fold, numbered from one"

    for balance in logged["class_balance"].values():
        assert set(balance) == {"calcite", "quartz"}
        assert all(entry["weight"] > 0 for entry in balance.values())
        assert all(entry["validation_count"] == 1 for entry in balance.values()), (
            "the watched slice is stratified, so every class gives up a spectrum to it"
        )
        assert all(
            entry["fit_count"] + entry["validation_count"] == entry["train_count"]
            for entry in balance.values()
        )

    assert logged["folds"] == training["save_run"]["folds"], (
        "the fold by fold record travels with the mean, since folds that agree and folds that "
        "do not carry the same mean"
    )
    assert all(record["n_test"] == 8 for record in logged["folds"])
    assert sum(record["n_augmented"] for record in logged["folds"]) == 12, (
        "six spectra of the fixture are fitted in each of the two folds"
    )


def test_the_run_names_the_spectra_it_held_out(training):
    """The digests pin the dataset, not the folds, so the held-out spectra are logged by name.

    Under cross-validation every spectrum is held out once, so the names are the whole screened
    set rather than the share one fold saw.
    """
    train_module.train(_cfg())

    held_out = training["tracked"].logged["held_out"]
    assert len(held_out) == 16, "every spectrum of the fixture is held out by exactly one fold"
    assert {entry["substance"] for entry in held_out} == {"quartz @ 532 nm", "calcite @ 532 nm"}
    assert all(entry["rruff_id"] == "not recorded" for entry in held_out), (
        "the fixture header carries no RRUFF id, which is recorded as absent rather than guessed"
    )


def test_the_run_scores_the_held_out_spectra_class_by_class(training):
    """A single accuracy hides which classes carry it, so the per-class report is logged too."""
    train_module.train(_cfg())

    scores = training["tracked"].logged["scores"]
    assert set(scores["per_class"]) == {"calcite", "quartz"}
    assert len(scores["confusion_matrix"]) == 2, "one row and one column per class"
    assert "recall" in scores["macro"]


def test_the_run_logs_how_long_the_fit_took(training):
    """Cost is recorded beside the score: the epoch timer is read off after the fit returns."""
    train_module.train(_cfg())

    total, per_epoch = training["tracked"].logged["durations"]
    assert total >= 0.0
    assert per_epoch == [], "the stand-in fit runs no epochs, so the timer records none"


def test_the_config_decides_whether_a_run_is_tracked(training):
    """A run told not to track still writes its directory, and asks for no tracked run."""
    train_module.train(_cfg(track=False))

    assert training["tracking"]["enabled"] is False


def test_the_config_names_the_architecture_that_is_built(training):
    """The name in the config reaches the builder and the run's record.

    There is one builder to choose from now, so this no longer tells two networks apart. It
    still matters that the name is carried through rather than assumed: a recorded run is read
    back by the architecture it names, and a name the flow dropped would leave the record
    claiming nothing about what was trained.
    """
    train_module.train(_cfg())

    assert TRAIN_CONFIG.model == "liu", "the paper's network stays the default"
    assert training["model_args"]["model"] == "liu"


def test_an_architecture_that_is_not_built_is_refused_before_the_data_is_read(training):
    """A name no builder has fails on the config, not part way through a run."""
    with pytest.raises(ValueError, match="not an architecture this framework builds"):
        train_module.train(_cfg(model="lenet"))

    assert "archive" not in training, "the refusal comes before anything is read"


def test_the_architecture_the_model_is_built_from_is_the_one_the_run_names(training):
    """The builder and the record take one architecture object, so the two cannot disagree.

    A config built where it is logged, rather than where the model is built, is a second
    object whose agreement with the first lasts only as long as the defaults do.
    """
    train_module.train(_cfg())

    arch = training["model_args"]["arch"]
    assert isinstance(arch, CnnConfig), "the builder is handed the architecture to build from"
    assert arch is training["save_run"]["config"].architecture, "the one the run's config names"
    assert training["tracking"]["arch"] is arch, "and the tracked run names that same one"


def test_the_architecture_the_command_line_names_reaches_the_model(training):
    """A slope asked for on the command line is the slope the builder is given."""
    train_module.main(
        ["--dataset", OTHER_DATASET, "--name", "trial", "--folds", str(FIXTURE_FOLDS),
         "--negative-slope", "0.3", "--no-track"]
    )

    arch = training["model_args"]["arch"]
    assert arch.negative_slope == 0.3
    assert training["save_run"]["config"].architecture is arch


def test_the_model_diagram_stays_out_of_the_tracked_run(training):
    """The layer list travels as data, so the picture of the same thing is not uploaded."""
    train_module.train(_cfg())

    assert training["tracked"].logged["files"] == [
        runs.MANIFEST_NAME, runs.TRAINING_CURVES_NAME
    ]
