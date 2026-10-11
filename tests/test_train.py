"""Importing the training module must not train, and a run must follow its config.

The module used to be a script: four wildcard imports, a hardcoded dataset path and a
hardcoded wavenumber range, all at module level, so importing it started a training run
and nothing about it could be reused or tested. These tests pin both halves of the fix,
using a dataset path and a wavenumber range that are deliberately not the defaults.
"""

from __future__ import annotations

import argparse
import importlib
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import ramanspy as rp
import torch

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

#: A network small enough to fit in milliseconds on a processor, in the shape of the shipped
#: one: three convolutional blocks, a wide dense layer with a tanh, a pool over it and a
#: classifier. These tests run the training loop itself rather than a stand-in for it, so the
#: network has to be real and cheap at once, and a fit of the shipped twenty million parameters
#: over fifty epochs is neither. The shipped architecture's layer list and parameter count are
#: pinned in ``test_model.py``, which is where a change to the network belongs.
FIXTURE_ARCHITECTURE = replace(
    CNN_CONFIG, conv_filters=(2, 2, 2), conv_kernel_sizes=(3, 3, 3), dense_units=8
)

#: Epochs a fixture fit runs for. Below the early-stop patience, so the stop cannot fire and
#: every fold runs exactly this many epochs: a test that needs to know how long a fit ran reads
#: a number rather than whatever the loss happened to do.
FIXTURE_EPOCHS = 2


def _cfg(**overrides):
    """The shipped config with the fixture's dataset, fold count, network and any test's own settings."""
    fixture = {
        "dataset": OTHER_DATASET,
        "name": "trial",
        "folds": FIXTURE_FOLDS,
        "epochs": FIXTURE_EPOCHS,
        "architecture": FIXTURE_ARCHITECTURE,
    }
    return replace(TRAIN_CONFIG, **{**fixture, **overrides})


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
    assert args.batch_size == TRAIN_CONFIG.batch_size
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
         "--epochs", "5", "--batch-size", "64",
         "--validation-fraction", "0.3", "--lr-drop-factor", "0.6",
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
    assert args.batch_size == 64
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
    recorded = {"run_dir": _FakeRunDir(), "monitors": []}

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

    def fake_builder(name, real_builder):
        """Wraps one architecture, recording the arguments it was asked for.

        The builder is wrapped rather than replaced, because the loop that does the fitting is
        the real one now and a stand-in model would leave it nothing to fit. One model per call,
        because each fold builds its own: a single model handed back to every fold would record
        only the last fold's fit and would hide a fold that never ran.
        """

        def build(num_classes, input_size, cfg=None):
            recorded["model_args"] = {
                "num_classes": num_classes, "input_size": input_size, "model": name,
                "arch": cfg,
            }
            model = real_builder(num_classes, input_size, cfg)
            recorded.setdefault("models", []).append(model)
            return model

        return build

    for name, builder in list(train_module.MODELS.items()):
        monkeypatch.setitem(train_module.MODELS, name, fake_builder(name, builder))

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

    # The folds are fitted on the processor here, whatever the machine running the suite has,
    # so a test does not wait on a card to be initialised for a network of a few hundred
    # parameters. Which device a real run picks is asserted where it is resolved.
    monkeypatch.setattr(train_module, "resolve_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        train_module, "_seed_the_fold",
        lambda seed: recorded.setdefault("seeds", []).append(seed),
    )

    # The two monitors a watched fit is driven by are recorded as they are built, so the
    # settings the loop hands them can be read back rather than inferred from the curve.
    real_plateau = train_module.Plateau

    def recording_plateau(optimizer, cfg):
        monitor = real_plateau(optimizer, cfg)
        recorded["monitors"].append(monitor)
        return monitor

    monkeypatch.setattr(train_module, "Plateau", recording_plateau)

    real_early_stop = train_module.EarlyStop

    def recording_early_stop(patience, min_delta=0.0):
        monitor = real_early_stop(patience, min_delta)
        recorded["monitors"].append(monitor)
        return monitor

    monkeypatch.setattr(train_module, "EarlyStop", recording_early_stop)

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

        def log_shifts(self, shifts):
            self.logged["shifts"] = list(shifts)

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
    assert all(
        record["epochs_run"] == 5 for record in training["save_run"]["folds"]
    ), "the epoch count is read from the config, and five is below the patience that would end a fit early"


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
    training part, and the two together are that whole part, so the held-out spectra take no
    part in the fit at all.
    """
    cfg = _cfg(epochs=5, validation_fraction=0.2, lr_drop_factor=0.5, lr_patience=2,
               early_stop_patience=7, min_delta=0.01)
    train_module.train(cfg)

    histories = training["curves"]["histories"]
    for history, record in zip(histories, training["save_run"]["folds"]):
        assert record["n_test"] == 8, "the fixture deals four spectra of each mineral into each fold"
        assert record["n_fit"] + record["n_validation"] == record["n_train"], (
            "what the fit trains on and what it watches are the two parts of the fold's training set"
        )
        assert len(history["loss"]) == record["epochs_run"] <= 5, (
            "the epoch count stays a cap rather than the schedule"
        )
        assert len(history["val_loss"]) == record["epochs_run"], (
            "one validation loss per epoch, from the slice the fold watches"
        )

    monitors = training["monitors"]
    assert {type(monitor).__name__ for monitor in monitors} == {"Plateau", "EarlyStop"}, (
        "the fit is stopped by the loss it watches and its rate is scheduled by it, and nothing else"
    )
    assert len(monitors) == 2 * FIXTURE_FOLDS, "one of each per fold, so no fold is left unscheduled"

    for plateau, stop in zip(monitors[0::2], monitors[1::2]):
        assert (plateau.factor, plateau.patience, plateau.min_delta) == (0.5, 2, 0.01)
        assert (stop.patience, stop.min_delta) == (7, 0.01)
        assert plateau.optimizer.param_groups[0]["lr"] == pytest.approx(
            cfg.architecture.learning_rate * plateau.factor ** plateau.drops
        ), "the rate is scheduled on the optimiser the fold trains with, and by its factor alone"


def test_a_fit_with_nothing_to_watch_runs_its_epoch_cap_in_full(training):
    """With no validation curve there is nothing for either monitor to read, so neither is given.

    Every class here has more than one spectrum, so an empty slice is asked for rather than
    forced by the fixture; the run is the one case where the epoch count is the schedule.
    """
    train_module.train(_cfg(validation_fraction=0.0, epochs=5))

    assert training["monitors"] == [], "nothing to watch, so nothing to read it with"

    for history, record in zip(training["curves"]["histories"], training["save_run"]["folds"]):
        assert "val_loss" not in history and "val_accuracy" not in history
        assert len(history["loss"]) == 5, "with nothing to end it, the fit runs its cap in full"
        assert record["epochs_run"] == 5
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

    metrics = saved["metrics"]
    assert 0.0 <= metrics["test_accuracy"] <= 1.0 and metrics["test_loss"] > 0.0, (
        "the score has to be measured on the held-out spectra and travel with the run"
    )
    assert metrics["n_folds"] == FIXTURE_FOLDS
    assert metrics["test_accuracy"] == pytest.approx(
        sum(record["test_accuracy"] for record in saved["folds"]) / FIXTURE_FOLDS
    ), "the run's number is the mean over the folds, and the fold rows are what it was taken over"
    assert metrics["test_accuracy_std"] >= 0.0
    assert metrics["epochs_run"] == FIXTURE_FOLDS * FIXTURE_EPOCHS, (
        "how long the fits ran cannot be recovered from the config, so the run totals it"
    )

    for history, record in zip(training["curves"]["histories"], saved["folds"]):
        assert record["best_epoch"] == int(np.argmin(history["val_loss"])), (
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

    saved = training["save_run"]
    assert 1 <= saved["metrics"]["saved_fold"] <= FIXTURE_FOLDS, (
        "the record names which fold's weights it carries, counted from one"
    )
    assert saved["model"] is training["models"][saved["metrics"]["saved_fold"] - 1], (
        "the weights that travel are the ones of the fold the record names"
    )


def test_the_run_directory_is_there_before_the_run_writes_into_it(training):
    """The curves and the manifest are written into the run's directory, so it has to exist first.

    A run under a name used for the first time is the ordinary case, and creating the
    directory only when the manifest was saved left that run with nowhere to write.
    """
    train_module.train(_cfg())

    assert training["run_dir"].created == [{"parents": True, "exist_ok": True}]


def test_the_score_is_measured_on_the_held_out_spectra(training):
    """The accuracy a report quotes is the model's on the spectra it did not train on.

    Every fold's model is scored on the spectra that fold held out, and the folds between
    them hold out every spectrum exactly once: that is what makes the mean over the folds a
    score over the whole set rather than over a sample of it.
    """
    train_module.train(_cfg())

    folds = training["save_run"]["folds"]
    assert len(folds) == FIXTURE_FOLDS, "one model is fitted and scored per fold, none of them twice"
    assert sum(record["n_test"] for record in folds) == 16, (
        "the folds between them hold out all sixteen spectra of the fixture"
    )
    assert all(record["n_fit"] == record["n_augmented"] for record in folds), (
        "the fixture adds no copies, so what a fold fits is what it trained on"
    )


def test_the_class_by_class_report_is_taken_over_every_fold_pooled(training):
    """One report over the whole set, not one per fold: the classes are what it is broken down by."""
    train_module.train(_cfg())

    assert len(training["models"]) == FIXTURE_FOLDS, "a model is built for each fold"
    scores = training["tracked"].logged["scores"]
    assert set(scores["per_class"]) == {"calcite", "quartz"}
    assert len(scores["confusion_matrix"]) == 2


def test_the_run_reports_top3_and_the_confidence_gap_beside_the_accuracy(training):
    """Three numbers about the same held-out spectra, each answering a different question.

    Top-3 is an accuracy over the three best guesses, so it cannot be below the top-1 one; the
    confidence gap is a margin between two probabilities, so it lies in the unit interval. Both
    are reported for the run and for every fold, since a run whose folds disagreed carries the
    same mean as one whose folds agreed.
    """
    train_module.train(_cfg())

    metrics = training["save_run"]["metrics"]
    assert 1.0 >= metrics["test_top3"] >= metrics["test_accuracy"] >= 0.0
    assert 1.0 >= metrics["test_confidence_gap"] >= 0.0
    assert metrics["test_top3_std"] >= 0.0 and metrics["test_confidence_gap_std"] >= 0.0

    folds = training["save_run"]["folds"]
    assert all("test_top3" in record and "confidence_gap" in record for record in folds)
    assert all(record["test_top3"] >= record["test_accuracy"] for record in folds)


def test_the_run_scores_the_held_out_spectra_at_every_swept_shift(training):
    """One row per shift the config names, in the order it names them, over the same spectra.

    The sweep is what the paper's robustness table is: the held-out spectra are moved along the
    axis and scored again. Every row therefore covers the same spectra as the run's own score,
    or the rows would be a comparison of different sets rather than of the same set at different
    shifts.
    """
    train_module.train(_cfg(sweep_shifts=(0, 12)))

    shifts = training["save_run"]["shifts"]
    assert [row["shift"] for row in shifts] == [0, 12], (
        "the rows follow the config's order, so the sweep reads as a curve"
    )
    assert all(row["n"] == 16 for row in shifts), "every row covers the whole held-out set"
    assert all(row["top3"] >= row["top1"] for row in shifts)
    assert training["tracked"].logged["shifts"] == shifts, (
        "the tracked copy holds the same rows the run directory does"
    )


def test_the_unmoved_row_repeats_the_run_s_own_score(training):
    """A shift of zero is the spectra as recorded, so its row is the score the run reports.

    Pinning this is what makes the rest of the sweep read as a departure from a known point: a
    row at zero that disagreed with the run's own numbers would mean the two were measured over
    different spectra, or summarised in different ways. The accuracy behind the row is the same
    counts read as a float32 mean in the one place and as a fraction in the other, which is where
    the tolerance comes from.
    """
    train_module.train(_cfg())

    metrics = training["save_run"]["metrics"]
    unmoved = next(row for row in training["save_run"]["shifts"] if row["shift"] == 0)
    assert unmoved["n"] == 16
    assert unmoved["top1"] == pytest.approx(metrics["test_accuracy"], abs=1e-6)
    assert unmoved["top1_std"] == pytest.approx(metrics["test_accuracy_std"], abs=1e-6)
    assert unmoved["top3"] == metrics["test_top3"]
    assert unmoved["top3_std"] == metrics["test_top3_std"]
    assert unmoved["confidence_gap"] == metrics["test_confidence_gap"]
    assert unmoved["confidence_gap_std"] == metrics["test_confidence_gap_std"]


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
    """The initial weights come from a generator of the framework's own, so it is seeded too.

    Without this, two runs of the same config would share a dataset and a deal and still
    produce different models, which is the case the repeatability check exists to rule out.
    Each fold takes the run's seed and its own number, so the folds are independent fits of
    one recipe and the whole run still repeats from the one number.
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
    """Cost is recorded beside the score: the loop times each epoch as it runs it."""
    train_module.train(_cfg())

    total, per_epoch = training["tracked"].logged["durations"]
    assert total >= 0.0
    assert len(per_epoch) == training["save_run"]["metrics"]["epochs_run"], (
        "one time per epoch run, over the folds between them"
    )
    assert all(seconds >= 0.0 for seconds in per_epoch)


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
    with pytest.raises(ValueError, match="not an architecture this project builds"):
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


def test_the_tracked_run_carries_the_files_the_directory_holds(training):
    """The layer list travels as data, and the two files a run writes are what is uploaded."""
    train_module.train(_cfg())

    assert training["tracked"].logged["files"] == [
        runs.MANIFEST_NAME, runs.TRAINING_CURVES_NAME
    ]
