"""An optional MLflow mirror of a training run, alongside its run directory.

``src/cnn/runs.py`` writes the record: one directory holding the model, the encoder, the
manifest and the figures, which is what a prediction loads and what a reported number is
defended from. This module adds a second, queryable copy of the same facts in MLflow, so
runs can be searched and compared without walking the filesystem. The directory stays
authoritative, and the two records point at each other: the MLflow run is named after the
run directory, and the manifest carries the MLflow run's id.

The tracked copy also carries facts the directory does not, because they are diagnostics
rather than something a prediction loads: how the split balanced the classes, which spectra
were held out, what the model scored class by class, how long the fit took, and the commit
the code was at. A number is only defensible with these beside it, and none of them can be
recovered from the run directory alone.

MLflow is an optional dependency. When the tracking extra is not installed, or a run is
told not to track, every call here is inert and the run proceeds untracked, because a
tracker is a convenience rather than something training needs.

The store is a local file store under the artifacts directory by default, so tracking a
run needs no server. Setting ``MLFLOW_TRACKING_URI`` points MLflow and this module at a
server instead. That default is why the dependency is held below MLflow 3, which refuses
the filesystem backend unless it is opted out of.
"""

from __future__ import annotations

import logging
import os
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from src import paths

logger = logging.getLogger(__name__)

#: The experiment runs are filed under. One experiment rather than one per dataset, so
#: runs over different tiers stay comparable; the dataset is a tag on each run instead.
EXPERIMENT_NAME = "raman-cnn"

#: The file store a run writes to when no tracking server is configured.
MLRUNS_DIRNAME = "mlruns"

#: The environment variable MLflow itself reads to locate a tracking server. Read here too
#: so this module and MLflow cannot disagree about where a run went.
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"

#: The artifact the layer list of the built model is uploaded as. JSON rather than a tag,
#: because MLflow caps a param and a tag at a few thousand characters and a layer list grows
#: with the network, and because a run's architecture is worth reading as data rather than as
#: the diagram beside it, which cannot be searched or diffed.
ARCHITECTURE_ARTIFACT = "architecture.json"

#: The artifact the per-class held-out scores and the confusion matrix are uploaded as. The
#: class list grows with the dataset, so this is JSON for the same reason as the layer list.
CLASS_SCORES_ARTIFACT = "class_scores.json"

#: The artifact the per-class counts and weights are uploaded as.
CLASS_BALANCE_ARTIFACT = "class_balance.json"

#: The artifact the held-out spectra are listed in, by the fields that name a measurement.
HELD_OUT_ARTIFACT = "held_out.json"

#: The artifact the per-fold scores and sizes are uploaded as, one entry per fold.
FOLD_SCORES_ARTIFACT = "fold_scores.json"

#: The artifact the score at each swept shift is uploaded as, one entry per shift. The run
#: directory's manifest holds the same rows, and they are uploaded as well because a sweep is
#: read beside the runs it is compared with rather than one run at a time.
SHIFT_SCORES_ARTIFACT = "shift_scores.json"

#: The artifact the recorded package versions are uploaded as. A version per package
#: outgrows the tag budget, and the manifest already holds the same mapping.
PACKAGE_VERSIONS_ARTIFACT = "package_versions.json"


def _mlflow():
    """The mlflow module, or None when the tracking extra is not installed.

    Imported inside the function rather than at module level, so importing this module is
    cheap and works in an environment that has no MLflow.
    """
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def available():
    """Whether MLflow is installed, so a caller can say a run went untracked."""
    return _mlflow() is not None


def git_revision(root=None):
    """The commit the code was at, and whether the tree had uncommitted changes.

    A run's numbers depend on the code that produced them as much as on the data, and the
    manifest's digests cover neither. Only the checkout knows its own revision, so it is
    read from git rather than recorded in a file the run also writes.

    Args:
        root (str | Path | None): The repository to ask. Defaults to this package's own
            checkout, since a run's artifacts directory is not where its code lives.

    Returns:
        dict: ``commit``, the full commit hash, or ``"not recorded"`` when git is missing
        or the directory is not a checkout; and ``dirty``, whether tracked files have
        uncommitted changes, or None when that could not be read.
    """
    directory = str(paths.REPO_ROOT if root is None else Path(root))
    try:
        commit = subprocess.run(
            ["git", "-C", directory, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", directory, "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "not recorded", "dirty": None}
    return {"commit": commit or "not recorded", "dirty": bool(status.strip())}



def tracking_uri(root=None):
    """Where MLflow keeps its runs.

    The environment variable wins when it is set, so pointing at a server needs no config
    field. Otherwise the store is a file store under ``<artifacts>/mlruns``, which needs
    no server and sits inside the directory the repository already ignores.

    Args:
        root (str | Path | None): An artifacts directory to use instead of the project's
            own. Tests pass a temporary directory here.
    """
    configured = os.environ.get(TRACKING_URI_ENV)
    if configured:
        return configured
    base = paths.artifacts_dir() if root is None else Path(root)
    return (base / MLRUNS_DIRNAME).as_uri()


class TrackedRun:
    """What a training run logs through, and inert when nothing is listening.

    Every method returns early when there is no MLflow run behind it, so the training flow
    calls them without asking whether tracking is on.
    """

    def __init__(self, mlflow_module=None, run_id=None):
        self._mlflow = mlflow_module
        self.run_id = run_id

    @property
    def tracked(self):
        """Whether this run is being recorded in MLflow."""
        return self._mlflow is not None

    def log_history(self, histories):
        """The per-epoch curves of every fold, as the metrics MLflow plots.

        Logged step by step rather than as a final pair of numbers, so the MLflow chart and
        ``training_curves.png`` are drawn from the same values. A fold's curves carry the fold's
        number in their name, because the folds stop after different numbers of epochs and
        MLflow would otherwise overwrite one fold's line with the next fold's at every epoch the
        two share.

        Args:
            histories (Sequence[dict]): One entry per fold, in fold order, each mapping a curve's
                name to one value per epoch.
        """
        if not self.tracked:
            return
        for number, history in enumerate(histories, start=1):
            for key, values in history.items():
                for step, value in enumerate(values):
                    self._mlflow.log_metric(f"fold{number}_{key}", float(value), step=step)

    def log_metrics(self, metrics):
        """The scores the finished model was measured at on the held-out spectra."""
        if not self.tracked:
            return
        self._mlflow.log_metrics({key: float(value) for key, value in metrics.items()})

    def log_folds(self, folds):
        """What each cross-validation fold scored, and how much data it trained on.

        The run's metrics are the mean over the folds, which is the number a report quotes but
        which hides whether the folds agreed: four folds at 0.8 and one at 0.2 average to the
        same 0.68 as five folds all at 0.68, and the two are not the same result. The fold by
        fold numbers are therefore uploaded as one artifact rather than folded into the mean.

        Args:
            folds (Sequence[dict]): One entry per fold, as the training flow recorded it: what
                the fold scored, how long it ran for, and how many spectra of each class it
                trained on.
        """
        if not self.tracked:
            return
        self._mlflow.log_dict(list(folds), FOLD_SCORES_ARTIFACT)

    def log_shifts(self, shifts):
        """What the held-out spectra scored once they were moved along the axis.

        A single accuracy says how often the model was right on the spectra as they were
        recorded, and nothing about how far a measurement may drift before it is not. The sweep
        is recorded row by row, including the unmoved row, so the curve of a score against a
        shift is readable from the tracked run rather than only its value at zero.

        Args:
            shifts (Sequence[dict]): One entry per swept shift, as the training flow recorded
                it: the shift in grid points, and what the pooled held-out spectra scored at it.
        """
        if not self.tracked:
            return
        self._mlflow.log_dict(list(shifts), SHIFT_SCORES_ARTIFACT)

    def log_data(self, counts, class_balance):
        """How much data the run read, and how each fold's split weighted the classes.

        The class weights are computed from the split at run time, so two runs can share
        every setting in the config and still train differently because their tiers
        balance the classes differently. The counts and the weights are recorded so such a
        pair can be told apart without recomputing them from the data.

        Args:
            counts (dict): What the dataset held, which is the same whichever fold is looked
                at, logged as params, for example
                ``{"n_folds": 5, "n_spectra": 300, "n_classes": 40}``.
            class_balance (dict): Per-class training and augmented counts and the weight
                the fit was given, keyed by fold and uploaded as one small artifact.
        """
        if not self.tracked:
            return
        self._mlflow.log_params({key: str(value) for key, value in counts.items()})
        self._mlflow.log_dict(class_balance, CLASS_BALANCE_ARTIFACT)

    def log_class_scores(self, scores):
        """The held-out scores per class, and where the model put each spectrum.

        The aggregate accuracy is already a metric. The macro averages are logged beside
        it because a run that scores well on the classes it saw most and poorly on the
        rest carries the same accuracy as an even run, and the two are not the same
        result. The per-class detail and the confusion matrix go up as one artifact, since
        the class list grows with the dataset.
        """
        if not self.tracked:
            return
        macro = scores.get("macro", {})
        self._mlflow.log_metrics({
            "test_macro_recall": float(macro.get("recall", 0.0)),
            "test_macro_f1": float(macro.get("f1_score", 0.0)),
        })
        self._mlflow.log_dict(scores, CLASS_SCORES_ARTIFACT)

    def log_held_out(self, held_out):
        """Which spectra the score was measured on, by the fields that name a measurement.

        A held-out score is only meaningful against the set it was taken over. The run's
        digests pin the dataset, not which part of it was held out, so the held-out spectra
        are listed here: a replay that would hold out others, or a leak where the twin of a
        held-out measurement stayed in training, is then visible without re-running the
        split. Under cross-validation every spectrum is held out once, so the list is the whole
        screened set. Each entry carries the mineral and wavelength a substance is, and the
        archive's own identifier for the sample.
        """
        if not self.tracked:
            return
        self._mlflow.log_dict(list(held_out), HELD_OUT_ARTIFACT)

    def log_durations(self, total_seconds, per_epoch):
        """How long the fit took, in total and epoch by epoch.

        The total is what makes two runs comparable in cost; the per-epoch series is what
        shows a run whose epochs slowed part way, which a single number would hide.
        """
        if not self.tracked:
            return
        self._mlflow.log_metric("train_seconds", float(total_seconds))
        for step, value in enumerate(per_epoch):
            self._mlflow.log_metric("epoch_seconds", float(value), step=step)

    def log_manifest(self, manifest):
        """The facts only the run's record knows, written as tags and as one small artifact.

        The digests identify the data the run read and the order it read it in, and the
        architecture is the layer list of the model that was built. Both are read out of the
        manifest rather than measured again, so the two records cannot disagree about the
        same run. The parameter count goes up beside the layer list as a param, since a
        tag or an artifact cannot be sorted on the way a run's size would want.
        """
        if not self.tracked:
            return
        self._mlflow.set_tags({
            "num_classes": str(manifest.num_classes),
            "dataset_hash": manifest.dataset_hash or "not recorded",
            "dataset_order": manifest.dataset_order or "not recorded",
            "created": manifest.created,
        })
        if manifest.architecture:
            self._mlflow.log_dict(manifest.architecture, ARCHITECTURE_ARTIFACT)
            self._mlflow.log_params({"total_params": str(manifest.architecture["total_params"])})
        if manifest.package_versions:
            self._mlflow.log_dict(manifest.package_versions, PACKAGE_VERSIONS_ARTIFACT)

    def log_files(self, paths):
        """Copies the named files into the run, skipping any that is not there.

        The trained model is deliberately not among them: it is the largest thing a run
        writes, and the run directory already holds it.
        """
        if not self.tracked:
            return
        for path in paths:
            path = Path(path)
            if path.is_file():
                self._mlflow.log_artifact(str(path))


@contextmanager
def run(cfg, run_name, arch=None, enabled=True, root=None):
    """Records a training run in MLflow for the duration of the ``with`` block.

    Yields a ``TrackedRun`` whose ``run_id`` the caller writes into the run's own manifest,
    which is what makes the two records findable from each other. When tracking is off, or
    MLflow is not installed, the yielded object is inert and one line says why.

    Args:
        cfg (TrainConfig): The settings, logged as the run's params.
        run_name (str): The run directory's name, used as the MLflow run's name and
            recorded as a tag, so the two records are found by the same string.
        arch (CnnConfig, optional): The architecture the model is built from, logged beside
            the training settings so the two runs the same data can be told apart by the
            network rather than by their names. None logs the training settings alone.
        enabled (bool): Whether to track at all. False is the command line's ``--no-track``.
        root (str | Path | None): An artifacts directory to keep the file store in. See
            ``tracking_uri``.
    """
    mlflow_module = _mlflow() if enabled else None

    if mlflow_module is None:
        if enabled:
            logger.warning(
                "MLflow is not installed, so this run is not tracked. Install it with "
                "'pip install -e .[tracking]' to record runs."
            )
        else:
            logger.info("Tracking is off for this run, so nothing was sent to MLflow.")
        yield TrackedRun()
        return

    mlflow_module.set_tracking_uri(tracking_uri(root))
    mlflow_module.set_experiment(EXPERIMENT_NAME)

    # The params are stringified because MLflow stores a param as text, and a config holds
    # values such as None and the folders tuple that it would otherwise refuse. The
    # architecture's settings go in the same set: both are flat records of scalars, and no
    # name occurs in both, so one param set describes the settings and the network. A field
    # holding a nested config is skipped rather than stringified, since the architecture it
    # holds is passed in as ``arch``: writing the object out would record those same
    # settings a second time as a single unreadable blob. ``name`` is skipped for a
    # different reason: an auto-named run leaves it None, which would be logged as the
    # string "None" while the run's real name is its MLflow run name and its tag.
    settings = {
        key: value
        for key, value in asdict(cfg).items()
        if key != "name" and not isinstance(value, dict)
    }
    params = {key: str(value) for key, value in settings.items()}
    if arch is not None:
        params.update({key: str(value) for key, value in asdict(arch).items()})

    revision = git_revision()

    with mlflow_module.start_run(run_name=run_name) as active:
        tracked = TrackedRun(mlflow_module, active.info.run_id)
        mlflow_module.log_params(params)
        mlflow_module.set_tags({
            "run_directory": run_name,
            "git_commit": revision["commit"],
            "git_dirty": "not recorded" if revision["dirty"] is None else str(revision["dirty"]),
        })
        logger.info("Tracking run '%s' in MLflow as %s.", run_name, tracked.run_id)
        yield tracked
