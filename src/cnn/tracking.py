"""An optional MLflow mirror of a training run, alongside its run directory."""

from __future__ import annotations

import logging
import os
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from src import paths

logger = logging.getLogger(__name__)

#: The experiment runs are filed under. One experiment for every dataset, the dataset being a
#: tag on each run instead, so runs over different tiers stay comparable.
EXPERIMENT_NAME = "raman-cnn"

#: The file store a run writes to when no tracking server is configured.
MLRUNS_DIRNAME = "mlruns"

#: The environment variable MLflow itself reads to locate a tracking server, read here too so
#: this module and MLflow cannot disagree about where a run went.
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"

#: The artifact the layer list of the built model is uploaded as. JSON rather than a tag, since
#: a layer list grows with the network and MLflow caps a param and a tag at a few thousand
#: characters.
ARCHITECTURE_ARTIFACT = "architecture.json"

#: The artifact the per-class held-out scores and the confusion matrix are uploaded as. JSON,
#: since the class list grows with the dataset.
CLASS_SCORES_ARTIFACT = "class_scores.json"

#: The artifact the per-class counts and weights are uploaded as.
CLASS_BALANCE_ARTIFACT = "class_balance.json"

#: The artifact the held-out spectra are listed in, by the fields that name a measurement.
HELD_OUT_ARTIFACT = "held_out.json"

#: The artifact the per-fold scores and sizes are uploaded as, one entry per fold.
FOLD_SCORES_ARTIFACT = "fold_scores.json"

#: The artifact the score at each swept shift is uploaded as, one entry per shift. The run
#: directory's manifest holds the same rows.
SHIFT_SCORES_ARTIFACT = "shift_scores.json"

#: The artifact the recorded package versions are uploaded as. The manifest already holds the
#: same mapping.
PACKAGE_VERSIONS_ARTIFACT = "package_versions.json"


def _mlflow():
    """The mlflow module, or None when the tracking extra is not installed."""
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def available():
    """Whether MLflow is installed."""
    return _mlflow() is not None


def git_revision(root=None):
    """The commit the code was at, and whether the tree had uncommitted changes.

    Args:
        root (str | Path | None): The repository to ask. Defaults to this package's own
            checkout.

    Returns:
        dict: commit, the full commit hash, or "not recorded" when git is missing or the
        directory is not a checkout; and dirty, whether tracked files have uncommitted
        changes, or None when that could not be read.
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

    The MLFLOW_TRACKING_URI environment variable wins when it is set; otherwise the store is
    a file store under <artifacts>/mlruns.

    Args:
        root (str | Path | None): An artifacts directory to use instead of the project's own.

    Returns:
        str: The configured tracking URI, or a file URI under <artifacts>/mlruns.
    """
    configured = os.environ.get(TRACKING_URI_ENV)
    if configured:
        return configured
    base = paths.artifacts_dir() if root is None else Path(root)
    return (base / MLRUNS_DIRNAME).as_uri()


class TrackedRun:
    """What a training run logs through, and inert when nothing is listening.

    Every method returns early when there is no MLflow run behind it.
    """

    def __init__(self, mlflow_module=None, run_id=None):
        """Holds the MLflow module and run id a run logs through.

        Args:
            mlflow_module: The imported mlflow module, or None when tracking is off.
            run_id (str | None): The MLflow run's id, or None when there is no run.
        """
        self._mlflow = mlflow_module
        self.run_id = run_id

    @property
    def tracked(self):
        """Whether this run is being recorded in MLflow."""
        return self._mlflow is not None

    def log_history(self, histories):
        """The per-epoch curves of every fold, as the metrics MLflow plots.

        Each value is logged at its epoch as fold<N>_<key>, since the folds stop after
        different numbers of epochs.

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

        The entries are uploaded together as one artifact.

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

        The rows are uploaded as one artifact, the unmoved shift included.

        Args:
            shifts (Sequence[dict]): One entry per swept shift, as the training flow recorded it:
                the shift in grid points, and what the pooled held-out spectra scored at it.
        """
        if not self.tracked:
            return
        self._mlflow.log_dict(list(shifts), SHIFT_SCORES_ARTIFACT)

    def log_data(self, counts, class_balance):
        """How much data the run read, and how each fold's split weighted the classes.

        The counts are logged as params, and the per-fold class balance is uploaded as one
        artifact.

        Args:
            counts (dict): What the dataset held, the same whichever fold is looked at, logged
                as params, for example {"n_folds": 5, "n_spectra": 300, "n_classes": 40}.
            class_balance (dict): Per-class training and augmented counts and the weight the fit
                was given, keyed by fold.
        """
        if not self.tracked:
            return
        self._mlflow.log_params({key: str(value) for key, value in counts.items()})
        self._mlflow.log_dict(class_balance, CLASS_BALANCE_ARTIFACT)

    def log_class_scores(self, scores):
        """The held-out scores per class, and where the model put each spectrum.

        The macro recall and f1 are logged as test_macro_recall and test_macro_f1; the
        per-class detail and the confusion matrix go up as one artifact.

        Args:
            scores (dict): Held-out scores per class, with the macro row, the labels and the
                confusion matrix, as class_scores returns them.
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

        The entry list is uploaded as one artifact, each entry naming a substance's mineral and
        wavelength and the archive's identifier for the sample. Under cross-validation every
        spectrum is held out once, so the list is the whole screened set.

        Args:
            held_out (Sequence[dict]): One entry per held-out spectrum, as the training flow
                recorded it.
        """
        if not self.tracked:
            return
        self._mlflow.log_dict(list(held_out), HELD_OUT_ARTIFACT)

    def log_durations(self, total_seconds, per_epoch):
        """How long the fit took, in total and epoch by epoch.

        The total is logged as train_seconds, and each epoch's time as epoch_seconds at its step.

        Args:
            total_seconds (float): The whole fit's wall-clock time.
            per_epoch (Sequence[float]): One time per epoch, in epoch order.
        """
        if not self.tracked:
            return
        self._mlflow.log_metric("train_seconds", float(total_seconds))
        for step, value in enumerate(per_epoch):
            self._mlflow.log_metric("epoch_seconds", float(value), step=step)

    def log_manifest(self, manifest):
        """The facts only the run's record knows, written as tags and as one small artifact.

        num_classes, dataset_hash, dataset_order and created are set as tags. The architecture
        and the package versions are uploaded as artifacts, with total_params as a param.

        Args:
            manifest (RunManifest): The run's record, read for the digests, the architecture and
                the package versions.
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

        Args:
            paths (Sequence[str | Path]): The files to upload.
        """
        if not self.tracked:
            return
        for path in paths:
            path = Path(path)
            if path.is_file():
                self._mlflow.log_artifact(str(path))


@contextmanager
def run(cfg, run_name, arch=None, enabled=True, root=None):
    """Records a training run in MLflow for the duration of the with block.

    Yields a TrackedRun whose run_id the caller writes into the run's own manifest. When
    tracking is off or MLflow is not installed, the yielded object is inert.

    Args:
        cfg (TrainConfig): The settings, logged as the run's params.
        run_name (str): The run directory's name, used as the MLflow run's name and recorded
            as a tag.
        arch (CnnConfig, optional): The architecture the model is built from, logged beside the
            training settings. None logs the training settings alone.
        enabled (bool): Whether to track at all. False is the command line's --no-track.
        root (str | Path | None): An artifacts directory to keep the file store in. See
            tracking_uri.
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

    # Params are stringified because MLflow stores a param as text, which a config's None and
    # folders tuple would otherwise fail. The architecture's settings go in the same set, both
    # being flat records of scalars with no name in common. A field holding a nested config is
    # skipped, since its architecture is passed in as arch. name is skipped, since an auto-named
    # run leaves it None and the run's real name is its MLflow run name and tag.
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
