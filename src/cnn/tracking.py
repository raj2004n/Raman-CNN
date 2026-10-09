"""An optional MLflow mirror of a training run, alongside its run directory.

``src/cnn/runs.py`` writes the record: one directory holding the model, the encoder, the
manifest and the figures, which is what a prediction loads and what a reported number is
defended from. This module adds a second, queryable copy of the same facts in MLflow, so
runs can be searched and compared without walking the filesystem. The directory stays
authoritative, and the two records point at each other: the MLflow run is named after the
run directory, and the manifest carries the MLflow run's id.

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

    def log_history(self, history):
        """The per-epoch curves, as the metrics MLflow plots.

        Logged step by step rather than as a final pair of numbers, so the MLflow chart and
        ``training_curves.png`` are drawn from the same values.
        """
        if not self.tracked:
            return
        for key, values in history.history.items():
            for step, value in enumerate(values):
                self._mlflow.log_metric(key, float(value), step=step)

    def log_metrics(self, metrics):
        """The scores the finished model was measured at on the held-out spectra."""
        if not self.tracked:
            return
        self._mlflow.log_metrics({key: float(value) for key, value in metrics.items()})

    def log_manifest(self, manifest):
        """The facts only the run's record knows, written as tags and as one small artifact.

        The digests identify the data the run read and the order it read it in, and the
        architecture is the layer list of the model that was built. Both are read out of the
        manifest rather than measured again, so the two records cannot disagree about the
        same run.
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
    # settings a second time as a single unreadable blob.
    settings = {key: value for key, value in asdict(cfg).items() if not isinstance(value, dict)}
    params = {key: str(value) for key, value in settings.items()}
    if arch is not None:
        params.update({key: str(value) for key, value in asdict(arch).items()})

    with mlflow_module.start_run(run_name=run_name) as active:
        tracked = TrackedRun(mlflow_module, active.info.run_id)
        mlflow_module.log_params(params)
        mlflow_module.set_tags({"run_directory": run_name})
        logger.info("Tracking run '%s' in MLflow as %s.", run_name, tracked.run_id)
        yield tracked
