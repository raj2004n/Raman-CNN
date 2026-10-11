"""One directory per training run, and the manifest that describes it.

Training writes the model, the label encoder, the weights and a ``run.json`` into a
single directory, and prediction loads all of them from that directory. The settings a
model was trained with therefore travel with the model instead of living as constants
in whichever script happens to load it.

The input length is the setting that matters most here. It decides how long a spectrum
is made before it reaches the network: the measured intensities are interpolated onto
an axis of that many points running from ``x_min`` to ``x_max``. Nothing recorded it
before, so the predicting script carried its own value and a model trained for one
length could be loaded by code that built spectra of another. A convolution accepts
either length, so the mistake was invisible.

A manifest also carries what a *replay* needs: the seed, the dataset it was trained on
and digests of that dataset's contents and of the order its files were read in, and the
versions of the packages that ran it. A reported accuracy is only defensible from the
run that produced it, and these are the facts that describe that run.

A run may also be mirrored into MLflow, which is a second copy of the same facts in a
form that can be searched. The manifest records the MLflow run's id when that happened, so
the directory and the tracked run can be found from each other.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import paths
from src.config import cnn_config
from src.cnn.model import MODELS

#: File names inside a run directory. ``model.pt`` holds the weights under the architecture
#: the manifest records, so there is no separate weights file to keep in step with it and no
#: pickled class definition either: the record names the settings and this repository holds the
#: builder.
MANIFEST_NAME = "run.json"
MODEL_NAME = "model.pt"
#: The model file runs were written with before the network was rebuilt in another framework.
#: Nothing loads one, since the weights are only half of what a model is and the other half was
#: the framework. The name is here so a directory holding one can be recognised, and the reason
#: it cannot be used said out loud rather than reported as a missing file.
LEGACY_MODEL_NAME = "model.keras"
ENCODER_NAME = "label_encoder.pkl"
TRAINING_CURVES_NAME = "training_curves.png"

RUNS_DIRNAME = "runs"

#: The distributions a run depends on directly, under the names they are installed as.
#: Recorded one by one rather than as a full environment freeze: these are what a result
#: depends on, and a few hundred transitive packages would bury them. ``scikit-learn``
#: rather than ``sklearn`` because that is the distribution name, whatever the import is
#: called. The names are the ones ``pyproject.toml`` declares, and a test asserts the two
#: lists agree, so a dependency added to one cannot go unrecorded by the other.
RECORDED_PACKAGES = (
    "torch",
    "numpy",
    "scipy",
    "scikit-learn",
    "ramanspy",
    "kneed",
    "pysptools",
    "pyyaml",
    "matplotlib",
    "pandas",
)

#: Read size when digesting a dataset file. Large enough that the 81 MB dataset is a
#: second of reading rather than thousands of small calls.
HASH_CHUNK_BYTES = 1 << 20


def package_versions(names=RECORDED_PACKAGES):
    """The installed version of each package a run depends on.

    Args:
        names: Distribution names to look up. Defaults to ``RECORDED_PACKAGES``.

    Returns:
        dict[str, str]: One entry per name. A package that is not installed is recorded
            as ``"not installed"`` rather than left out, since a missing entry reads as a
            name nobody asked for.
    """
    versions = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def dataset_files(root, folders, pattern):
    """The spectra files a run reads, in the order the loader reads them.

    The loader walks the folders in the order the config names them and the files of each
    folder in name order, so this list is what the train and test index arrays are
    positions in. A digest of it therefore says which order a run saw.

    Args:
        root (str | Path): The directory the archive was unpacked into.
        folders (Sequence[str]): The subdirectories the run reads.
        pattern (str): The glob the export file names match.

    Returns:
        list[Path]: The matching files, folder by folder.

    Raises:
        FileNotFoundError: The root is not a directory, which would otherwise be recorded
            as a run over no data.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory, so there is no dataset to digest")

    files = []
    for folder in folders:
        files.extend(sorted(entry for entry in (root / folder).glob(pattern) if entry.is_file()))
    return files


def hash_dataset(root, files, chunk_bytes=HASH_CHUNK_BYTES):
    """A digest of the spectra files' contents, so the data behind a number can be identified.

    Each file is digested over its bytes, the per-file digests are listed in sorted path
    order, and that list is digested again. Each line names the file by its path under the
    root, so two folders holding a file of the same name are two entries rather than one.
    Contents only: copying the root elsewhere, moving it, or touching a file's modification
    time leaves the digest alone, while editing, adding or removing a spectrum changes it.

    Args:
        root (str | Path): The directory the file paths are read against.
        files (Sequence[str | Path]): The files to digest.
        chunk_bytes (int): Read size per file.

    Returns:
        str: ``"sha256:<hex>"``.

    Raises:
        FileNotFoundError: No files were given, which would otherwise be recorded as the
            digest of an empty dataset.
    """
    root = Path(root).expanduser()
    if not files:
        raise FileNotFoundError(f"no spectra match under {root}, so there is no dataset to digest")

    digests = []
    for file in sorted(Path(file) for file in files):
        digest = hashlib.sha256()
        with open(file, "rb") as handle:
            for chunk in iter(lambda: handle.read(chunk_bytes), b""):
                digest.update(chunk)
        digests.append(f"{digest.hexdigest()}  {file.relative_to(root).as_posix()}")

    return "sha256:" + hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest()


def dataset_order_digest(root, files):
    """A digest of the spectra file names in the order the loader reads them.

    ``load_archive`` hands the spectra to training in the order it walks the folders, and
    the train and test index arrays are positions in that order. That order comes from
    ``glob``, so it is stable for a directory nobody touches and can differ for a fresh
    copy of the same data. This digest records which order a run saw, so a replay that
    would split the spectra a different way is detectable rather than silent.

    A name is recorded with its folder, since the same export name can appear in more than
    one folder.

    Args:
        root (str | Path): The directory the file paths are read against.
        files (Sequence[str | Path]): The files, in the order the loader reads them.

    Returns:
        str: ``"sha256:<hex>"`` over the file paths, in the order given.
    """
    root = Path(root).expanduser()
    names = [Path(file).relative_to(root).as_posix() for file in files]
    return "sha256:" + hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def model_architecture(model):
    """The built model as data: its name, its size, and one row per layer.

    What the layers were asked to be is a config. This is what they came out as, and the
    shapes are the part a config cannot state, since they follow from the input length. The
    layer list and the parameter count are what identify the network a run holds, so they are
    recorded here rather than left to the diagram a run used to write, which is a picture and
    can be neither searched nor diffed.

    The rows come from one forward pass of a dummy spectrum with a recording hook on every
    layer, because a torch model is a tree of containers that hold no shape of their own: the
    hook is the one place a layer's output is visible, and it reports the shape the layer
    actually produced. Containers are left out, so a row is a layer the same way it was when
    the layers were read off the model directly. The leading axis is written as None rather
    than as the single dummy spectrum that was passed, since a layer's shape in the record is
    a shape for any number of spectra.

    Args:
        model: A built ``RamanCnnLiu``, the one ``save_run`` is writing.

    Returns:
        dict: The model's name, its total parameter count, and its layers in the order they
        run, each with its name, its class, its output shape and its parameter count.
    """
    shapes = {}
    handles = [
        layer.register_forward_hook(
            lambda layer, inputs, output, name=name: shapes.__setitem__(
                name, (None, *(int(size) for size in output.shape[1:]))
            )
        )
        for name, layer in model.named_modules()
        if name and not isinstance(layer, nn.Sequential)
    ]

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(
                1, model.input_size, 1, dtype=torch.float32,
                device=next(model.parameters()).device,
            ))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    layers = []
    for name, layer in model.named_modules():
        if not name or isinstance(layer, nn.Sequential):
            continue
        layers.append({
            "name": name,
            "class": type(layer).__name__,
            "output_shape": list(shapes.get(name, ())),
            "params": int(sum(parameter.numel() for parameter in layer.parameters(recurse=False))),
        })

    return {
        "model": model.name,
        "total_params": int(sum(parameter.numel() for parameter in model.parameters())),
        "layers": layers,
    }


@dataclass(frozen=True)
class RunManifest:
    """What a model was trained with, as written to and read back from ``run.json``.

    Every field below ``classes`` has a default, so a manifest written before they
    existed still loads: a replay that is missing facts reports them as absent rather
    than refusing to open the run.

    Attributes:
        seed: The seed the run was trained under, or None for a manifest written before
            one was recorded.
        dataset: The dataset path as it was given, unexpanded, so it reads the way the
            command line that produced it did.
        dataset_hash: ``hash_dataset`` of the spectra files the run read.
        dataset_order: ``dataset_order_digest`` of them, which is what pins the order the
            train and test split was taken in.
        package_versions: The versions the run was trained with, from
            ``package_versions``.
        mlflow_run_id: The MLflow run this one was mirrored to, when tracking was on. It
            is what makes the directory findable from the tracked run and the tracked run
            findable from the directory. None when the run was not tracked.
        metrics: What the fitted model scored, from ``model.evaluate`` on the held-out
            spectra, averaged over the folds with the spread beside it.
        folds: One entry per cross-validation fold, holding what that fold scored, how long
            it ran for, and how many spectra of each class it trained on. It is empty for a
            manifest written before the run was cross-validated.
        shifts: One entry per shift the run swept, holding that shift in grid points and what
            the folds' held-out spectra scored once they were moved by it. It is empty for a
            manifest written before the sweep existed.
        config: The training config as it was passed, so the epoch cap and the
            augmentation counts travel with the run.
        architecture: The layer list of the model that was built, from ``model_architecture``,
            so which network a run holds is readable without opening the diagram or the
            weights file.
    """

    name: str
    created: str
    input_size: int
    num_classes: int
    x_min: float
    x_max: float
    classes: list = field(default_factory=list)
    seed: int | None = None
    dataset: str | None = None
    dataset_hash: str | None = None
    dataset_order: str | None = None
    package_versions: dict = field(default_factory=dict)
    mlflow_run_id: str | None = None
    metrics: dict = field(default_factory=dict)
    folds: list = field(default_factory=list)
    shifts: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    architecture: dict = field(default_factory=dict)

    def to_json(self):
        """The manifest as the text of a ``run.json``.

        Every field is written, including the ones still holding their default, so the
        file shows which facts the run recorded and which it never had.
        """
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text):
        """Rebuilds a manifest from the text of a ``run.json``."""
        return cls(**json.loads(text))


@dataclass(frozen=True)
class Run:
    """A run directory, its manifest, and the artifacts loaded out of it."""

    directory: Path
    manifest: RunManifest
    model: object
    encoder: object


def new_run_name(prefix="run"):
    """A run name that sorts by time, for when no name is given on the command line."""
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"


def runs_root(root=None):
    """The directory that holds every run.

    Args:
        root (str | Path | None): An artifacts directory to use instead of the
            project's own. Tests pass a temporary directory here.

    Returns:
        Path: ``<artifacts>/runs``.
    """
    base = paths.artifacts_dir() if root is None else Path(root)
    return base / RUNS_DIRNAME


def run_directory(name, root=None):
    """The directory for one named run.

    The directory is not created by this call.

    Args:
        name (str): The run name, as passed to training.

    Returns:
        Path: ``<artifacts>/runs/<name>``.
    """
    return runs_root(root) / name


def list_runs(root=None):
    """The names of the runs on disk, most recently created first.

    Args:
        root (str | Path | None): See ``runs_root``.

    Returns:
        list[str]: Names of directories that hold a manifest. Empty if there are none.
    """
    directory = runs_root(root)
    if not directory.is_dir():
        return []

    created = {}
    for child in directory.iterdir():
        manifest_path = child / MANIFEST_NAME
        if child.is_dir() and manifest_path.is_file():
            try:
                created[child.name] = RunManifest.from_json(manifest_path.read_text()).created
            except (json.JSONDecodeError, TypeError):
                # A directory someone has edited by hand is still a run; it just sorts
                # by name rather than by the time it was written.
                created[child.name] = ""

    return sorted(created, key=lambda name: (created[name], name), reverse=True)


def latest_run(root=None):
    """The most recently created run directory, or None if there are no runs."""
    names = list_runs(root)
    return run_directory(names[0], root) if names else None


def check_model_input_length(manifest, model_input_size):
    """Confirms a manifest and a model agree on how long a spectrum is.

    Args:
        manifest (RunManifest): The manifest that came with the model.
        model_input_size (int | None): The number of points the model was built for, which
            the model file itself records, or None when it does not say.

    Raises:
        ValueError: The model expects a different number of points per spectrum than
            the manifest claims. This is worth refusing rather than warning about:
            the network will accept whatever length it is handed, so a mismatch
            produces predictions from a model applied outside its training geometry.
    """
    if model_input_size is None:
        raise ValueError(
            "the model does not declare an input length, so the manifest cannot be checked"
        )
    if int(model_input_size) != int(manifest.input_size):
        raise ValueError(
            f"the model expects {int(model_input_size)} points per spectrum but {MANIFEST_NAME} "
            f"says {int(manifest.input_size)}, so the model and the manifest do not belong together"
        )


def check_axis_covers_training_range(manifest, spectral_axis):
    """Confirms the measured range covers what the model was trained on.

    Args:
        manifest (RunManifest): The manifest that came with the model.
        spectral_axis (np.ndarray): Raman shifts of the spectra about to be predicted.

    Raises:
        ValueError: The spectra do not span the training range. Interpolation onto
            the training axis fills anything outside the measured range with zeros,
            so the model would be shown padding that never appears in its training
            data, and its answer would depend on how narrow the measurement happened
            to be.
    """
    low = float(np.min(spectral_axis))
    high = float(np.max(spectral_axis))
    if low > manifest.x_min or high < manifest.x_max:
        raise ValueError(
            f"the spectra cover {low:.1f} to {high:.1f} cm^-1 but the model was trained on "
            f"{manifest.x_min:.1f} to {manifest.x_max:.1f} cm^-1; resampling outside the "
            f"measured range would pad the spectrum with zeros"
        )


def save_run(
    directory, config, model, encoder, metrics=None, folds=None, shifts=None, mlflow_run_id=None
):
    """Writes a trained model and everything needed to use and to re-run it into one directory.

    Args:
        directory (str | Path): Destination, usually from ``run_directory``. Its last
            path component is the run name recorded in the manifest, so the name a run
            is listed under and the name it reports cannot disagree.
        config (TrainConfig): The config the run was trained with. Every manifest field
            that comes from a setting is read out of it, so the record cannot disagree
            with what was trained: there is one object rather than two lists that have to
            be kept in step.
        model: The trained ``RamanCnnLiu``. Its architecture is described from the model itself,
            so the layer list in the record is the one that was built rather than a second
            reading of the settings it was built from.
        encoder: The fitted ``LabelEncoder`` that maps predictions back to minerals.
        metrics (dict, optional): What the fitted model scored, usually the loss and
            accuracy from ``model.evaluate`` on the held-out spectra, averaged over the
            cross-validation folds. Recorded as given.
        folds (list, optional): One entry per fold, as the training flow recorded it. It
            travels with the mean in ``metrics``, so a run whose folds disagreed can be
            told from one whose folds agreed.
        shifts (list, optional): One entry per swept shift, as the training flow recorded
            it. It travels with the mean in ``metrics`` for the same reason, since a score
            that only holds up at no shift is a different result from one that holds up
            across the sweep.
        mlflow_run_id (str, optional): The MLflow run this one was mirrored to, when
            tracking was on. None records a run that was not tracked, which is also what
            a manifest written before the field existed reads as.

    Returns:
        RunManifest: What was written, for the caller to report.

    Raises:
        FileNotFoundError: The dataset the config names is not there. The digest of it is
            part of the record, and a run whose data has gone cannot be replayed, so this
            is refused rather than recorded as a manifest with the hash left out.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    files = dataset_files(config.dataset, config.folders, config.file_pattern)

    manifest = RunManifest(
        name=directory.name,
        created=datetime.now().isoformat(timespec="seconds"),
        input_size=int(config.input_size),
        num_classes=len(getattr(encoder, "classes_", [])),
        x_min=float(config.x_min),
        x_max=float(config.x_max),
        classes=[str(label) for label in getattr(encoder, "classes_", [])],
        seed=config.seed,
        dataset=config.dataset,
        dataset_hash=hash_dataset(config.dataset, files),
        dataset_order=dataset_order_digest(config.dataset, files),
        package_versions=package_versions(),
        mlflow_run_id=mlflow_run_id,
        metrics=dict(metrics or {}),
        folds=list(folds or []),
        shifts=list(shifts or []),
        config=asdict(config),
        architecture=model_architecture(model),
    )

    # The weights travel with the length and the class count they were built for, so a model
    # file copied in from another run is caught against the manifest instead of being loaded
    # into a network of the wrong shape.
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_size": int(model.input_size),
            "num_classes": int(model.num_classes),
        },
        directory / MODEL_NAME,
    )
    with open(directory / ENCODER_NAME, "wb") as handle:
        pickle.dump(encoder, handle)
    (directory / MANIFEST_NAME).write_text(manifest.to_json())

    return manifest


def load_run(directory):
    """Loads a run directory and checks that its parts agree with each other.

    The model is rebuilt from the architecture the manifest records and the weights it holds
    are loaded into it, which is why a run directory is a record of settings as well as of
    numbers: the weights say nothing on their own about the network they were trained in.

    Args:
        directory (str | Path): A directory written by ``save_run``.

    Returns:
        Run: The directory, its manifest, its model and its label encoder.

    Raises:
        FileNotFoundError: The directory holds no manifest, so it is not a run.
        ValueError: The directory holds a model written by a framework this project no longer
            builds with, the manifest records no architecture to rebuild one from, the
            architecture is not one this project builds, or the model and the manifest
            disagree about the input length.
    """
    directory = Path(directory)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        available = list_runs()
        hint = f" Runs available: {', '.join(available)}." if available else ""
        raise FileNotFoundError(
            f"{directory} is not a run directory: it holds no {MANIFEST_NAME}.{hint}"
        )

    manifest = RunManifest.from_json(manifest_path.read_text())

    # A directory holding only the older model file gets said plainly rather than reported as a
    # file that is not there: the run is intact as a record and the model in it is not loadable,
    # and only one of those is worth acting on.
    if not (directory / MODEL_NAME).is_file() and (directory / LEGACY_MODEL_NAME).is_file():
        raise ValueError(
            f"{directory} holds a model saved as {LEGACY_MODEL_NAME}, which was written before "
            f"the network was rebuilt in another framework. The weights in it can only be read "
            f"back by the framework that wrote them, so this run has to be trained again to be "
            f"predicted from. Its {MANIFEST_NAME} is unchanged and still readable."
        )

    name = manifest.config.get("model")
    if name not in MODELS:
        raise ValueError(
            f"this run was built by the {name!r} architecture, which this project no longer "
            f"builds, so the network in {MODEL_NAME} cannot be rebuilt; the architectures it "
            f"builds are {', '.join(sorted(MODELS))}"
        )
    architecture = manifest.config.get("architecture")
    if not architecture:
        raise ValueError(
            f"{manifest_path.name} records no architecture, so the network in {MODEL_NAME} "
            f"cannot be rebuilt to load its weights into"
        )

    # Predicting is done on the processor: a run is loaded to classify a map, which is one pass
    # over spectra that are read from disk a row at a time, and a map's worth of pixels does not
    # pay for a transfer to a card and back.
    checkpoint = torch.load(directory / MODEL_NAME, map_location="cpu", weights_only=True)
    check_model_input_length(manifest, checkpoint.get("input_size"))
    model = MODELS[name](
        int(checkpoint["num_classes"]), int(manifest.input_size), cnn_config(architecture)
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with open(directory / ENCODER_NAME, "rb") as handle:
        encoder = pickle.load(handle)

    return Run(directory=directory, manifest=manifest, model=model, encoder=encoder)
