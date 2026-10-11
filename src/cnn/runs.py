"""One directory per training run, and the manifest that describes it."""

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

#: File names inside a run directory. model.pt holds the weights under the architecture the
#: manifest records, so there is no separate weights file to keep in step with it.
MANIFEST_NAME = "run.json"
MODEL_NAME = "model.pt"
#: The model file runs were written with before the network was rebuilt in another framework.
#: The name is here so a directory holding one can be recognised.
LEGACY_MODEL_NAME = "model.keras"
ENCODER_NAME = "label_encoder.pkl"
TRAINING_CURVES_NAME = "training_curves.png"

RUNS_DIRNAME = "runs"

#: The distributions a run depends on directly, under the names they are installed as.
#: scikit-learn rather than sklearn, since that is the distribution name and not the import.
#: The names are the ones pyproject.toml declares, and a test asserts the two lists agree.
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

#: Read size when digesting a dataset file.
HASH_CHUNK_BYTES = 1 << 20


def package_versions(names=RECORDED_PACKAGES):
    """The installed version of each package a run depends on.

    Args:
        names (Sequence[str]): Distribution names to look up. Defaults to RECORDED_PACKAGES.

    Returns:
        dict[str, str]: One entry per name, "not installed" for a package that is not
            installed.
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

    The folders are walked in the order the config names them and each folder's files in
    name order, which is the order the train and test index arrays are positions in.

    Args:
        root (str | Path): The directory the archive was unpacked into.
        folders (Sequence[str]): The subdirectories the run reads.
        pattern (str): The glob the export file names match.

    Returns:
        list[Path]: The matching files, folder by folder.

    Raises:
        FileNotFoundError: The root is not a directory.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory, so there is no dataset to digest")

    files = []
    for folder in folders:
        files.extend(sorted(entry for entry in (root / folder).glob(pattern) if entry.is_file()))
    return files


def hash_dataset(root, files, chunk_bytes=HASH_CHUNK_BYTES):
    """A digest of the spectra files' contents.

    Each file is digested over its bytes, the per-file digests are listed in sorted path
    order, and that list is digested again, each naming the file by its path under the root.
    The digest covers contents only, so moving the root or touching a file's modification
    time leaves it unchanged.

    Args:
        root (str | Path): The directory the file paths are read against.
        files (Sequence[str | Path]): The files to digest.
        chunk_bytes (int): Read size per file.

    Returns:
        str: "sha256:<hex>".

    Raises:
        FileNotFoundError: No files were given.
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

    The train and test index arrays are positions in that order, which comes from the folder
    walk. A name is recorded with its folder, since the same export name can appear in more
    than one folder.

    Args:
        root (str | Path): The directory the file paths are read against.
        files (Sequence[str | Path]): The files, in the order the loader reads them.

    Returns:
        str: "sha256:<hex>" over the file paths, in the order given.
    """
    root = Path(root).expanduser()
    names = [Path(file).relative_to(root).as_posix() for file in files]
    return "sha256:" + hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def model_architecture(model):
    """The built model as data: its name, its size, and one row per layer.

    The rows come from one forward pass of a dummy spectrum with a recording hook on every
    layer, which reports the shape each layer produced. Containers are left out, and the
    leading axis is written as None rather than as the single dummy spectrum passed.

    Args:
        model: A built RamanCnnLiu, the one save_run is writing.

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
    """What a model was trained with, as written to and read back from run.json.

    Every field below classes has a default, so a manifest written before they existed still
    loads, and a replay missing facts reports them as absent rather than refusing to open the
    run.

    Attributes:
        name (str): The run name, the directory's last path component.
        created (str): The ISO timestamp the manifest was written, to the second.
        input_size (int): The number of points a spectrum is resampled to before the network.
        num_classes (int): The number of classes the run was trained on.
        x_min (float): The low end of the training axis, in cm^-1.
        x_max (float): The high end of the training axis, in cm^-1.
        classes (list): The class labels, in label order, as the encoder names them.
        seed (int | None): The seed the run was trained under, or None for a manifest written
            before one was recorded.
        dataset (str | None): The dataset path as it was given, unexpanded.
        dataset_hash (str | None): hash_dataset of the spectra files the run read.
        dataset_order (str | None): dataset_order_digest of the same files, which pins the
            order the train and test split was taken in.
        package_versions (dict): The versions the run was trained with, from package_versions.
        mlflow_run_id (str | None): The MLflow run this one was mirrored to, when tracking was
            on. None when the run was not tracked.
        metrics (dict): What the fitted model scored, from model.evaluate on the held-out
            spectra, averaged over the folds with the spread beside it.
        folds (list): One entry per cross-validation fold, holding what that fold scored, how
            long it ran for, and how many spectra of each class it trained on. Empty for a
            manifest written before the run was cross-validated.
        shifts (list): One entry per shift the run swept, holding that shift in grid points and
            what the folds' held-out spectra scored once moved by it. Empty for a manifest
            written before the sweep existed.
        config (dict): The training config as it was passed.
        architecture (dict): The layer list of the model that was built, from
            model_architecture.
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
        """The manifest as the text of a run.json.

        Every field is written, including one still holding its default.
        """
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text):
        """Rebuilds a manifest from the text of a run.json.

        Args:
            text (str): The contents of a run.json.
        """
        return cls(**json.loads(text))


@dataclass(frozen=True)
class Run:
    """A run directory, its manifest, and the artifacts loaded out of it.

    Attributes:
        directory (Path): The run directory.
        manifest (RunManifest): Its run.json, as read back.
        model: The rebuilt model, with the weights from model.pt loaded.
        encoder: The fitted LabelEncoder that maps predictions back to minerals.
    """

    directory: Path
    manifest: RunManifest
    model: object
    encoder: object


def new_run_name(prefix="run"):
    """A run name that sorts by time.

    Args:
        prefix (str): The name's leading part. Defaults to "run".

    Returns:
        str: "<prefix>_<YYYYmmdd>_<HHMMSS>".
    """
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"


def runs_root(root=None):
    """The directory that holds every run.

    Args:
        root (str | Path | None): An artifacts directory to use instead of the project's own.

    Returns:
        Path: <artifacts>/runs.
    """
    base = paths.artifacts_dir() if root is None else Path(root)
    return base / RUNS_DIRNAME


def run_directory(name, root=None):
    """The directory for one named run.

    The directory is not created by this call.

    Args:
        name (str): The run name, as passed to training.
        root (str | Path | None): An artifacts directory to use instead of the project's own.

    Returns:
        Path: <artifacts>/runs/<name>.
    """
    return runs_root(root) / name


def list_runs(root=None):
    """The names of the runs on disk, most recently created first.

    Args:
        root (str | Path | None): See runs_root.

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
                # A manifest that will not parse still lists its run, sorted by name rather
                # than by the time it was written.
                created[child.name] = ""

    return sorted(created, key=lambda name: (created[name], name), reverse=True)


def latest_run(root=None):
    """The most recently created run directory, or None if there are no runs.

    Args:
        root (str | Path | None): See runs_root.
    """
    names = list_runs(root)
    return run_directory(names[0], root) if names else None


def check_model_input_length(manifest, model_input_size):
    """Confirms a manifest and a model agree on how long a spectrum is.

    Args:
        manifest (RunManifest): The manifest that came with the model.
        model_input_size (int | None): The number of points the model was built for, as the
            model file records it, or None when it does not say.

    Raises:
        ValueError: The model records no input length, or expects a different number of
            points per spectrum than the manifest records.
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
        ValueError: The spectra cover a range narrower than x_min to x_max, so resampling
            onto the training axis would pad with zeros.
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
        directory (str | Path): Destination, usually from run_directory. Its last path
            component is the run name recorded in the manifest.
        config (TrainConfig): The config the run was trained with. Every manifest field that
            comes from a setting is read out of it.
        model: The trained RamanCnnLiu, described from the model itself.
        encoder: The fitted LabelEncoder that maps predictions back to minerals.
        metrics (dict, optional): What the fitted model scored, usually the loss and accuracy
            from model.evaluate on the held-out spectra, averaged over the cross-validation
            folds.
        folds (list, optional): One entry per fold, as the training flow recorded it.
        shifts (list, optional): One entry per swept shift, as the training flow recorded it.
        mlflow_run_id (str, optional): The MLflow run this one was mirrored to, when tracking
            was on. None records a run that was not tracked.

    Returns:
        RunManifest: The manifest written.

    Raises:
        FileNotFoundError: The dataset the config names is not there.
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

    # The checkpoint carries the weights with the input length and class count they were built
    # for, so a model file copied from another run is caught against the manifest.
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

    The model is rebuilt from the architecture the manifest records, and the weights the model
    file holds are loaded into it.

    Args:
        directory (str | Path): A directory written by save_run.

    Returns:
        Run: The directory, its manifest, its model and its label encoder.

    Raises:
        FileNotFoundError: The directory holds no manifest.
        ValueError: The directory holds a model written by a framework this project no longer
            builds with, the manifest records no architecture, the architecture is not one this
            project builds, or the model and the manifest disagree about the input length.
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

    # A directory holding only the older model file is reported as such rather than as a missing
    # file: the run is intact as a record, the model in it is not loadable.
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

    # The checkpoint is loaded onto the processor: predicting classifies a map one row at a
    # time, which does not pay for a transfer to a card and back.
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
