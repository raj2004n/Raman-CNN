"""The dataclass schemas for the settings files under configs/, and their loaders."""

import dataclasses
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import get_origin, get_type_hints

import yaml

from src import paths

#: The directory under the repository root that holds the settings files.
CONFIGS_DIRNAME = "configs"

#: The file holding the settings two jobs share.
PROJECT_FILE = "project.yaml"

#: The names a config class may give its seed field. A class with one of these takes the
#: project seed when its job file leaves the field out; ``estimator`` and ``architecture``
#: have no seed field and so are unaffected.
SEED_FIELDS = ("seed", "random_state")


@dataclass(frozen=True)
class NmfConfig:
    """The settings for an NMF decomposition of a preprocessed cube.

    The values are in the nmf block of configs/unmix.yaml. The component count is an
    argument to as_kwargs rather than a field, decided per call by the caller or by the
    phase estimator.

    Attributes:
        init (str): How the two factors start.
        solver (str): The solver the fit runs.
        beta_loss (str): Which divergence the fit minimises.
        tol (float): The improvement between sweeps below which the fit stops.
        max_iter (int): The cap on sweeps.
        random_state (int | None): The project seed; with an initialisation computed from
            the data rather than drawn, it does not change the result.
        alpha_W (float): The regularisation on the endmember matrix.
        alpha_H (float | str): The regularisation on the abundance matrix; "same" takes the
            value of alpha_W.
        l1_ratio (float): The mix between L1 and L2 in that regularisation; zero is L2
            throughout.
        verbose (int): How much the fit prints.
        shuffle (bool): Whether the order of the data is shuffled before the fit.
    """

    init: str
    solver: str
    beta_loss: str
    tol: float
    max_iter: int
    random_state: int | None
    alpha_W: float
    alpha_H: float | str
    l1_ratio: float
    verbose: int
    shuffle: bool

    def as_kwargs(self, n_components: int) -> dict:
        """The keyword arguments for ramanspy's NMF, component count included."""
        settings = {field.name: getattr(self, field.name) for field in fields(self)}
        return {"n_components": n_components, **settings}


@dataclass(frozen=True)
class EstimatorConfig:
    """The bounds that decide whether a phase-count estimate is usable.

    The values are in the estimator block of configs/unmix.yaml. Each bound is exclusive at
    its own limit.

    Attributes:
        reject_above (int): An estimate larger than this is rejected.
        min_votes (int): How many estimates have to survive before a count is named.
        hfc_tolerance (int): How close the NW-HFC estimate has to be to the largest PCA
            estimate to count as agreeing with it.
    """

    reject_above: int
    min_votes: int
    hfc_tolerance: int


@dataclass(frozen=True)
class CnnConfig:
    """The shape and the optimiser of the convolutional model.

    The values are in the architecture block of configs/train.yaml. conv_filters,
    conv_kernel_sizes, strides and paddings carry one entry per convolutional block, so the
    four are the same length and a file that disagrees is refused rather than built short.

    Attributes:
        conv_filters (tuple[int, ...]): Filters per convolutional block.
        conv_kernel_sizes (tuple[int, ...]): Kernel width per block.
        strides (tuple[int, ...]): The step the kernel takes along the axis, per block.
        bias (bool): Whether a bias term is carried, on every convolutional and dense layer.
        paddings (tuple[str | int, ...]): What the convolution is given for the ends, per
            block: "valid" for none, "same" to hold the block's input length, or a point
            count.
        pool_size (int): The window the max pool takes, in each of the three pools.
        dense_units (int): Units in the dense layer before the output.
        dropout (float): The share of the dense layer's units dropped during the fit.
        negative_slope (float): The gradient on the negative half of the LeakyReLU.
        initializer_variance (float): A variance; the initialiser is built with its square
            root as the standard deviation.
        learning_rate (float): The Adam learning rate.
        beta_1 (float): Adam's first moment decay.
        beta_2 (float): Adam's second moment decay.
        epsilon (float): The constant Adam adds to the denominator.
    """

    conv_filters: tuple[int, ...]
    conv_kernel_sizes: tuple[int, ...]
    strides: tuple[int, ...]
    bias: bool
    paddings: tuple[str | int, ...]
    pool_size: int
    dense_units: int
    dropout: float
    negative_slope: float
    initializer_variance: float
    learning_rate: float
    beta_1: float
    beta_2: float
    epsilon: float

    def __post_init__(self):
        """Refuse per-block settings that do not match the filter list.

        Raises:
            ValueError: The per-block sequences are not all the same length; the message
                names each length.
        """
        lengths = {
            "conv_filters": len(self.conv_filters),
            "conv_kernel_sizes": len(self.conv_kernel_sizes),
            "strides": len(self.strides),
            "paddings": len(self.paddings),
        }
        if len(set(lengths.values())) > 1:
            raise ValueError(
                "the per-block architecture settings have to be the same length: "
                + ", ".join(f"{name}={count}" for name, count in lengths.items())
            )


@dataclass(frozen=True)
class TrainConfig:
    """What one training run needs, and nothing about where the process was started.

    The values are in configs/train.yaml, with the network under architecture.

    Attributes:
        dataset (str): The root the archive was unpacked into.
        folders (tuple[str, ...]): The quality tiers a run reads from that root.
        file_pattern (str): Which export to read; every measurement is written twice, as a
            RAW export and a Processed one.
        unconfirmed_status (str): The STATUS value an identification is dropped at.
        max_wavenumber (float): The highest wavenumber a kept spectrum may end on.
        min_class_samples (int): The fewest spectra a mineral may be identified as and still
            carry a class.
        input_size (int): The points on the shared axis the model reads.
        x_min (float): The lowest wavenumber on the shared axis.
        x_max (float): The highest wavenumber on the shared axis.
        folds (int): How many folds the run is cross-validated over; every spectrum is held
            out in exactly one fold.
        epochs (int): The cap on the epochs each fold is fitted for, not the schedule.
        batch_size (int): How many spectra one gradient step reads.
        validation_fraction (float): The share of the training half the fit watches, drawn
            class by class so both sides carry every class.
        lr_drop_factor (float): What the learning rate is multiplied by when the watched
            loss stops improving.
        lr_patience (int): How many consecutive epochs without an improvement pass before the
            rate is dropped.
        early_stop_patience (int): How many consecutive epochs without an improvement the fit
            is allowed before it ends.
        min_delta (float): How far the loss has to fall to count as an improvement.
        n_shift (int): Copies of each spectrum moved along the axis.
        n_noise (int): Copies carrying proportional noise.
        n_amplitude (int): Copies carrying an added background.
        n_gaussian (int): Copies carrying additive Gaussian noise.
        n_resample (int): Copies redrawn through a random selection of the spectrum's own
            points.
        shift_samples (int): How far a shift copy may move, in grid points.
        noise_fraction (float): The size of a noise copy's noise, as a fraction of the
            intensity at each wavenumber.
        amplitude_scale (float): The size of an amplitude copy's background, as a fraction
            of the spectrum's mean.
        gaussian_sigma (float): The standard deviation of a gaussian copy's noise.
        min_resample_points (int): The fewest of the spectrum's points a resampled copy is
            drawn through.
        sweep_shifts (tuple[int, ...]): How far the held-out spectra are moved along the
            axis, in grid points, before they are scored again; zero is included, so the
            unshifted score comes from the same measurement.
        seed (int): The seed a run draws from; taken from configs/project.yaml unless this
            file names one.
        model (str): The architecture to build, under the keys of MODELS in src/cnn/model.py.
        architecture (CnnConfig): The settings the named builder reads.
        name (str | None): The name the run is recorded under and the directory it is
            written to; empty generates one from the time the run started.
        track (bool): Whether the run is also mirrored into MLflow; the run directory is
            written either way.
    """

    dataset: str
    folders: tuple[str, ...]
    file_pattern: str
    unconfirmed_status: str
    max_wavenumber: float
    min_class_samples: int
    input_size: int
    x_min: float
    x_max: float
    folds: int
    epochs: int
    batch_size: int
    validation_fraction: float
    lr_drop_factor: float
    lr_patience: int
    early_stop_patience: int
    min_delta: float
    n_shift: int
    n_noise: int
    n_amplitude: int
    n_gaussian: int
    n_resample: int
    shift_samples: int
    noise_fraction: float
    amplitude_scale: float
    gaussian_sigma: float
    min_resample_points: int
    sweep_shifts: tuple[int, ...]
    seed: int
    model: str
    architecture: CnnConfig
    name: str | None
    track: bool


def configs_dir(root=None) -> Path:
    """The directory the settings files are read from.

    Args:
        root (str | Path | None): A repository root to use instead of the project's own.

    Returns:
        Path: <repo root>/configs, whether or not it exists.
    """
    return (paths.REPO_ROOT if root is None else Path(root)) / CONFIGS_DIRNAME


def config_path(name, root=None) -> Path:
    """The path of one shipped settings file.

    Args:
        name (str): The file's name without its extension, for example "train".
        root (str | Path | None): See configs_dir.
    """
    return configs_dir(root) / f"{name}.yaml"


def _read(path) -> dict:
    """One settings file as a mapping.

    Raises:
        FileNotFoundError: The file is not there.
        ValueError: The file is empty or holds something other than a mapping of settings.
    """
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping of settings")
    return data


def _seed_field(cls):
    """The field on a config class that holds its seed, or None when it has none."""
    names = {field.name for field in fields(cls)}
    for name in SEED_FIELDS:
        if name in names:
            return name
    return None


def _coerce(hint, value):
    """A loaded value in the type its field declares.

    YAML has one sequence type, so a field declared a tuple arrives as a list.
    """
    if get_origin(hint) is tuple and isinstance(value, list):
        return tuple(value)
    return value


def _build(cls, data, project):
    """One config object, from the mapping a settings file holds for it.

    A field whose declared type is another config is built from the nested mapping, which
    is how the network's settings are read from the architecture block. A class with a seed
    field that the mapping leaves out takes the project seed.

    Raises:
        ValueError: A field the class declares has no value, or the mapping holds a name the
            class does not have.
    """
    hints = get_type_hints(cls)
    declared = {field.name for field in fields(cls)}

    unknown = set(data) - declared
    if unknown:
        raise ValueError(f"{cls.__name__} has no setting named {', '.join(sorted(unknown))}")

    missing = declared - set(data)
    seed_field = _seed_field(cls)
    if seed_field in missing:
        data = {**data, seed_field: project["seed"]}
        missing.discard(seed_field)
    if missing:
        raise ValueError(f"{cls.__name__} needs a value for {', '.join(sorted(missing))}")

    values = {}
    for field in fields(cls):
        hint = hints[field.name]
        value = data[field.name]
        if dataclasses.is_dataclass(hint):
            values[field.name] = _build(hint, value, project)
        else:
            values[field.name] = _coerce(hint, value)
    return cls(**values)


def _job_file(name, path):
    """The settings file to read: the path given, or the shipped file of that name."""
    return config_path(name) if path is None else Path(path)


def _project_of(file):
    """The project settings beside a job file, read from the same directory."""
    return _read(file.parent / PROJECT_FILE)


@lru_cache(maxsize=None)
def load_project_seed(path=None) -> int:
    """The seed two jobs share.

    Args:
        path (str | Path | None): A project file to read instead of the shipped one.
    """
    return _read(config_path("project") if path is None else Path(path))["seed"]


@lru_cache(maxsize=None)
def load_train(path=None) -> TrainConfig:
    """A training run's settings.

    Args:
        path (str | Path | None): A job file to read instead of configs/train.yaml.
            The project file is read from the same directory.
    """
    file = _job_file("train", path)
    return _build(TrainConfig, _read(file), _project_of(file))


def cnn_config(architecture) -> CnnConfig:
    """One architecture block as a CnnConfig, for a stored record read back.

    It is built from the mapping a run recorded, so the tuple coercion and the missing-field
    check are applied to a record as they are to a file.

    Raises:
        ValueError: The mapping holds a name CnnConfig does not have, or leaves one of its
            fields without a value.
    """
    return _build(CnnConfig, architecture, {"seed": PROJECT_SEED})


@lru_cache(maxsize=None)
def load_nmf(path=None) -> NmfConfig:
    """The decomposition's settings, from the nmf block of a job file.

    Args:
        path (str | Path | None): A job file to read instead of configs/unmix.yaml.
    """
    file = _job_file("unmix", path)
    return _build(NmfConfig, _read(file)["nmf"], _project_of(file))


@lru_cache(maxsize=None)
def load_estimator(path=None) -> EstimatorConfig:
    """The phase-count bounds, from the estimator block of a job file.

    Args:
        path (str | Path | None): A job file to read instead of configs/unmix.yaml.
    """
    file = _job_file("unmix", path)
    return _build(EstimatorConfig, _read(file)["estimator"], _project_of(file))


#: The shipped settings, read once when this module is first imported. A caller with no
#: reason to name another file uses these rather than building its own.
PROJECT_SEED = load_project_seed()
TRAIN_CONFIG = load_train()
CNN_CONFIG = TRAIN_CONFIG.architecture
NMF_CONFIG = load_nmf()
ESTIMATOR_CONFIG = load_estimator()
