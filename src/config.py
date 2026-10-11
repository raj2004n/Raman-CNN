"""The settings this project runs on: a typed schema here, the values under ``configs/``.

Each job's settings are a frozen dataclass holding a name and a type for every field,
and for the training config a nested architecture. The values those fields take are not
here. They live in the YAML files under ``configs/``, so changing what a run uses is
changing a value rather than editing code, and a second dataset or a second network is a
second file.

Three files ship. ``project.yaml`` holds the seed that training and decomposition share,
written once so the two cannot drift apart. ``train.yaml`` holds one training run's
settings, with the network's shape and optimiser under ``architecture``. ``unmix.yaml``
holds the decomposition's settings under ``nmf`` and the bounds the phase-count rule is
applied with under ``estimator``. A job file with a seed field of its own that it leaves
out takes the project seed.

A caller that wants the shipped settings reads them straight off this module, as
``TRAIN_CONFIG``, ``CNN_CONFIG``, ``NMF_CONFIG`` or ``ESTIMATOR_CONFIG``. A caller that
wants another file, such as the training command line's ``--config``, builds one with the
``load_*`` functions, which read a job file and the project file beside it.
"""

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

    The values are in the ``nmf`` block of ``configs/unmix.yaml``.

    The component count is an argument to :meth:`as_kwargs` rather than a field,
    because it is decided per call: it comes from the caller, or from the phase
    estimator when the caller does not know it.

    ``random_state`` is the project seed rather than a setting of this job, so a
    decomposition is repeatable from the same number a training run is. With the
    ``nndsvda`` initialisation it does not change the result: that initialisation is
    computed from the data, not drawn, so the field is the seed being written down
    rather than the decomposition depending on it.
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
        """The keyword arguments for ``ramanspy``'s ``NMF``, component count included."""
        settings = {field.name: getattr(self, field.name) for field in fields(self)}
        return {"n_components": n_components, **settings}


@dataclass(frozen=True)
class EstimatorConfig:
    """The bounds that decide whether a phase-count estimate is usable.

    The values are in the ``estimator`` block of ``configs/unmix.yaml``.

    These were literals inside the combination rule, which meant the rule could not
    be read in one place and a caller could not loosen or tighten it. Each bound is
    exclusive at its own limit, so the value named in the file is still kept.

    Attributes:
        reject_above: An estimate larger than this is rejected. On a real cube the
            PCA methods can return a count in the tens, which no sample of this kind
            has, so anything past this is treated as a failure of the method rather
            than as an answer.
        min_votes: How many estimates have to survive before a count is named at all.
            Below this the result is undetermined, because the largest of one or two
            numbers is not something to decompose a cube on.
        hfc_tolerance: How close the NW-HFC estimate has to be to the largest PCA
            estimate to count as agreeing with it.
    """

    reject_above: int
    min_votes: int
    hfc_tolerance: int


@dataclass(frozen=True)
class CnnConfig:
    """The shape and the optimiser of the convolutional model.

    The values are in the ``architecture`` block of ``configs/train.yaml``.

    The shipped architecture is three convolutional blocks with filters of 16, 32 and 64
    and kernels of 21, 11 and 5, then a 2048-unit dense layer. Changing a value changes
    the model, which is the point of the block existing, but any change to these numbers
    changes the parameter count and so the model that a training run produces.

    ``conv_filters``, ``conv_kernel_sizes``, ``strides`` and ``paddings`` carry one entry
    per convolutional block, so the four are the same length and a run whose file disagrees
    is refused rather than built short. ``strides`` is the step the kernel takes along the
    axis and ``paddings`` what the convolution is given for the ends, either ``"valid"``,
    ``"same"`` or a number of points. ``bias`` reaches the bias term of every convolutional
    and dense layer. The shipped values for all three are the framework's defaults, so the
    default model is the one the earlier literal built; a non-default value changes the
    output lengths and the parameter count.

    ``initializer_variance`` is a variance, and the initialiser is built with its
    square root as the standard deviation.

    ``negative_slope`` is the gradient on the negative half of the LeakyReLU. The paper
    writes it as alpha and gives it no value, so the shipped value is the 0.01 of Maas
    et al., the reference the paper cites for the function.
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

        The builders zip the four sequences together, and ``zip`` stops at the shortest,
        so a list shorter than ``conv_filters`` would quietly build fewer blocks than the
        run's record shows. Naming the lengths is what makes the file at fault findable.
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

    The values are in ``configs/train.yaml``, with the network under ``architecture``.

    The dataset and the wavenumber range would otherwise be literals in the middle of the
    training script, so a second dataset would mean editing the script. They are fields
    now, and the command line reads its defaults from them, so the two cannot drift
    apart: ``--input-size`` with no argument offers ``input_size``.

    ``dataset`` is the root the archive was unpacked into and ``folders`` the quality
    tiers a run reads from it, so one run can train on the tiers whose identification
    is trusted without editing the loader. ``file_pattern`` selects the export to read:
    every measurement is written twice, a RAW export and a Processed one, and reading
    the RAW pair of a folder keeps each measurement in the set once.

    ``input_size``, ``x_min`` and ``x_max`` are the shared axis every spectrum is
    resampled onto before the model reads it. The shipped values are the axis the paper
    trains on: one point per cm-1 from 200 to 1600, cut to the 1392 points that fit the
    network's downsampling. A run records them, because a prediction has to rebuild the
    same axis. ``max_wavenumber`` drops the few spectra that end on overtone bands far
    above the rest, which would otherwise stretch that axis for every spectrum, and
    ``min_class_samples`` drops the minerals too few spectra are identified as, which
    would otherwise carry a class the model cannot learn and a score that swings on it.

    ``folds`` is how many folds the run is cross-validated over. The spectra are dealt into
    that many folds, each fold holds out a share of every class and is fitted on the rest, and
    the score the run reports is the mean over the folds with the spread beside it. Every
    spectrum is held out in exactly one fold, so the mean is a score over the whole screened set
    rather than over one draw of it, which is what a single held-out spectrum per class gives.
    Five is the paper's number. The cost is that the run takes about that many times as long.

    ``epochs`` is the cap rather than the schedule. The fit watches a slice of its own
    training half and ends itself when the loss on that slice stops improving, which is the
    paper's protocol, so the test spectra still score the finished model and never decide how
    long it trains. ``batch_size`` is how many spectra one gradient step reads, and it is a
    setting rather than whatever the framework does by default because the batches are part of
    what a run repeats from its seed. ``validation_fraction`` is the share of the training half
    the slice takes, drawn class by class so both sides carry every class; the paper's five folds
    each hold out a fifth, which is where the shipped fifth comes from, though the paper states
    no share for this purpose. ``lr_drop_factor`` and ``lr_patience`` are the paper's 0.7 and
    three epochs, and ``early_stop_patience`` its five. ``min_delta`` is how far the loss has to
    fall to count as an improvement, which the paper leaves unstated and which therefore requires
    nothing at all.

    The augmentation is five transforms. ``n_shift``, ``n_noise``, ``n_amplitude``,
    ``n_gaussian`` and ``n_resample`` are how many copies of each an individual
    measured spectrum contributes, and the size of each is set by the setting beside
    it: ``shift_samples`` is how far a shift may move in grid points, ``noise_fraction``
    the size of the proportional noise relative to the intensity at each wavenumber,
    ``amplitude_scale`` the size of the added background relative to the spectrum's own
    mean, ``gaussian_sigma`` the standard deviation of the additive noise, and
    ``min_resample_points`` the fewest of the spectrum's points a resampled copy is
    drawn through. The paper names the five transforms and says the resampling is used
    more often than the rest, but gives no count or size for any of them, so every
    number here is this project's.

    ``sweep_shifts`` is how far the held-out spectra are moved along the axis before they are
    scored again, in grid points, and it is the paper's robustness measurement: the paper
    re-scores its test set at shifts of 15 and 30 wavenumbers either way and reports the
    accuracy it falls to. One point is one wavenumber on the shipped axis, so the shipped
    values are those numbers. The paper does not say how the shift is applied, and this project
    moves a spectrum the way the shift augmentation moves a training copy and re-scores the
    model the fold already fits rather than training one per shift. Zero is in the list, so the
    unshifted score is reported from the same measurement as the rest.

    ``seed`` is the single seed a run draws from, taken from ``configs/project.yaml``
    unless this file names one. It fixes which fold each spectrum lands in, which spectra of
    a fold's training part the fit watches, the augmentations applied to the rest, and the
    network's initial weights, so a run is repeatable from the config alone. It is a fixed
    number rather than None, because a training run with no seed cannot be replayed and the
    record of it would say nothing.

    ``model`` names the architecture to build, under the keys of ``MODELS`` in
    ``src/cnn/model.py``: ``"liu"`` for the network drawn in the paper, the one builder left.
    The name stays a setting rather than becoming a constant because every recorded run names
    the architecture it was built from, and those records have to resolve.

    ``architecture`` is the ``CnnConfig`` the named builder reads. It is a field rather
    than a constant inside the training flow so that a run which varies one of its
    settings, the LeakyReLU's slope say, is repeatable from its own record: two such runs
    have the same shapes and the same parameter count, so nothing else in the record tells
    them apart.

    ``track`` decides whether the run is also mirrored into MLflow. The run directory is
    written either way, so this only chooses whether a searchable copy of the same facts
    is kept; it does nothing when the tracking extra is not installed.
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
        Path: ``<repo root>/configs``, whether or not it exists.
    """
    return (paths.REPO_ROOT if root is None else Path(root)) / CONFIGS_DIRNAME


def config_path(name, root=None) -> Path:
    """The path of one shipped settings file.

    Args:
        name (str): The file's name without its extension, for example ``"train"``.
        root (str | Path | None): See ``configs_dir``.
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
    is how the network's settings are read from the ``architecture`` block. A class with a
    seed field that the mapping leaves out takes the project seed.

    Raises:
        ValueError: A field the class declares has no value, or the mapping holds a name
            the class does not have. Both are mistakes worth reporting rather than
            silently taking a default for.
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
        path (str | Path | None): A job file to read instead of ``configs/train.yaml``.
            The project file is read from the same directory.
    """
    file = _job_file("train", path)
    return _build(TrainConfig, _read(file), _project_of(file))


def cnn_config(architecture) -> CnnConfig:
    """One architecture block as a ``CnnConfig``, for a stored record read back.

    A run records the architecture it built as the mapping of this config's fields, so the
    record is what a model loaded from that run is built from. Reading it back here rather
    than in the loader keeps the tuple coercion and the missing-field check beside the rest
    of the settings handling, and means a record written by an older version of this project
    fails on a setting it is missing rather than on a model that was built wrong.

    Raises:
        ValueError: The mapping holds a name ``CnnConfig`` does not have, or leaves one of its
            fields without a value.
    """
    return _build(CnnConfig, architecture, {"seed": PROJECT_SEED})


@lru_cache(maxsize=None)
def load_nmf(path=None) -> NmfConfig:
    """The decomposition's settings, from the ``nmf`` block of a job file.
        path (str | Path | None): A job file to read instead of ``configs/unmix.yaml``.
    """
    file = _job_file("unmix", path)
    return _build(NmfConfig, _read(file)["nmf"], _project_of(file))


@lru_cache(maxsize=None)
def load_estimator(path=None) -> EstimatorConfig:
    """The phase-count bounds, from the ``estimator`` block of a job file.

    Args:
        path (str | Path | None): A job file to read instead of ``configs/unmix.yaml``.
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
