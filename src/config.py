"""Settings that used to be literals inside the module that happened to need them.

Keeping a number next to the code that reads it is fine until a second caller wants
a different one, or until you need to know what a run actually used. Each config
here is a frozen dataclass with defaults that reproduce the behaviour that was
inlined, so constructing the default object changes nothing.
"""

from dataclasses import dataclass, field, fields

#: The seed the configs here start from. Training and decomposition are separate jobs, so
#: either can be pointed somewhere else, but a number quoted from one of them is
#: defensible for the same reason as a number from the other: the run that produced it can
#: be repeated. A fixed value rather than None, since None means the choice depends on the
#: process rather than on the config.
PROJECT_SEED = 20260924


@dataclass(frozen=True)
class NmfConfig:
    """The settings for an NMF decomposition of a preprocessed cube.

    The component count is an argument to :meth:`as_kwargs` rather than a field,
    because it is decided per call: it comes from the caller, or from the phase
    estimator when the caller does not know it.

    ``random_state`` is fixed rather than left open so that every setting a decomposition
    reads is readable in one place. With the ``nndsvda`` initialisation it does not change
    the result: that initialisation is computed from the data, not drawn, so this is the
    setting being explicit rather than the decomposition becoming repeatable.
    """

    init: str = "nndsvda"
    solver: str = "cd"
    beta_loss: str = "frobenius"
    tol: float = 1e-4
    max_iter: int = 10000
    random_state: int | None = PROJECT_SEED
    alpha_W: float = 0.0
    alpha_H: float | str = "same"
    l1_ratio: float = 0.0
    verbose: int = 0
    shuffle: bool = False

    def as_kwargs(self, n_components: int) -> dict:
        """The keyword arguments for ``ramanspy``'s ``NMF``, component count included."""
        settings = {field.name: getattr(self, field.name) for field in fields(self)}
        return {"n_components": n_components, **settings}


@dataclass(frozen=True)
class EstimatorConfig:
    """The bounds that decide whether a phase-count estimate is usable.

    These were literals inside the combination rule, which meant the rule could not
    be read in one place and a caller could not loosen or tighten it. Each bound is
    exclusive at its own limit, so the value named here is still kept.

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

    reject_above: int = 10
    min_votes: int = 2
    hfc_tolerance: int = 2


@dataclass(frozen=True)
class CnnConfig:
    """The shape and the optimiser of the convolutional model.

    The defaults are the architecture that was hardcoded in ``CNN_Model``: three
    convolutional blocks with filters of 16, 32 and 64 and kernels of 21, 11 and 5,
    then a 2048-unit dense layer. Changing them here changes the model, which is the
    point of the config existing, but any change to the defaults changes the
    parameter count and so the model that a training run produces.

    ``initializer_variance`` is a variance, and the initialiser is built with its
    square root as the standard deviation.

    ``negative_slope`` is the gradient on the negative half of the LeakyReLU. The paper
    writes it as alpha and gives it no value, so the default is the 0.01 of Maas et al.,
    the reference the paper cites for the function. Only the paper's model reads it: the
    earlier model leaves its slope at the framework's default, and moving that one to this
    value would change a network whose runs are already recorded.
    """

    conv_filters: tuple[int, ...] = (16, 32, 64)
    conv_kernel_sizes: tuple[int, ...] = (21, 11, 5)
    pool_size: int = 2
    dense_units: int = 2048
    dropout: float = 0.5
    negative_slope: float = 0.01
    initializer_variance: float = 0.05
    learning_rate: float = 0.001
    beta_1: float = 0.9
    beta_2: float = 0.999
    epsilon: float = 1e-08


@dataclass(frozen=True)
class TrainConfig:
    """What one training run needs, and nothing about where the process was started.

    The dataset and the wavenumber range used to be literals in the middle of the
    training script, so a second dataset meant editing the script. They are fields
    now, and the command line reads its defaults from them, so the two cannot drift
    apart: ``--input-size`` with no argument offers ``input_size``.

    ``dataset`` is the root the archive was unpacked into and ``folders`` the quality
    tiers a run reads from it, so one run can train on the tiers whose identification
    is trusted without editing the loader. ``file_pattern`` selects the export to read:
    every measurement is written twice, a RAW export and a Processed one, and reading
    the RAW pair of a folder keeps each measurement in the set once.

    ``input_size``, ``x_min`` and ``x_max`` are the shared axis every spectrum is
    resampled onto before the model reads it. The defaults are the axis the archive
    needs: the lowest wavenumber any kept spectrum reaches, up to the highest, stepped
    by 0.200 cm⁻¹. A run records them, because a prediction has to rebuild the same
    axis. ``max_wavenumber`` drops the few spectra that end on overtone bands far above
    the rest, which would otherwise stretch that axis for every spectrum.

    ``epochs`` is the whole training schedule: the fit runs it in full and nothing
    reads a held-out loss to stop early, so the test spectra score the finished model
    and never decide how long it trains. ``n_shift`` and ``n_noise`` are how many
    shifted and noisy copies each measured spectrum contributes, ``shift_samples`` how
    far a shift may move in grid points, and ``noise_fraction`` the size of the noise
    relative to the intensity at each wavenumber.

    ``seed`` is the single seed a run draws from. It fixes which spectrum of each class
    is held out, the augmentations applied to the rest, and the network's initial
    weights, so a run is repeatable from the config alone. The default is a fixed
    number rather than None, because a training run with no seed cannot be replayed and
    the record of it would say nothing.

    ``model`` names the architecture to build, as ``src/cnn/model.py`` names it: ``"liu"``
    for the network drawn in the paper, ``"legacy"`` for the earlier one. Both are built
    from ``CnnConfig`` and take the same arguments, so this name is all that differs
    between two runs over the same data, seed and architecture.

    ``architecture`` is that ``CnnConfig``, the settings the named builder reads. It is a
    field rather than a constant inside the training flow so that a run which varies one of
    them, the LeakyReLU's slope say, is repeatable from its own record: two such runs have
    the same shapes and the same parameter count, so nothing else in the record tells them
    apart.

    ``track`` decides whether the run is also mirrored into MLflow. The run directory is
    written either way, so this only chooses whether a searchable copy of the same facts
    is kept; it does nothing when the tracking extra is not installed.
    """

    dataset: str = "~/Desktop/raman_data"
    folders: tuple[str, ...] = ("excellent_unoriented", "fair_unoriented")
    file_pattern: str = "*Raman_Data_RAW*.txt"
    unconfirmed_status: str = "The identification of this mineral is not yet confirmed"
    max_wavenumber: float = 1600.0
    input_size: int = 7722
    x_min: float = 26.288
    x_max: float = 1570.488
    epochs: int = 50
    n_shift: int = 1
    n_noise: int = 1
    shift_samples: int = 25
    noise_fraction: float = 0.02
    seed: int = PROJECT_SEED
    model: str = "liu"
    architecture: CnnConfig = field(default_factory=CnnConfig)
    name: str | None = None
    track: bool = True

