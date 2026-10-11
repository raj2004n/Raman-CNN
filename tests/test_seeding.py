"""What a training run's seed decides, and that nothing else decides it.

A run draws in many places: how the spectra are dealt into folds, which spectra of a fold's
training part the fit watches, the shift, the proportional noise, the background, the
additive noise, the points and interpolation order of every resampling, the mixing
coefficient of every combination, and the network's initial weights. Everything but the
weights is drawn from a generator built from the run's seed, so it is repeatable and can be
tested by giving the same seed twice; the weights are drawn by Keras from its own global
state, so ``train`` seeds that too.

The last test is the one that keeps this true: it reads the package's syntax tree and
fails if any module reaches for the global generator again.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.cnn import cnn_preprocessing as pre
from src.config import TRAIN_CONFIG

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The only thing a module may reach for through ``np.random``: the constructor of a
#: generator that belongs to one run. Everything else on that namespace reads or writes
#: the process-wide state, which is what makes a result unrepeatable.
ALLOWED_GLOBAL_RNG_ATTRIBUTES = {"default_rng", "Generator"}


def _spectrum(points=16, offset=0.0):
    """One standardised spectrum, shaped the way the augmentation functions expect."""
    return (np.linspace(0.0, 1.0, points) + offset).reshape(-1, 1)


def _deal(seed, labels=None, n_folds=3):
    """The folds for one seed, as pairs of plain tuples so that two deals can be compared.

    Three spectra of each of two classes over three folds, unless the test says otherwise: the
    smallest case where a fold can be short and the deal can still be the same shape from one
    seed to the next.
    """
    labels = np.array(["quartz"] * 3 + ["calcite"] * 3) if labels is None else labels
    return [
        (tuple(train), tuple(test))
        for train, test in pre.stratified_folds(labels, np.random.default_rng(seed), n_folds)
    ]


def _augmented(seed, n_shift=2, n_noise=2):
    """One augmentation pass over the same spectra, from a seed.

    The spectra are the same for every seed, so anything that differs between two calls
    of this came from the augmentation rather than from which spectra were augmented.
    Each class is one substance here, which is the case where a class and a substance
    group the same way.

    Every transform draws, so every transform is switched on: a transform left at zero
    would be a draw this test never makes.
    """
    labels = np.array(["quartz"] * 3 + ["calcite"] * 3)
    x = np.array([_spectrum(offset=i * 0.1) for i in range(len(labels))])
    return pre.build_augmented_dataset(
        x, labels, labels,
        n_shift=n_shift, n_noise=n_noise, n_amplitude=2, n_gaussian=2, n_resample=2,
        rng=np.random.default_rng(seed),
    )


def test_the_deal_is_the_same_for_the_same_seed():
    """Which spectra the accuracy is measured on has to be a property of the config."""
    assert _deal(7) == _deal(7)


def test_the_deal_moves_with_the_seed():
    """A seed that changed nothing would not be a seed.

    Every fold's size is fixed by the class sizes alone, so what a different seed has to move is
    which spectrum of each class each fold holds out.
    """
    assert len({tuple(deal) for deal in (_deal(seed) for seed in range(6))}) > 1


def test_every_spectrum_is_held_out_by_exactly_one_fold():
    """The mean over the folds is a score over the whole set only if the folds cover it exactly.

    A class of two and a class of seven are in the mix here, so the folds are not all the same
    size and the rotation that deals the classes has to be doing its work.
    """
    labels = np.array(["quartz"] * 10 + ["calcite"] * 7 + ["pyrite"] * 2)
    folds = _deal(0, labels, n_folds=4)

    held_out = [index for _, test in folds for index in test]
    assert sorted(held_out) == list(range(len(labels))), "every spectrum is held out once"
    for train, test in folds:
        assert set(train) & set(test) == set(), "a fold does not train on what it holds out"
        assert sorted(train + test) == list(range(len(labels))), "every fold splits the whole set"


def test_each_fold_carries_about_the_same_share_of_every_class():
    """Ten spectra of a class dealt over three folds is four, three and three, whichever ten they are."""
    labels = np.array(["quartz"] * 10 + ["calcite"] * 10)
    folds = _deal(0, labels, n_folds=3)

    for _, test in folds:
        counts = Counter(labels[list(test)])
        assert set(counts) == {"quartz", "calcite"}, "every fold carries every class it can"
        assert abs(counts["quartz"] - counts["calcite"]) <= 1, "and carries them in like numbers"

    assert sorted(Counter(labels[list(test)])["quartz"] for _, test in folds) == [3, 3, 4]


def test_a_class_too_small_to_reach_every_fold_leaves_folds_out():
    """Two spectra cannot fill five folds, and the deal must not invent copies to fill them.

    The class goes into as many folds as it has spectra and the rest carry none of it, which is
    readable from the fold it is short in rather than being silently made up.
    """
    labels = np.array(["quartz"] * 8 + ["pyrite"] * 2)
    folds = _deal(0, labels, n_folds=5)

    assert sorted(sum(labels[index] == "pyrite" for index in test) for _, test in folds) == [0, 0, 0, 1, 1]
    assert sorted(sum(labels[index] == "quartz" for index in test) for _, test in folds) == [1, 1, 2, 2, 2]


def test_fewer_than_two_folds_is_refused():
    """One fold would hold every spectrum out and leave the fit with nothing to train on."""
    with pytest.raises(ValueError, match="not a split"):
        pre.stratified_folds(np.array(["quartz", "calcite"]), np.random.default_rng(0), 1)


def test_the_watched_slice_is_drawn_class_by_class():
    """Every class gives up the same share of itself, and a class of one gives up nothing.

    A slice drawn from the whole training half at once can come back missing a class
    entirely, and a loss measured over a slice missing a class says nothing about the classes
    it did keep.
    """
    labels = np.array(["quartz"] * 10 + ["calcite"] * 10 + ["pyrite"])
    fit_index, validation_index = pre.validation_split(labels, np.random.default_rng(0), 0.2)

    assert sorted(labels[validation_index]) == ["calcite", "calcite", "quartz", "quartz"], (
        "a fifth of each class of ten, and nothing from the class of one"
    )
    assert "pyrite" in labels[fit_index], "a class of one has nothing to spare"
    assert sorted(list(fit_index) + list(validation_index)) == list(range(len(labels))), (
        "every spectrum is either fitted on or watched, and none is both"
    )


def test_a_slice_of_nothing_leaves_the_whole_half_to_the_fit():
    """A share of nothing rounds to nothing, which is the case a run watches no spectrum in."""
    labels = np.array(["quartz"] * 3 + ["calcite"] * 3)
    fit_index, validation_index = pre.validation_split(labels, np.random.default_rng(0), 0.0)

    assert len(validation_index) == 0
    assert sorted(fit_index.tolist()) == list(range(6))
    assert validation_index.dtype.kind == "i", "an empty index is still an index and not a float"


def test_the_watched_slice_follows_the_seed():
    """Which spectra the fit watches decides how long it trains, so it repeats from the seed."""
    labels = np.array(["quartz"] * 4 + ["calcite"] * 4)

    def watched(seed):
        return tuple(pre.validation_split(labels, np.random.default_rng(seed), 0.25)[1])

    assert watched(7) == watched(7)
    assert len({watched(seed) for seed in range(6)}) > 1, "one spectrum per class is drawn"


def test_the_augmentation_is_the_same_for_the_same_seed():
    """The augmented set is part of what the network is fitted on, so it has to repeat."""
    first = _augmented(11)
    second = _augmented(11)

    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_the_augmentation_moves_with_the_seed():
    """Different seeds, different shifts, noise and mixing coefficients.

    The spectra handed in are the same either way, so the difference has to come from
    the draws and not from which spectra were drawn together.
    """
    first = _augmented(11)
    second = _augmented(12)

    assert np.array_equal(first[1], second[1]), "the same spectra are augmented either way"
    assert not np.array_equal(first[0], second[0]), "the augmented intensities have to differ"


def test_the_shifted_spectrum_is_never_the_unshifted_one():
    """A zero shift would add a duplicate of the original to the training set."""
    spectrum = np.arange(16, dtype=float).reshape(-1, 1)

    for _ in range(20):
        assert not np.array_equal(pre.augment_shift(spectrum, np.random.default_rng(_)), spectrum)


def test_the_shift_stays_within_the_distance_it_is_given():
    """The move is the configured one, in grid points, either way of the band."""
    spectrum = np.zeros((100, 1))
    spectrum[50, 0] = 1.0

    for seed in range(20):
        moved = pre.augment_shift(spectrum, np.random.default_rng(seed), max_shift=3)
        assert np.flatnonzero(moved[:, 0]).item() in range(47, 54)


def test_the_noise_copy_is_not_rescaled_after_the_noise():
    """The copy carries the measured spectrum's scale, so only the noise moves it.

    Rescaling the copy would divide out part of the perturbation the copy exists to
    carry, which is why the noise is added and nothing is done after it.
    """
    spectrum = np.ones((8, 1))
    noise = np.random.default_rng(5).normal(0, 0.02 * spectrum[:, 0])

    copy = pre.augment_noise(spectrum, np.random.default_rng(5))

    assert np.allclose(copy[:, 0], np.clip(spectrum[:, 0] + noise, 0, None))


def test_the_augmented_set_is_the_originals_plus_the_copies():
    """Two shifts and one of each other transform per original, plus one combination per pair."""
    labels = np.array(["quartz"] * 3)
    x = np.array([_spectrum(offset=i * 0.1) for i in range(3)])

    x_all, y_all = pre.build_augmented_dataset(
        x, labels, labels,
        n_shift=2, n_noise=1, n_amplitude=1, n_gaussian=1, n_resample=1,
        rng=np.random.default_rng(3),
    )

    combinations = 3  # 3 choose 2
    assert len(x_all) == 3 + (2 + 1 + 1 + 1 + 1) * 3 + combinations
    assert len(y_all) == len(x_all)
    assert np.array_equal(x_all[:3], x), "the originals come first, unaugmented"


def test_combinations_are_drawn_within_a_substance_not_the_whole_class():
    """Two spectra of one mineral at different laser wavelengths share no bands to mix.

    Quartz at 532 nm and quartz at 780 nm are the same class but sit on different bands,
    so a mixture of the two belongs to neither substance and must not be made.
    """
    labels = np.array(["quartz"] * 4)
    substances = np.array(["quartz @ 532 nm", "quartz @ 532 nm", "quartz @ 780 nm", "quartz @ 780 nm"])
    x = np.array([_spectrum(offset=i * 0.1) for i in range(4)])

    x_all, _ = pre.build_augmented_dataset(
        x, labels, substances,
        n_shift=0, n_noise=0, n_amplitude=0, n_gaussian=0, n_resample=0,
        rng=np.random.default_rng(3),
    )

    assert len(x_all) == 4 + 2, "one combination per pair within a substance, so two"


def test_a_class_with_one_spectrum_gets_no_combinations():
    """There is no pair to combine, and a combination of a spectrum with itself is not augmentation."""
    x_all, _ = pre.build_augmented_dataset(
        np.array([_spectrum()]), np.array(["quartz"]), np.array(["quartz @ 532 nm"]),
        n_shift=1, n_noise=0, n_amplitude=0, n_gaussian=0, n_resample=0,
        rng=np.random.default_rng(3),
    )

    assert len(x_all) == 2, "the original and its one shifted copy"


def _global_rng_uses():
    """Every attribute access on ``np.random`` under ``src/``, as file:line:text."""
    uses = []
    for file in sorted((REPO_ROOT / "src").rglob("*.py")):
        tree = ast.parse(file.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "np"
                and node.value.attr == "random"
            ):
                uses.append(f"{file.relative_to(REPO_ROOT)}:{node.lineno}:np.random.{node.attr}")
    return uses


def test_no_module_draws_from_the_global_generator():
    """The global generator is process-wide, so a draw from it is a draw from no seed.

    Checked against the parsed tree rather than the text, so the docstrings that explain
    this rule are not counted as breaking it.
    """
    offenders = [
        use for use in _global_rng_uses()
        if use.rsplit(".", 1)[-1] not in ALLOWED_GLOBAL_RNG_ATTRIBUTES
    ]

    assert offenders == [], "these draw from the process-wide generator: " + ", ".join(offenders)


def test_the_check_above_would_notice_a_draw(monkeypatch, tmp_path):
    """The guard is only worth having if it fails on the thing it forbids."""
    stray = tmp_path / "src"
    (stray / "pkg").mkdir(parents=True)
    (stray / "pkg" / "drawn.py").write_text("import numpy as np\n\nnp.random.seed(0)\n")
    monkeypatch.setattr("tests.test_seeding.REPO_ROOT", tmp_path)

    offenders = [
        use for use in _global_rng_uses()
        if use.rsplit(".", 1)[-1] not in ALLOWED_GLOBAL_RNG_ATTRIBUTES
    ]

    assert offenders == ["src/pkg/drawn.py:3:np.random.seed"]


def test_the_config_default_is_a_seed():
    """A default of None would leave the shipped configuration as unrepeatable as before."""
    assert isinstance(TRAIN_CONFIG.seed, int)
