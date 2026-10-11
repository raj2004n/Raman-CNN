"""The five augmentation transforms, and what each one is allowed to do to a spectrum.

The spectra here are built in the test rather than read from the archive, so the assertions
say what a copy is without needing real data: a band in the middle for the transforms that
disturb the whole axis, and a flat stretch beside a single band for the two that add noise,
which is the case that tells the additive one apart from the proportional one.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.cnn import cnn_preprocessing as pre


def _band(points=64):
    """One standardised spectrum: a band in the middle, tapering to nothing at both ends."""
    position = np.linspace(-3.0, 3.0, points)
    return np.exp(-position ** 2).reshape(-1, 1)


def _band_on_a_quiet_stretch(points=256):
    """One band with a stretch either side that is exactly zero.

    Exactly zero matters: the proportional noise is written against the intensity, so a
    quiet stretch that carried even a trace of the band would leave it a trace of noise,
    and the two transforms would not be told apart.
    """
    spectrum = np.zeros((points, 1))
    middle = points // 2
    spectrum[middle - 2: middle + 3, 0] = [0.2, 0.6, 1.0, 0.6, 0.2]
    return spectrum


def test_the_background_is_sized_against_the_mean_of_the_spectrum():
    """The paper scales the added function by the spectrum's mean, not by its peak or its span.

    The two spectra below have the same peak and the same span but different means, so a
    transform that reached for either of those would pass the first bound and fail the second.
    """
    flat = np.full((32, 1), 0.5)
    peaked = np.zeros((32, 1))
    peaked[0, 0] = 1.0

    for seed in range(20):
        copy = pre.augment_amplitude(flat, np.random.default_rng(seed), scale=0.2)
        assert np.max(np.abs(copy[:, 0] - flat[:, 0])) <= 0.2 * flat.mean()

    for seed in range(20):
        copy = pre.augment_amplitude(peaked, np.random.default_rng(seed), scale=0.2)
        assert np.max(np.abs(copy[:, 0] - peaked[:, 0])) <= 0.2 * peaked.mean()


def test_the_background_takes_both_shapes_the_paper_names():
    """It is a tanh(·) or a cos(·), so both a monotone ramp and a wave have to turn up."""
    spectrum = np.ones((64, 1))

    ramps, waves = 0, 0
    for seed in range(40):
        offset = pre.augment_amplitude(spectrum, np.random.default_rng(seed), scale=0.2)[:, 0] - 1.0
        steps = np.diff(offset)
        if np.all(steps >= -1e-12) or np.all(steps <= 1e-12):
            ramps += 1
        else:
            waves += 1

    assert ramps > 0, "the tanh form rises once across the axis"
    assert waves > 0, "the cos form, which stands in for fluorescence, turns back on itself"


def test_the_additive_noise_is_the_same_size_where_the_spectrum_is_quiet():
    """One sigma across the axis, which is what tells it apart from the proportional noise.

    The proportional copy writes its noise against the intensity, so it is exactly silent
    wherever the spectrum is. Detector noise is not, and that is the variation the paper says
    this copy stands in for. Only the positive half of the additive noise survives the clip
    at zero, which is why the bound below is a little under sigma rather than at it.
    """
    spectrum = _band_on_a_quiet_stretch()
    quiet = slice(0, 100)

    additive = np.array([
        pre.augment_gaussian(spectrum, np.random.default_rng(seed), sigma=0.05)[:, 0]
        for seed in range(64)
    ])
    proportional = np.array([
        pre.augment_noise(spectrum, np.random.default_rng(seed), fraction=0.05)[:, 0]
        for seed in range(64)
    ])

    assert additive[:, quiet].std() > 0.02, "the quiet stretch carries noise of its own"
    assert proportional[:, quiet].std() < 1e-9, "written against zero intensity, it is silent"


def test_a_resampled_copy_keeps_the_shape_of_the_axis_it_came_from():
    """It is interpolated back onto the same grid, so the model still reads the same length."""
    spectrum = _band(64)

    for seed in range(10):
        copy = pre.augment_resample(spectrum, np.random.default_rng(seed), min_points=8)

        assert copy.shape == spectrum.shape


def test_a_resampled_copy_is_redrawn_rather_than_returned_whole():
    """A copy drawn through every point is the original, and that is the rare draw, not the usual one."""
    spectrum = _band(64)

    copies = [
        pre.augment_resample(spectrum, np.random.default_rng(seed), min_points=8)
        for seed in range(20)
    ]

    assert sum(np.array_equal(copy, spectrum) for copy in copies) <= 2


def test_the_resampling_moves_with_the_seed():
    """Which points are kept and which order runs through them are both drawn."""
    spectrum = _band(64)

    first = pre.augment_resample(spectrum, np.random.default_rng(1), min_points=8)
    second = pre.augment_resample(spectrum, np.random.default_rng(2), min_points=8)

    assert not np.array_equal(first, second)


@pytest.mark.parametrize("points", [2, 3, 4, 5, 8])
def test_a_resampling_never_asks_for_more_points_than_the_spectrum_has(points):
    """A spectrum shorter than the configured minimum is resampled rather than refused."""
    spectrum = _band(points)

    copy = pre.augment_resample(spectrum, np.random.default_rng(0), min_points=64)

    assert copy.shape == (points, 1)


def test_a_spectrum_of_one_point_has_nothing_to_redraw():
    """No interpolation order fits through a single point, so the spectrum comes back as it was."""
    spectrum = np.array([[0.7]])

    copy = pre.augment_resample(spectrum, np.random.default_rng(0), min_points=64)

    assert np.array_equal(copy, spectrum)


def test_the_new_copies_stay_on_the_scale_of_the_spectrum_they_came_from():
    """Every copy is clipped at zero, since a standardised spectrum has no negative intensity."""
    spectrum = _band(64)

    for transform in (pre.augment_amplitude, pre.augment_gaussian, pre.augment_resample):
        for seed in range(10):
            copy = transform(spectrum, np.random.default_rng(seed))

            assert copy.shape == spectrum.shape
            assert np.all(copy >= 0.0)


def test_a_shift_moves_the_spectrum_and_pads_what_it_leaves_behind():
    """A positive move carries the band towards higher wavenumbers, a negative one back down."""
    spectrum = np.zeros((16, 1))
    spectrum[6:10, 0] = [0.3, 0.7, 0.7, 0.3]

    moved = pre.shift_spectra(spectrum[np.newaxis], 3)[0]

    assert moved.shape == spectrum.shape
    assert np.array_equal(moved[9:13, 0], spectrum[6:10, 0]), "the band travelled three points"
    assert np.all(moved[:3] == 0.0), "the three points it left behind read nothing"

    back = pre.shift_spectra(spectrum[np.newaxis], -3)[0]
    assert np.array_equal(back[3:7, 0], spectrum[6:10, 0])
    assert np.all(back[-3:] == 0.0)


def test_what_a_move_carries_off_the_end_of_the_axis_is_dropped_not_wrapped():
    """A value carried round to the other end would be an intensity at a wavenumber never measured.

    The band starts at the lowest wavenumber, so moving it down carries it off the axis
    altogether: the moved spectrum reads nothing at all. Wrapping it would have put it at the
    top of the axis instead.
    """
    spectrum = np.zeros((16, 1))
    spectrum[0, 0] = 1.0

    moved = pre.shift_spectra(spectrum[np.newaxis], 3)[0]
    assert moved[3, 0] == 1.0
    assert np.all(moved[:3] == 0.0)

    carried_off = pre.shift_spectra(spectrum[np.newaxis], -3)[0]
    assert np.all(carried_off == 0.0)


def test_a_move_of_zero_returns_the_spectra_as_they_were():
    """The unmoved case is not a special case for a caller, only for the arithmetic.

    The sweep names zero among its shifts, and the row it produces has to be the spectra as
    recorded, so a zero move returns them whole rather than moved by nothing.
    """
    spectra = np.array([_band(32), _band(32)])

    unmoved = pre.shift_spectra(spectra, 0)

    assert np.array_equal(unmoved, spectra)
    assert unmoved is not spectra, "a copy, so a caller cannot reach back into the input"


def test_a_swept_shift_moves_a_spectrum_the_way_the_augmentation_does():
    """One move in one place: an augmentation is a swept shift with a drawn size.

    The two are measured the same way and have to travel along the axis the same way, or a
    sweep of the held-out spectra would not be measuring the robustness the augmentation
    trained for.
    """
    spectrum = _band(32)
    for shift in (-4, -1, 1, 4):
        # the augmentation draws until it has a non-zero move, so the stub answers with the
        # wanted value on its first call and the comparison stays a single call against a
        # single call
        assert np.array_equal(
            pre.augment_shift(spectrum, _FixedRng(shift), max_shift=4),
            pre.shift_spectra(spectrum[np.newaxis], shift)[0],
        )


class _FixedRng:
    """A generator stub whose only draw is the given shift."""

    def __init__(self, shift):
        self.shift = shift

    def integers(self, low, high):
        return self.shift


def test_each_transform_draws_the_copies_it_is_asked_for():
    labels = np.array(["quartz"])
    x = np.array([_band(32)])

    x_all, y_all = pre.build_augmented_dataset(
        x, labels, labels,
        n_shift=1, n_noise=2, n_amplitude=3, n_gaussian=4, n_resample=5,
        rng=np.random.default_rng(0),
    )

    assert len(x_all) == 1 + (1 + 2 + 3 + 4 + 5)
    assert len(y_all) == len(x_all)


def test_every_transform_acts_on_the_original_and_not_on_another_copy(monkeypatch):
    """Copies are never composed, so no transform is handed the output of another.

    Each transform is replaced by a recorder that hands its input straight back, and every
    input is then read off. A transform fed another's copy would show that copy here rather
    than the spectrum that came in.
    """
    spectrum = _band(32)
    x = np.array([spectrum])
    labels = np.array(["quartz"])
    handed = {}

    for name in ("shift", "noise", "amplitude", "gaussian", "resample"):
        def record(sample, rng, *args, _name=name, **kwargs):
            handed.setdefault(_name, []).append(np.array(sample))
            return sample

        monkeypatch.setattr(pre, f"augment_{name}", record)

    pre.build_augmented_dataset(
        x, labels, labels,
        n_shift=1, n_noise=1, n_amplitude=1, n_gaussian=1, n_resample=1,
        rng=np.random.default_rng(0),
    )

    for name, samples in handed.items():
        assert samples, f"augment_{name} was drawn at all"
        for sample in samples:
            assert np.array_equal(sample, spectrum), (
                f"augment_{name} was handed something other than the measured spectrum"
            )
