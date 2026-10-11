import logging
from collections import defaultdict

import numpy as np
from scipy.interpolate import interp1d

from src.config import TRAIN_CONFIG

logger = logging.getLogger(__name__)

def standardise_data(spectra_list, target_length, x_min, x_max):
    """Puts every spectrum on one shared wavenumber axis, ready for the model.

    Each spectrum is interpolated onto a grid of target_length points running from x_min to
    x_max, read as zero outside its own range, clipped at zero and scaled to a peak of one.

    Args:
        spectra_list (Sequence): The spectra to standardise, each with a spectral_axis and a
            spectral_data.
        target_length (int): The number of points the model takes as input.
        x_min, x_max (float): The ends of the shared axis, in cm⁻¹.

    Returns:
        np.ndarray: The spectra, shaped (spectra, target_length, 1).
    """
    standardised_data = []
    new_x = np.linspace(x_min, x_max, target_length)
    for spectrum in spectra_list:
        x = spectrum.spectral_axis
        y = spectrum.spectral_data
        f = interp1d(x, y, kind='linear', bounds_error=False, fill_value=0)
        new_y = f(new_x)
        new_y = np.clip(new_y, 0, None)
        new_y /= (new_y.max() + 1e-8)
        standardised_data.append(new_y.reshape(-1, 1))
    return np.array(standardised_data)

def shift_spectra(spectra, shift):
    """Copies of spectra moved along the axis by a fixed number of points.

    The points are rolled along the axis, and whatever the roll wraps round to the far end is
    zeroed rather than kept. Where the move opens a gap the spectra are padded with zeros, the
    same padding the shared axis uses outside a spectrum's own range. A move of zero returns the
    spectra unchanged.

    Args:
        spectra (np.ndarray): Standardised spectra, shaped (spectra, points, 1).
        shift (int): How far to move them, in grid points, positive towards higher
            wavenumbers.

    Returns:
        np.ndarray: The moved spectra, the same shape.
    """
    spectra = np.asarray(spectra)
    if shift == 0:
        return spectra.copy()

    moved = np.roll(spectra, shift, axis=1)
    if shift > 0:
        moved[:, :shift] = 0
    else:
        moved[:, shift:] = 0
    return moved

def augment_shift(spectrum, rng, max_shift=TRAIN_CONFIG.shift_samples):
    """A copy of the spectrum moved along the axis by a random number of points.

    The move is drawn from the radius either way, redrawing a zero, and applied by
    shift_spectra.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator.
        max_shift (int): The largest move, in grid points, either way.

    Returns:
        np.ndarray: The copy, shaped (points, 1).
    """
    shift = int(rng.integers(-max_shift, max_shift + 1))
    while shift == 0:
        shift = int(rng.integers(-max_shift, max_shift + 1))

    return shift_spectra(spectrum[np.newaxis], shift)[0]

def augment_noise(spectrum, rng, fraction=TRAIN_CONFIG.noise_fraction):
    """A copy of the spectrum with noise added in proportion to its own intensity.

    A standard deviation of fraction times that point's intensity is drawn at every point, added
    to the spectrum and the sum clipped at zero.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator.
        fraction (float): The standard deviation of the noise as a fraction of the intensity
            it is added to.

    Returns:
        np.ndarray: The copy, shaped (points, 1).
    """
    intensity = spectrum[:, 0].copy()
    noise = rng.normal(0, fraction * np.abs(intensity))

    spectrum = np.clip(intensity + noise, 0, None).reshape(-1, 1)
    return spectrum

def augment_amplitude(spectrum, rng, scale=TRAIN_CONFIG.amplitude_scale):
    """A copy with a broad background added, sized against the spectrum's own mean.

    A tanh ramp or a cosine across the axis, drawn at size scale times the spectrum's mean, is
    added and the sum clipped at zero.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator.
        scale (float): The size of the background as a fraction of the spectrum's mean
            intensity.

    Returns:
        np.ndarray: The copy, shaped (points, 1).
    """
    intensity = spectrum[:, 0].copy()
    position = np.linspace(0.0, 1.0, intensity.size)
    magnitude = scale * float(np.mean(intensity))

    if rng.random() < 0.5:
        centre = rng.uniform(0.0, 1.0)
        offset = magnitude * np.tanh(2.0 * (position - centre))
    else:
        phase = rng.uniform(0.0, 1.0)
        offset = magnitude * np.cos(2.0 * np.pi * (position - phase))

    return np.clip(intensity + offset, 0, None).reshape(-1, 1)

def augment_gaussian(spectrum, rng, sigma=TRAIN_CONFIG.gaussian_sigma):
    """A copy with noise of one size added at every point.

    The same standard deviation is drawn at every point, so the noise does not scale with the
    intensity under it, and the sum is clipped at zero.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator.
        sigma (float): The standard deviation of the noise, in the units of a spectrum that
            peaks at one.

    Returns:
        np.ndarray: The copy, shaped (points, 1).
    """
    intensity = spectrum[:, 0].copy()
    noise = rng.normal(0, sigma, size=intensity.shape)

    return np.clip(intensity + noise, 0, None).reshape(-1, 1)

#: The interpolation orders augment_resample may draw, and the fewest points each needs.
RESAMPLE_KINDS = {"linear": 2, "quadratic": 3, "cubic": 4}

def augment_resample(spectrum, rng, min_points=TRAIN_CONFIG.min_resample_points):
    """A copy redrawn through a random selection of the points it was measured at.

    How many points are kept, which of them and the interpolation order run through them are all
    drawn, and the curve is read back onto the full grid.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator.
        min_points (int): The fewest of the spectrum's points a copy may be drawn through. A
            copy keeps between this and all of them.

    Returns:
        np.ndarray: The redrawn copy, shaped (points, 1).
    """
    intensity = spectrum[:, 0]
    n = intensity.size

    if n < 2:
        return np.clip(intensity, 0, None).reshape(-1, 1)

    fewest = min(max(2, min_points), n)
    kept = int(rng.integers(fewest, n + 1))

    indices = np.sort(rng.choice(n, size=kept, replace=False))
    orders = [kind for kind, needs in RESAMPLE_KINDS.items() if kept >= needs]
    interpolator = interp1d(
        indices, intensity[indices], kind=rng.choice(orders),
        bounds_error=False, fill_value=0,
    )
    redrawn = interpolator(np.arange(n))

    return np.clip(redrawn, 0, None).reshape(-1, 1)

def augment_linear_combinations(spectra_for_substance, rng):
    """Every pair of spectra of one substance mixed by a random coefficient.

    Each unordered pair is mixed by a coefficient drawn from the unit interval and the mixture
    scaled to a peak of one.

    Args:
        spectra_for_substance (Sequence): The standardised spectra of one substance.
        rng (np.random.Generator): The run's generator.

    Returns:
        list: One mixed spectrum per pair, shaped (points, 1), and empty for fewer than two
        spectra.
    """
    augmented = []
    n = len(spectra_for_substance)
    if n < 2:
        return augmented

    for i in range(n):
        for j in range(i + 1, n):
            coeff = rng.uniform(0, 1)
            combined_intensity = (
                coeff * spectra_for_substance[i][:, 0] +
                (1 - coeff) * spectra_for_substance[j][:, 0]
            )
            combined_intensity /= (combined_intensity.max() + 1e-8)
            augmented.append(combined_intensity.reshape(-1, 1))
    return augmented

def build_augmented_dataset(
    x_train, y_train_labels, substances, n_shift, n_noise, n_amplitude, n_gaussian, n_resample, rng,
    max_shift=TRAIN_CONFIG.shift_samples, noise_fraction=TRAIN_CONFIG.noise_fraction,
    amplitude_scale=TRAIN_CONFIG.amplitude_scale, gaussian_sigma=TRAIN_CONFIG.gaussian_sigma,
    min_resample_points=TRAIN_CONFIG.min_resample_points,
):
    """The originals plus their augmented copies, and their labels.

    The originals are copied through first, then the copies of the five transforms are appended
    transform by transform, then the pairs within each substance, each with the label it came
    from. Every transform acts on an original spectrum, never on another transform's output.

    Args:
        x_train (Sequence): The standardised training spectra.
        y_train_labels (Sequence): The class label of each training spectrum.
        substances (Sequence): The substance of each training spectrum. A pair is mixed only
            when the two agree on it, so it is not the class alone.
        n_shift, n_noise, n_amplitude, n_gaussian, n_resample (int): How many copies of each
            transform each spectrum yields.
        rng (np.random.Generator): The run's generator.
        max_shift (int): The largest move a shift copy may take, in grid points.
        noise_fraction (float): The size of a noise copy's noise, as a fraction of the
            intensity it is added to.
        amplitude_scale (float): The size of an amplitude copy's background, as a fraction
            of the spectrum's mean.
        gaussian_sigma (float): The standard deviation of a gaussian copy's noise.
        min_resample_points (int): The fewest points a resampled copy is drawn through.

    Returns:
        tuple[np.ndarray, np.ndarray]: The augmented spectra and their labels.
    """

    original_x  = list(x_train)
    original_y  = list(y_train_labels)
    augmented_x = []
    augmented_y = []

    for spectrum, label in zip(x_train, y_train_labels):
        for _ in range(n_shift):
            augmented_x.append(augment_shift(spectrum, rng, max_shift))
            augmented_y.append(label)

        for _ in range(n_noise):
            augmented_x.append(augment_noise(spectrum, rng, noise_fraction))
            augmented_y.append(label)

        for _ in range(n_amplitude):
            augmented_x.append(augment_amplitude(spectrum, rng, amplitude_scale))
            augmented_y.append(label)

        for _ in range(n_gaussian):
            augmented_x.append(augment_gaussian(spectrum, rng, gaussian_sigma))
            augmented_y.append(label)

        for _ in range(n_resample):
            augmented_x.append(augment_resample(spectrum, rng, min_resample_points))
            augmented_y.append(label)

    indices_by_substance = defaultdict(list)
    for index, name in enumerate(substances):
        indices_by_substance[name].append(index)

    for indices in indices_by_substance.values():
        combos = augment_linear_combinations([x_train[i] for i in indices], rng)
        for combo in combos:
            augmented_x.append(combo)
            augmented_y.append(y_train_labels[indices[0]])

    x_all = np.array(original_x + augmented_x)
    y_all = np.array(original_y + augmented_y)

    per_transform = (n_shift + n_noise + n_amplitude + n_gaussian + n_resample) * len(x_train)

    logger.info("Original samples:            %s", len(original_x))
    logger.info("Shift augmented:             %s", n_shift * len(x_train))
    logger.info("Noise augmented:             %s", n_noise * len(x_train))
    logger.info("Amplitude augmented:         %s", n_amplitude * len(x_train))
    logger.info("Gaussian augmented:          %s", n_gaussian * len(x_train))
    logger.info("Resampled:                   %s", n_resample * len(x_train))
    logger.info("Linear combinations:         %s", len(augmented_x) - per_transform)
    logger.info("Total augmented samples:     %s", len(augmented_x))
    logger.info("Total samples:               %s", len(x_all))
    logger.info("Augmentation multiplier:     %.1fx", len(x_all) / len(original_x))

    return x_all, y_all

def stratified_folds(y_data, rng, n_folds):
    """The indices to train on and the indices to score on, for each of n_folds folds.

    The spectra of each class are shuffled and dealt round the folds in turn, each class starting
    one fold further along than the class before it, and a fold is the spectra whose number it
    landed on.

    Args:
        y_data (Sequence[str]): The class label of every spectrum.
        rng (np.random.Generator): The run's generator.
        n_folds (int): How many folds to deal the spectra into.

    Returns:
        list: n_folds pairs of the indices to train on and the indices to score on, both into
        y_data.

    Raises:
        ValueError: Fewer than two folds were asked for, which leaves the fit with nothing.
    """
    if n_folds < 2:
        raise ValueError(f"{n_folds} folds is not a split: two or more are needed")

    class_indices = defaultdict(list)
    for index, label in enumerate(y_data):
        class_indices[label].append(index)

    fold_of = np.empty(len(y_data), dtype=int)
    for start, indices in enumerate(class_indices.values()):
        shuffled = rng.permutation(np.asarray(indices, dtype=int))
        fold_of[shuffled] = (np.arange(len(shuffled)) + start) % n_folds

    logger.info("Dealt %s spectra into %s folds", len(y_data), n_folds)

    return [
        (np.flatnonzero(fold_of != number), np.flatnonzero(fold_of == number))
        for number in range(n_folds)
    ]


def validation_split(y_train_labels, rng, fraction):
    """The indices to fit on and the indices the fit watches, drawn class by class.

    A share of each class is drawn without replacement for the watched slice, and the rest of
    that class makes up the fit.

    Args:
        y_train_labels (Sequence[str]): The class label of each spectrum in the training half.
        rng (np.random.Generator): The run's generator.
        fraction (float): The share of each class the watched slice takes.

    Returns:
        tuple: The indices to fit on and the indices to watch, both into the training half.
    """
    class_indices = defaultdict(list)
    for index, label in enumerate(y_train_labels):
        class_indices[label].append(index)

    fit_index = []
    validation_index = []

    for indices in class_indices.values():
        watched = min(int(round(fraction * len(indices))), len(indices) - 1)
        if watched < 1:
            fit_index.extend(indices)
            continue

        picked = set(rng.choice(np.asarray(indices), size=watched, replace=False).tolist())
        validation_index.extend(sorted(picked))
        fit_index.extend(index for index in indices if index not in picked)

    return np.array(fit_index, dtype=int), np.array(validation_index, dtype=int)
