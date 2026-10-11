import logging
from collections import defaultdict

import numpy as np
from scipy.interpolate import interp1d

from src.config import TRAIN_CONFIG

logger = logging.getLogger(__name__)

def standardise_data(spectra_list, target_length, x_min, x_max):
    """Puts every spectrum on one shared wavenumber axis, ready for the model.

    The model reads a fixed number of points, so each spectrum is interpolated onto
    ``target_length`` points spread evenly between ``x_min`` and ``x_max``. A point
    outside the spectrum's own range reads as zero rather than raising, since the spectra
    of one dataset do not all cover the same wavenumbers at the ends. Each spectrum is
    then clipped at zero and scaled to a peak of one, so that brightness of the sample
    does not decide what the model sees.

    The ends of the axis are arguments rather than defaults, because an axis that does not
    match the one a model was trained on builds a spectrum the model has never seen.

    Args:
        spectra_list (Sequence): The spectra to standardise, each with ``spectral_axis``
            and ``spectral_data``.
        target_length (int): The number of points the model takes as input.
        x_min, x_max (float): The ends of the shared axis, in cm⁻¹.

    Returns:
        np.ndarray: The spectra, shaped (spectra, target_length, 1). The trailing axis of
        one is the shape the convolution layers take their input in.
    """
    standardised_data = []
    # new wavenumber axis the intensity will be interpolated to
    new_x = np.linspace(x_min, x_max, target_length)
    # get all standardised data
    for spectrum in spectra_list:
        x = spectrum.spectral_axis
        y = spectrum.spectral_data
        # interpolator
        f = interp1d(x, y, kind='linear', bounds_error=False, fill_value=0)
        # new interpolated intensities
        new_y = f(new_x)
        # clip the new_y to avoid intensity being below 0
        new_y = np.clip(new_y, 0, None)
        # normalise
        new_y /= (new_y.max() + 1e-8) # plus small value to avoid div by 0 error
        # append new y as a column as required by CNN model
        standardised_data.append(new_y.reshape(-1, 1))
    # returns shape (target_length, 1)
    return np.array(standardised_data)

def shift_spectra(spectra, shift):
    """Copies of spectra moved along the axis by a fixed number of points.

    The move stands in for a calibration drift, or for the shift a measurement of the same
    mineral shows under conditions other than the ones it was recorded under. Where the move
    opens a gap the spectra are padded with zeros, which is the same padding the shared axis
    uses outside a spectrum's own range.

    A move of zero returns the spectra unchanged, so a caller listing the shifts it means can
    include the unmoved case in the list without it being a special case.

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

    # numpy roll moves the points for its quickness; what it wraps round to the other end is
    # then replaced, since a wrapped value is a point the spectrum was never measured at.
    moved = np.roll(spectra, shift, axis=1)
    if shift > 0:
        moved[:, :shift] = 0
    else:
        moved[:, shift:] = 0
    return moved

def augment_shift(spectrum, rng, max_shift=TRAIN_CONFIG.shift_samples):
    """A copy of the spectrum moved along the axis by a random number of points.

    The move stands in for the small calibration drift a spectrometer shows between runs, and
    is applied by ``shift_spectra``, so an augmentation and a swept shift move a spectrum the
    same way.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator. Passed in rather than drawn from
            ``np.random`` so that a run's augmentations depend on its seed and on nothing
            else that happens to be drawing from the global generator.
        max_shift (int): The largest move, in grid points, either way.
    """
    # draw the move, redrawing a zero which would only duplicate the original
    shift = int(rng.integers(-max_shift, max_shift + 1))
    while shift == 0:
        shift = int(rng.integers(-max_shift, max_shift + 1))

    # reshape to fit CNN model's req
    return shift_spectra(spectrum[np.newaxis], shift)[0]

def augment_noise(spectrum, rng, fraction=TRAIN_CONFIG.noise_fraction):
    """A copy of the spectrum with noise added in proportion to its own intensity.

    The noise is written against the intensity at each wavenumber, so a band is disturbed
    by the same fraction of itself wherever it sits. The copy is not rescaled after the
    noise: the measured spectrum already peaks at one, and dividing again would undo part
    of the very perturbation the copy exists to carry.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator, as in ``augment_shift``.
        fraction (float): The standard deviation of the noise as a fraction of the
            intensity it is added to.
    """
    intensity = spectrum[:, 0].copy()
    noise = rng.normal(0, fraction * np.abs(intensity))

    # clip to stay bounded between 0 and inf, then reshape to fit CNN model's req
    spectrum = np.clip(intensity + noise, 0, None).reshape(-1, 1)
    return spectrum

def augment_amplitude(spectrum, rng, scale=TRAIN_CONFIG.amplitude_scale):
    """A copy with a broad background added, sized against the spectrum's own mean.

    The paper adds "a function, such as tanh(·) or a cos(·), with the magnitude scaled by the
    mean value of the spectrum", and notes that the cosine form stands in for the
    fluorescence a Raman measurement can pick up. Both are functions of the wavenumber axis,
    so a band moves with its neighbourhood rather than being disturbed on its own, and the
    copy is clipped back onto the scale every standardised spectrum is on.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator, as in ``augment_shift``.
        scale (float): The size of the background as a fraction of the spectrum's mean
            intensity. The paper gives no value for it.
    """
    intensity = spectrum[:, 0].copy()
    position = np.linspace(0.0, 1.0, intensity.size)
    magnitude = scale * float(np.mean(intensity))

    if rng.random() < 0.5:
        # a ramp: one monotone rise or fall across the whole axis
        centre = rng.uniform(0.0, 1.0)
        offset = magnitude * np.tanh(2.0 * (position - centre))
    else:
        # a broad cosine, the shape a fluorescence background takes
        phase = rng.uniform(0.0, 1.0)
        offset = magnitude * np.cos(2.0 * np.pi * (position - phase))

    return np.clip(intensity + offset, 0, None).reshape(-1, 1)

def augment_gaussian(spectrum, rng, sigma=TRAIN_CONFIG.gaussian_sigma):
    """A copy with noise of one size added at every point.

    The paper adds "Gaussian noise, simulating measurements from different instruments".
    Unlike ``augment_noise``, whose noise is written against the intensity at each point and
    so vanishes wherever the spectrum is quiet, one sigma is used across the whole axis. That
    is what a detector's own noise looks like: as large in a flat stretch between bands as on
    a peak.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator, as in ``augment_shift``.
        sigma (float): The standard deviation of the noise, in the units of a spectrum that
            peaks at one. The paper gives no value for it.
    """
    intensity = spectrum[:, 0].copy()
    noise = rng.normal(0, sigma, size=intensity.shape)

    return np.clip(intensity + noise, 0, None).reshape(-1, 1)

#: The interpolation orders ``augment_resample`` may draw, and the fewest points each needs.
RESAMPLE_KINDS = {"linear": 2, "quadratic": 3, "cubic": 4}

def augment_resample(spectrum, rng, min_points=TRAIN_CONFIG.min_resample_points):
    """A copy redrawn through a random selection of the points it was measured at.

    The paper uses "down-sampling and interpolating the signal, with a random selection of
    points in the spectrum", and says it is the interpolation parameters that raise the
    variance of the result. Three of them are drawn here: how many points are kept, which
    ones, and which order runs through them. Keeping too few loses the narrowest bands, which
    is the variation two instruments show on one mineral rather than the difference between
    two minerals.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator, as in ``augment_shift``.
        min_points (int): The fewest of the spectrum's points a copy may be drawn through. A
            copy keeps between this and all of them. The paper gives no value for it.

    Returns:
        np.ndarray: The redrawn copy, shaped (points, 1).
    """
    intensity = spectrum[:, 0]
    n = intensity.size

    # One point holds nothing for an order to be drawn through, so there is no copy to make
    # and the spectrum comes back as it was.
    if n < 2:
        return np.clip(intensity, 0, None).reshape(-1, 1)

    # A copy that kept everything would be the original, and an interpolation order needs a
    # point per coefficient, so the fewest kept is raised to fit the lowest order available.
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

    Only spectra of one substance are paired: two spectra whose bands sit in the same
    place mix into a spectrum that still looks like that substance, while two unrelated
    minerals mix into a shape belonging to neither.
    """
    augmented = []
    n = len(spectra_for_substance)
    if n < 2:
        return augmented

    # all unique pairs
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

    Augmentation is applied to the originals only, never to an augmented spectrum, so a
    run's augmented set is ``n_shift + n_noise + n_amplitude + n_gaussian + n_resample``
    copies per spectrum plus one combination per pair of spectra of the same substance. Each
    transform acts on the original on its own; none of them is composed with another or given
    the output of one as its input.

    Args:
        x_train (Sequence): The standardised training spectra.
        y_train_labels (Sequence): The class label of each training spectrum.
        substances (Sequence): The substance of each training spectrum. A pair is mixed
            only when the two agree on it, so it is not the class alone.
        n_shift, n_noise, n_amplitude, n_gaussian, n_resample (int): How many copies of each
            transform each spectrum yields.
        rng (np.random.Generator): The run's generator, as in ``augment_shift``.
        max_shift (int): The largest move a shift copy may take, in grid points.
        noise_fraction (float): The size of a noise copy's noise, as a fraction of the
            intensity it is added to.
        amplitude_scale (float): The size of an amplitude copy's background, as a fraction
            of the spectrum's mean.
        gaussian_sigma (float): The standard deviation of a gaussian copy's noise.
        min_resample_points (int): The fewest points a resampled copy is drawn through.
    """

    original_x  = list(x_train)
    original_y  = list(y_train_labels)
    augmented_x = []
    augmented_y = []

    for spectrum, label in zip(x_train, y_train_labels):

        # every transform below acts on the original, and on nothing an earlier one produced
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

    # combinations within a substance, over the spectra that share one
    indices_by_substance = defaultdict(list)
    for index, name in enumerate(substances):
        indices_by_substance[name].append(index)

    for indices in indices_by_substance.values():
        combos = augment_linear_combinations([x_train[i] for i in indices], rng)
        for combo in combos:
            augmented_x.append(combo)
            # every spectrum of a substance carries the same mineral, so the first
            # stands in for the label of the mixture
            augmented_y.append(y_train_labels[indices[0]])

    # originals + augmented, never augmenting augmented data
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
    """The indices to train on and the indices to score on, for each of ``n_folds`` folds.

    Every spectrum is held out in exactly one fold and trained on by every other fold, so the
    mean over the folds is a score over the whole screened set rather than over a sample of it,
    which is what a single held-out draw gives. Each class is dealt round the folds in turn,
    so the folds differ from one another by at most one spectrum per class instead of by
    however the set happened to fall, and a class too small to reach every fold leaves the
    same number of spectra in as many folds as it can fill. The deal starts one fold further
    along for each class, so a short class does not always leave the same folds out.

    Which spectrum lands in which fold is drawn from ``rng``, so the folds are a property of
    the run's seed, as the augmentation and the watched slice are.

    Args:
        y_data (Sequence[str]): The class label of every spectrum.
        rng (np.random.Generator): The run's generator.
        n_folds (int): How many folds to deal the spectra into.

    Returns:
        list: ``n_folds`` pairs of the indices to train on and the indices to score on, both
        into ``y_data``.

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

    The slice the fit watches is drawn from the training half, so the spectra the run is
    later scored on play no part in how long it trains. It is stratified: each class gives up
    the same share of itself, since a slice drawn from the whole half at once can come back
    missing a class entirely, and a loss measured over a slice missing a class says nothing
    about the classes it did keep. A class with one spectrum in the training half has nothing
    to spare and stays whole, which is the rule ``stratified_folds`` applies for the same
    reason.

    Which spectra are watched is drawn from ``rng``, so it is a property of the run's seed,
    as which spectra are held out is.

    Args:
        y_train_labels (Sequence[str]): The class label of each spectrum in the training half.
        rng (np.random.Generator): The run's generator, as in ``stratified_folds``.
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
        # A class of one has nothing to spare, and a slice that took a whole class would
        # leave the fit with no example of that class at all.
        watched = min(int(round(fraction * len(indices))), len(indices) - 1)
        if watched < 1:
            fit_index.extend(indices)
            continue

        picked = set(rng.choice(np.asarray(indices), size=watched, replace=False).tolist())
        validation_index.extend(sorted(picked))
        fit_index.extend(index for index in indices if index not in picked)

    # An empty slice is a real outcome, since a share of nothing rounds to nothing, and an
    # untyped empty array is a float one that cannot index anything.
    return np.array(fit_index, dtype=int), np.array(validation_index, dtype=int)
