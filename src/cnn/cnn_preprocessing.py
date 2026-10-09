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

def augment_shift(spectrum, rng, max_shift=TRAIN_CONFIG.shift_samples):
    """A copy of the spectrum moved along the axis by a random number of points.

    The move stands in for the small calibration drift a spectrometer shows between runs.
    Where the move opens a gap the spectrum is padded with zeros, which is the same
    padding the shared axis uses outside a spectrum's own range.

    Args:
        spectrum: One standardised spectrum, shaped (points, 1).
        rng (np.random.Generator): The run's generator. Passed in rather than drawn from
            ``np.random`` so that a run's augmentations depend on its seed and on nothing
            else that happens to be drawing from the global generator.
        max_shift (int): The largest move, in grid points, either way.
    """
    intensity = spectrum[:, 0].copy() # again, the shape is (target_length, 1)

    # draw the move, redrawing a zero which would only duplicate the original
    shift = int(rng.integers(-max_shift, max_shift + 1))
    while shift == 0:
        shift = int(rng.integers(-max_shift, max_shift + 1))

    # use numpy roll to shift for its quickness
    intensity = np.roll(intensity, shift)
    # np roll wraps, replace values to 0 that were wrapped around
    if shift > 0:
        intensity[:shift] = 0
    else:
        intensity[shift:] = 0

    # reshape to fit CNN model's req
    spectrum = intensity.reshape(-1, 1)
    return spectrum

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
    x_train, y_train_labels, substances, n_shift, n_noise, rng,
    max_shift=TRAIN_CONFIG.shift_samples, noise_fraction=TRAIN_CONFIG.noise_fraction,
):
    """The originals plus their augmented copies, and their labels.

    Augmentation is applied to the originals only, never to an augmented spectrum, so a
    run's augmented set is ``n_shift + n_noise`` copies per spectrum plus one combination
    per pair of spectra of the same substance.

    Args:
        x_train (Sequence): The standardised training spectra.
        y_train_labels (Sequence): The class label of each training spectrum.
        substances (Sequence): The substance of each training spectrum. A pair is mixed
            only when the two agree on it, so it is not the class alone.
        n_shift, n_noise (int): How many shifted and noisy copies each spectrum yields.
        rng (np.random.Generator): The run's generator, as in ``augment_shift``.
        max_shift (int): The largest move a shift copy may take, in grid points.
        noise_fraction (float): The size of a noise copy's noise, as a fraction of the
            intensity it is added to.
    """

    original_x  = list(x_train)
    original_y  = list(y_train_labels)
    augmented_x = []
    augmented_y = []

    for spectrum, label in zip(x_train, y_train_labels):

        # shift augmentation on originals only
        for _ in range(n_shift):
            augmented_x.append(augment_shift(spectrum, rng, max_shift))
            augmented_y.append(label)

        # noise augmentation on originals only
        for _ in range(n_noise):
            augmented_x.append(augment_noise(spectrum, rng, noise_fraction))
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

    logger.info("Original samples:            %s", len(original_x))
    logger.info("Shift augmented:             %s", n_shift * len(x_train))
    logger.info("Noise augmented:             %s", n_noise * len(x_train))
    logger.info("Linear combinations:         %s", len(augmented_x) - (n_shift + n_noise) * len(x_train))
    logger.info("Total augmented samples:     %s", len(augmented_x))
    logger.info("Total samples:               %s", len(x_all))
    logger.info("Augmentation multiplier:     %.1fx", len(x_all) / len(original_x))

    return x_all, y_all

def leave_one_out_split(y_data, rng):
    """The indices to train on and the indices held out, one spectrum per class.

    A class with a single spectrum stays in the training set, since holding it out would
    leave nothing to train that class on. Which spectrum is held out for the others is
    drawn from ``rng``, so the split is a property of the run's seed: it decides which
    spectra the reported accuracy was measured on.
    """
    # since dictionary can not hold duplicate keys, use that to hold index
    class_indices = defaultdict(list)
    for i, label in enumerate(y_data):
        class_indices[label].append(i)

    train_index = []
    test_index = []

    for label, indices in class_indices.items():
        if len(indices) == 1:
            train_index.extend(indices)
        else:
            test_pick = rng.choice(np.asarray(indices))
            test_index.append(test_pick)
            train_index.extend([i for i in indices if i != test_pick])

    return np.array(train_index), np.array(test_index)
