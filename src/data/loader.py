import os
import numpy as np
import pandas as pd
import ramanspy as rp
from dataclasses import dataclass
from .grid import RamanGrid
from scipy.integrate import cumulative_trapezoid


@dataclass(frozen=True)
class Cube:
    """A cube of values per pixel together with the arrays that describe it.

    Attributes:
        cube: The values, shaped (rows, cols, bands).
        spectra: One row per pixel holding the preprocessed spectrum the cube was built
            from, shaped (rows * cols + 1, bands). Row 0 is unused, because pixel
            numbering starts at 1.
        axis: The wavenumber axis the bands sit on, after any cropping, shaped (bands,).
        pixel_map: The pixel number at each position, shaped (rows, cols).
    """

    cube: np.ndarray
    spectra: np.ndarray
    axis: np.ndarray
    pixel_map: np.ndarray


def load_CNN_data(path="~/Code/Data_SH/poor_unoriented"):
    """Loads a Raman spectra dataset from RRUFF for training the CNN model.

    The spectra come back in the order the files are read, which is the order glob
    returns them in rather than a sorted one.

    Args:
        path (str, optional): File path for the dataset.
            Defaults to "~/Code/Data_SH/poor_unoriented".

    Returns:
        tuple: A RamanSPy spectral container of the spectra and their metadata.
    """
    path = os.path.expanduser(path)
    spectra, metadata = rp.datasets.rruff(path, download=False)
    return spectra, metadata

def read_spectrum(file):
    """Reads one exported spectrum.

    The files hold two tab-separated columns, one row per band, with no header: the
    wavenumber and the intensity.

    Args:
        file (str or Path): The .txt file to read.

    Returns:
        tuple: The wavenumbers as a list, and the intensities as an array.
    """
    df = pd.read_csv(file, sep='\t', names=['raman_shift', 'intensity'], header=None, usecols=[0, 1])
    return df['raman_shift'].tolist(), df['intensity'].values

def build_pipeline(pipeline_id, normalisation_pixelwise=True, fingerprint=False):
    """The preprocessing protocol a pipeline id names.

    The protocols are the three from Georgiev et al. (2023).

    Args:
        pipeline_id (int): 0 for no preprocessing, 1 to 3 for protocols P1 to P3.
        normalisation_pixelwise (bool): Whether normalisation is applied to each pixel
            separately rather than to the cube as a whole.
        fingerprint (bool): Whether the protocol crops to the fingerprint region.

    Returns:
        ramanspy Pipeline or None: The protocol, or None for an id asking for none.

    Raises:
        ValueError: The id names no protocol.
    """
    if pipeline_id == 0:
        return None
    elif pipeline_id == 1:
        return rp.preprocessing.protocols.georgiev2023_P1(normalisation_pixelwise, fingerprint)
    elif pipeline_id == 2:
        return rp.preprocessing.protocols.georgiev2023_P2(normalisation_pixelwise, fingerprint)
    elif pipeline_id == 3:
        return rp.preprocessing.protocols.georgiev2023_P3(normalisation_pixelwise, fingerprint)
    else:
        raise ValueError(f"Unknown pipeline id: {pipeline_id}")

def crop_axis(spectral_axis, start=None, end=None):
    """Narrows a wavenumber axis to a range, and says which bands that leaves.

    A bound need not be a wavenumber the axis holds: each is found by binary search, so
    a bound between two bands cuts at the band above it.

    Args:
        spectral_axis: The wavenumbers, one per band.
        start, end: The bounds to keep. Either may be None, which keeps that side whole.

    Returns:
        tuple: The cropped axis, and the start and end indexes it was taken from. The
        end index is exclusive, so the indexes crop a matching intensity array.
    """
    spectral_axis = np.array(spectral_axis)
    start_idx = np.searchsorted(spectral_axis, start) if start is not None else 0
    end_idx = np.searchsorted(spectral_axis, end) if end is not None else len(spectral_axis)
    return spectral_axis[start_idx:end_idx], start_idx, end_idx

def get_raw_hsi_cube(path, x, y, start=None, end=None):
    """Loads the grid as a cube of intensities, with no preprocessing applied.

    The wavenumber axis is read from one file and taken to be the same in all of them.

    Args:
        path: Directory holding the .txt spectra.
        x, y: Rows and columns of the grid.
        start, end: Wavenumber bounds to crop to. Either may be None.

    Returns:
        ramanspy SpectralImage: The intensities as a cube of shape
        (rows, columns, bands) on the cropped axis.
    """
    # x is the row count and y the column count, which is the order the grid is
    # addressed in everywhere below: (row, column), never (column, row).
    grid = RamanGrid(path, x, y)

    # read the spectral axis from the first file only; it is the same across all
    files = grid.get_sorted_files()
    spectral_axis, _ = read_spectrum(files[0])

    spectral_axis, start_idx, end_idx = crop_axis(spectral_axis, start, end)

    spectral_data = np.zeros((x, y, len(spectral_axis)))

    for file, row, col in grid.traverse():
        _, intensity = read_spectrum(file)
        spectral_data[row, col] = intensity[start_idx:end_idx]
    
    return rp.SpectralImage(spectral_data, spectral_axis)

def get_cumulative_hsi_cube(path, x, y, pipeline_id, start=None, end=None):
    """Loads the grid, preprocesses each pixel, and integrates each spectrum.

    The cube holds the cumulative trapezoidal integral of every preprocessed spectrum,
    so a band is the area under the spectrum up to that wavenumber and the difference
    between two bands is the area between them.

    Args:
        path: Directory holding the .txt spectra.
        x, y: Rows and columns of the grid.
        pipeline_id: Which preprocessing protocol to apply, 0 for none.
        start, end: Wavenumber bounds to crop to. Either may be None.

    Returns:
        Cube: The cumulative cube, the spectra behind it, the cropped axis, and the
        pixel number at each position.
    """
    grid = RamanGrid(path, x, y)

    pipeline = build_pipeline(pipeline_id)
    cropper = rp.preprocessing.misc.Cropper(region=(start, end))

    files = grid.get_sorted_files()
    spectral_axis, _ = read_spectrum(files[0])
    ref_spectrum = rp.Spectrum(np.zeros(len(spectral_axis)), spectral_axis)
    ref_spectrum = cropper.apply(ref_spectrum)
    cropped_axis = ref_spectrum.spectral_axis
    n = len(cropped_axis)

    cumulative_cube = np.zeros((x, y, n)) # will hold the cumulative area
    spectra_list = np.zeros((x * y + 1, n)) # will hold the spectrum for each pixel
    pixel_map = np.zeros((x, y), dtype=int) # the pixel number at each position

    pixel = 1
    for file, row, col in grid.traverse():
        spectral_axis, spectral_data = read_spectrum(file)
        spectrum = rp.Spectrum(spectral_data, spectral_axis)
        spectrum = cropper.apply(spectrum)
        if pipeline is not None:
            spectrum = pipeline.apply(spectrum)

        spectral_data = spectrum.spectral_data # intensities
        spectra_list[pixel] = spectral_data

        cum = cumulative_trapezoid(spectral_data, cropped_axis, initial=0) # returns n-1 vals so prepend 0 to get n vals
        cumulative_cube[row, col] = cum

        pixel_map[row, col] = pixel
        pixel += 1

    return Cube(cumulative_cube, spectra_list, cropped_axis, pixel_map)
