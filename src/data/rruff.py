"""Reads the archive's exported spectra, and the set one training run keeps."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
from ramanspy import Spectrum

logger = logging.getLogger(__name__)


def read_header(path):
    """The ##KEY=VALUE header of one export, read without touching the spectrum body.

    Keys come back as the file writes them with the leading ## removed, so NAMES and
    RAMAN WAVELENGTH are looked up by those names.

    Args:
        path (str | Path): The export to read.

    Returns:
        dict[str, str]: One entry per header line, in the order the file writes them.
    """
    header = {}
    with Path(path).open(encoding="latin-1") as handle:
        for line in handle:
            if line.startswith("##"):
                key, _, value = line[2:].partition("=")
                header[key.strip()] = value.strip()
            elif line.strip():
                # The first line that is neither a header line nor blank is the body, so
                # there is nothing after it left to read for the header.
                break
    return header


def read_export(path):
    """One exported spectrum and its header.

    Args:
        path (str | Path): The export to read.

    Returns:
        tuple[ramanspy.Spectrum, dict] | None: The spectrum and its header, or None for a
        file that holds no spectrum body at all. The header is still read for a file with
        no body.
    """
    lines = Path(path).read_text(encoding="latin-1").replace("\r\n", "\n").splitlines()
    header = {}
    start = None
    for index, line in enumerate(lines):
        if line.startswith("##"):
            key, _, value = line[2:].partition("=")
            header[key.strip()] = value.strip()
            continue
        values = line.replace(",", " ").split()
        if len(values) == 2:
            try:
                float(values[0]), float(values[1])
            except ValueError:
                continue
            # The first two-number line starts the body: everything above it is header.
            start = index
            break

    if start is None:
        return None, header

    body = "\n".join(lines[start:]).replace(",", " ")
    # np.loadtxt reads '#' as a comment marker, so the trailing comment lines the archive
    # writes need no stripping here. ndmin keeps a one-row body two-dimensional.
    values = np.loadtxt(io.StringIO(body), comments="#", dtype=np.float64, ndmin=2)
    return Spectrum(values[:, 1], values[:, 0]), header


def mineral(header):
    """The mineral a spectrum is identified as: the first name in the NAMES field."""
    return header["NAMES"].split(",")[0].strip()


def substance(header):
    """The mineral and the laser wavelength together, which is what the bands depend on."""
    return f"{mineral(header)} @ {header['RAMAN WAVELENGTH']} nm"


def load_archive(root, folders, pattern):
    """Every export matching pattern under each folder, kept to the minerals all share.

    Args:
        root (str | Path): The directory the archive was unpacked into.
        folders (Sequence[str]): The subdirectories to read, each a quality tier.
        pattern (str): The glob the export file names match.

    Returns:
        tuple[list, list[dict]]: The spectra and the matching headers, in folder then
        file-name order.
    """
    root = Path(root).expanduser()
    loaded = {}
    for folder in folders:
        entries = []
        for path in sorted((root / folder).glob(pattern)):
            spectrum, header = read_export(path)
            if spectrum is None:
                logger.warning("Skipped %s: it holds no spectrum body", path)
                continue
            entries.append((spectrum, header))
        loaded[folder] = entries

    if not loaded:
        return [], []

    shared = set.intersection(*[{header["NAMES"] for _, header in entries} for entries in loaded.values()])

    spectra, headers = [], []
    for entries in loaded.values():
        for spectrum, header in entries:
            if header["NAMES"] in shared:
                spectra.append(spectrum)
                headers.append(header)

    logger.info(
        "Read %s spectra from %s over %s folders, on %s names every folder shares",
        len(spectra), root, len(folders), len(shared),
    )
    return spectra, headers


def select_for_training(spectra, headers, unconfirmed_status, max_wavenumber):
    """The spectra a run trains on, narrowed by two header and axis fields.

    A spectrum is dropped when its STATUS equals unconfirmed_status, or when its axis ends
    past max_wavenumber.

    Args:
        spectra (Sequence): The spectra to screen, paired with headers.
        headers (Sequence[dict]): The header of each spectrum.
        unconfirmed_status (str): The STATUS value an identification is dropped at.
        max_wavenumber (float): The highest wavenumber a kept spectrum may end on.

    Returns:
        tuple[list, list[dict]]: The kept spectra and their headers, in the order given.
    """
    kept_spectra, kept_headers = [], []
    for spectrum, header in zip(spectra, headers):
        if header.get("STATUS") == unconfirmed_status:
            continue
        if float(np.max(spectrum.spectral_axis)) > max_wavenumber:
            continue
        kept_spectra.append(spectrum)
        kept_headers.append(header)

    logger.info(
        "Kept %s of %s spectra after the status and high-end screen",
        len(kept_spectra), len(spectra),
    )
    return kept_spectra, kept_headers


def prune_small_classes(spectra, headers, min_samples):
    """Drop every mineral the archive holds fewer than min_samples spectra of.

    The spectra are counted by mineral name, and a mineral is kept when its count reaches
    min_samples. The count is of the spectra in the set handed here.

    Args:
        spectra (Sequence): The spectra to screen, paired with headers.
        headers (Sequence[dict]): The header of each spectrum.
        min_samples (int): The fewest spectra a mineral may have and still be kept.

    Returns:
        tuple[list, list[dict]]: The kept spectra and their headers, in the order given.
    """
    counts = {}
    for header in headers:
        name = mineral(header)
        counts[name] = counts.get(name, 0) + 1

    kept_spectra, kept_headers = [], []
    for spectrum, header in zip(spectra, headers):
        if counts[mineral(header)] < min_samples:
            continue
        kept_spectra.append(spectrum)
        kept_headers.append(header)

    dropped = sorted(name for name, count in counts.items() if count < min_samples)
    logger.info(
        "Kept %s of %s spectra over %s minerals after the class-size prune; dropped %s "
        "minerals with fewer than %s spectra",
        len(kept_spectra), len(spectra), len(counts) - len(dropped), len(dropped), min_samples,
    )
    if dropped:
        logger.info("Dropped: %s", ", ".join(dropped))
    return kept_spectra, kept_headers
