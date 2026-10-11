"""Reading the archive exports, and the set a run keeps.

The fixtures are written here rather than taken from the archive, so the tests say what
an export looks like and what the screen does to it without needing the real data.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data import rruff

PENDING = "The identification of this mineral is not yet confirmed"


def _write_export(path, names, status="Confirmed", wavelength="532", axis=None, intensity=None):
    """One export in the format the archive writes: header lines, a blank line, two columns."""
    if axis is None:
        axis = np.linspace(100.0, 200.0, 11)
    if intensity is None:
        intensity = np.linspace(0.0, 1.0, 11)

    header = [
        f"##NAMES={names}",
        "##RRUFFID=R000001",
        f"##RAMAN WAVELENGTH={wavelength}",
        f"##STATUS={status}",
    ]
    body = "\n".join(f"{x:.4f}\t{y:.4f}" for x, y in zip(axis, intensity))
    path.write_text("\n".join(header) + "\n\n" + body + "\n# end of data\n", encoding="latin-1")
    return path


def test_the_header_reads_without_the_body(tmp_path):
    """A caller screening a whole folder reads names and status, not every spectrum."""
    path = _write_export(tmp_path / "a.txt", "Quartz, SiO2", status=PENDING)

    header = rruff.read_header(path)

    assert header["NAMES"] == "Quartz, SiO2"
    assert header["STATUS"] == PENDING
    assert "100.0000" not in "".join(header.values()), "no row of the body reached the header"


def test_an_export_reads_as_a_spectrum_with_its_header(tmp_path):
    """The two columns come back as the intensity and the axis, in that order."""
    axis = np.linspace(100.0, 200.0, 11)
    intensity = np.linspace(0.0, 10.0, 11)
    path = _write_export(tmp_path / "a.txt", "Quartz, SiO2", axis=axis, intensity=intensity)

    spectrum, header = rruff.read_export(path)

    assert header["NAMES"] == "Quartz, SiO2"
    assert np.allclose(spectrum.spectral_data, intensity)
    assert np.allclose(spectrum.spectral_axis, axis)
    assert len(spectrum.spectral_axis) == 11, "the trailing comment line is not read as data"


def test_an_export_without_a_body_reads_as_nothing(tmp_path):
    """A header-only file keeps its header, so the caller can still account for it."""
    path = tmp_path / "empty.txt"
    path.write_text("##NAMES=Quartz, SiO2\n##STATUS=Confirmed\n\n# no data\n", encoding="latin-1")

    spectrum, header = rruff.read_export(path)

    assert spectrum is None
    assert header["NAMES"] == "Quartz, SiO2"


def test_a_mineral_is_the_first_name_and_a_substance_its_wavelength(tmp_path):
    """The band positions depend on the mineral and the laser, so the two name a substance."""
    _, header = rruff.read_export(_write_export(tmp_path / "a.txt", "Quartz, SiO2", wavelength="780"))

    assert rruff.mineral(header) == "Quartz"
    assert rruff.substance(header) == "Quartz @ 780 nm"


def test_the_screen_drops_unconfirmed_identifications(tmp_path):
    """A mineral the archive has not confirmed is not a label worth learning."""
    confirmed = _write_export(tmp_path / "a.txt", "Quartz, SiO2")
    pending = _write_export(tmp_path / "b.txt", "Mystery, X", status=PENDING)

    spectra, headers = zip(*(rruff.read_export(path) for path in (confirmed, pending)))
    kept_spectra, kept_headers = rruff.select_for_training(spectra, headers, PENDING, 1600.0)

    assert [rruff.mineral(header) for header in kept_headers] == ["Quartz"]
    assert len(kept_spectra) == 1


def test_the_screen_drops_spectra_that_end_high(tmp_path):
    """A spectrum ending far above the rest would stretch the shared axis for every spectrum."""
    low = _write_export(tmp_path / "a.txt", "Quartz, SiO2")
    high = _write_export(tmp_path / "b.txt", "Calcite, CaCO3",
                         axis=np.linspace(100.0, 6500.0, 11))

    spectra, headers = zip(*(rruff.read_export(path) for path in (low, high)))
    _, kept_headers = rruff.select_for_training(spectra, headers, PENDING, 1600.0)

    assert [rruff.mineral(header) for header in kept_headers] == ["Quartz"]


def test_the_class_size_prune_keeps_a_mineral_at_the_threshold(tmp_path):
    """The count is per mineral, and the threshold itself is kept rather than dropped."""
    names = ["Quartz, SiO2", "Quartz, SiO2", "Calcite, CaCO3", "Pyrite, FeS2"]
    paths = [_write_export(tmp_path / f"{i}.txt", name) for i, name in enumerate(names)]
    spectra, headers = zip(*(rruff.read_export(path) for path in paths))

    kept_spectra, kept_headers = rruff.prune_small_classes(spectra, headers, min_samples=2)

    assert [rruff.mineral(header) for header in kept_headers] == ["Quartz", "Quartz"]
    assert len(kept_spectra) == 2


def test_the_class_size_prune_leaves_the_order_of_the_kept_spectra(tmp_path):
    """The kept list keeps the archive's order, so the split draws from the same sequence."""
    names = ["Calcite, CaCO3", "Quartz, SiO2", "Quartz, SiO2", "Calcite, CaCO3", "Pyrite, FeS2"]
    paths = [_write_export(tmp_path / f"{i}.txt", name) for i, name in enumerate(names)]
    spectra, headers = zip(*(rruff.read_export(path) for path in paths))

    _, kept_headers = rruff.prune_small_classes(spectra, headers, min_samples=2)

    assert [rruff.mineral(header) for header in kept_headers] == [
        "Calcite", "Quartz", "Quartz", "Calcite",
    ]


def test_every_mineral_is_dropped_when_none_reaches_the_threshold(tmp_path):
    """A set smaller than the threshold empties rather than keeping the largest class."""
    paths = [_write_export(tmp_path / f"{i}.txt", "Quartz, SiO2") for i in range(2)]
    spectra, headers = zip(*(rruff.read_export(path) for path in paths))

    kept_spectra, kept_headers = rruff.prune_small_classes(spectra, headers, min_samples=8)

    assert (kept_spectra, kept_headers) == ([], [])


def test_the_archive_keeps_only_the_names_every_folder_shares(tmp_path):
    """A mineral only one folder holds would carry that folder's weight, not the mineral's."""
    for folder, names in (
        ("excellent_unoriented", ("Quartz, SiO2", "Calcite, CaCO3")),
        ("fair_unoriented", ("Quartz, SiO2", "Pyrite, FeS2")),
    ):
        directory = tmp_path / folder
        directory.mkdir()
        for index, name in enumerate(names):
            _write_export(directory / f"{index}__Raman_Data_RAW__532.txt", name)

    spectra, headers = rruff.load_archive(
        tmp_path, ("excellent_unoriented", "fair_unoriented"), "*Raman_Data_RAW*.txt"
    )

    assert [rruff.mineral(header) for header in headers] == ["Quartz", "Quartz"]
    assert len(spectra) == 2


def test_the_archive_reads_only_the_export_the_pattern_names(tmp_path):
    """The Processed export of a measurement is the same measurement, so it is not read too."""
    directory = tmp_path / "excellent_unoriented"
    directory.mkdir()
    _write_export(directory / "a__Raman_Data_RAW__532.txt", "Quartz, SiO2")
    _write_export(directory / "a__Raman_Data_Processed__532.txt", "Quartz, SiO2")

    spectra, headers = rruff.load_archive(tmp_path, ("excellent_unoriented",), "*Raman_Data_RAW*.txt")

    assert len(spectra) == 1
    assert len(headers) == 1


def test_the_archive_skips_a_file_with_no_body(tmp_path, caplog):
    """A header-only export is reported rather than passed on as an empty spectrum."""
    directory = tmp_path / "excellent_unoriented"
    directory.mkdir()
    _write_export(directory / "a__Raman_Data_RAW__532.txt", "Quartz, SiO2")
    (directory / "b__Raman_Data_RAW__532.txt").write_text("##NAMES=Quartz, SiO2\n\n# no data\n")

    spectra, headers = rruff.load_archive(tmp_path, ("excellent_unoriented",), "*Raman_Data_RAW*.txt")

    assert len(spectra) == 1
    assert any("no spectrum body" in record.message for record in caplog.records)
