"""The run record's digests: which files a run read, in which order.

A reported accuracy is only defensible from the run that produced it, so the manifest
carries a digest of the spectra the run read and a digest of the order it read them in.
Both are computed over the files the loader actually walks, which is the folders the
config names and the export pattern it selects, not the whole archive root.
"""

from __future__ import annotations

import json
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import CNN_CONFIG, TRAIN_CONFIG
from src.cnn import runs


class _Layer:
    """Stands in for one layer of a built model: a name, an output shape and a weight count."""

    def __init__(self, name, shape, params):
        self.name = name
        self.output = types.SimpleNamespace(shape=shape)
        self._params = params

    def count_params(self):
        return self._params


class _Model:
    """Stands in for a trained model: a run writes it down and describes the layers in it."""

    name = "Raman_CNN_Liu"
    layers = (
        _Layer("conv1d", (None, 3, 16), 352),
        _Layer("dense", (None, 2), 66),
    )

    def save(self, path):
        Path(path).write_bytes(b"weights")

    def count_params(self):
        return sum(layer.count_params() for layer in self.layers)


class _Encoder:
    """Stands in for the fitted label encoder: saving a run reads only its classes."""

    classes_ = ["calcite", "quartz"]


def _config(root):
    """A config naming the fixture root, so the run's digests are taken over written files."""
    return replace(TRAIN_CONFIG, dataset=str(root), folders=("excellent_unoriented",))


def _write(root, folder, name, value=1.0):
    """One export file, written into ``root/folder`` and returned."""
    directory = root / folder
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    np.savetxt(path, np.column_stack([np.arange(3.0), np.full(3, value)]), delimiter="\t")
    return path


def test_the_files_are_the_ones_the_pattern_names(tmp_path):
    """The Processed twin of a measurement is not part of what the run read."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_Processed__532.txt")

    files = runs.dataset_files(tmp_path, ("excellent_unoriented",), "*Raman_Data_RAW*.txt")

    assert [file.name for file in files] == ["a__Raman_Data_RAW__532.txt"]


def test_the_files_follow_the_folder_and_name_order_the_loader_walks(tmp_path):
    """The index arrays are positions in this list, so its order is what a replay must match."""
    _write(tmp_path, "excellent_unoriented", "b__Raman_Data_RAW__532.txt")
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")
    _write(tmp_path, "fair_unoriented", "a__Raman_Data_RAW__532.txt")

    files = runs.dataset_files(
        tmp_path, ("excellent_unoriented", "fair_unoriented"), "*Raman_Data_RAW*.txt"
    )

    assert [file.relative_to(tmp_path).as_posix() for file in files] == [
        "excellent_unoriented/a__Raman_Data_RAW__532.txt",
        "excellent_unoriented/b__Raman_Data_RAW__532.txt",
        "fair_unoriented/a__Raman_Data_RAW__532.txt",
    ]


def test_no_files_is_refused_rather_than_recorded_as_an_empty_dataset(tmp_path):
    """A run whose data has gone cannot be replayed, so it is refused rather than recorded."""
    with pytest.raises(FileNotFoundError):
        runs.hash_dataset(tmp_path, [])


def test_the_content_digest_moves_with_a_spectrum(tmp_path):
    """Editing a spectrum changes the digest; the manifest is what a replay is checked against."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt", value=1.0)
    files = runs.dataset_files(tmp_path, ("excellent_unoriented",), "*Raman_Data_RAW*.txt")
    before = runs.hash_dataset(tmp_path, files)

    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt", value=2.0)
    after = runs.hash_dataset(tmp_path, files)

    assert before != after


def test_the_content_digest_ignores_where_the_root_sits(tmp_path):
    """A copied archive is the same data, so the digest is over the paths under the root."""
    for root in (tmp_path / "here", tmp_path / "there"):
        _write(root, "excellent_unoriented", "a__Raman_Data_RAW__532.txt", value=1.0)

    def digest(root):
        files = runs.dataset_files(root, ("excellent_unoriented",), "*Raman_Data_RAW*.txt")
        return runs.hash_dataset(root, files)

    assert digest(tmp_path / "here") == digest(tmp_path / "there")


def test_the_order_digest_separates_the_folders(tmp_path):
    """A name alone is not enough: the same export name can stand in two folders."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")
    _write(tmp_path, "fair_unoriented", "a__Raman_Data_RAW__532.txt")

    one_folder = runs.dataset_files(tmp_path, ("excellent_unoriented",), "*Raman_Data_RAW*.txt")
    both_folders = runs.dataset_files(
        tmp_path, ("excellent_unoriented", "fair_unoriented"), "*Raman_Data_RAW*.txt"
    )

    assert runs.dataset_order_digest(tmp_path, one_folder) != runs.dataset_order_digest(tmp_path, both_folders)


def test_a_run_records_the_mlflow_run_it_was_mirrored_to(tmp_path):
    """The manifest names the tracked run, which is what ties the two records together."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")

    manifest = runs.save_run(
        tmp_path / "run_a",
        config=_config(tmp_path),
        model=_Model(),
        encoder=_Encoder(),
        metrics={"test_loss": 1.0},
        mlflow_run_id="mlflow-run-1",
    )

    assert manifest.mlflow_run_id == "mlflow-run-1"
    written = runs.RunManifest.from_json((tmp_path / "run_a" / runs.MANIFEST_NAME).read_text())
    assert written.mlflow_run_id == "mlflow-run-1"


def test_a_manifest_written_before_tracking_reads_as_untracked():
    """The field has a default, so a run.json from before it existed still loads."""
    manifest = runs.RunManifest.from_json(json.dumps({
        "name": "run_a", "created": "2026-01-01T00:00:00", "input_size": 100,
        "num_classes": 2, "x_min": 0.0, "x_max": 10.0,
    }))

    assert manifest.mlflow_run_id is None


def test_a_run_records_what_each_fold_scored(tmp_path):
    """The mean is one number where the folds' agreement is what says how much it is worth."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")
    folds = [
        {"fold": 1, "test_accuracy": 0.8, "n_test": 60},
        {"fold": 2, "test_accuracy": 0.2, "n_test": 58},
    ]

    manifest = runs.save_run(
        tmp_path / "run_a",
        config=_config(tmp_path),
        model=_Model(),
        encoder=_Encoder(),
        metrics={"test_accuracy": 0.5},
        folds=folds,
    )

    assert manifest.folds == folds
    written = runs.RunManifest.from_json((tmp_path / "run_a" / runs.MANIFEST_NAME).read_text())
    assert written.folds == folds, "the rows survive the round trip through run.json"


def test_a_manifest_written_before_the_folds_existed_reads_as_uncross_validated():
    """The field has a default, so a run.json from a single-split run still loads."""
    manifest = runs.RunManifest.from_json(json.dumps({
        "name": "run_a", "created": "2026-01-01T00:00:00", "input_size": 100,
        "num_classes": 2, "x_min": 0.0, "x_max": 10.0,
    }))

    assert manifest.folds == []


def test_a_run_records_the_architecture_it_trained(tmp_path):
    """Which network a run holds travels in its config, so two runs cannot read alike."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")

    manifest = runs.save_run(
        tmp_path / "run_a",
        config=replace(_config(tmp_path), model="legacy"),
        model=_Model(),
        encoder=_Encoder(),
    )

    assert manifest.config["model"] == "legacy"


def test_a_run_records_the_settings_its_model_was_built_from(tmp_path):
    """The architecture settings travel in the config, since the layer list does not show them.

    A slope other than the default changes no shape and no parameter count, so the config is
    the only part of the record from which such a run can be repeated.
    """
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")

    manifest = runs.save_run(
        tmp_path / "run_a",
        config=replace(_config(tmp_path), architecture=replace(CNN_CONFIG, negative_slope=0.3)),
        model=_Model(),
        encoder=_Encoder(),
    )

    assert manifest.config["architecture"]["negative_slope"] == 0.3
    written = runs.RunManifest.from_json((tmp_path / "run_a" / runs.MANIFEST_NAME).read_text())
    assert written.config["architecture"]["negative_slope"] == 0.3, (
        "the settings survive the round trip through run.json"
    )


def test_a_run_records_the_architecture_of_the_model_it_saved(tmp_path):
    """The layer list is read off the model, so the record cannot describe another network."""
    _write(tmp_path, "excellent_unoriented", "a__Raman_Data_RAW__532.txt")

    manifest = runs.save_run(
        tmp_path / "run_a",
        config=_config(tmp_path),
        model=_Model(),
        encoder=_Encoder(),
    )

    architecture = manifest.architecture
    assert architecture["model"] == "Raman_CNN_Liu"
    assert architecture["total_params"] == 418
    assert [layer["name"] for layer in architecture["layers"]] == ["conv1d", "dense"]
    assert [tuple(layer["output_shape"]) for layer in architecture["layers"]] == [(None, 3, 16), (None, 2)]
    assert [layer["params"] for layer in architecture["layers"]] == [352, 66]

    written = runs.RunManifest.from_json((tmp_path / "run_a" / runs.MANIFEST_NAME).read_text())
    assert written.architecture == architecture, "the layer list survives the round trip"


def test_a_manifest_written_before_the_architecture_reads_as_empty():
    """The field has a default, so a run.json from before it existed still loads."""
    manifest = runs.RunManifest.from_json(json.dumps({
        "name": "run_a", "created": "2026-01-01T00:00:00", "input_size": 100,
        "num_classes": 2, "x_min": 0.0, "x_max": 10.0,
    }))

    assert manifest.architecture == {}
