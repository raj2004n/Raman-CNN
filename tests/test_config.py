"""The settings files, and the loader that turns one into a config object.

The schema is a frozen dataclass in ``src/config.py`` and the values are YAML under
``configs/``. These tests pin both halves: that the shipped files hold the values the
framework is documented to run with, and that the loader reports a file it cannot read
rather than quietly taking a default for a setting nobody wrote.
"""

from __future__ import annotations

import pytest

from src import config
from src.config import CnnConfig

#: A project file and a job file that load on their own, so a test can change one thing
#: about them. The job file leaves its seed field out on purpose.
PROJECT = "seed: 7\n"

NMF_BLOCK = """
nmf:
  init: nndsvda
  solver: cd
  beta_loss: frobenius
  tol: 1.0e-4
  max_iter: 200
  alpha_W: 0.0
  alpha_H: same
  l1_ratio: 0.0
  verbose: 0
  shuffle: false
"""

ESTIMATOR_BLOCK = """
estimator:
  reject_above: 10
  min_votes: 2
  hfc_tolerance: 2
"""


def _write(directory, name, text):
    """One settings file in ``directory``, returned by path."""
    path = directory / name
    path.write_text(text)
    return path


def test_the_shipped_files_hold_the_values_the_framework_runs_with():
    """The numbers a run is documented with are in the files, not in the module."""
    assert config.TRAIN_CONFIG.dataset == "~/Desktop/raman_data"
    assert config.TRAIN_CONFIG.folders == ("excellent_unoriented", "fair_unoriented")
    assert config.TRAIN_CONFIG.input_size == 1392
    assert (config.TRAIN_CONFIG.x_min, config.TRAIN_CONFIG.x_max) == (200.0, 1591.0)
    assert config.TRAIN_CONFIG.min_class_samples == 8
    assert config.TRAIN_CONFIG.folds == 5, "the paper's five-fold cross-validation"
    assert config.TRAIN_CONFIG.epochs == 50
    assert (
        config.TRAIN_CONFIG.validation_fraction,
        config.TRAIN_CONFIG.lr_drop_factor,
        config.TRAIN_CONFIG.lr_patience,
        config.TRAIN_CONFIG.early_stop_patience,
        config.TRAIN_CONFIG.min_delta,
    ) == (0.2, 0.7, 3, 5, 0.0), "the paper's schedule and stop, plus the share it leaves unstated"
    assert config.TRAIN_CONFIG.model == "liu"
    assert (
        config.TRAIN_CONFIG.n_shift,
        config.TRAIN_CONFIG.n_noise,
        config.TRAIN_CONFIG.n_amplitude,
        config.TRAIN_CONFIG.n_gaussian,
        config.TRAIN_CONFIG.n_resample,
    ) == (1, 1, 1, 1, 2), "the paper gives the transforms no count; this is the shipped one"
    assert (
        config.TRAIN_CONFIG.shift_samples,
        config.TRAIN_CONFIG.noise_fraction,
        config.TRAIN_CONFIG.amplitude_scale,
        config.TRAIN_CONFIG.gaussian_sigma,
        config.TRAIN_CONFIG.min_resample_points,
    ) == (25, 0.02, 0.05, 0.02, 64)
    assert config.TRAIN_CONFIG.sweep_shifts == (-30, -15, 0, 15, 30), (
        "the paper's shifts either way, plus the unmoved case the run's own score is measured at"
    )
    assert config.NMF_CONFIG.max_iter == 10000
    assert (config.ESTIMATOR_CONFIG.reject_above, config.ESTIMATOR_CONFIG.min_votes) == (10, 2)


def test_both_jobs_take_the_one_project_seed():
    """Neither job file names a seed, so both read the shared value and cannot drift."""
    assert config.PROJECT_SEED == 20260924
    assert config.TRAIN_CONFIG.seed == config.PROJECT_SEED
    assert config.NMF_CONFIG.random_state == config.PROJECT_SEED


def test_the_architecture_block_is_built_into_a_config():
    """The network is a nested object, so a builder reads ``cfg.architecture`` as before."""
    assert isinstance(config.CNN_CONFIG, CnnConfig)
    assert config.CNN_CONFIG is config.TRAIN_CONFIG.architecture
    assert config.CNN_CONFIG.conv_filters == (16, 32, 64)


def test_a_sequence_setting_is_a_tuple_on_the_config():
    """YAML has one sequence type, so the loader gives back the type the field declares."""
    assert isinstance(config.TRAIN_CONFIG.folders, tuple)
    assert isinstance(config.CNN_CONFIG.conv_kernel_sizes, tuple)


def test_a_job_file_takes_the_project_seed_when_it_leaves_the_field_out(tmp_path):
    """The seed field is filled from the file beside the job file, not from the module."""
    _write(tmp_path, "project.yaml", PROJECT)
    job = _write(tmp_path, "unmix.yaml", NMF_BLOCK)

    assert config.load_nmf(job).random_state == 7


def test_a_job_file_can_name_its_own_seed(tmp_path):
    """A job that writes the field down overrides the shared value rather than sharing it."""
    _write(tmp_path, "project.yaml", PROJECT)
    job = _write(tmp_path, "unmix.yaml", NMF_BLOCK + "  random_state: 3\n")

    assert config.load_nmf(job).random_state == 3


def test_a_setting_the_config_does_not_have_is_refused(tmp_path):
    """A misspelt key is a setting nobody reads, so it is reported rather than ignored."""
    _write(tmp_path, "project.yaml", PROJECT)
    job = _write(tmp_path, "unmix.yaml", ESTIMATOR_BLOCK.replace("reject_above", "reject_abov"))

    with pytest.raises(ValueError, match="no setting named reject_abov"):
        config.load_estimator(job)


def test_a_setting_with_no_value_is_refused(tmp_path):
    """A field the file leaves out has no default to fall back on, so the file is named."""
    _write(tmp_path, "project.yaml", PROJECT)
    job = _write(tmp_path, "unmix.yaml", "estimator:\n  reject_above: 10\n  hfc_tolerance: 2\n")

    with pytest.raises(ValueError, match="needs a value for min_votes"):
        config.load_estimator(job)


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path):
    """An empty or wrongly shaped file must not read as a config of no settings."""
    path = _write(tmp_path, "unmix.yaml", "- not\n- a\n- mapping\n")

    with pytest.raises(ValueError, match="does not hold a mapping"):
        config._read(path)


def test_a_file_that_is_not_there_is_reported(tmp_path):
    """A missing settings file fails on the file, naming it, rather than on a bare key."""
    with pytest.raises(FileNotFoundError):
        config.load_nmf(tmp_path / "missing.yaml")
