"""What a run reports about its held-out spectra beyond one accuracy.

The numbers here are hand-built probability rows rather than a fitted model's, so each
assertion says what a score means: which spectra a top-k accuracy counts, what margin the
confidence gap is, and how several folds' reports become the one the run reports.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.cnn import evaluate


def _rows(*rows):
    """Probability rows, given as plain lists rather than written out as arrays."""
    return np.array(rows, dtype=float)


def test_top_k_counts_the_true_class_wherever_it_is_ranked():
    """A second-place answer counts towards top-3 and not towards top-1.

    Two models that score the same by top-1 are told apart by this: one puts the right mineral
    second every time and the other scatters its errors, and only the second is a model that has
    failed to learn the classes.
    """
    probabilities = _rows(
        [0.1, 0.8, 0.1],   # true class 1: right first
        [0.7, 0.2, 0.1],   # true class 1: right second
        [0.6, 0.3, 0.1],   # true class 1: right second
        [0.9, 0.05, 0.05],  # true class 0: right first
    )
    true = np.array([1, 1, 1, 0])

    assert evaluate.ranked_hits(probabilities, true, 1) == 2
    assert evaluate.ranked_hits(probabilities, true, 3) == 4, (
        "every row has its true class somewhere in three"
    )


def test_the_confidence_gap_is_the_margin_between_the_two_best():
    """Top-1 minus top-2, averaged over the spectra, and not the top-1 probability itself."""
    probabilities = _rows([0.6, 0.4, 0.0], [0.5, 0.25, 0.25])

    assert evaluate.confidence_gap(probabilities) == 0.5 * ((0.6 - 0.4) + (0.5 - 0.25))


def test_a_model_with_one_class_has_no_gap_to_report():
    """There is no second class to take a margin against, so the gap is zero.

    A run over a single mineral still has an accuracy to report, so the number has to exist
    rather than the call failing on a row of one probability.
    """
    assert evaluate.confidence_gap(_rows([1.0], [1.0])) == 0.0


def test_a_report_holds_the_three_scores_as_fractions_of_the_set():
    """One set's scores, scaled by its own size, so a report says nothing of how big the set was."""
    probabilities = _rows([0.9, 0.1], [0.4, 0.6], [0.2, 0.8])
    true = np.array([0, 1, 0])

    report = evaluate.held_out_report(probabilities, true)

    assert report["n"] == 3
    assert report["top1"] == 2 / 3, "the first and second rows are right, the third is not"
    assert report["top3"] == 1.0, "three classes are all of them, so every row is in the top three"
    assert report["confidence_gap"] == (0.8 + 0.2 + 0.6) / 3


def test_a_report_over_no_spectra_scores_zero_throughout():
    """Nothing scored is the one thing there is to report about nothing, and it does not divide by it."""
    empty = evaluate.held_out_report(np.empty((0, 2)), np.array([], dtype=int))

    assert empty == {"n": 0, "top1": 0.0, "top3": 0.0, "confidence_gap": 0.0}


def test_the_folds_are_summarised_by_their_mean_and_spread():
    """The run's convention: every number is the mean over the folds with the spread beside it.

    The folds differ only in which spectra they held out, so the mean is the score and the
    spread is the answer to how much they differed. Reporting one of these numbers pooled over
    the spectra instead would put it on a different footing from the accuracy it sits beside.
    """
    folds = [
        evaluate.held_out_report(_rows([0.9, 0.1], [0.2, 0.8]), np.array([0, 0])),
        evaluate.held_out_report(_rows([0.9, 0.1], [0.2, 0.8]), np.array([0, 1])),
    ]

    summary = evaluate.fold_summary(folds)

    assert summary["n"] == 4
    assert summary["top1"] == 0.75
    assert summary["top1_std"] == 0.25, "one fold scored everything and one scored half"
    assert summary["top3"] == 1.0 and summary["top3_std"] == 0.0
    assert summary["confidence_gap"] == pytest.approx(0.7), (
        "the two rows of each fold are 0.8 and 0.6 apart"
    )
    assert summary["confidence_gap_std"] == pytest.approx(0.0)


def test_a_summary_over_no_folds_scores_zero_throughout():
    """A run with no folds to average over reports the zero of every field rather than failing."""
    summary = evaluate.fold_summary([])

    assert summary == {
        "n": 0, "top1": 0.0, "top1_std": 0.0,
        "top3": 0.0, "top3_std": 0.0,
        "confidence_gap": 0.0, "confidence_gap_std": 0.0,
    }
