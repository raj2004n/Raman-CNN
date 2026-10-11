"""The unmixing a screen asks for, and what it runs with."""

from __future__ import annotations

import logging
from dataclasses import fields

import ramanspy as rp

from src.analysis.phase_number_est import PhaseEstimate, estimate_phase_number
from src.config import ESTIMATOR_CONFIG, NMF_CONFIG

logger = logging.getLogger(__name__)

#: The preprocessing an unmixing runs behind, in the order it runs it, named as the
#: screen shows them. The names are here as well as in :func:`pipeline` so the card
#: that says what will run cannot drift from what does.
PIPELINE_STEPS = ("WhitakerHayes", "ASLS", "MinMax")

#: The fewest components a decomposition can be asked for. One component is a
#: decomposition of a kind; none is not, so the screen's stepper stops here.
COUNT_MIN = 1


def pipeline():
    """The fixed preprocessing an unmixing runs behind.

    Returns:
        ramanspy Pipeline: The three steps, in the order they are applied.
    """
    return rp.preprocessing.Pipeline([
        rp.preprocessing.despike.WhitakerHayes(),
        rp.preprocessing.baseline.ASLS(),
        rp.preprocessing.normalise.MinMax(),
    ])


def settings() -> dict:
    """The settings a decomposition runs with, as the screen shows them.

    The NmfConfig fields are read off the config object in declaration order.

    Returns:
        dict: The NmfConfig fields in the order they are declared, the steps of the
        fixed pipeline, the smallest count that can be asked for, and how many estimates
        have to survive before the estimator will name a count at all.
    """
    config = NMF_CONFIG
    return {
        "settings": {field.name: getattr(config, field.name) for field in fields(config)},
        "pipeline": list(PIPELINE_STEPS),
        "count_min": COUNT_MIN,
        "min_votes": ESTIMATOR_CONFIG.min_votes,
    }


def crop(cube, start, end):
    """The cube narrowed to a wavenumber range.

    Args:
        cube: The cube to narrow.
        start, end: The bounds to keep. Either may be None, which keeps that side whole.

    Returns:
        The cropped cube, or the cube itself when neither bound was given.
    """
    if start is None and end is None:
        return cube
    return rp.preprocessing.misc.Cropper(region=(start, end)).apply(cube)


def resolve_count(cube, count) -> tuple[int | None, PhaseEstimate | None]:
    """How many components to decompose into, and the estimate when one was taken.

    A count the caller gives is passed straight through, and None is estimated by
    estimate_phase_number.

    Args:
        cube: The cube to estimate from.
        count (int or None): The count the caller fixed, or None to estimate it.

    Returns:
        tuple: The count to decompose with, which is None when the estimator abstained,
        and the estimate as it came back, which is None when the caller fixed a count.
    """
    if count is not None:
        return int(count), None

    estimate = estimate_phase_number(cube)
    return estimate.n, estimate


def decomposition(cube, count: int):
    """Decomposes a cube into end-member spectra and their abundance maps.

    The fixed pipeline is applied to the cube first, then the NMF built from
    NMF_CONFIG.as_kwargs(count).

    Args:
        cube: The cube to decompose, with no preprocessing on it.
        count (int): How many components to look for.

    Returns:
        tuple: One abundance map per component, shaped like the grid, and one end-member
        spectrum per component.
    """
    nmf = rp.analysis.decompose.NMF(**NMF_CONFIG.as_kwargs(count))
    return nmf.apply(pipeline().apply(cube))


def report(estimate: PhaseEstimate) -> dict:
    """The estimator's findings as the screen draws them.

    Every vote is listed with its name, value, rejection reason and whether it counted.

    Args:
        estimate (PhaseEstimate): The estimate to report.

    Returns:
        dict: The count, which is None when the methods did not agree on one, the
        confidence, every method's vote with its rejection reason, and the two counts the
        rule was applied with.
    """
    counted = [vote for vote in estimate.votes if vote.votes]
    return {
        "n": estimate.n,
        "confidence": estimate.confidence,
        "votes": [
            {
                "name": vote.name,
                "value": vote.value,
                "rejected": vote.rejected,
                "counted": vote.votes,
            }
            for vote in estimate.votes
        ],
        "counted": len(counted),
        "methods": len(estimate.votes),
        "min_votes": ESTIMATOR_CONFIG.min_votes,
    }
