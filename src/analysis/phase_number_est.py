import logging
from dataclasses import dataclass

import kneed
import numpy as np
import ramanspy as rp
from pysptools import material_count
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import ESTIMATOR_CONFIG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MethodEstimate:
    """What one method found, or why it contributes no number.

    A method ends up with nothing to contribute in two ways: it produced no estimate at
    all, or it produced one and a bound threw it away. Both are recorded the same way, an
    empty value with the reason beside it.

    Attributes:
        name: The method, as it is reported to the user.
        value: The number of phases this method suggests, or None.
        rejected: Why this estimate does not vote, or None when it does. A method that
            produced nothing carries its reason here too.
    """

    name: str
    value: int | None = None
    rejected: str | None = None

    @property
    def votes(self) -> bool:
        """Whether this estimate is one of the numbers the answer is decided from."""
        return self.value is not None and self.rejected is None


@dataclass(frozen=True)
class PhaseEstimate:
    """The phase count, the confidence in it, and what every method reported.

    Attributes:
        n: How many phases, or None when too few methods produced an estimate for
            there to be an answer.
        confidence: 'high', 'moderate' or 'low' when there is a count, and
            'undetermined' when there is not.
        votes: Every method's report, in the order the methods ran, the rejections
            and their reasons included.
    """

    n: int | None
    confidence: str
    votes: tuple[MethodEstimate, ...]


def _n_by_pca(hsi_cube):
    """Estimates the number of phases from the shape of the principal components.

    Two readings of one PCA are taken: how many components describe 80% of the variance,
    and the knee in the explained variance of the first ten components. The bands are
    scaled to unit variance before the PCA.

    Args:
        hsi_cube: The cube to estimate from, with spectral_data shaped
            (rows, columns, bands).

    Returns:
        tuple: The 80% variance count, and the knee, which is None when the variance
        curve has no knee at all.
    """
    X = hsi_cube.spectral_data

    rows, cols, b = X.shape
    X = X.reshape(rows * cols, b).astype(np.float64)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    pca_80 = PCA(n_components=0.8)
    pca_80.fit_transform(X)
    n_80 = pca_80.n_components_

    pca_elbow = PCA(n_components=10)
    pca_elbow.fit_transform(X)
    ev = pca_elbow.explained_variance_
    x = np.arange(1, 11)
    kn = kneed.KneeLocator(x, ev, curve='convex', direction='decreasing')
    n_elbow = kn.elbow

    """
    # Kaiser's method: Only keep those whose eigenvalues greater than 1.
    # In practice, principal components with eigenvales like 0.95 may still
    # contain significant variance. Hence, this method is not the only one being used.
    pca_kaiser = PCA()
    pca_kaiser.fit_transform(X)
    ev = pca_kaiser.explained_variance_
    # pick out principal components with eigenvalue >= 1
    n_kaiser = np.sum(ev >= 1.0)
    """
    return n_80, n_elbow

def _n_by_hfc(hsi_cube):
    """Estimates the number of phases by the Hysime, or HFC, virtual dimensionality test.

    The test asks how many of the cube's eigenvalues stand out from the noise, at each
    of several false alarm rates, and returns one count per rate. The cube is scaled to 0
    to 1 band by band first.

    Args:
        hsi_cube: The cube to estimate from, with spectral_data shaped
            (rows, columns, bands).

    Returns:
        list[int]: One count per false alarm rate, in the order the rates were given.
    """
    X = hsi_cube.spectral_data
    X = (X - X.min()) / (X.max() - X.min())

    hfcvd = material_count.HfcVd()
    fars = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    ns_hfc = hfcvd.count(X, far=fars, noise_whitening=True)
    return ns_hfc

def _determine_confidence(ns):
    """How far the estimates agree with each other.

    Args:
        ns (Sequence[int]): The estimates that counted. A method that produced no
            estimate is not in this sequence.

    Possible confidence values:
    - 'high' three or more estimates, all the same
    - 'moderate' some of them the same, or fewer than three of them
    - 'low' no two of them the same
    """
    values = list(ns)
    if len(values) < 2:
        return 'low'
    if len(set(values)) == 1:
        return 'high' if len(values) >= 3 else 'moderate'
    if len(set(values)) < len(values):
        return 'moderate'
    return 'low'


def _check_bound(name, value, cfg):
    """The estimate as a vote, or a rejection saying which bound it broke.

    A method that returned nothing is rejected here as well, with the reason saying so.
    """
    if value is None:
        return MethodEstimate(name, None, "the method produced no estimate")

    value = int(value)
    if value > cfg.reject_above:
        return MethodEstimate(
            name, None,
            f"the estimate of {value} is above the limit of {cfg.reject_above}",
        )
    return MethodEstimate(name, value)


def _consistent_with_pca(name, ns_hfc, surviving_pca, cfg):
    """The NW-HFC estimate nearest what the surviving PCA estimates agree on.

    The HFC-VD count nearest the mean of the surviving PCA estimates is taken, and it
    votes only if it lies within cfg.hfc_tolerance of the largest PCA estimate. With no
    PCA estimate surviving it abstains.
    """
    if not surviving_pca:
        return MethodEstimate(name, None, "there was no PCA estimate to compare against")

    values = [estimate.value for estimate in surviving_pca]
    target = float(np.mean(values))
    value = int(ns_hfc[np.abs(np.asarray(ns_hfc) - target).argmin()])

    largest = max(values)
    gap = abs(value - largest)
    if gap < cfg.hfc_tolerance:
        return MethodEstimate(name, value)
    return MethodEstimate(
        name, None,
        f"the nearest estimate of {value} is {gap} from the largest PCA estimate of "
        f"{largest}, beyond the tolerance of {cfg.hfc_tolerance}",
    )


def combine(votes, cfg):
    """The phase count the estimates agree on, or None when they do not agree enough.

    The answer is the largest estimate that survived, and fewer than cfg.min_votes
    survivors gives no count at all.

    Args:
        votes: One MethodEstimate per method, in the order the methods ran.
        cfg (EstimatorConfig): The bounds the rule is applied with.

    Returns:
        PhaseEstimate: The count, its confidence, and the reports it was decided from.
    """
    survivors = [estimate for estimate in votes if estimate.votes]
    if len(survivors) < cfg.min_votes:
        return PhaseEstimate(None, "undetermined", tuple(votes))

    values = [estimate.value for estimate in survivors]
    return PhaseEstimate(max(values), _determine_confidence(values), tuple(votes))


def _report(estimate, cfg):
    """Logs what each method reported and what was decided from it.

    Every method is named, including the ones that contributed nothing.
    """
    logger.info("-----------------------------")
    logger.info("Final estimates of number of distinct spectra:")
    for vote in estimate.votes:
        if vote.votes:
            logger.info("%s: %s", vote.name, vote.value)
        else:
            logger.info("%s: no vote, %s", vote.name, vote.rejected)
    logger.info("-----------------------------")

    if estimate.n is None:
        survivors = sum(1 for vote in estimate.votes if vote.votes)
        logger.info(
            "Best estimate of number of distinct spectra is undetermined: "
            "%s of %s methods gave an estimate, fewer than the %s needed to decide",
            survivors, len(estimate.votes), cfg.min_votes,
        )
    else:
        logger.info(
            "Best estimate of number of distinct spectra is %s with %s confidence",
            estimate.n, estimate.confidence,
        )


def estimate_phase_number(hsi_cube, cfg=None):
    """Estimates how many distinct spectra the cube holds, and how far to trust that.

    Three methods estimate the count and are combined by combine.

    Args:
        hsi_cube: The cube to estimate from.
        cfg (EstimatorConfig, optional): The bounds to apply. Defaults to
            ESTIMATOR_CONFIG, the bounds in configs/unmix.yaml.

    Returns:
        PhaseEstimate: The count, which is None when the methods did not agree on one,
        the confidence, and every method's report.
    """
    if cfg is None:
        cfg = ESTIMATOR_CONFIG

    pipeline_pca = rp.preprocessing.Pipeline([
    rp.preprocessing.despike.WhitakerHayes(),
    rp.preprocessing.baseline.ASLS(),
    ])

    pipeline_hfc = rp.preprocessing.Pipeline([
    rp.preprocessing.despike.WhitakerHayes(),
    rp.preprocessing.baseline.ASLS(),
    ])

    hsi_cube_pca = pipeline_pca.apply(hsi_cube)
    hsi_cube_hfc = pipeline_hfc.apply(hsi_cube)

    n_80, n_elbow = _n_by_pca(hsi_cube_pca)
    ns_hfc        = _n_by_hfc(hsi_cube_hfc)

    logger.info("-----------------------------")
    logger.info("PCA 80%% estimate: %s", n_80)
    logger.info("-----------------------------")
    logger.info("PCA elbow estimate: %s", n_elbow)
    if n_elbow is None:
        logger.info("No knee in the PC variance curve, so this method has nothing to report.")
    logger.info("-----------------------------")
    logger.info("NW-HFC estimates: %s", ns_hfc)

    # the two PCA estimates are checked against the bound first, since the NW-HFC
    # check compares against the PCA estimates that survived it
    pca_votes = [
        _check_bound("PCA 80%", n_80, cfg),
        _check_bound("PCA elbow", n_elbow, cfg),
    ]
    surviving_pca = [estimate for estimate in pca_votes if estimate.votes]
    hfc_vote = _consistent_with_pca("NW-HFC", ns_hfc, surviving_pca, cfg)

    estimate = combine([*pca_votes, hfc_vote], cfg)
    _report(estimate, cfg)
    return estimate
