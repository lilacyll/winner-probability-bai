"""Theory-aligned estimators, mixture thresholds, and C-Tracking utilities.

The public functions in this module implement the finite-precision contract
used by the public algorithms.  In particular, the Bayesian-mixture regret is enlarged
by a validated KKT-defect term.  This makes the concentration theorem apply to
the same binary64 parameter point that centers the numerical GLR, instead of
silently identifying that point with an ideal exact constrained MLE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from flint import arb, ctx


def _down(value: float) -> float:
    return float(np.nextafter(float(value), -math.inf))


def _up(value: float) -> float:
    return float(np.nextafter(float(value), math.inf))


def _ball_lower(value: arb) -> float:
    return _down(float(value.lower()))


def _ball_upper(value: arb) -> float:
    return _up(float(value.upper()))


@dataclass(frozen=True)
class GaussianModelBox:
    """Compact Gaussian location--scale model used by the PAC theorem."""

    mu_low: float
    mu_high: float
    sigma_low: float
    sigma_high: float

    def __post_init__(self) -> None:
        values = (self.mu_low, self.mu_high, self.sigma_low, self.sigma_high)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("Gaussian model bounds must be finite")
        if not self.mu_low < self.mu_high:
            raise ValueError("Require mu_low < mu_high")
        if not 0.0 < self.sigma_low < self.sigma_high:
            raise ValueError("Require 0 < sigma_low < sigma_high")

    def to_dict(self) -> dict[str, float]:
        return {
            "mu_low": float(self.mu_low),
            "mu_high": float(self.mu_high),
            "sigma_low": float(self.sigma_low),
            "sigma_high": float(self.sigma_high),
        }


@dataclass(frozen=True)
class NIGPrior:
    """One Normal--Inverse-Gamma component fixed before reward sampling."""

    mean: float
    kappa: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        values = (self.mean, self.kappa, self.alpha, self.beta)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("NIG hyperparameters must be finite")
        if not self.kappa > 0.0 or not self.alpha > 0.0 or not self.beta > 0.0:
            raise ValueError("NIG kappa, alpha, and beta must be positive")

    def to_dict(self) -> dict[str, float]:
        return {
            "mean": float(self.mean),
            "kappa": float(self.kappa),
            "alpha": float(self.alpha),
            "beta": float(self.beta),
        }


@dataclass(frozen=True)
class KnownVarianceNormalPrior:
    """Normal prior for a Gaussian mean with a fixed, known variance.

    The prior is ``N(mean, sigma^2 / kappa)``.  It is fixed before sampling
    and may have support outside the compact model interval; this causes no
    difficulty for the mixture-martingale argument.
    """

    mean: float
    kappa: float

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.mean)):
            raise ValueError("normal-prior mean must be finite")
        if not math.isfinite(float(self.kappa)) or not self.kappa > 0.0:
            raise ValueError("normal-prior kappa must be finite and positive")

    def to_dict(self) -> dict[str, float]:
        return {"mean": float(self.mean), "kappa": float(self.kappa)}




class ValidatedGaussianStatistics:
    """Arb enclosures of sufficient statistics for binary64 observations."""

    def __init__(self, n_arms: int, precision_bits: int = 160) -> None:
        if int(n_arms) <= 0:
            raise ValueError("n_arms must be positive")
        if int(precision_bits) < 80:
            raise ValueError("precision_bits must be at least 80")
        self.precision_bits = int(precision_bits)
        self.counts = np.zeros(int(n_arms), dtype=np.int64)
        self.sums = [arb(0) for _ in range(int(n_arms))]
        self.sums_sq = [arb(0) for _ in range(int(n_arms))]

    @property
    def n_arms(self) -> int:
        return int(len(self.sums))

    def update(self, arm: int, observation: float) -> None:
        arm = int(arm)
        observation = float(observation)
        if not 0 <= arm < self.n_arms:
            raise IndexError("arm index outside sufficient-statistic array")
        if not math.isfinite(observation):
            raise ValueError("observations must be finite")
        with ctx.workprec(self.precision_bits):
            value = arb(observation)
            self.sums[arm] += value
            self.sums_sq[arm] += value * value
        self.counts[arm] += 1

    def assert_counts(self, counts: Sequence[int] | np.ndarray) -> None:
        expected = np.asarray(counts, dtype=np.int64)
        if expected.shape != self.counts.shape or not np.array_equal(expected, self.counts):
            raise AssertionError("Validated and simulation arm counts diverged")




def constrained_gaussian_point_estimate(
    counts: Sequence[int] | np.ndarray,
    sums: Sequence[float] | np.ndarray,
    sums_sq: Sequence[float] | np.ndarray,
    model: GaussianModelBox,
) -> tuple[np.ndarray, np.ndarray]:
    """Binary64 point approximation of the Gaussian constrained MLE.

    The returned point is guaranteed to lie in ``model``.  The validated
    mixture threshold accounts for any finite-precision KKT defect, so this
    function is not claimed to return the ideal real-arithmetic maximizer.
    """

    n = np.asarray(counts, dtype=float)
    s1 = np.asarray(sums, dtype=float)
    s2 = np.asarray(sums_sq, dtype=float)
    if n.ndim != 1 or s1.shape != n.shape or s2.shape != n.shape:
        raise ValueError("counts, sums, and sums_sq must have the same 1D shape")
    if np.any(n <= 0.0):
        raise ValueError("every arm must have at least one observation")
    mean = s1 / n
    mu = np.clip(mean, model.mu_low, model.mu_high)
    q = s2 - 2.0 * mu * s1 + n * mu * mu
    q = np.maximum(q, 0.0)
    variance = np.clip(q / n, model.sigma_low**2, model.sigma_high**2)
    return mu.astype(float), np.sqrt(variance).astype(float)


def project_to_simplex(values: Sequence[float], mass: float = 1.0) -> np.ndarray:
    """Euclidean projection onto ``{x >= 0, sum(x) = mass}``."""

    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or len(vector) == 0:
        raise ValueError("values must be a nonempty one-dimensional vector")
    if not math.isfinite(float(mass)) or mass < 0.0:
        raise ValueError("mass must be finite and nonnegative")
    if mass == 0.0:
        return np.zeros_like(vector)
    if np.any(~np.isfinite(vector)):
        raise ValueError("simplex projection requires finite values")
    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered)
    candidates = ordered - (cumulative - mass) / np.arange(1, len(vector) + 1)
    positive = np.flatnonzero(candidates > 0.0)
    if len(positive) == 0:
        return np.ones_like(vector) * (mass / len(vector))
    rho = int(positive[-1])
    theta = float((cumulative[rho] - mass) / float(rho + 1))
    projected = np.maximum(vector - theta, 0.0)
    residual = float(mass - math.fsum(float(value) for value in projected))
    projected[int(np.argmax(projected))] += residual
    return projected


def vanishing_floor(t: int, n_arms: int) -> float:
    if int(t) < 0 or int(n_arms) <= 0:
        raise ValueError("t must be nonnegative and n_arms positive")
    return float(1.0 / (2.0 * math.sqrt(float(n_arms * n_arms + int(t)))))


def project_with_vanishing_floor(
    target: Sequence[float],
    t: int,
) -> tuple[np.ndarray, float]:
    """Project a raw target onto the paper's vanishing-floor simplex."""

    raw = np.asarray(target, dtype=float)
    if raw.ndim != 1 or len(raw) == 0 or np.any(~np.isfinite(raw)):
        raise ValueError("target must be a finite nonempty 1D vector")
    k = len(raw)
    epsilon = vanishing_floor(int(t), k)
    residual_mass = 1.0 - k * epsilon
    if residual_mass < 0.0:
        raise AssertionError("vanishing floor makes the simplex empty")
    projected = epsilon + project_to_simplex(raw - epsilon, residual_mass)
    sum_error = 1.0 - math.fsum(float(value) for value in projected)
    projected[int(np.argmax(projected))] += sum_error
    if np.any(projected < np.nextafter(epsilon, -math.inf)):
        raise AssertionError("projected target violates the vanishing floor")
    return projected, epsilon


class CumulativeCTracking:
    """Cumulative-deficit C-Tracking with the paper's vanishing projection."""

    def __init__(self, initial_counts: Sequence[int] | np.ndarray) -> None:
        counts = np.asarray(initial_counts, dtype=float)
        if counts.ndim != 1 or len(counts) == 0 or np.any(counts < 0.0):
            raise ValueError("initial_counts must be a nonnegative 1D vector")
        # Initial pulls correspond to the initialization targets p(s)=e_{A_s}.
        self.cumulative_target = counts.copy()
        self.last_projected_target = np.ones(len(counts), dtype=float) / len(counts)
        self.last_epsilon = math.nan
        self.steps = 0

    def choose(
        self,
        counts: Sequence[int] | np.ndarray,
        raw_target: Sequence[float],
        t: int,
    ) -> int:
        counts_array = np.asarray(counts, dtype=float)
        if counts_array.shape != self.cumulative_target.shape:
            raise ValueError("counts shape changed during C-Tracking")
        projected, epsilon = project_with_vanishing_floor(raw_target, int(t))
        self.cumulative_target += projected
        self.last_projected_target = projected
        self.last_epsilon = float(epsilon)
        self.steps += 1
        deficits = self.cumulative_target - counts_array
        return int(np.argmax(deficits))

    def tracking_error(self, counts: Sequence[int] | np.ndarray) -> np.ndarray:
        counts_array = np.asarray(counts, dtype=float)
        if counts_array.shape != self.cumulative_target.shape:
            raise ValueError("counts shape changed during C-Tracking")
        return counts_array - self.cumulative_target


def _nig_log_marginal_ball(
    n: int,
    sum_x: arb,
    sum_x_sq: arb,
    prior: NIGPrior,
) -> arb:
    n_ball = arb(int(n))
    kappa0 = arb(float(prior.kappa))
    alpha0 = arb(float(prior.alpha))
    beta0 = arb(float(prior.beta))
    mean0 = arb(float(prior.mean))
    kappa_n = kappa0 + n_ball
    alpha_n = alpha0 + n_ball / 2
    mean = sum_x / n_ball
    scatter = sum_x_sq - sum_x * sum_x / n_ball
    beta_n = (
        beta0
        + scatter / 2
        + kappa0 * n_ball * (mean - mean0) * (mean - mean0) / (2 * kappa_n)
    )
    if not bool(beta_n.lower() > 0):
        raise ArithmeticError("NIG posterior beta is not validated positive")
    return (
        -(n_ball / 2) * (2 * arb.pi()).log()
        + (kappa0 / kappa_n).log() / 2
        + alpha0 * beta0.log()
        - alpha_n * beta_n.log()
        + alpha_n.lgamma()
        - alpha0.lgamma()
    )


def validated_gaussian_adjusted_regret_upper(
    statistics: ValidatedGaussianStatistics,
    arm: int,
    mu_point: float,
    sigma_point: float,
    model: GaussianModelBox,
    priors: Sequence[NIGPrior],
    precision_bits: int | None = None,
) -> dict[str, float | bool | str]:
    """Validated upper bound on mixture regret plus the KKT defect."""

    if len(priors) == 0:
        raise ValueError("at least one fixed NIG prior is required")
    arm = int(arm)
    n = int(statistics.counts[arm])
    if n <= 0:
        return {
            "certified": False,
            "regret_upper": math.inf,
            "kkt_defect_upper": math.inf,
            "status": "no_observations",
        }
    mu_point = float(mu_point)
    sigma_point = float(sigma_point)
    if not (
        model.mu_low <= mu_point <= model.mu_high
        and model.sigma_low <= sigma_point <= model.sigma_high
    ):
        return {
            "certified": False,
            "regret_upper": math.inf,
            "kkt_defect_upper": math.inf,
            "status": "point_outside_model",
        }

    bits = int(precision_bits or statistics.precision_bits)
    try:
        with ctx.workprec(bits):
            n_ball = arb(n)
            sum_x = +statistics.sums[arm]
            sum_x_sq = +statistics.sums_sq[arm]
            mu = arb(mu_point)
            sigma = arb(sigma_point)
            variance = sigma * sigma
            q = sum_x_sq - 2 * mu * sum_x + n_ball * mu * mu
            log_likelihood = (
                -(n_ball / 2) * (2 * arb.pi() * variance).log()
                - q / (2 * variance)
            )

            marginals = [
                _nig_log_marginal_ball(n, sum_x, sum_x_sq, prior).exp()
                for prior in priors
            ]
            marginal = sum(marginals, arb(0)) / len(marginals)
            if not bool(marginal.lower() > 0):
                raise ArithmeticError("mixture marginal is not validated positive")
            log_marginal = marginal.log()

            mean = sum_x / n_ball
            second = sum_x_sq / n_ball
            g1 = mean - mu
            g2 = second - (mu * mu + variance)
            eta1 = mu / variance
            eta2 = -arb(1) / (2 * variance)
            dot_point = eta1 * g1 + eta2 * g2

            support_upper = -math.inf
            for mu_corner in (model.mu_low, model.mu_high):
                for sigma_corner in (model.sigma_low, model.sigma_high):
                    corner_variance = arb(float(sigma_corner)) ** 2
                    corner_eta1 = arb(float(mu_corner)) / corner_variance
                    corner_eta2 = -arb(1) / (2 * corner_variance)
                    corner_value = corner_eta1 * g1 + corner_eta2 * g2
                    support_upper = max(support_upper, _ball_upper(corner_value))
            dot_lower = _ball_lower(dot_point)
            defect_upper = _up(max(0.0, n * _up(support_upper - dot_lower)))
            regret_upper = _up(
                _ball_upper(log_likelihood)
                - _ball_lower(log_marginal)
                + defect_upper
            )
    except Exception as error:  # Fail closed at the stopping boundary.
        return {
            "certified": False,
            "regret_upper": math.inf,
            "kkt_defect_upper": math.inf,
            "status": f"failed:{type(error).__name__}:{error}",
        }

    return {
        "certified": True,
        "regret_upper": float(regret_upper),
        "kkt_defect_upper": float(defect_upper),
        "status": "certified_arb_nig_mixture_regret",
    }


def validated_joint_threshold_from_regret_uppers(
    delta: float,
    regret_uppers: Sequence[float],
    precision_bits: int = 192,
) -> float:
    """Recombine certified arm regrets with an Arb-enclosed confidence term.

    This helper makes confidence sweeps auditable: once the armwise regret
    upper bounds are fixed at a checking time, every confidence level is
    recomputed with the same directed-rounding operations as the original
    joint threshold.  A binary64 log-shift is not treated as a certificate.
    """

    delta = float(delta)
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")
    regrets = [float(value) for value in regret_uppers]
    if not regrets or any(not math.isfinite(value) or value < 0.0 for value in regrets):
        raise ValueError("regret_uppers must be a nonempty finite nonnegative sequence")
    with ctx.workprec(int(precision_bits)):
        total = float(_ball_upper(-arb(delta).log()))
    for value in regrets:
        total = _up(total + value)
    return float(_up(max(0.0, total)))


def validated_joint_nig_threshold(
    delta: float,
    statistics: ValidatedGaussianStatistics,
    mu_point: Sequence[float] | np.ndarray,
    sigma_point: Sequence[float] | np.ndarray,
    model: GaussianModelBox,
    priors: Sequence[NIGPrior],
    precision_bits: int | None = None,
) -> dict[str, object]:
    """Joint leading-delta-one threshold, failing closed on any arm error."""

    delta = float(delta)
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")
    mu_array = np.asarray(mu_point, dtype=float)
    sigma_array = np.asarray(sigma_point, dtype=float)
    if mu_array.shape != (statistics.n_arms,) or sigma_array.shape != (statistics.n_arms,):
        raise ValueError("point-estimator arrays do not match the arm count")

    arm_results = [
        validated_gaussian_adjusted_regret_upper(
            statistics,
            arm,
            float(mu_array[arm]),
            float(sigma_array[arm]),
            model,
            priors,
            precision_bits=precision_bits,
        )
        for arm in range(statistics.n_arms)
    ]
    certified = all(bool(result["certified"]) for result in arm_results)
    if not certified:
        beta = math.inf
        status = "failed_closed_regret_enclosure"
    else:
        bits = int(precision_bits or statistics.precision_bits)
        beta = validated_joint_threshold_from_regret_uppers(
            delta,
            [float(result["regret_upper"]) for result in arm_results],
            precision_bits=bits,
        )
        status = "certified_joint_nig_mixture_regret"
    return {
        "beta": float(beta),
        "certified": bool(certified),
        "status": status,
        "leading_log_delta_coefficient": 1.0,
        "arm_regret_upper": [float(result["regret_upper"]) for result in arm_results],
        "arm_kkt_defect_upper": [
            float(result["kkt_defect_upper"]) for result in arm_results
        ],
        "arm_status": [str(result["status"]) for result in arm_results],
    }


def _known_variance_log_marginal_ball(
    n: int,
    sum_x: arb,
    sum_x_sq: arb,
    sigma: float,
    prior: KnownVarianceNormalPrior,
) -> arb:
    """Closed-form normal--normal log marginal in Arb arithmetic."""

    n_ball = arb(int(n))
    sigma_ball = arb(float(sigma))
    variance = sigma_ball * sigma_ball
    kappa0 = arb(float(prior.kappa))
    mean0 = arb(float(prior.mean))
    kappa_n = kappa0 + n_ball
    mean = sum_x / n_ball
    scatter = sum_x_sq - sum_x * sum_x / n_ball
    augmented_q = scatter + kappa0 * n_ball * (mean - mean0) ** 2 / kappa_n
    return (
        -(n_ball / 2) * (2 * arb.pi() * variance).log()
        + (kappa0 / kappa_n).log() / 2
        - augmented_q / (2 * variance)
    )


def validated_known_variance_adjusted_regret_upper(
    statistics: ValidatedGaussianStatistics,
    arm: int,
    mu_point: float,
    sigma_known: float,
    mu_bounds: tuple[float, float],
    priors: Sequence[KnownVarianceNormalPrior],
    precision_bits: int | None = None,
) -> dict[str, float | bool | str]:
    """Validated mixture regret for a fixed-variance Gaussian arm.

    A support-function KKT correction covers any discrepancy between the
    representable center ``mu_point`` and the exact compact constrained MLE.
    """

    if len(priors) == 0:
        raise ValueError("at least one fixed normal prior is required")
    arm = int(arm)
    n = int(statistics.counts[arm])
    mu_low, mu_high = map(float, mu_bounds)
    mu_point = float(mu_point)
    sigma_known = float(sigma_known)
    if not (math.isfinite(mu_low) and math.isfinite(mu_high) and mu_low < mu_high):
        raise ValueError("require finite mu_low < mu_high")
    if n <= 0:
        return {
            "certified": False,
            "regret_upper": math.inf,
            "kkt_defect_upper": math.inf,
            "status": "no_observations",
        }
    if not (mu_low <= mu_point <= mu_high) or not (
        math.isfinite(sigma_known) and sigma_known > 0.0
    ):
        return {
            "certified": False,
            "regret_upper": math.inf,
            "kkt_defect_upper": math.inf,
            "status": "point_outside_model_or_invalid_sigma",
        }

    bits = int(precision_bits or statistics.precision_bits)
    try:
        with ctx.workprec(bits):
            n_ball = arb(n)
            sum_x = +statistics.sums[arm]
            sum_x_sq = +statistics.sums_sq[arm]
            mu = arb(mu_point)
            sigma = arb(sigma_known)
            variance = sigma * sigma
            q = sum_x_sq - 2 * mu * sum_x + n_ball * mu * mu
            log_likelihood = (
                -(n_ball / 2) * (2 * arb.pi() * variance).log()
                - q / (2 * variance)
            )

            marginals = [
                _known_variance_log_marginal_ball(
                    n, sum_x, sum_x_sq, sigma_known, prior
                ).exp()
                for prior in priors
            ]
            marginal = sum(marginals, arb(0)) / len(marginals)
            if not bool(marginal.lower() > 0):
                raise ArithmeticError("normal-mixture marginal is not positive")
            log_marginal = marginal.log()

            score = (sum_x - n_ball * mu) / variance
            displacement_low = arb(mu_low) - mu
            displacement_high = arb(mu_high) - mu
            support_upper = max(
                _ball_upper(displacement_low * score),
                _ball_upper(displacement_high * score),
            )
            defect_upper = _up(max(0.0, support_upper))
            regret_upper = _up(
                _ball_upper(log_likelihood)
                - _ball_lower(log_marginal)
                + defect_upper
            )
    except Exception as error:
        return {
            "certified": False,
            "regret_upper": math.inf,
            "kkt_defect_upper": math.inf,
            "status": f"failed:{type(error).__name__}:{error}",
        }
    return {
        "certified": True,
        "regret_upper": float(regret_upper),
        "kkt_defect_upper": float(defect_upper),
        "status": "certified_arb_known_variance_normal_mixture_regret",
    }


def validated_joint_known_variance_threshold(
    delta: float,
    statistics: ValidatedGaussianStatistics,
    mu_point: Sequence[float] | np.ndarray,
    sigma_known: Sequence[float] | np.ndarray,
    mu_bounds: tuple[float, float],
    priors: Sequence[KnownVarianceNormalPrior],
    precision_bits: int | None = None,
) -> dict[str, object]:
    """Joint leading-delta-one threshold for known-variance Gaussians."""

    delta = float(delta)
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")
    mu_array = np.asarray(mu_point, dtype=float)
    sigma_array = np.asarray(sigma_known, dtype=float)
    expected_shape = (statistics.n_arms,)
    if mu_array.shape != expected_shape or sigma_array.shape != expected_shape:
        raise ValueError("point and known-sigma arrays must match the arm count")
    arm_results = [
        validated_known_variance_adjusted_regret_upper(
            statistics,
            arm,
            float(mu_array[arm]),
            float(sigma_array[arm]),
            mu_bounds,
            priors,
            precision_bits=precision_bits,
        )
        for arm in range(statistics.n_arms)
    ]
    certified = all(bool(result["certified"]) for result in arm_results)
    if certified:
        bits = int(precision_bits or statistics.precision_bits)
        with ctx.workprec(bits):
            total = _ball_upper(-arb(delta).log())
        for result in arm_results:
            total = _up(total + float(result["regret_upper"]))
        beta = _up(max(0.0, total))
        status = "certified_joint_known_variance_normal_mixture_regret"
    else:
        beta = math.inf
        status = "failed_closed_known_variance_regret_enclosure"
    return {
        "beta": float(beta),
        "certified": bool(certified),
        "status": status,
        "leading_log_delta_coefficient": 1.0,
        "arm_regret_upper": [float(result["regret_upper"]) for result in arm_results],
        "arm_kkt_defect_upper": [
            float(result["kkt_defect_upper"]) for result in arm_results
        ],
        "arm_status": [str(result["status"]) for result in arm_results],
    }


def priors_from_dicts(items: Iterable[dict[str, float]]) -> tuple[NIGPrior, ...]:
    return tuple(
        NIGPrior(
            mean=float(item["mean"]),
            kappa=float(item["kappa"]),
            alpha=float(item["alpha"]),
            beta=float(item["beta"]),
        )
        for item in items
    )


def known_variance_priors_from_dicts(
    items: Iterable[dict[str, float]],
) -> tuple[KnownVarianceNormalPrior, ...]:
    return tuple(
        KnownVarianceNormalPrior(
            mean=float(item["mean"]),
            kappa=float(item["kappa"]),
        )
        for item in items
    )




