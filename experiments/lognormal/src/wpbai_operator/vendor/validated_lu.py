"""Validated primal upper bounds for deterministic full-GLR L--U audits."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
from flint import arb, ctx
from scipy.special import ndtr, roots_hermite

try:
    from .validated_gaussian import (
        DEFAULT_TABLE_PATH,
        ValidatedNormalCdf,
        winner_probability_box_intervals,
    )
except ImportError:  # pragma: no cover
    from validated_gaussian import (
        DEFAULT_TABLE_PATH,
        ValidatedNormalCdf,
        winner_probability_box_intervals,
    )


def _up(value: float) -> float:
    return float(np.nextafter(float(value), math.inf))


def _down(value: float) -> float:
    return float(np.nextafter(float(value), -math.inf))


def _ball_upper(value: arb) -> float:
    return _up(float(value.upper()))


@lru_cache(maxsize=8)
def _validated_backend(n_bins: int) -> tuple[ValidatedNormalCdf, tuple[np.ndarray, np.ndarray]]:
    cdf = ValidatedNormalCdf.load(DEFAULT_TABLE_PATH)
    return cdf, cdf.quantile_enclosures(int(n_bins))


@lru_cache(maxsize=8)
def _hermite(n_gh: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = roots_hermite(int(n_gh))
    return np.asarray(nodes, dtype=float), np.asarray(weights, dtype=float)


def _winner_probabilities_diagnostic(
    mu: np.ndarray,
    sigma: np.ndarray,
    n_gh: int = 1024,
) -> np.ndarray:
    nodes, weights = _hermite(int(n_gh))
    probabilities = np.zeros(len(mu), dtype=float)
    for arm in range(len(mu)):
        values = mu[arm] + math.sqrt(2.0) * sigma[arm] * nodes
        standardized = (values[:, None] - mu[None, :]) / sigma[None, :]
        cdf_values = ndtr(standardized)
        cdf_values[:, arm] = 1.0
        probabilities[arm] = float(
            np.dot(weights, np.prod(cdf_values, axis=1)) / math.sqrt(math.pi)
        )
    return probabilities


def _diagnostic_gap_gradient(
    mu: np.ndarray,
    sigma: np.ndarray,
    leader: int,
    challenger: int,
    n_gh: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Numerical direction only; feasibility is checked independently."""

    grad_mu = np.zeros(len(mu), dtype=float)
    grad_sigma = np.zeros(len(mu), dtype=float)
    for arm in range(len(mu)):
        mean_step = 1e-5 * max(1.0, abs(float(mu[arm])), float(sigma[arm]))
        plus_mu = mu.copy()
        minus_mu = mu.copy()
        plus_mu[arm] += mean_step
        minus_mu[arm] -= mean_step
        plus_gap = _winner_probabilities_diagnostic(plus_mu, sigma, n_gh)[challenger] - _winner_probabilities_diagnostic(plus_mu, sigma, n_gh)[leader]
        minus_gap = _winner_probabilities_diagnostic(minus_mu, sigma, n_gh)[challenger] - _winner_probabilities_diagnostic(minus_mu, sigma, n_gh)[leader]
        grad_mu[arm] = (plus_gap - minus_gap) / (2.0 * mean_step)

        sigma_step = 1e-5 * max(0.1, float(sigma[arm]))
        sigma_step = min(sigma_step, 0.25 * float(sigma[arm]))
        plus_sigma = sigma.copy()
        minus_sigma = sigma.copy()
        plus_sigma[arm] += sigma_step
        minus_sigma[arm] -= sigma_step
        plus_gap = _winner_probabilities_diagnostic(mu, plus_sigma, n_gh)[challenger] - _winner_probabilities_diagnostic(mu, plus_sigma, n_gh)[leader]
        minus_gap = _winner_probabilities_diagnostic(mu, minus_sigma, n_gh)[challenger] - _winner_probabilities_diagnostic(mu, minus_sigma, n_gh)[leader]
        grad_sigma[arm] = (plus_gap - minus_gap) / (2.0 * sigma_step)
    return grad_mu, grad_sigma


def validated_answer_change_at_point(
    mu: Sequence[float] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    leader: int,
    challenger: int,
    validated_bins: int = 1024,
) -> dict[str, Any]:
    """Prove ``P_challenger >= P_leader`` at a fixed Gaussian parameter."""

    mu_array = np.asarray(mu, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    if mu_array.ndim != 1 or sigma_array.shape != mu_array.shape:
        raise ValueError("mu and sigma must be one-dimensional with the same shape")
    if np.any(~np.isfinite(mu_array)) or np.any(~np.isfinite(sigma_array)):
        raise ValueError("candidate parameters must be finite")
    if np.any(sigma_array <= 0.0):
        raise ValueError("candidate standard deviations must be positive")
    cdf, quantiles = _validated_backend(int(validated_bins))
    lower, upper = winner_probability_box_intervals(
        mu_array,
        mu_array,
        sigma_array,
        sigma_array,
        cdf=cdf,
        n_bins=int(validated_bins),
        quantile_enclosures=quantiles,
        arms=[int(leader), int(challenger)],
    )
    gap_lower = _down(float(lower[int(challenger)]) - float(upper[int(leader)]))
    return {
        "certified": bool(gap_lower >= 0.0),
        "gap_lower": float(gap_lower),
        "leader_probability_lower": float(lower[int(leader)]),
        "leader_probability_upper": float(upper[int(leader)]),
        "challenger_probability_lower": float(lower[int(challenger)]),
        "challenger_probability_upper": float(upper[int(challenger)]),
    }


def validated_gaussian_kl_objective_upper(
    counts: Sequence[int] | np.ndarray,
    mu_hat: Sequence[float] | np.ndarray,
    sigma_hat: Sequence[float] | np.ndarray,
    mu_alt: Sequence[float] | np.ndarray,
    sigma_alt: Sequence[float] | np.ndarray,
    precision_bits: int = 192,
) -> float:
    """Directed Arb upper bound on the weighted Gaussian KL objective."""

    count_array = np.asarray(counts, dtype=np.int64)
    arrays = [
        np.asarray(value, dtype=float)
        for value in (mu_hat, sigma_hat, mu_alt, sigma_alt)
    ]
    if any(array.shape != count_array.shape for array in arrays):
        raise ValueError("all arm arrays must have the same shape")
    if np.any(count_array < 0) or np.any(arrays[1] <= 0.0) or np.any(arrays[3] <= 0.0):
        raise ValueError("counts must be nonnegative and sigmas positive")
    with ctx.workprec(int(precision_bits)):
        total = arb(0)
        for arm in range(len(count_array)):
            source_mu = arb(float(arrays[0][arm]))
            source_sigma = arb(float(arrays[1][arm]))
            target_mu = arb(float(arrays[2][arm]))
            target_sigma = arb(float(arrays[3][arm]))
            kl = (
                (target_sigma / source_sigma).log()
                + (
                    source_sigma * source_sigma
                    + (source_mu - target_mu) * (source_mu - target_mu)
                )
                / (2 * target_sigma * target_sigma)
                - arb(1) / 2
            )
            total += int(count_array[arm]) * kl
    return float(max(0.0, _ball_upper(total)))


def validated_tie_copy_primal_upper(
    counts: Sequence[int] | np.ndarray,
    mu_hat: Sequence[float] | np.ndarray,
    sigma_hat: Sequence[float] | np.ndarray,
    leader: int,
    mu_bounds: Sequence[float] | None = None,
    sigma_bounds: Sequence[float] | None = None,
    precision_bits: int = 192,
) -> dict[str, Any]:
    """Cheap certified upper bound from an exact distribution-copying tie.

    For each challenger, either copy the empirical leader distribution onto
    the challenger or copy the challenger distribution onto the leader.  In
    both constructions those two labelled arms have identical distributions,
    hence exactly equal winner probabilities by label symmetry.  The point is
    therefore in the closure of the answer-changing alternative set without
    numerical winner-probability integration, optimization, B&B, or instance
    information.  A directed Arb evaluation then gives a rigorous upper bound
    on the weighted Gaussian KL objective.  Taking the best construction over
    all challengers preserves the upper-bound property.
    """

    count_array = np.asarray(counts, dtype=np.int64)
    center_mu = np.asarray(mu_hat, dtype=float)
    center_sigma = np.asarray(sigma_hat, dtype=float)
    if count_array.ndim != 1 or center_mu.shape != count_array.shape:
        raise ValueError("counts and Gaussian center arrays must match")
    if center_sigma.shape != count_array.shape:
        raise ValueError("counts and Gaussian center arrays must match")
    if np.any(count_array < 0):
        raise ValueError("counts must be nonnegative")
    if np.any(~np.isfinite(center_mu)) or np.any(~np.isfinite(center_sigma)):
        raise ValueError("Gaussian center parameters must be finite")
    if np.any(center_sigma <= 0.0):
        raise ValueError("Gaussian center sigmas must be positive")
    if not 0 <= int(leader) < len(center_mu):
        raise ValueError("leader is outside the arm set")
    if len(center_mu) < 2:
        raise ValueError("at least two arms are required")

    def validate_compact_bounds(
        values: np.ndarray,
        bounds: Sequence[float] | None,
        name: str,
    ) -> None:
        if bounds is None:
            return
        if len(bounds) != 2:
            raise ValueError(f"{name} bounds must contain two values")
        low, high = float(bounds[0]), float(bounds[1])
        if not math.isfinite(low) or not math.isfinite(high) or not low < high:
            raise ValueError(f"{name} bounds must be finite and increasing")
        if np.any(values < low) or np.any(values > high):
            raise ValueError(f"Gaussian center lies outside the {name} bounds")

    validate_compact_bounds(center_mu, mu_bounds, "mu")
    validate_compact_bounds(center_sigma, sigma_bounds, "sigma")

    candidates: list[dict[str, Any]] = []
    for challenger in range(len(center_mu)):
        if challenger == int(leader):
            continue
        for copied_arm, source_arm, construction in (
            (challenger, int(leader), "copy_leader_onto_challenger"),
            (int(leader), challenger, "copy_challenger_onto_leader"),
        ):
            candidate_mu = center_mu.copy()
            candidate_sigma = center_sigma.copy()
            candidate_mu[copied_arm] = center_mu[source_arm]
            candidate_sigma[copied_arm] = center_sigma[source_arm]
            objective_upper = validated_gaussian_kl_objective_upper(
                count_array,
                center_mu,
                center_sigma,
                candidate_mu,
                candidate_sigma,
                precision_bits=int(precision_bits),
            )
            candidates.append(
                {
                    "challenger": int(challenger),
                    "objective_upper": float(objective_upper),
                    "candidate_construction": construction,
                    "copied_arm": int(copied_arm),
                    "source_arm": int(source_arm),
                    "mu_alt": candidate_mu.tolist(),
                    "sigma_alt": candidate_sigma.tolist(),
                    "feasibility_status": "exact_label_symmetry_tie",
                }
            )

    active = min(candidates, key=lambda item: float(item["objective_upper"]))
    return {
        "certified": True,
        "upper": float(active["objective_upper"]),
        "status": "validated_exact_tie_copy_primal_upper",
        "active_challenger": int(active["challenger"]),
        "active_candidate": active,
        "candidates": candidates,
    }


def validated_primal_upper_from_projections(
    counts: Sequence[int] | np.ndarray,
    mu_hat: Sequence[float] | np.ndarray,
    sigma_hat: Sequence[float] | np.ndarray,
    leader: int,
    projections: Sequence[dict[str, Any]],
    validated_bins: int = 1024,
    bisection_steps: int = 36,
    precision_bits: int = 192,
) -> dict[str, Any]:
    """Turn numerical boundary candidates into validated feasible upper bounds.

    For each challenger, the raw numerical projection is connected to a
    distribution-swapped endpoint.  The latter is answer-changing whenever the
    empirical leader is separated.  Bisection returns a point whose answer
    change is itself proved by winner-probability enclosures.
    """

    count_array = np.asarray(counts, dtype=np.int64)
    center_mu = np.asarray(mu_hat, dtype=float)
    center_sigma = np.asarray(sigma_hat, dtype=float)
    k = len(center_mu)
    if center_mu.shape != center_sigma.shape or count_array.shape != center_mu.shape:
        raise ValueError("counts and Gaussian center arrays must match")
    candidates: list[dict[str, Any]] = []
    for projection in projections:
        challenger = int(projection["challenger"])
        if challenger == int(leader) or not 0 <= challenger < k:
            continue
        raw_mu = np.asarray(projection.get("mu_alt"), dtype=float)
        raw_sigma = np.asarray(projection.get("sigma_alt"), dtype=float)
        if raw_mu.shape != center_mu.shape or raw_sigma.shape != center_sigma.shape:
            continue
        if np.any(~np.isfinite(raw_mu)) or np.any(~np.isfinite(raw_sigma)) or np.any(raw_sigma <= 0.0):
            continue

        swapped_mu = center_mu.copy()
        swapped_sigma = center_sigma.copy()
        swapped_mu[int(leader)], swapped_mu[challenger] = (
            center_mu[challenger],
            center_mu[int(leader)],
        )
        swapped_sigma[int(leader)], swapped_sigma[challenger] = (
            center_sigma[challenger],
            center_sigma[int(leader)],
        )
        endpoint_check = validated_answer_change_at_point(
            swapped_mu,
            swapped_sigma,
            int(leader),
            challenger,
            validated_bins=int(validated_bins),
        )
        if not bool(endpoint_check["certified"]):
            continue

        raw_check = validated_answer_change_at_point(
            raw_mu,
            raw_sigma,
            int(leader),
            challenger,
            validated_bins=int(validated_bins),
        )
        if bool(raw_check["certified"]):
            lower_rho = upper_rho = 0.0
            feasible_mu = raw_mu
            feasible_sigma = raw_sigma
            feasible_check = raw_check
            construction = "raw_projection_already_validated"
        else:
            lower_rho = 0.0
            upper_rho = 1.0
            feasible_mu = swapped_mu
            feasible_sigma = swapped_sigma
            feasible_check = endpoint_check
            construction = "line_to_distribution_swap"
            for _ in range(int(bisection_steps)):
                midpoint = 0.5 * (lower_rho + upper_rho)
                candidate_mu = (1.0 - midpoint) * raw_mu + midpoint * swapped_mu
                candidate_sigma = (
                    (1.0 - midpoint) * raw_sigma + midpoint * swapped_sigma
                )
                check = validated_answer_change_at_point(
                    candidate_mu,
                    candidate_sigma,
                    int(leader),
                    challenger,
                    validated_bins=int(validated_bins),
                )
                if bool(check["certified"]):
                    upper_rho = midpoint
                    feasible_mu = candidate_mu
                    feasible_sigma = candidate_sigma
                    feasible_check = check
                else:
                    lower_rho = midpoint

            # The swap line can initially move to the wrong side of a curved
            # answer boundary.  Also try the local information-scaled gap
            # gradient.  This direction is only a proposal mechanism; the
            # returned point is accepted solely through the validated check.
            grad_mu, grad_sigma = _diagnostic_gap_gradient(
                raw_mu,
                raw_sigma,
                int(leader),
                challenger,
                n_gh=1024,
            )
            safe_counts = np.maximum(count_array.astype(float), 1.0)
            direction_mu = grad_mu * raw_sigma**2 / safe_counts
            direction_sigma = grad_sigma * raw_sigma**2 / (2.0 * safe_counts)
            directional_derivative = float(
                np.dot(grad_mu, direction_mu)
                + np.dot(grad_sigma, direction_sigma)
            )
            if math.isfinite(directional_derivative) and directional_derivative > 0.0:
                gradient_low = 0.0
                gradient_high = max(
                    1e-12,
                    1.25 * max(1e-12, -float(raw_check["gap_lower"]))
                    / directional_derivative,
                )
                gradient_option: tuple[np.ndarray, np.ndarray, dict[str, Any], float, float] | None = None
                for _ in range(24):
                    gradient_mu = raw_mu + gradient_high * direction_mu
                    gradient_sigma = raw_sigma + gradient_high * direction_sigma
                    if np.any(gradient_sigma <= 0.0) or np.any(~np.isfinite(gradient_sigma)):
                        break
                    gradient_check = validated_answer_change_at_point(
                        gradient_mu,
                        gradient_sigma,
                        int(leader),
                        challenger,
                        validated_bins=int(validated_bins),
                    )
                    if bool(gradient_check["certified"]):
                        gradient_option = (
                            gradient_mu,
                            gradient_sigma,
                            gradient_check,
                            gradient_low,
                            gradient_high,
                        )
                        break
                    gradient_low = gradient_high
                    gradient_high *= 2.0
                if gradient_option is not None:
                    for _ in range(int(bisection_steps)):
                        midpoint = 0.5 * (gradient_low + gradient_high)
                        gradient_mu = raw_mu + midpoint * direction_mu
                        gradient_sigma = raw_sigma + midpoint * direction_sigma
                        gradient_check = validated_answer_change_at_point(
                            gradient_mu,
                            gradient_sigma,
                            int(leader),
                            challenger,
                            validated_bins=int(validated_bins),
                        )
                        if bool(gradient_check["certified"]):
                            gradient_high = midpoint
                            gradient_option = (
                                gradient_mu,
                                gradient_sigma,
                                gradient_check,
                                gradient_low,
                                gradient_high,
                            )
                        else:
                            gradient_low = midpoint
                    gradient_mu, gradient_sigma, gradient_check, _, _ = gradient_option
                    gradient_upper = validated_gaussian_kl_objective_upper(
                        count_array,
                        center_mu,
                        center_sigma,
                        gradient_mu,
                        gradient_sigma,
                        precision_bits=int(precision_bits),
                    )
                    swap_upper = validated_gaussian_kl_objective_upper(
                        count_array,
                        center_mu,
                        center_sigma,
                        feasible_mu,
                        feasible_sigma,
                        precision_bits=int(precision_bits),
                    )
                    if gradient_upper < swap_upper:
                        feasible_mu = gradient_mu
                        feasible_sigma = gradient_sigma
                        feasible_check = gradient_check
                        lower_rho = gradient_low
                        upper_rho = gradient_high
                        construction = "validated_information_scaled_gap_gradient"

        objective_upper = validated_gaussian_kl_objective_upper(
            count_array,
            center_mu,
            center_sigma,
            feasible_mu,
            feasible_sigma,
            precision_bits=int(precision_bits),
        )
        candidates.append(
            {
                "challenger": challenger,
                "objective_upper": float(objective_upper),
                "answer_change_gap_lower": float(feasible_check["gap_lower"]),
                "proposal_path_parameter_upper": float(upper_rho),
                "proposal_path_infeasible_or_unresolved_lower": float(lower_rho),
                "candidate_construction": construction,
                "mu_alt": feasible_mu.tolist(),
                "sigma_alt": feasible_sigma.tolist(),
                "raw_numerical_objective": float(projection.get("z_raw", math.nan)),
                "validated_bins": int(validated_bins),
                "feasibility_status": "validated_answer_changing_primal",
            }
        )
    if not candidates:
        return {
            "certified": False,
            "upper": math.inf,
            "status": "no_validated_primal_candidate",
            "candidates": [],
        }
    active = min(candidates, key=lambda item: float(item["objective_upper"]))
    return {
        "certified": True,
        "upper": float(active["objective_upper"]),
        "status": "validated_answer_changing_primal_upper",
        "active_challenger": int(active["challenger"]),
        "active_candidate": active,
        "candidates": candidates,
    }
