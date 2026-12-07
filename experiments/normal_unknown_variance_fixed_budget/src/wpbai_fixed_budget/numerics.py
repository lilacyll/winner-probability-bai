from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np


@dataclass(frozen=True)
class GaussianModelBox:
    """Compact Gaussian location--scale parameter domain."""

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


def constrained_gaussian_point_estimate(
    counts: Sequence[int] | np.ndarray,
    sums: Sequence[float] | np.ndarray,
    sums_sq: Sequence[float] | np.ndarray,
    model: GaussianModelBox,
) -> tuple[np.ndarray, np.ndarray]:
    """Binary64 point approximation of the Gaussian constrained MLE.

    The returned point lies in ``model``. This is not claimed to be the
    ideal real-arithmetic maximizer; this experiment evaluates no stopping rule.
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


def constrained_estimates(
    counts: Sequence[int],
    sums: Sequence[float],
    sums_sq: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
) -> dict[str, np.ndarray]:
    n = np.asarray(counts, dtype=float)
    s1 = np.asarray(sums, dtype=float)
    s2 = np.asarray(sums_sq, dtype=float)
    if np.any(n <= 0.0):
        raise ValueError("all arms must be observed before estimating unknown variances")
    mu_unconstrained = s1 / n
    raw_variance = np.maximum(s2 / n - mu_unconstrained**2, 0.0)
    sigma_unconstrained = np.sqrt(raw_variance)
    model = GaussianModelBox(
        float(mu_bounds[0]),
        float(mu_bounds[1]),
        float(sigma_bounds[0]),
        float(sigma_bounds[1]),
    )
    mu, sigma = constrained_gaussian_point_estimate(n, s1, s2, model)
    return {
        "mu_unconstrained": mu_unconstrained,
        "sigma_unconstrained": sigma_unconstrained,
        "mu": mu,
        "sigma": sigma,
        "mu_boundary_hit": mu != mu_unconstrained,
        "sigma_boundary_hit": sigma != sigma_unconstrained,
        "mu_lower_boundary_hit": mu == float(mu_bounds[0]),
        "mu_upper_boundary_hit": mu == float(mu_bounds[1]),
        "sigma_lower_boundary_hit": sigma == float(sigma_bounds[0]),
        "sigma_upper_boundary_hit": sigma == float(sigma_bounds[1]),
    }


@dataclass
class CumulativeCTracking:
    n_arms: int

    def __post_init__(self) -> None:
        self.cumulative_target = np.zeros(int(self.n_arms), dtype=float)
        self.last_projected_target = np.ones(int(self.n_arms), dtype=float) / int(self.n_arms)
        self.last_epsilon = math.nan
        self.steps = 0

    def choose(
        self,
        adaptive_counts: Sequence[int],
        raw_target: Sequence[float],
        *,
        global_t: int,
    ) -> tuple[int, np.ndarray, np.ndarray, float]:
        projected, epsilon = project_with_vanishing_floor(raw_target, int(global_t))
        self.cumulative_target += projected
        self.last_projected_target = projected
        self.last_epsilon = float(epsilon)
        self.steps += 1
        deficit = self.cumulative_target - np.asarray(adaptive_counts, dtype=float)
        return int(np.argmax(deficit)), deficit, projected, float(epsilon)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cumulative_target": self.cumulative_target.tolist(),
            "last_projected_target": self.last_projected_target.tolist(),
            "last_epsilon": self.last_epsilon,
            "steps": self.steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cumulative_target = np.asarray(state["cumulative_target"], dtype=float)
        self.last_projected_target = np.asarray(state["last_projected_target"], dtype=float)
        self.last_epsilon = float(state["last_epsilon"])
        self.steps = int(state["steps"])
