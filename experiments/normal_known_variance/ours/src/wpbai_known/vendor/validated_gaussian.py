"""Validated Gaussian probability enclosures for exact-GLR experiments.

The module avoids treating a fixed Gauss--Hermite rule as exact.  It builds a
directed-rounding enclosure of the standard-normal CDF and then integrates
winner probabilities with equal-normal-mass quantile bins.  For every arm,
the conditional win integrand is monotone in the latent standard-normal
variable.  Therefore left/right endpoint sums enclose the exact integral.

The implementation assumes IEEE-754 binary64 arithmetic for ``nextafter`` and
uses ``mpmath.iv`` only when constructing the reusable CDF table.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


INV_SQRT_TWO_PI = 1.0 / math.sqrt(2.0 * math.pi)
DEFAULT_TABLE_PATH = Path(__file__).resolve().with_name("validated_normal_cdf_table_v1.npz")
_LOG_TWO_NEAREST = float.fromhex("0x1.62e42fefa39efp-1")
_LOG_TWO_LOW = float(np.nextafter(_LOG_TWO_NEAREST, -math.inf))
_LOG_TWO_HIGH = float(np.nextafter(_LOG_TWO_NEAREST, math.inf))


def _down(value: float) -> float:
    return float(np.nextafter(float(value), -math.inf))


def _up(value: float) -> float:
    return float(np.nextafter(float(value), math.inf))


def _array_down(values: np.ndarray) -> np.ndarray:
    return np.nextafter(np.asarray(values, dtype=float), -math.inf)


def _array_up(values: np.ndarray) -> np.ndarray:
    return np.nextafter(np.asarray(values, dtype=float), math.inf)


def positive_log_lower(value: float, *, series_terms: int = 12) -> float:
    """Return a directed binary64 lower bound on ``log(value)``.

    Range reduction uses ``value = m * 2**e`` and

    ``log(m) = 2 * sum(y**(2j+1)/(2j+1))``,
    ``y = (m-1)/(m+1)``.

    After reduction ``abs(y) <= (sqrt(2)-1)/(sqrt(2)+1)``.  Positive
    series are truncated downward; negative series include an outward upper
    bound on the geometric tail before negation.  The hexadecimal binary64
    value bracketing ``log(2)`` is widened by one ulp.
    """
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("positive_log_lower requires a positive finite value")
    if series_terms < 2:
        raise ValueError("series_terms must be at least 2")
    mantissa, exponent = math.frexp(value)
    if mantissa < math.sqrt(0.5):
        mantissa *= 2.0
        exponent -= 1

    numerator_low = _down(mantissa - 1.0)
    numerator_high = _up(mantissa - 1.0)
    denominator_low = _down(mantissa + 1.0)
    denominator_high = _up(mantissa + 1.0)
    if numerator_high < 0.0:
        y_lower = _down(numerator_low / denominator_low)
    elif numerator_low >= 0.0:
        y_lower = _down(numerator_low / denominator_high)
    else:
        y_lower = min(
            _down(numerator_low / denominator_low),
            _down(numerator_low / denominator_high),
        )

    if y_lower >= 0.0:
        y_squared_low = max(0.0, _down(y_lower * y_lower))
        power_low = y_lower
        total_low = 0.0
        for index in range(int(series_terms)):
            term_low = _down(power_low / float(2 * index + 1))
            total_low = _down(total_low + term_low)
            power_low = _down(power_low * y_squared_low)
        mantissa_log_low = _down(2.0 * total_low)
    else:
        magnitude = -y_lower
        magnitude_squared_high = _up(magnitude * magnitude)
        power_high = magnitude
        total_high = 0.0
        for index in range(int(series_terms)):
            term_high = _up(power_high / float(2 * index + 1))
            total_high = _up(total_high + term_high)
            power_high = _up(power_high * magnitude_squared_high)
        denominator_tail_low = _down(
            float(2 * series_terms + 1)
            * _down(1.0 - magnitude_squared_high)
        )
        tail_high = _up(power_high / denominator_tail_low)
        total_with_tail_high = _up(total_high + tail_high)
        mantissa_log_low = -_up(2.0 * total_with_tail_high)

    if exponent >= 0:
        exponent_term_low = _down(float(exponent) * _LOG_TWO_LOW)
    else:
        exponent_term_low = _down(float(exponent) * _LOG_TWO_HIGH)
    return _down(exponent_term_low + mantissa_log_low)


def gaussian_kl_box_lower(
    mu_hat: float,
    sigma_hat: float,
    mu_low: float,
    mu_high: float,
    sigma_low: float,
    sigma_high: float,
) -> float:
    """Outward lower bound on Gaussian KL over one parameter box.

    The exact minimizer in sigma is ``sqrt(sigma_hat**2 + gap**2)``.  Interval
    comparisons select a boundary only when that location is unambiguous;
    otherwise the unconstrained minimum is used, which remains a lower bound.
    All logarithms use :func:`positive_log_lower`.
    """
    values = [mu_hat, sigma_hat, mu_low, mu_high, sigma_low, sigma_high]
    if any(not math.isfinite(float(item)) for item in values):
        raise ValueError("Finite Gaussian parameters are required")
    if not mu_low <= mu_high or not 0.0 < sigma_low <= sigma_high or sigma_hat <= 0.0:
        raise ValueError("Invalid Gaussian KL parameter box")

    if mu_hat < mu_low:
        gap_low = max(0.0, _down(mu_low - mu_hat))
        gap_high = _up(mu_low - mu_hat)
    elif mu_hat > mu_high:
        gap_low = max(0.0, _down(mu_hat - mu_high))
        gap_high = _up(mu_hat - mu_high)
    else:
        gap_low = 0.0
        gap_high = 0.0
    gap_squared_low = max(0.0, _down(gap_low * gap_low))
    gap_squared_high = _up(gap_high * gap_high)
    sigma_hat_squared_low = _down(sigma_hat * sigma_hat)
    sigma_hat_squared_high = _up(sigma_hat * sigma_hat)
    a_low = _down(sigma_hat_squared_low + gap_squared_low)
    a_high = _up(sigma_hat_squared_high + gap_squared_high)

    sigma_low_squared_low = _down(sigma_low * sigma_low)
    sigma_high_squared_high = _up(sigma_high * sigma_high)
    boundary: float | None
    if a_high <= sigma_low_squared_low:
        boundary = sigma_low
    elif a_low >= sigma_high_squared_high:
        boundary = sigma_high
    else:
        boundary = None

    if boundary is None:
        ratio_low = max(
            np.finfo(float).tiny,
            _down(a_low / sigma_hat_squared_high),
        )
        value_low = _down(0.5 * positive_log_lower(ratio_low))
        return float(max(0.0, value_low))

    ratio_low = max(
        np.finfo(float).tiny,
        _down(boundary / sigma_hat),
    )
    log_low = positive_log_lower(ratio_low)
    boundary_squared_high = _up(boundary * boundary)
    denominator_high = _up(2.0 * boundary_squared_high)
    fraction_low = _down(a_low / denominator_high)
    value_low = _down(_down(log_low + fraction_low) - 0.5)
    return float(max(0.0, value_low))


def _iv_float_bounds(value: object) -> tuple[float, float]:
    low = float(value.a)  # type: ignore[attr-defined]
    high = float(value.b)  # type: ignore[attr-defined]
    return _down(low), _up(high)


def build_validated_normal_cdf_table(
    path: Path | str = DEFAULT_TABLE_PATH,
    *,
    lower: float = -8.0,
    upper: float = 8.0,
    step: float = 2e-4,
    interval_dps: int = 50,
) -> Path:
    """Build a reusable CDF enclosure table with a trapezoid remainder bound."""
    import mpmath as mp

    path = Path(path)
    if not lower < 0.0 < upper or step <= 0.0:
        raise ValueError("Require lower < 0 < upper and step > 0")
    n_cells = int(math.ceil((upper - lower) / step))
    grid = np.linspace(lower, upper, n_cells + 1, dtype=float)
    mp.iv.dps = int(interval_dps)
    two_pi = mp.iv.mpf(2) * mp.iv.pi
    phi_low = np.empty_like(grid)
    phi_high = np.empty_like(grid)
    for index, value in enumerate(grid):
        exact_float = mp.iv.mpf(
            [
                float(np.nextafter(value, -math.inf)),
                float(np.nextafter(value, math.inf)),
            ]
        )
        density = mp.iv.exp(-(exact_float * exact_float) / 2) / mp.iv.sqrt(two_pi)
        phi_low[index], phi_high[index] = _iv_float_bounds(density)

    # Mills' inequality Q(x) < phi(x)/x gives a rigorous left-tail seed.
    left_tail_upper = _up(phi_high[0] / abs(float(grid[0])))
    cdf_low = np.empty_like(grid)
    cdf_high = np.empty_like(grid)
    cdf_low[0] = 0.0
    cdf_high[0] = left_tail_upper
    second_derivative_bound = _up(INV_SQRT_TWO_PI)
    for index in range(n_cells):
        width_low = max(
            0.0,
            _down(
                float(np.nextafter(grid[index + 1], -math.inf))
                - float(np.nextafter(grid[index], math.inf))
            ),
        )
        width_high = _up(
            float(np.nextafter(grid[index + 1], math.inf))
            - float(np.nextafter(grid[index], -math.inf))
        )
        density_sum_low = _down(phi_low[index] + phi_low[index + 1])
        density_sum_high = _up(phi_high[index] + phi_high[index + 1])
        trap_low = _down(0.5 * width_low * density_sum_low)
        trap_high = _up(0.5 * width_high * density_sum_high)
        error = _up(second_derivative_bound * width_high**3 / 12.0)
        mass_low = max(0.0, _down(trap_low - error))
        mass_high = _up(trap_high + error)
        cdf_low[index + 1] = max(0.0, _down(cdf_low[index] + mass_low))
        cdf_high[index + 1] = min(1.0, _up(cdf_high[index] + mass_high))

    cdf_low = np.maximum.accumulate(np.clip(cdf_low, 0.0, 1.0))
    cdf_high = np.maximum.accumulate(np.clip(cdf_high, 0.0, 1.0))
    if np.any(cdf_low > cdf_high):
        raise AssertionError("Constructed CDF lower bound exceeds upper bound")
    metadata = {
        "version": 1,
        "lower": float(grid[0]),
        "upper": float(grid[-1]),
        "nominal_step": float(step),
        "n_cells": int(n_cells),
        "interval_dps": int(interval_dps),
        "left_tail_bound": "Mills Q(x) < phi(x)/x",
        "cell_rule": "trapezoid plus |phi''| <= 1/sqrt(2*pi)",
        "rounding": "mpmath.iv density nodes and IEEE-754 nextafter outward rounding",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        grid=grid,
        phi_low=phi_low,
        phi_high=phi_high,
        cdf_low=cdf_low,
        cdf_high=cdf_high,
        metadata=np.asarray(json.dumps(metadata)),
    )
    return path


@dataclass(frozen=True)
class ValidatedNormalCdf:
    grid: np.ndarray
    phi_low: np.ndarray
    phi_high: np.ndarray
    cdf_low: np.ndarray
    cdf_high: np.ndarray
    metadata: dict[str, object]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_TABLE_PATH) -> "ValidatedNormalCdf":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Validated CDF table not found: {path}. Run build_validated_normal_cdf_table first."
            )
        payload = np.load(path, allow_pickle=False)
        return cls(
            grid=np.asarray(payload["grid"], dtype=float),
            phi_low=np.asarray(payload["phi_low"], dtype=float),
            phi_high=np.asarray(payload["phi_high"], dtype=float),
            cdf_low=np.asarray(payload["cdf_low"], dtype=float),
            cdf_high=np.asarray(payload["cdf_high"], dtype=float),
            metadata=json.loads(str(payload["metadata"].item())),
        )

    def interval(self, values: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(values, dtype=float)
        low = np.empty_like(x)
        high = np.empty_like(x)
        left = x <= self.grid[0]
        right = x >= self.grid[-1]
        middle = ~(left | right)
        low[left] = 0.0
        high[left] = self.cdf_high[0]
        low[right] = self.cdf_low[-1]
        high[right] = 1.0
        if np.any(middle):
            xm = x[middle]
            indices = np.searchsorted(self.grid, xm, side="right") - 1
            indices = np.clip(indices, 0, len(self.grid) - 2)
            base = self.grid[indices]
            width_low = np.maximum(
                0.0,
                _array_down(
                    np.nextafter(xm, -math.inf) - np.nextafter(base, math.inf)
                ),
            )
            width_high = _array_up(
                np.nextafter(xm, math.inf) - np.nextafter(base, -math.inf)
            )
            negative = xm <= 0.0
            density_min = np.where(
                negative, self.phi_low[indices], self.phi_low[indices + 1]
            )
            density_max = np.where(
                negative, self.phi_high[indices + 1], self.phi_high[indices]
            )
            local_low = _array_down(width_low * density_min)
            local_high = _array_up(width_high * density_max)
            low[middle] = np.maximum(
                0.0, _array_down(self.cdf_low[indices] + local_low)
            )
            high[middle] = np.minimum(
                1.0, _array_up(self.cdf_high[indices] + local_high)
            )
        return low, high

    def quantile_enclosures(self, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
        """Return lower/upper enclosures of q_r=Phi^{-1}(r/n_bins)."""
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        probabilities = np.arange(n_bins + 1, dtype=float) / float(n_bins)
        lower = np.empty(n_bins + 1, dtype=float)
        upper = np.empty(n_bins + 1, dtype=float)
        lower[0] = upper[0] = -math.inf
        lower[-1] = upper[-1] = math.inf
        for index, probability in enumerate(probabilities[1:-1], start=1):
            lower_index = int(np.searchsorted(self.cdf_high, probability, side="right") - 1)
            upper_index = int(np.searchsorted(self.cdf_low, probability, side="left"))
            lower_index = max(0, min(lower_index, len(self.grid) - 1))
            upper_index = max(0, min(upper_index, len(self.grid) - 1))
            lower[index] = float(self.grid[lower_index])
            upper[index] = float(self.grid[upper_index])
        if np.any(lower[1:-1] > upper[1:-1]):
            raise AssertionError("Invalid quantile enclosure")
        return lower, upper


def _linear_gaussian_interval(
    mu_low: float,
    mu_high: float,
    sigma_low: float,
    sigma_high: float,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positive = z >= 0.0
    # Enclose multiplication before addition: one final nextafter cannot
    # cover both rounding errors when mu and sigma*z nearly cancel.
    product_low = _array_down(np.where(positive, sigma_low, sigma_high) * z)
    product_high = _array_up(np.where(positive, sigma_high, sigma_low) * z)
    y_low = mu_low + product_low
    y_high = mu_high + product_high
    return _array_down(y_low), _array_up(y_high)


def _positive_denominator_ratio_interval(
    numerator_low: np.ndarray,
    numerator_high: np.ndarray,
    denominator_low: float,
    denominator_high: float,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = np.stack(
        [
            numerator_low / denominator_low,
            numerator_low / denominator_high,
            numerator_high / denominator_low,
            numerator_high / denominator_high,
        ],
        axis=0,
    )
    return _array_down(np.min(candidates, axis=0)), _array_up(np.max(candidates, axis=0))


def winner_probability_box_intervals(
    mu_low: Sequence[float],
    mu_high: Sequence[float],
    sigma_low: Sequence[float],
    sigma_high: Sequence[float],
    *,
    cdf: ValidatedNormalCdf,
    n_bins: int = 4096,
    quantile_enclosures: tuple[np.ndarray, np.ndarray] | None = None,
    arms: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose exact Gaussian winner probabilities uniformly over a box."""
    mu_low = np.asarray(mu_low, dtype=float)
    mu_high = np.asarray(mu_high, dtype=float)
    sigma_low = np.asarray(sigma_low, dtype=float)
    sigma_high = np.asarray(sigma_high, dtype=float)
    k = len(mu_low)
    if any(array.shape != (k,) for array in (mu_high, sigma_low, sigma_high)):
        raise ValueError("All parameter bounds must have shape (K,)")
    if np.any(mu_low > mu_high) or np.any(sigma_low <= 0.0) or np.any(sigma_low > sigma_high):
        raise ValueError("Invalid Gaussian parameter box")
    if quantile_enclosures is None:
        quantile_enclosures = cdf.quantile_enclosures(n_bins)
    q_low, q_high = quantile_enclosures
    if len(q_low) != n_bins + 1 or len(q_high) != n_bins + 1:
        raise ValueError("Quantile enclosure length does not match n_bins")

    probability_low = np.full(k, np.nan, dtype=float)
    probability_high = np.full(k, np.nan, dtype=float)
    arm_indices = list(range(k)) if arms is None else [int(arm) for arm in arms]
    if any(arm < 0 or arm >= k for arm in arm_indices):
        raise ValueError("Requested arm index is outside [0, K)")
    for arm in arm_indices:
        integrand_low = np.zeros(n_bins, dtype=float)
        integrand_high = np.ones(n_bins, dtype=float)
        others = np.asarray([other for other in range(k) if other != arm], dtype=int)

        finite_left = np.isfinite(q_low[:-1])
        if np.any(finite_left):
            z = q_low[:-1][finite_left]
            y_low, y_high = _linear_gaussian_interval(
                mu_low[arm], mu_high[arm], sigma_low[arm], sigma_high[arm], z
            )
            ratio_low, _ = _positive_denominator_ratio_interval(
                _array_down(y_low[None, :] - mu_high[others, None]),
                _array_up(y_high[None, :] - mu_low[others, None]),
                sigma_low[others, None],
                sigma_high[others, None],
            )
            cdf_low, _ = cdf.interval(ratio_low)
            product = np.ones_like(z)
            for row in cdf_low:
                product = _array_down(product * row)
            integrand_low[finite_left] = product

        finite_right = np.isfinite(q_high[1:])
        if np.any(finite_right):
            z = q_high[1:][finite_right]
            y_low, y_high = _linear_gaussian_interval(
                mu_low[arm], mu_high[arm], sigma_low[arm], sigma_high[arm], z
            )
            _, ratio_high = _positive_denominator_ratio_interval(
                _array_down(y_low[None, :] - mu_high[others, None]),
                _array_up(y_high[None, :] - mu_low[others, None]),
                sigma_low[others, None],
                sigma_high[others, None],
            )
            _, cdf_high = cdf.interval(ratio_high)
            product = np.ones_like(z)
            for row in cdf_high:
                product = _array_up(product * row)
            integrand_high[finite_right] = product

        lower_sum = math.fsum(float(value) for value in integrand_low)
        upper_sum = math.fsum(float(value) for value in integrand_high)
        probability_low[arm] = max(0.0, _down(lower_sum / float(n_bins)))
        probability_high[arm] = min(1.0, _up(upper_sum / float(n_bins)))
    return probability_low, probability_high


def kl_variance_ratio_sublevel_bounds(
    c_values: Sequence[float] | np.ndarray,
    *,
    interval_dps: int = 50,
    bisection_steps: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward bounds for ``f(r) < c``, where

    ``f(r) = log(r) + 1/(2 r^2) - 1/2``.

    The function decreases on ``(0, 1)`` and increases on ``(1, infinity)``.
    Each returned lower endpoint is verified to satisfy ``f(r) >= c`` and
    each upper endpoint is verified likewise, using ``mpmath.iv``.  Hence the
    strict sublevel set is contained in the returned open interval.  Tight
    variance-ratio roots substantially reduce the exact-certificate search
    box compared with the elementary ``exp(c+1/2)`` upper bound.
    """
    import mpmath as mp

    c_array = np.asarray(c_values, dtype=float)
    if np.any(~np.isfinite(c_array)) or np.any(c_array <= 0.0):
        raise ValueError("Positive finite c values are required")
    mp.iv.dps = int(interval_dps)
    lower = np.empty_like(c_array)
    upper = np.empty_like(c_array)

    def residual_interval(r_value: float, c_value: float) -> tuple[float, float]:
        r_interval = mp.iv.mpf([_down(r_value), _up(r_value)])
        c_interval = mp.iv.mpf([_down(c_value), _up(c_value)])
        residual = (
            mp.iv.log(r_interval)
            + 1 / (2 * r_interval * r_interval)
            - mp.iv.mpf("0.5")
            - c_interval
        )
        return _iv_float_bounds(residual)

    for flat_index, c_value in enumerate(c_array.flat):
        c_value = float(c_value)

        # The elementary lower bracket is safe because, for
        # s=sqrt(2c), f(1/(1+s))=-log(1+s)+s+s^2/2 >= c.
        c_upper = _up(c_value)
        left_safe = _down(1.0 / (1.0 + math.sqrt(2.0 * c_upper)))
        left_inside = 1.0
        left_residual, _ = residual_interval(left_safe, c_value)
        while not left_residual >= 0.0:
            left_safe = _down(0.5 * left_safe)
            left_residual, _ = residual_interval(left_safe, c_value)
        for _ in range(int(bisection_steps)):
            midpoint = 0.5 * (left_safe + left_inside)
            residual_low, residual_high = residual_interval(midpoint, c_value)
            if residual_low >= 0.0:
                left_safe = _up(midpoint)
            elif residual_high < 0.0:
                left_inside = _down(midpoint)
            else:
                # The interval straddles zero only at machine-scale proximity
                # to the root.  Keeping the existing safe bracket is rigorous.
                break
        lower.flat[flat_index] = _down(left_safe)

        # f(exp(c+1/2)) = c + exp(-2c-1)/2 > c, so this is a
        # verified finite right bracket before bisection.
        right_inside = 1.0
        right_safe = _up(math.exp(_up(c_value + 0.5)))
        right_residual, _ = residual_interval(right_safe, c_value)
        while not right_residual >= 0.0:
            right_safe = _up(2.0 * right_safe)
            right_residual, _ = residual_interval(right_safe, c_value)
        for _ in range(int(bisection_steps)):
            midpoint = 0.5 * (right_inside + right_safe)
            residual_low, residual_high = residual_interval(midpoint, c_value)
            if residual_low >= 0.0:
                right_safe = _down(midpoint)
            elif residual_high < 0.0:
                right_inside = _up(midpoint)
            else:
                break
        upper.flat[flat_index] = _up(right_safe)

    if np.any(lower <= 0.0) or np.any(lower >= 1.0) or np.any(upper <= 1.0):
        raise AssertionError("Invalid verified variance-ratio sublevel bounds")
    return lower, upper


def objective_sublevel_parameter_box(
    counts: Sequence[int],
    mu_hat: Sequence[float],
    sigma_hat: Sequence[float],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cover every parameter vector whose Gaussian KL objective is < threshold.

    For each arm, ``c_i = threshold / N_i``.  Directed interval bisection
    encloses both roots of

    ``log(r) + 1/(2r^2) - 1/2 = c_i``, where
    ``r = sigma/sigma_hat``.

    Combining the upper sigma bound with the Gaussian mean term yields a safe
    mean interval.  Consequently every point outside the returned product box
    has total weighted KL at least ``threshold``.
    """
    counts = np.asarray(counts, dtype=float)
    mu_hat = np.asarray(mu_hat, dtype=float)
    sigma_hat = np.asarray(sigma_hat, dtype=float)
    if np.any(counts <= 0.0) or np.any(sigma_hat <= 0.0) or threshold <= 0.0:
        raise ValueError("Positive counts, sigma_hat, and threshold are required")
    c = threshold / counts
    radius = np.sqrt(2.0 * c)
    ratio_low, ratio_high = kl_variance_ratio_sublevel_bounds(c)
    sigma_low = _array_down(sigma_hat * ratio_low)
    sigma_high = _array_up(sigma_hat * ratio_high)
    mean_radius = _array_up(sigma_high * radius)
    mu_low = _array_down(mu_hat - mean_radius)
    mu_high = _array_up(mu_hat + mean_radius)
    return mu_low, mu_high, sigma_low, sigma_high
