from __future__ import annotations

import hashlib
import json
import math
from typing import Any


FORMULA_ID = "instance_rate_chernoff_proxy_expected_stop_v1"
SCHEDULE_ID = "expected_grid_floored_by_previous_online_t_final_persistent_binary_v2"


def seal_expected_stop_estimate(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-stable copy whose hash covers every recorded field."""
    result = json.loads(json.dumps(payload))
    result.pop("estimate_sha256", None)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
    result["estimate_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result


def verify_expected_stop_estimate(payload: dict[str, Any]) -> bool:
    expected = str(payload.get("estimate_sha256", ""))
    return bool(expected) and seal_expected_stop_estimate(payload)["estimate_sha256"] == expected


def expected_stop_time_estimate(
    *,
    rate: float,
    delta: float,
    n_arms: int,
    initialization_total: int,
    algorithm: str,
    rate_source: str,
    alpha: float = 1.1,
) -> dict[str, Any]:
    """Solve t * rate >= log(1/delta)+log(K-1)+alpha*log(t+1).

    This deterministic instance-based quantity schedules expensive checks only;
    it never enters sampling, recommendation, threshold, or crossing decisions.
    """
    rate = float(rate)
    delta = float(delta)
    n_arms = int(n_arms)
    initialization_total = int(initialization_total)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("expected-stop rate must be finite and positive")
    if not 0.0 < delta < 1.0 or n_arms < 2 or initialization_total < 1:
        raise ValueError("invalid expected-stop inputs")

    def margin(t: int) -> float:
        beta = math.log(1.0 / delta) + math.log(float(n_arms - 1)) + float(alpha) * math.log(float(t) + 1.0)
        return float(t) * rate - beta

    high = initialization_total
    while margin(high) < 0.0:
        high *= 2
        if high > 10**12:
            raise OverflowError("expected-stop proxy exceeded 1e12 observations")
    low = initialization_total - 1
    while high - low > 1:
        middle = (low + high) // 2
        if margin(middle) >= 0.0:
            high = middle
        else:
            low = middle
    payload: dict[str, Any] = {
        "schema_version": "expected_stop_time_estimate_v1",
        "formula_id": FORMULA_ID,
        "schedule_id": SCHEDULE_ID,
        "algorithm": str(algorithm),
        "delta": delta,
        "expected_stop_time_observations": int(high),
        "instance_objective_rate_proxy": rate,
        "rate_source": str(rate_source),
        "threshold_proxy": "log(1/delta)+log(K-1)+1.1*log(t+1)",
        "initialization_total": initialization_total,
        "probe_fractions": [0.5, 0.75, 1.0],
        "post_expectation_growth_factor": 1.25,
        "cross_delta_probe_floor_policy": "max_initialization_each_original_probe_previous_t_final_then_deduplicate",
        "persistent_crossing_assumption": True,
        "shared_across_formal_trials": True,
        "affects_sampling_or_crossing": False,
    }
    return seal_expected_stop_estimate(payload)


def initial_probe_times(expected_stop_time: int, initialization_total: int) -> tuple[int, ...]:
    expected = max(int(expected_stop_time), int(initialization_total))
    minimum = int(initialization_total)
    candidates = (
        max(minimum, int(math.floor(0.50 * expected))),
        max(minimum, int(math.floor(0.75 * expected))),
        expected,
    )
    return tuple(dict.fromkeys(candidates))


def next_probe_time(
    expected_stop_time: int,
    initialization_total: int,
    previous_noncrossing_time: int | None,
    minimum_probe_time: int | None = None,
) -> int:
    """Return the next distinct probe after applying a per-trial time floor.

    The unfloored schedule remains 0.5E, 0.75E, E, then repeated 1.25x
    growth.  Every unfloored probe p is mapped to
    max(initialization_total, p, minimum_probe_time), and duplicates created
    by that mapping are skipped.  For cross-delta reuse the minimum is the
    immediately preceding delta's online ``t_final``.
    """

    probes = initial_probe_times(expected_stop_time, initialization_total)
    minimum = max(
        int(initialization_total),
        int(initialization_total if minimum_probe_time is None else minimum_probe_time),
    )
    previous = (
        None if previous_noncrossing_time is None else int(previous_noncrossing_time)
    )
    base_probes = list(probes)
    base = int(base_probes[-1])
    index = 0
    while True:
        if index < len(base_probes):
            base = int(base_probes[index])
            index += 1
        else:
            base = max(base + 1, int(math.ceil(1.25 * base)))
        candidate = max(minimum, base)
        if previous is None or candidate > previous:
            return int(candidate)


def scheduled_probe_times_through(
    expected_stop_time: int,
    initialization_total: int,
    final_time: int,
    minimum_probe_time: int | None = None,
) -> list[int]:
    result: list[int] = []
    previous: int | None = None
    while True:
        probe = next_probe_time(
            expected_stop_time,
            initialization_total,
            previous,
            minimum_probe_time,
        )
        if probe > int(final_time):
            return result
        result.append(probe)
        previous = probe
