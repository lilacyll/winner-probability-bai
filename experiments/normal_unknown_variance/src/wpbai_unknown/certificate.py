from __future__ import annotations

import hashlib
import heapq
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np
from flint import arb, ctx

from .numerics import numerical_full_glr, winner_probabilities
from .vendor.validated_gaussian import (
    DEFAULT_TABLE_PATH,
    ValidatedNormalCdf,
    gaussian_kl_box_lower,
    winner_probability_box_intervals,
)
from .vendor.validated_lu import (
    validated_primal_upper_from_projections,
    validated_tie_copy_primal_upper,
)


FORMULA_ID = "unknown_sigma_wp_glr_primal_bb_crossing_v1"


@lru_cache(maxsize=8)
def _validated_backend(
    bins: int,
) -> tuple[ValidatedNormalCdf, tuple[np.ndarray, np.ndarray]]:
    """Load immutable validated tables once per worker and bin count."""

    cdf = ValidatedNormalCdf.load(DEFAULT_TABLE_PATH)
    quantiles = cdf.quantile_enclosures(int(bins))
    for array in quantiles:
        array.setflags(write=False)
    return cdf, quantiles


class CertificateSearchPaused(RuntimeError):
    def __init__(self, resume_bundle: dict[str, Any]) -> None:
        super().__init__("unknown-Gaussian certificate search paused cooperatively")
        self.resume_bundle = resume_bundle


def _down(value: float) -> float:
    return float(np.nextafter(float(value), -math.inf))


def _up(value: float) -> float:
    return float(np.nextafter(float(value), math.inf))


def _arb_upper(value: arb) -> float:
    return _up(float(value.upper()))


def _weighted_gaussian_kl_upper(
    weights: np.ndarray,
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    mu_alt: np.ndarray,
    sigma_alt: np.ndarray,
    *,
    precision_bits: int = 192,
) -> float:
    """Directed Arb upper bound that accepts non-integer Oracle weights."""

    with ctx.workprec(int(precision_bits)):
        total = arb(0)
        for arm in range(len(weights)):
            source_mu = arb(float(mu_hat[arm]))
            source_sigma = arb(float(sigma_hat[arm]))
            target_mu = arb(float(mu_alt[arm]))
            target_sigma = arb(float(sigma_alt[arm]))
            kl = (
                (target_sigma / source_sigma).log()
                + (
                    source_sigma * source_sigma
                    + (source_mu - target_mu) * (source_mu - target_mu)
                )
                / (2 * target_sigma * target_sigma)
                - arb(1) / 2
            )
            total += arb(float(weights[arm])) * kl
    return float(max(0.0, _arb_upper(total)))


def _float_weight_tie_copy_upper(
    weights: np.ndarray,
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    leader: int,
) -> dict[str, Any]:
    """Certified closure-feasible primal upper for continuous weights."""

    candidates: list[dict[str, Any]] = []
    for challenger in range(len(weights)):
        if challenger == int(leader):
            continue
        for copied_arm, source_arm, construction in (
            (challenger, int(leader), "copy_leader_onto_challenger"),
            (int(leader), challenger, "copy_challenger_onto_leader"),
        ):
            mu_alt = mu_hat.copy()
            sigma_alt = sigma_hat.copy()
            mu_alt[copied_arm] = mu_hat[source_arm]
            sigma_alt[copied_arm] = sigma_hat[source_arm]
            candidates.append(
                {
                    "certified": True,
                    "challenger": int(challenger),
                    "construction": construction,
                    "upper": _weighted_gaussian_kl_upper(
                        weights, mu_hat, sigma_hat, mu_alt, sigma_alt
                    ),
                    "mu_alt": mu_alt,
                    "sigma_alt": sigma_alt,
                    "feasibility_reason": "exact_label_symmetry_tie",
                }
            )
    return min(
        candidates,
        key=lambda item: (float(item["upper"]), int(item["challenger"])),
    )


def _point_intervals(
    mu: np.ndarray,
    sigma: np.ndarray,
    cdf: ValidatedNormalCdf,
    bins: int,
    quantiles: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    return winner_probability_box_intervals(
        mu,
        mu,
        sigma,
        sigma,
        cdf=cdf,
        n_bins=int(bins),
        quantile_enclosures=quantiles,
    )


def _certified_leader_and_pinsker(
    counts: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    cdf: ValidatedNormalCdf,
    bins: int,
    quantiles: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    p_low, p_high = _point_intervals(mu, sigma, cdf, bins, quantiles)
    leaders = []
    for arm in range(len(mu)):
        other_upper = max(float(p_high[j]) for j in range(len(mu)) if j != arm)
        if float(p_low[arm]) > other_upper:
            leaders.append(arm)
    leader = int(leaders[0]) if len(leaders) == 1 else int(np.argmax(0.5 * (p_low + p_high)))
    lower_by_challenger: dict[int, float] = {}
    if len(leaders) == 1:
        minimum_count = float(np.min(counts))
        for challenger in range(len(mu)):
            if challenger == leader:
                continue
            gap = max(0.0, _down(float(p_low[leader]) - float(p_high[challenger])))
            lower_by_challenger[challenger] = max(0.0, _down(minimum_count * gap * gap / 2.0))
    return {
        "certified": len(leaders) == 1,
        "leader": leader,
        "pwin_lower": p_low,
        "pwin_upper": p_high,
        "global_lower": min(lower_by_challenger.values()) if lower_by_challenger else 0.0,
        "challenger_lower": lower_by_challenger,
        "status": (
            "certified_product_pinsker_lower_reference"
            if len(leaders) == 1
            else "validated_empirical_leader_not_separated"
        ),
    }


def _objective_box_lower(
    counts: np.ndarray,
    mu_hat: np.ndarray,
    sigma_hat: np.ndarray,
    mu_low: np.ndarray,
    mu_high: np.ndarray,
    sigma_low: np.ndarray,
    sigma_high: np.ndarray,
) -> float:
    total = 0.0
    for arm in range(len(counts)):
        component = gaussian_kl_box_lower(
            float(mu_hat[arm]),
            float(sigma_hat[arm]),
            float(mu_low[arm]),
            float(mu_high[arm]),
            float(sigma_low[arm]),
            float(sigma_high[arm]),
        )
        total = _down(total + _down(float(counts[arm]) * float(component)))
    return max(0.0, float(total))


@dataclass(frozen=True)
class _Node:
    mu_low: np.ndarray
    mu_high: np.ndarray
    sigma_low: np.ndarray
    sigma_high: np.ndarray
    lower: float
    gap_upper: float
    creation_id: int

    @property
    def mesh(self) -> float:
        return float(
            max(
                np.max(self.mu_high - self.mu_low),
                np.max(self.sigma_high - self.sigma_low),
            )
        )


class _ChallengerSearch:
    def __init__(
        self,
        counts: np.ndarray,
        mu_hat: np.ndarray,
        sigma_hat: np.ndarray,
        leader: int,
        challenger: int,
        mu_bounds: tuple[float, float],
        sigma_bounds: tuple[float, float],
        threshold: float,
        cdf: ValidatedNormalCdf,
        bins: int,
        quantiles: tuple[np.ndarray, np.ndarray],
    ) -> None:
        self.counts = np.asarray(counts, dtype=float)
        self.mu_hat = np.asarray(mu_hat, dtype=float)
        self.sigma_hat = np.asarray(sigma_hat, dtype=float)
        self.leader = int(leader)
        self.challenger = int(challenger)
        self.threshold = float(threshold)
        self.cdf = cdf
        self.bins = int(bins)
        self.quantiles = quantiles
        self.heap: list[tuple[tuple[float, float, int], _Node]] = []
        self.terminal: list[_Node] = []
        self.terminal_min = math.inf
        self.creation_counter = 0
        self.boxes_evaluated = 0
        self.boxes_pruned_objective = 0
        self.boxes_pruned_infeasible = 0
        self.boxes_split = 0
        self.stage_snapshots: list[dict[str, Any]] = []
        k = len(mu_hat)
        self._evaluate_and_add(
            np.full(k, float(mu_bounds[0])),
            np.full(k, float(mu_bounds[1])),
            np.full(k, float(sigma_bounds[0])),
            np.full(k, float(sigma_bounds[1])),
        )

    @staticmethod
    def _pack(node: _Node) -> list[float | int]:
        return [
            int(node.creation_id),
            float(node.lower),
            float(node.gap_upper),
            *node.mu_low.tolist(),
            *node.mu_high.tolist(),
            *node.sigma_low.tolist(),
            *node.sigma_high.tolist(),
        ]

    def _unpack(self, item: Sequence[float | int]) -> _Node:
        k = len(self.mu_hat)
        if len(item) != 3 + 4 * k:
            raise RuntimeError("packed unknown-Gaussian B&B node has the wrong dimension")
        return _Node(
            np.asarray(item[3 : 3 + k], dtype=float),
            np.asarray(item[3 + k : 3 + 2 * k], dtype=float),
            np.asarray(item[3 + 2 * k : 3 + 3 * k], dtype=float),
            np.asarray(item[3 + 3 * k : 3 + 4 * k], dtype=float),
            float(item[1]),
            float(item[2]),
            int(item[0]),
        )

    @classmethod
    def from_state(
        cls,
        counts: np.ndarray,
        mu_hat: np.ndarray,
        sigma_hat: np.ndarray,
        leader: int,
        challenger: int,
        threshold: float,
        cdf: ValidatedNormalCdf,
        bins: int,
        quantiles: tuple[np.ndarray, np.ndarray],
        state: dict[str, Any],
    ) -> "_ChallengerSearch":
        self = cls.__new__(cls)
        self.counts = np.asarray(counts, dtype=float)
        self.mu_hat = np.asarray(mu_hat, dtype=float)
        self.sigma_hat = np.asarray(sigma_hat, dtype=float)
        self.leader = int(leader)
        self.challenger = int(challenger)
        self.threshold = float(threshold)
        self.cdf = cdf
        self.bins = int(bins)
        self.quantiles = quantiles
        self.creation_counter = int(state["creation_counter"])
        self.boxes_evaluated = int(state["boxes_evaluated"])
        self.boxes_pruned_objective = int(state["boxes_pruned_objective"])
        self.boxes_pruned_infeasible = int(state["boxes_pruned_infeasible"])
        self.boxes_split = int(state["boxes_split"])
        self.stage_snapshots = list(state.get("stage_snapshots", []))
        self.heap = []
        self.terminal = []
        for packed in state["heap_nodes_packed"]:
            node = self._unpack(packed)
            heapq.heappush(self.heap, ((node.lower, -node.mesh, node.creation_id), node))
        self.terminal = [self._unpack(item) for item in state["terminal_nodes_packed"]]
        self.terminal_min = min(
            (float(node.lower) for node in self.terminal), default=math.inf
        )
        if float(state.get("terminal_min", self.terminal_min)) != self.terminal_min:
            raise RuntimeError("restored unknown-Gaussian terminal minimum mismatch")
        if self.queue_hash() != state["queue_hash"]:
            raise RuntimeError("restored unknown-Gaussian B&B queue hash mismatch")
        return self

    def _gap_upper(
        self,
        mu_low: np.ndarray,
        mu_high: np.ndarray,
        sigma_low: np.ndarray,
        sigma_high: np.ndarray,
    ) -> float:
        p_low, p_high = winner_probability_box_intervals(
            mu_low,
            mu_high,
            sigma_low,
            sigma_high,
            cdf=self.cdf,
            n_bins=self.bins,
            quantile_enclosures=self.quantiles,
            arms=(self.leader, self.challenger),
        )
        return _up(float(p_high[self.challenger]) - float(p_low[self.leader]))

    def _evaluate_and_add(
        self,
        mu_low: np.ndarray,
        mu_high: np.ndarray,
        sigma_low: np.ndarray,
        sigma_high: np.ndarray,
    ) -> None:
        self.boxes_evaluated += 1
        lower = _objective_box_lower(
            self.counts,
            self.mu_hat,
            self.sigma_hat,
            mu_low,
            mu_high,
            sigma_low,
            sigma_high,
        )
        if lower >= self.threshold:
            self.boxes_pruned_objective += 1
            return
        gap_upper = self._gap_upper(mu_low, mu_high, sigma_low, sigma_high)
        if gap_upper < 0.0:
            self.boxes_pruned_infeasible += 1
            return
        node = _Node(
            mu_low.copy(),
            mu_high.copy(),
            sigma_low.copy(),
            sigma_high.copy(),
            lower,
            gap_upper,
            self.creation_counter,
        )
        self.creation_counter += 1
        heapq.heappush(self.heap, ((node.lower, -node.mesh, node.creation_id), node))

    def _current_lower(self) -> float:
        heap_min = float(self.heap[0][1].lower) if self.heap else math.inf
        return float(min(heap_min, self.terminal_min))

    def _nodes_by_creation(self) -> list[tuple[bool, _Node]]:
        nodes = [(False, node) for _, node in self.heap]
        nodes.extend((True, node) for node in self.terminal)
        return sorted(nodes, key=lambda item: item[1].creation_id)

    def queue_hash(self) -> str:
        digest = hashlib.sha256()
        for terminal, node in self._nodes_by_creation():
            digest.update(bytes([int(terminal)]))
            for array in (node.mu_low, node.mu_high, node.sigma_low, node.sigma_high):
                digest.update(np.asarray(array, dtype="<f8").tobytes())
            digest.update(np.asarray([node.lower, node.gap_upper], dtype="<f8").tobytes())
            digest.update(int(node.creation_id).to_bytes(8, "little", signed=False))
        return digest.hexdigest()

    def snapshot(self, mesh: float, reason: str) -> dict[str, Any]:
        return {
            "challenger": self.challenger,
            "requested_mesh": float(mesh),
            "z_lower": self._current_lower(),
            "boxes_evaluated": self.boxes_evaluated,
            "boxes_active": len(self.heap) + len(self.terminal),
            "boxes_pruned_objective": self.boxes_pruned_objective,
            "boxes_pruned_infeasible": self.boxes_pruned_infeasible,
            "boxes_split": self.boxes_split,
            "queue_hash": self.queue_hash(),
            "snapshot_reason": str(reason),
        }

    def state_dict(self, mesh: float) -> dict[str, Any]:
        return {
            "schema_version": "unknown_gaussian_bnb_queue_v1",
            "challenger": self.challenger,
            "requested_mesh": float(mesh),
            "creation_counter": self.creation_counter,
            "boxes_evaluated": self.boxes_evaluated,
            "boxes_pruned_objective": self.boxes_pruned_objective,
            "boxes_pruned_infeasible": self.boxes_pruned_infeasible,
            "boxes_split": self.boxes_split,
            "stage_snapshots": self.stage_snapshots,
            "terminal_min": float(self.terminal_min),
            "heap_nodes_packed": [self._pack(node) for _, node in self.heap],
            "terminal_nodes_packed": [self._pack(node) for node in self.terminal],
            "queue_hash": self.queue_hash(),
        }

    def run_to_cap(
        self,
        mesh: float,
        cap: int,
        *,
        checkpoint_boxes: int,
        checkpoint_seconds: float,
        checkpoint_callback: Callable[[dict[str, Any]], None] | None,
        pause_requested: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        started_wall = time.perf_counter()
        started_cpu = time.process_time()
        last_checkpoint_boxes = self.boxes_evaluated
        last_checkpoint_wall = time.perf_counter()
        while self.heap and self.boxes_evaluated < int(cap):
            if pause_requested is not None and pause_requested():
                state = self.state_dict(mesh)
                if checkpoint_callback is not None:
                    checkpoint_callback(state)
                raise CertificateSearchPaused({"challenger_state": state})
            if self._current_lower() >= self.threshold:
                break
            _, node = heapq.heappop(self.heap)
            if node.mesh <= float(mesh):
                self.terminal.append(node)
                self.terminal_min = min(self.terminal_min, float(node.lower))
                continue
            # A split evaluates exactly two children; never overshoot the
            # registered hard cap by one box.
            if self.boxes_evaluated + 2 > int(cap):
                heapq.heappush(
                    self.heap,
                    ((node.lower, -node.mesh, node.creation_id), node),
                )
                break
            mu_width = node.mu_high - node.mu_low
            sigma_log_width = np.log(node.sigma_high / node.sigma_low)
            mu_score = np.sqrt(np.maximum(self.counts, 1.0)) * mu_width / self.sigma_hat
            sigma_score = np.sqrt(2.0 * np.maximum(self.counts, 1.0)) * sigma_log_width
            if float(np.max(mu_score)) >= float(np.max(sigma_score)):
                arm = int(np.argmax(mu_score))
                midpoint = 0.5 * (node.mu_low[arm] + node.mu_high[arm])
                left_high = node.mu_high.copy()
                right_low = node.mu_low.copy()
                left_high[arm] = midpoint
                right_low[arm] = midpoint
                children = (
                    (node.mu_low, left_high, node.sigma_low, node.sigma_high),
                    (right_low, node.mu_high, node.sigma_low, node.sigma_high),
                )
            else:
                arm = int(np.argmax(sigma_score))
                midpoint = math.sqrt(node.sigma_low[arm] * node.sigma_high[arm])
                left_high = node.sigma_high.copy()
                right_low = node.sigma_low.copy()
                left_high[arm] = midpoint
                right_low[arm] = midpoint
                children = (
                    (node.mu_low, node.mu_high, node.sigma_low, left_high),
                    (node.mu_low, node.mu_high, right_low, node.sigma_high),
                )
            self.boxes_split += 1
            for child in children:
                self._evaluate_and_add(*child)
            now = time.perf_counter()
            due = (
                self.boxes_evaluated - last_checkpoint_boxes >= int(checkpoint_boxes)
                or now - last_checkpoint_wall >= float(checkpoint_seconds)
            )
            if due and checkpoint_callback is not None:
                checkpoint_callback(self.state_dict(mesh))
                last_checkpoint_boxes = self.boxes_evaluated
                last_checkpoint_wall = now
        lower = self._current_lower()
        mesh_limited = bool(not self.heap and self.terminal and lower < self.threshold)
        hard_cap_blocked = bool(
            self.heap and self.boxes_evaluated + 2 > int(cap) and lower < self.threshold
        )
        return {
            **self.snapshot(mesh, "stage_cap"),
            "z_lower": lower,
            "certified_above_threshold": bool(lower >= self.threshold),
            "cap_triggered": bool(
                (self.boxes_evaluated >= int(cap) or hard_cap_blocked)
                and lower < self.threshold
            ),
            "mesh_limited": mesh_limited,
            "wall_seconds_incremental": time.perf_counter() - started_wall,
            "cpu_seconds_incremental": time.process_time() - started_cpu,
        }


def _stage_gate(
    stage_cap: int,
    lower: float,
    threshold: float,
    history: Sequence[dict[str, Any]],
    force_extension: bool,
) -> tuple[bool, str, float]:
    if force_extension:
        return True, "forced_for_registered_replay_or_oracle_precompute", math.inf
    ratio = float(lower / threshold) if threshold > 0.0 else math.inf
    predicted_total = math.inf
    if len(history) >= 2:
        left, right = history[-2], history[-1]
        improvement = float(right["z_lower"] - left["z_lower"])
        boxes = int(right["stage_cap"] - left["stage_cap"])
        if improvement > 0.0 and boxes > 0:
            predicted_total = float(right["stage_cap"] + (threshold - lower) * boxes / improvement)
    if stage_cap == 100000:
        return ratio >= 0.80, "lower_ratio_at_least_0p80", predicted_total
    if stage_cap == 200000:
        allowed = ratio >= 0.90 or predicted_total <= 400000
        return allowed, "ratio_0p90_or_predicted_400k", predicted_total
    if stage_cap == 400000:
        allowed = ratio >= 0.95 or (ratio >= 0.90 and predicted_total <= 800000)
        return allowed, "ratio_0p95_or_ratio_0p90_predicted_800k", predicted_total
    return False, "final_stage", predicted_total


def evaluate_unknown_gaussian_certificate(
    counts: Sequence[float] | np.ndarray,
    mu_hat: Sequence[float] | np.ndarray,
    sigma_hat: Sequence[float] | np.ndarray,
    threshold: float,
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    n_gh: int,
    mesh: float,
    stage_caps: Sequence[int],
    max_boxes_per_challenger: int,
    validated_bins: int,
    checkpoint_boxes: int = 10000,
    checkpoint_seconds: float = 60.0,
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    pause_requested: Callable[[], bool] | None = None,
    resume_bundle: dict[str, Any] | None = None,
    force_stage_extension: bool = False,
) -> dict[str, Any]:
    count_array = np.asarray(counts, dtype=float)
    mu = np.asarray(mu_hat, dtype=float)
    sigma = np.asarray(sigma_hat, dtype=float)
    if (
        count_array.shape != mu.shape
        or sigma.shape != mu.shape
        or np.any(count_array < 0)
        or not np.any(count_array > 0)
    ):
        raise ValueError("certificate requires matching nonnegative weights with positive total")
    if not math.isfinite(float(threshold)) or float(threshold) <= 0.0:
        return {
            "z_lower": 0.0,
            "z_upper": math.inf,
            "certified": False,
            "status": "threshold_failed_closed",
            "formula_id": FORMULA_ID,
            "crossing_authorized_by": "none",
        }
    cdf, quantiles = _validated_backend(int(validated_bins))
    pinsker = _certified_leader_and_pinsker(
        count_array, mu, sigma, cdf, int(validated_bins), quantiles
    )
    if not pinsker["certified"]:
        return {
            "z_lower": 0.0,
            "z_upper": math.inf,
            "pinsker_lower_reference": 0.0,
            "certified": False,
            "status": "validated_empirical_leader_not_separated",
            "formula_id": FORMULA_ID,
            "crossing_authorized_by": "none",
            "leader": int(pinsker["leader"]),
            "pwin_validated_lower": pinsker["pwin_lower"],
            "pwin_validated_upper": pinsker["pwin_upper"],
        }
    leader = int(pinsker["leader"])
    numerical = numerical_full_glr(
        count_array,
        mu,
        sigma,
        mu_bounds=mu_bounds,
        sigma_bounds=sigma_bounds,
        n_gh=int(n_gh),
    )
    integer_counts = bool(np.all(count_array == np.floor(count_array)))
    if integer_counts:
        integer_count_array = count_array.astype(np.int64)
        tie_upper = validated_tie_copy_primal_upper(
            integer_count_array,
            mu,
            sigma,
            leader,
            mu_bounds=mu_bounds,
            sigma_bounds=sigma_bounds,
            precision_bits=192,
        )
        projected_upper = validated_primal_upper_from_projections(
            integer_count_array,
            mu,
            sigma,
            leader,
            numerical["projections"],
            validated_bins=int(validated_bins),
            precision_bits=192,
        )
    else:
        tie_upper = _float_weight_tie_copy_upper(count_array, mu, sigma, leader)
        projected_upper = {
            "certified": False,
            "status": "numerical_projection_not_used_for_float_weights",
        }
    feasible_candidates = [
        item for item in (tie_upper, projected_upper) if bool(item.get("certified", False))
    ]
    primal = min(feasible_candidates, key=lambda item: float(item["upper"]))
    z_upper = float(primal["upper"])
    if z_upper < float(threshold):
        return {
            "z_lower": float(pinsker["global_lower"]),
            "z_upper": z_upper,
            "pinsker_lower_reference": float(pinsker["global_lower"]),
            "primal_upper": z_upper,
            "certified": False,
            "certified_noncrossing": True,
            "status": "validated_primal_upper_below_threshold",
            "formula_id": FORMULA_ID,
            "crossing_authorized_by": "none",
            "leader": leader,
            "feasible_primal": primal,
            "numeric_glr": numerical,
            "boxes_evaluated": 0,
            "max_boxes_triggered": False,
        }

    challengers = [arm for arm in range(len(mu)) if arm != leader]
    completed: dict[int, dict[str, Any]] = {}
    current_challenger = challengers[0]
    resume_challenger: int | None = None
    current_state = None
    if resume_bundle is not None:
        identity = resume_bundle.get("identity", {})
        expected_identity = {
            "counts": count_array.tolist(),
            "mu_hat": mu.tolist(),
            "sigma_hat": sigma.tolist(),
            "threshold": float(threshold),
            "validated_bins": int(validated_bins),
        }
        if identity != expected_identity:
            raise RuntimeError("certificate resume bundle belongs to a different frozen state")
        completed = {int(key): value for key, value in resume_bundle.get("completed", {}).items()}
        resume_challenger = int(resume_bundle.get("current_challenger", current_challenger))
        current_challenger = resume_challenger
        current_state = resume_bundle.get("current_state")

    def whole_bundle(challenger: int, state: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "schema_version": "unknown_gaussian_certificate_resume_v1",
            "identity": {
                "counts": count_array.tolist(),
                "mu_hat": mu.tolist(),
                "sigma_hat": sigma.tolist(),
                "threshold": float(threshold),
                "validated_bins": int(validated_bins),
            },
            "completed": {str(key): value for key, value in completed.items()},
            "current_challenger": int(challenger),
            "current_state": state,
        }

    for challenger in challengers:
        if challenger in completed:
            continue
        current_challenger = challenger
        if current_state is not None and challenger == resume_challenger:
            search = _ChallengerSearch.from_state(
                count_array,
                mu,
                sigma,
                leader,
                challenger,
                float(threshold),
                cdf,
                int(validated_bins),
                quantiles,
                current_state,
            )
        else:
            search = _ChallengerSearch(
                count_array,
                mu,
                sigma,
                leader,
                challenger,
                mu_bounds,
                sigma_bounds,
                float(threshold),
                cdf,
                int(validated_bins),
                quantiles,
            )
        stage_history: list[dict[str, Any]] = list(search.stage_snapshots)

        def queue_checkpoint(state: dict[str, Any]) -> None:
            if checkpoint_callback is not None:
                checkpoint_callback(whole_bundle(challenger, state))

        final_stage: dict[str, Any] | None = None
        try:
            for stage_cap in stage_caps:
                if search.boxes_evaluated >= int(stage_cap) and stage_history:
                    continue
                queue_checkpoint(search.state_dict(float(mesh)))
                final_stage = search.run_to_cap(
                    float(mesh),
                    min(int(stage_cap), int(max_boxes_per_challenger)),
                    checkpoint_boxes=int(checkpoint_boxes),
                    checkpoint_seconds=float(checkpoint_seconds),
                    checkpoint_callback=queue_checkpoint,
                    pause_requested=pause_requested,
                )
                final_stage["stage_cap"] = int(stage_cap)
                stage_history.append(final_stage)
                search.stage_snapshots = stage_history
                if bool(final_stage["certified_above_threshold"]) or bool(final_stage["mesh_limited"]):
                    queue_checkpoint(search.state_dict(float(mesh)))
                    break
                if int(stage_cap) >= int(max_boxes_per_challenger):
                    queue_checkpoint(search.state_dict(float(mesh)))
                    break
                allowed, gate, predicted = _stage_gate(
                    int(stage_cap),
                    float(final_stage["z_lower"]),
                    float(threshold),
                    stage_history,
                    bool(force_stage_extension),
                )
                final_stage["stage_gate"] = gate
                final_stage["predicted_total_boxes"] = predicted
                if not allowed:
                    final_stage["stage_gate_blocked"] = True
                queue_checkpoint(search.state_dict(float(mesh)))
                if not allowed:
                    break
        except CertificateSearchPaused as error:
            state = error.resume_bundle.get("challenger_state")
            bundle = whole_bundle(challenger, state)
            if checkpoint_callback is not None:
                checkpoint_callback(bundle)
            raise CertificateSearchPaused(bundle)
        if final_stage is None and stage_history:
            final_stage = dict(stage_history[-1])
        assert final_stage is not None
        completed[challenger] = {
            **final_stage,
            "stage_snapshots": stage_history,
        }
        current_state = None
        if not bool(final_stage["certified_above_threshold"]):
            break

    lower_by_challenger = {
        challenger: float(result["z_lower"]) for challenger, result in completed.items()
    }
    all_completed = all(challenger in completed for challenger in challengers)
    all_cross = all_completed and all(
        bool(completed[challenger]["certified_above_threshold"]) for challenger in challengers
    )
    z_lower = min(lower_by_challenger.values()) if lower_by_challenger else float(pinsker["global_lower"])
    if all_cross:
        status = "certified_full_bnb_above_threshold"
    elif any(bool(item.get("mesh_limited", False)) for item in completed.values()):
        status = "mesh_limited_inconclusive"
    elif any(bool(item.get("stage_gate_blocked", False)) for item in completed.values()):
        status = "stage_gate_inconclusive"
    else:
        status = "box_cap_inconclusive"
    return {
        "z_lower": float(z_lower),
        "z_upper": z_upper,
        "pinsker_lower_reference": float(pinsker["global_lower"]),
        "primal_upper": z_upper,
        "certified": bool(all_cross),
        "certified_noncrossing": False,
        "status": status,
        "formula_id": FORMULA_ID,
        "crossing_authorized_by": "full_unknown_gaussian_bnb" if all_cross else "none",
        "leader": leader,
        "challengers": {str(key): value for key, value in completed.items()},
        "boxes_evaluated": int(sum(item["boxes_evaluated"] for item in completed.values())),
        "max_boxes_triggered": bool(
            any(item.get("cap_triggered", False) for item in completed.values())
        ),
        "validated_bins": int(validated_bins),
        "cdf_table_sha256": hashlib.sha256(DEFAULT_TABLE_PATH.read_bytes()).hexdigest(),
        "proof_logic_tolerance": 0.0,
        "objective_slack": 0.0,
        "feasible_primal": primal,
        "numeric_glr": numerical,
        "pwin_diagnostic": winner_probabilities(mu, sigma, n_gh=int(n_gh)),
    }
