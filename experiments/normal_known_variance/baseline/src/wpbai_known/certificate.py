from __future__ import annotations

import hashlib
import heapq
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .numerics import known_variance_kl, winner_probabilities, wp_glr_numeric
from .vendor.validated_gaussian import (
    DEFAULT_TABLE_PATH,
    ValidatedNormalCdf,
    winner_probability_box_intervals,
)


FORMULA_ID = "known_sigma_wp_glr_certified_pinsker_primal_bb_v1"


@lru_cache(maxsize=8)
def _validated_backend(
    bins: int,
) -> tuple[ValidatedNormalCdf, tuple[np.ndarray, np.ndarray]]:
    cdf = ValidatedNormalCdf.load(DEFAULT_TABLE_PATH)
    quantiles = cdf.quantile_enclosures(int(bins))
    for array in quantiles:
        array.setflags(write=False)
    return cdf, quantiles


class CertificateSearchPaused(RuntimeError):
    """Cooperative pause carrying a complete deterministic B&B resume bundle."""

    def __init__(self, resume_bundle: dict[str, Any]) -> None:
        super().__init__("certificate search paused cooperatively")
        self.resume_bundle = resume_bundle


def _down(value: float) -> float:
    return float(np.nextafter(float(value), -math.inf))


def _up(value: float) -> float:
    return float(np.nextafter(float(value), math.inf))


def _objective_box_lower(
    counts: np.ndarray,
    center: np.ndarray,
    sigma: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> float:
    total = 0.0
    for arm in range(len(center)):
        if center[arm] < low[arm]:
            distance = _down(low[arm] - center[arm])
        elif center[arm] > high[arm]:
            distance = _down(center[arm] - high[arm])
        else:
            distance = 0.0
        squared = max(0.0, _down(distance * distance))
        denominator = _up(2.0 * _up(sigma[arm] * sigma[arm]))
        component = max(0.0, _down(squared / denominator))
        total = _down(total + _down(float(counts[arm]) * component))
    return max(0.0, float(total))


def _objective_point_upper(
    counts: np.ndarray,
    center: np.ndarray,
    sigma: np.ndarray,
    candidate: np.ndarray,
) -> float:
    total = 0.0
    for arm, value in enumerate(known_variance_kl(center, candidate, sigma)):
        total = _up(total + _up(float(counts[arm]) * _up(float(value))))
    return max(0.0, total)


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
    center: np.ndarray,
    sigma: np.ndarray,
    cdf: ValidatedNormalCdf,
    bins: int,
    quantiles: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    p_low, p_high = _point_intervals(center, sigma, cdf, bins, quantiles)
    leaders = []
    for arm in range(len(center)):
        competitor = max(float(p_high[other]) for other in range(len(center)) if other != arm)
        if float(p_low[arm]) > competitor:
            leaders.append(arm)
    if len(leaders) != 1:
        return {
            "certified": False,
            "leader": int(np.argmax(0.5 * (p_low + p_high))),
            "pwin_lower": p_low,
            "pwin_upper": p_high,
            "global_lower": 0.0,
            "challenger_lower": {},
            "status": "validated_empirical_leader_not_separated",
        }
    leader = int(leaders[0])
    minimum_count = float(np.min(counts))
    challenger_lower: dict[int, float] = {}
    for challenger in range(len(center)):
        if challenger == leader:
            continue
        gap_lower = max(0.0, _down(float(p_low[leader]) - float(p_high[challenger])))
        # For product P and any answer-changing product Q, gap <= 2 TV(P,Q).
        # Pinsker and sum_i N_i KL_i >= min_i N_i sum_i KL_i give this bound.
        challenger_lower[challenger] = max(
            0.0, _down(minimum_count * _down(gap_lower * gap_lower) / 2.0)
        )
    return {
        "certified": True,
        "leader": leader,
        "pwin_lower": p_low,
        "pwin_upper": p_high,
        "global_lower": min(challenger_lower.values()),
        "challenger_lower": challenger_lower,
        "status": "certified_product_pinsker_lower",
    }


def _validated_feasible_candidate(
    counts: np.ndarray,
    center: np.ndarray,
    sigma: np.ndarray,
    leader: int,
    challenger: int,
    candidate: np.ndarray,
    bounds: tuple[float, float],
    cdf: ValidatedNormalCdf,
    bins: int,
    quantiles: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    low_bound, high_bound = map(float, bounds)
    extreme = np.full(len(center), low_bound, dtype=float)
    extreme[challenger] = high_bound

    def certified_gap(point: np.ndarray) -> tuple[bool, float, np.ndarray, np.ndarray]:
        p_low, p_high = _point_intervals(point, sigma, cdf, bins, quantiles)
        gap = _down(float(p_low[challenger]) - float(p_high[leader]))
        return bool(gap >= 0.0), gap, p_low, p_high

    point = np.clip(np.asarray(candidate, dtype=float), low_bound, high_bound)
    feasible, gap, p_low, p_high = certified_gap(point)
    source = "numeric_projection_validated"
    if not feasible:
        extreme_feasible, extreme_gap, _, _ = certified_gap(extreme)
        if not extreme_feasible:
            return {
                "certified": False,
                "upper": math.inf,
                "status": "no_validated_feasible_point_in_compact_model",
                "candidate": extreme,
                "validated_gap_lower": extreme_gap,
            }
        left = 0.0
        right = 1.0
        for _ in range(64):
            midpoint = (left + right) / 2.0
            trial = (1.0 - midpoint) * point + midpoint * extreme
            trial_feasible, _, _, _ = certified_gap(trial)
            if trial_feasible:
                right = midpoint
            else:
                left = midpoint
        point = (1.0 - right) * point + right * extreme
        feasible, gap, p_low, p_high = certified_gap(point)
        source = "validated_interpolation_to_extreme"
    return {
        "certified": bool(feasible),
        "upper": _objective_point_upper(counts, center, sigma, point) if feasible else math.inf,
        "status": source if feasible else "validated_feasibility_failed_closed",
        "candidate": point,
        "validated_gap_lower": gap,
        "pwin_lower": p_low,
        "pwin_upper": p_high,
    }


@dataclass(frozen=True)
class _Node:
    low: np.ndarray
    high: np.ndarray
    lower: float
    gap_upper: float
    creation_id: int

    @property
    def mesh(self) -> float:
        return float(np.max(self.high - self.low))


class _ChallengerSearch:
    def __init__(
        self,
        counts: np.ndarray,
        center: np.ndarray,
        sigma: np.ndarray,
        leader: int,
        challenger: int,
        bounds: tuple[float, float],
        threshold: float,
        cdf: ValidatedNormalCdf,
        bins: int,
        quantiles: tuple[np.ndarray, np.ndarray],
    ) -> None:
        self.counts = counts
        self.center = center
        self.sigma = sigma
        self.leader = int(leader)
        self.challenger = int(challenger)
        self.threshold = float(threshold)
        self.cdf = cdf
        self.bins = int(bins)
        self.quantiles = quantiles
        low = np.full(len(center), float(bounds[0]))
        high = np.full(len(center), float(bounds[1]))
        self.heap: list[tuple[tuple[float, float, int], _Node]] = []
        self.terminal: list[_Node] = []
        self._terminal_lower = math.inf
        self.creation_counter = 0
        self.boxes_evaluated = 0
        self.boxes_pruned_objective = 0
        self.boxes_pruned_infeasible = 0
        self.boxes_split = 0
        self.stage_snapshots: list[dict[str, Any]] = []
        self.absolute_cap_blocked = False
        self._evaluate_and_add(low, high)

    @classmethod
    def from_state(
        cls,
        counts: np.ndarray,
        center: np.ndarray,
        sigma: np.ndarray,
        leader: int,
        challenger: int,
        threshold: float,
        cdf: ValidatedNormalCdf,
        bins: int,
        quantiles: tuple[np.ndarray, np.ndarray],
        state: dict[str, Any],
    ) -> "_ChallengerSearch":
        self = cls.__new__(cls)
        self.counts = counts
        self.center = center
        self.sigma = sigma
        self.leader = int(leader)
        self.challenger = int(challenger)
        self.threshold = float(threshold)
        self.cdf = cdf
        self.bins = int(bins)
        self.quantiles = quantiles
        self.heap = []
        self.terminal = []
        self._terminal_lower = math.inf
        self.creation_counter = int(state["creation_counter"])
        self.boxes_evaluated = int(state["boxes_evaluated"])
        self.boxes_pruned_objective = int(state["boxes_pruned_objective"])
        self.boxes_pruned_infeasible = int(state["boxes_pruned_infeasible"])
        self.boxes_split = int(state["boxes_split"])
        self.stage_snapshots = list(state.get("stage_snapshots", []))
        self.absolute_cap_blocked = bool(state.get("absolute_cap_blocked", False))

        def decode(item: dict[str, Any] | list[Any]) -> _Node:
            if isinstance(item, list):
                k = len(center)
                if len(item) != 3 + 2 * k:
                    raise RuntimeError("packed B&B node has the wrong dimension")
                return _Node(
                    np.asarray(item[3 : 3 + k], dtype=float),
                    np.asarray(item[3 + k : 3 + 2 * k], dtype=float),
                    float(item[1]),
                    float(item[2]),
                    int(item[0]),
                )
            return _Node(
                np.asarray(item["low"], dtype=float),
                np.asarray(item["high"], dtype=float),
                float(item["lower"]),
                float(item["gap_upper"]),
                int(item["creation_id"]),
            )

        heap_items = state.get("heap_nodes_packed", state.get("heap_nodes", []))
        terminal_items = state.get(
            "terminal_nodes_packed", state.get("terminal_nodes", [])
        )
        for item in heap_items:
            node = decode(item)
            priority = (float(node.lower), -float(node.mesh), int(node.creation_id))
            heapq.heappush(self.heap, (priority, node))
        self.terminal = [decode(item) for item in terminal_items]
        self._refresh_terminal_lower()
        if self.queue_hash() != state["queue_hash"]:
            raise RuntimeError("restored B&B queue hash does not match checkpoint")
        return self

    def _gap_upper(self, low: np.ndarray, high: np.ndarray) -> float:
        p_low, p_high = winner_probability_box_intervals(
            low,
            high,
            self.sigma,
            self.sigma,
            cdf=self.cdf,
            n_bins=self.bins,
            quantile_enclosures=self.quantiles,
            arms=(self.leader, self.challenger),
        )
        # Requested arms preserve their original positions in the returned K-vector.
        return _up(float(p_high[self.challenger]) - float(p_low[self.leader]))

    def _evaluate_and_add(self, low: np.ndarray, high: np.ndarray) -> None:
        self.boxes_evaluated += 1
        lower = _objective_box_lower(self.counts, self.center, self.sigma, low, high)
        if lower >= self.threshold:
            self.boxes_pruned_objective += 1
            return
        gap_upper = self._gap_upper(low, high)
        if gap_upper < 0.0:
            self.boxes_pruned_infeasible += 1
            return
        node = _Node(low.copy(), high.copy(), lower, gap_upper, self.creation_counter)
        self.creation_counter += 1
        priority = (float(node.lower), -float(node.mesh), int(node.creation_id))
        heapq.heappush(self.heap, (priority, node))

    def _reinsert_for_mesh(self, mesh: float) -> None:
        kept: list[_Node] = []
        for node in self.terminal:
            if node.mesh > float(mesh):
                priority = (float(node.lower), -float(node.mesh), int(node.creation_id))
                heapq.heappush(self.heap, (priority, node))
            else:
                kept.append(node)
        self.terminal = kept
        self._refresh_terminal_lower()

    def _refresh_terminal_lower(self) -> None:
        self._terminal_lower = (
            float(min(node.lower for node in self.terminal))
            if self.terminal
            else math.inf
        )

    def _append_terminal(self, node: _Node) -> None:
        self.terminal.append(node)
        self._terminal_lower = min(self._terminal_lower, float(node.lower))

    def _current_lower(self) -> float:
        heap_lower = float(self.heap[0][0][0]) if self.heap else math.inf
        return min(heap_lower, self._terminal_lower)

    def _queue_nodes_by_creation(self) -> list[tuple[bool, _Node]]:
        nodes = [(False, node) for _, node in self.heap]
        nodes.extend((True, node) for node in self.terminal)
        nodes.sort(key=lambda item: item[1].creation_id)
        return nodes

    def queue_hash(
        self, nodes_by_creation: Sequence[tuple[bool, _Node]] | None = None
    ) -> str:
        digest = hashlib.sha256()
        nodes = self._queue_nodes_by_creation() if nodes_by_creation is None else nodes_by_creation
        for _, node in nodes:
            digest.update(np.asarray(node.low, dtype="<f8").tobytes())
            digest.update(np.asarray(node.high, dtype="<f8").tobytes())
            digest.update(np.asarray([node.lower, node.gap_upper], dtype="<f8").tobytes())
            digest.update(int(node.creation_id).to_bytes(8, "little", signed=False))
        return digest.hexdigest()

    def run_to_mesh(
        self,
        mesh: float,
        absolute_box_cap: int,
        stage_caps: Sequence[int],
        checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
        pause_requested: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        self._reinsert_for_mesh(mesh)
        started_wall = time.perf_counter()
        started_cpu = time.process_time()
        stage_set = set(int(x) for x in stage_caps)
        recorded_stage_caps = {
            int(item.get("stage_cap", -1)) for item in self.stage_snapshots
        }
        next_checkpoint = ((self.boxes_evaluated // 10_000) + 1) * 10_000
        while self.heap:
            if pause_requested is not None and pause_requested():
                state = self.state_dict(mesh)
                if checkpoint_callback is not None:
                    checkpoint_callback(state)
                raise CertificateSearchPaused({"challenger_state": state})
            if self._current_lower() >= self.threshold:
                break
            if self.boxes_evaluated + 2 > int(absolute_box_cap):
                self.absolute_cap_blocked = True
                break
            _, node = heapq.heappop(self.heap)
            if node.mesh <= float(mesh):
                self._append_terminal(node)
                continue
            widths = node.high - node.low
            scores = np.sqrt(np.maximum(self.counts, 1.0)) * widths / self.sigma
            split_arm = int(np.argmax(scores))
            midpoint = 0.5 * (node.low[split_arm] + node.high[split_arm])
            left_high = node.high.copy()
            left_high[split_arm] = midpoint
            right_low = node.low.copy()
            right_low[split_arm] = midpoint
            boxes_before_split = self.boxes_evaluated
            self.boxes_split += 1
            self._evaluate_and_add(node.low, left_high)
            self._evaluate_and_add(right_low, node.high)
            for stage_cap in sorted(stage_set):
                if (
                    boxes_before_split < stage_cap <= self.boxes_evaluated
                    and stage_cap not in recorded_stage_caps
                ):
                    snapshot = self.snapshot(mesh, "box_stage")
                    snapshot["stage_cap"] = int(stage_cap)
                    self.stage_snapshots.append(snapshot)
                    recorded_stage_caps.add(stage_cap)
            if checkpoint_callback is not None and self.boxes_evaluated >= next_checkpoint:
                checkpoint_callback(self.state_dict(mesh))
                next_checkpoint += 10_000
        lower = self._current_lower()
        cap_triggered = bool(self.absolute_cap_blocked and lower < self.threshold)
        mesh_reached = not self.heap or all(node.mesh <= float(mesh) for _, node in self.heap)
        return {
            **self.snapshot(mesh, "mesh_snapshot"),
            "z_lower": lower,
            "certified_above_threshold": bool(lower >= self.threshold),
            "cap_triggered": bool(cap_triggered),
            "mesh_tolerance_reached": bool(mesh_reached),
            "wall_seconds_incremental": time.perf_counter() - started_wall,
            "cpu_seconds_incremental": time.process_time() - started_cpu,
            "stage_snapshots": list(self.stage_snapshots),
        }

    def snapshot(self, mesh: float, reason: str) -> dict[str, Any]:
        return {
            "challenger": self.challenger,
            "requested_mesh": float(mesh),
            "z_lower": self._current_lower(),
            "boxes_evaluated": int(self.boxes_evaluated),
            "boxes_active": int(len(self.heap) + len(self.terminal)),
            "boxes_pruned_objective": int(self.boxes_pruned_objective),
            "boxes_pruned_infeasible": int(self.boxes_pruned_infeasible),
            "boxes_split": int(self.boxes_split),
            "queue_hash": self.queue_hash(),
            "snapshot_reason": str(reason),
        }

    def state_dict(self, mesh: float) -> dict[str, Any]:
        # Recovery state remains lossless, but packed positional rows avoid two
        # dictionaries plus six repeated JSON keys per active node.  The reader
        # still accepts the original v1 dictionary representation.
        nodes_by_creation = self._queue_nodes_by_creation()

        def packed(node: _Node) -> list[Any]:
            return [
                int(node.creation_id),
                float(node.lower),
                float(node.gap_upper),
                *(float(value) for value in node.low),
                *(float(value) for value in node.high),
            ]

        queue_hash = self.queue_hash(nodes_by_creation)
        return {
            "challenger": self.challenger,
            "requested_mesh": float(mesh),
            "z_lower": self._current_lower(),
            "boxes_evaluated": int(self.boxes_evaluated),
            "boxes_active": int(len(nodes_by_creation)),
            "boxes_pruned_objective": int(self.boxes_pruned_objective),
            "boxes_pruned_infeasible": int(self.boxes_pruned_infeasible),
            "boxes_split": int(self.boxes_split),
            "queue_hash": queue_hash,
            "snapshot_reason": "checkpoint",
            "node_encoding": "packed_v2_creation_lower_gap_low_high",
            "creation_counter": self.creation_counter,
            "heap_nodes_packed": [
                packed(node) for terminal, node in nodes_by_creation if not terminal
            ],
            "terminal_nodes_packed": [
                packed(node) for terminal, node in nodes_by_creation if terminal
            ],
            "stage_snapshots": self.stage_snapshots,
            "absolute_cap_blocked": self.absolute_cap_blocked,
        }


def evaluate_fixed_sigma_certificate(
    counts: Sequence[int],
    mu_center: Sequence[float],
    sigma_known: Sequence[float],
    threshold: float,
    *,
    mu_bounds: tuple[float, float] = (-1.0, 1.0),
    n_gh: int = 64,
    meshes: Sequence[float] = (0.001,),
    stage_caps: Sequence[int] = (100_000, 200_000, 400_000, 800_000),
    max_boxes_per_challenger: int = 800_000,
    validated_bins: int = 256,
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    pause_requested: Callable[[], bool] | None = None,
    resume_bundle: dict[str, Any] | None = None,
    continue_after_certification_for_sensitivity: bool = False,
) -> dict[str, Any]:
    counts_array = np.asarray(counts, dtype=float)
    center = np.asarray(mu_center, dtype=float)
    sigma = np.asarray(sigma_known, dtype=float)
    if np.any(counts_array <= 0.0):
        return {
            "z_lower": 0.0,
            "z_upper": math.inf,
            "certified": False,
            "status": "unobserved_arm_trivial_zero",
            "formula_id": FORMULA_ID,
            "pinsker_can_authorize_crossing": False,
            "crossing_authorized_by": "none",
        }
    if list(meshes) != sorted((float(x) for x in meshes), reverse=True):
        raise ValueError("meshes must follow cumulative coarse-to-fine order")
    cdf, quantiles = _validated_backend(int(validated_bins))
    pinsker = _certified_leader_and_pinsker(
        counts_array, center, sigma, cdf, int(validated_bins), quantiles
    )
    if not pinsker["certified"]:
        return {
            "z_lower": 0.0,
            "z_upper": math.inf,
            "certified": False,
            "status": pinsker["status"],
            "leader": pinsker["leader"],
            "pwin_validated_lower": pinsker["pwin_lower"],
            "pwin_validated_upper": pinsker["pwin_upper"],
            "formula_id": FORMULA_ID,
            "boxes_evaluated": 0,
            "max_boxes_triggered": False,
            "pinsker_can_authorize_crossing": False,
            "crossing_authorized_by": "none",
        }
    leader = int(pinsker["leader"])

    numeric = wp_glr_numeric(
        counts_array,
        center,
        sigma,
        bounds=mu_bounds,
        n_gh=int(n_gh),
    )
    feasible_uppers: dict[int, dict[str, Any]] = {}
    for projection in numeric["projections"]:
        challenger = int(projection["challenger"])
        feasible_uppers[challenger] = _validated_feasible_candidate(
            counts_array,
            center,
            sigma,
            leader,
            challenger,
            np.asarray(projection["mu_alt"], dtype=float),
            mu_bounds,
            cdf,
            int(validated_bins),
            quantiles,
        )
    z_upper = min(float(item["upper"]) for item in feasible_uppers.values())
    if z_upper < float(threshold):
        return {
            "z_lower": float(pinsker["global_lower"]),
            "z_upper": z_upper,
            "certified": False,
            "status": "validated_primal_upper_below_threshold",
            "leader": leader,
            "pinsker_challenger_lower": pinsker["challenger_lower"],
            "pinsker_global_lower": float(pinsker["global_lower"]),
            "pinsker_lower_reference": float(pinsker["global_lower"]),
            "pinsker_can_authorize_crossing": False,
            "feasible_primal": feasible_uppers,
            "formula_id": FORMULA_ID,
            "boxes_evaluated": 0,
            "max_boxes_triggered": False,
            "crossing_authorized_by": "none",
        }

    mesh_results: dict[str, Any] = {}
    prior_challenger_hashes: dict[int, str | None] = {
        challenger: None for challenger in range(len(center)) if challenger != leader
    }
    prior_global_hash: str | None = None
    if resume_bundle is None:
        searches = {
            challenger: _ChallengerSearch(
                counts_array,
                center,
                sigma,
                leader,
                challenger,
                mu_bounds,
                float(threshold),
                cdf,
                int(validated_bins),
                quantiles,
            )
            for challenger in range(len(center))
            if challenger != leader
        }
        start_mesh_index = 0
        partial_challenger_results: dict[int, dict[str, Any]] = {}
        mesh_start_boxes: dict[int, int] = {}
    else:
        if str(resume_bundle.get("frozen_state_hash")) != hashlib.sha256(
            np.asarray(counts_array, dtype="<f8").tobytes()
            + np.asarray(center, dtype="<f8").tobytes()
            + np.asarray(sigma, dtype="<f8").tobytes()
        ).hexdigest():
            raise RuntimeError("certificate resume bundle belongs to a different frozen state")
        mesh_results = dict(resume_bundle["mesh_results_completed"])
        prior_challenger_hashes = {
            int(key): value for key, value in resume_bundle["prior_challenger_hashes"].items()
        }
        prior_global_hash = resume_bundle["prior_global_hash"]
        start_mesh_index = int(resume_bundle["mesh_index"])
        partial_challenger_results = {
            int(key): value for key, value in resume_bundle["partial_challenger_results"].items()
        }
        mesh_start_boxes = {
            int(key): int(value) for key, value in resume_bundle.get("mesh_start_boxes", {}).items()
        }
        searches = {
            int(challenger): _ChallengerSearch.from_state(
                counts_array,
                center,
                sigma,
                leader,
                int(challenger),
                float(threshold),
                cdf,
                int(validated_bins),
                quantiles,
                state,
            )
            for challenger, state in resume_bundle["search_states"].items()
        }

    frozen_state_hash = hashlib.sha256(
        np.asarray(counts_array, dtype="<f8").tobytes()
        + np.asarray(center, dtype="<f8").tobytes()
        + np.asarray(sigma, dtype="<f8").tobytes()
    ).hexdigest()

    def make_resume_bundle(
        mesh_index: int,
        partial: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "schema_version": "fixed_sigma_certificate_bnb_resume_v1",
            "frozen_state_hash": frozen_state_hash,
            "mesh_index": int(mesh_index),
            "meshes": list(map(float, meshes)),
            "mesh_results_completed": mesh_results,
            "partial_challenger_results": partial,
            "mesh_start_boxes": mesh_start_boxes,
            "prior_challenger_hashes": prior_challenger_hashes,
            "prior_global_hash": prior_global_hash,
            "search_states": {
                int(challenger): search.state_dict(float(meshes[mesh_index]))
                for challenger, search in searches.items()
            },
        }

    for mesh_index in range(start_mesh_index, len(meshes)):
        mesh = float(meshes[mesh_index])
        challenger_results = dict(partial_challenger_results if mesh_index == start_mesh_index else {})
        for challenger, search in searches.items():
            if challenger in challenger_results:
                continue
            boxes_before = int(mesh_start_boxes.setdefault(challenger, search.boxes_evaluated))
            try:
                result = search.run_to_mesh(
                    mesh,
                    int(max_boxes_per_challenger),
                    stage_caps,
                    checkpoint_callback=(
                        None
                        if checkpoint_callback is None
                        else lambda _state, mi=mesh_index, partial=challenger_results: checkpoint_callback(
                            make_resume_bundle(mi, partial)
                        )
                    ),
                    pause_requested=pause_requested,
                )
            except CertificateSearchPaused:
                bundle = make_resume_bundle(mesh_index, challenger_results)
                if checkpoint_callback is not None:
                    checkpoint_callback(bundle)
                raise CertificateSearchPaused(bundle)
            result["queue_parent_hash"] = prior_challenger_hashes[challenger]
            result["incremental_boxes_from_parent"] = int(
                result["boxes_evaluated"] - boxes_before
            )
            prior_challenger_hashes[challenger] = str(result["queue_hash"])
            challenger_results[challenger] = result
        global_lower = min(float(item["z_lower"]) for item in challenger_results.values())
        max_boxes_triggered = any(bool(item["cap_triggered"]) for item in challenger_results.values())
        certified = bool(global_lower >= float(threshold))
        if certified:
            status = "certified_above_threshold"
        elif max_boxes_triggered:
            status = "inconclusive_cap"
        else:
            status = "not_certified_by_requested_mesh_lower"
        global_digest = hashlib.sha256()
        for challenger in sorted(challenger_results):
            global_digest.update(str(challenger_results[challenger]["queue_hash"]).encode("ascii"))
        global_queue_hash = global_digest.hexdigest()
        mesh_results[f"{float(mesh):.6g}"] = {
            "mesh": float(mesh),
            "z_lower": global_lower,
            "z_upper": z_upper,
            "certified": certified,
            "status": status,
            # Every value used for a crossing decision comes from the full
            # fixed-known-sigma B&B.  The Pinsker bound is retained below only
            # as a reported reference and never authorizes stopping.
            "crossing_authorized_by": "full_known_gaussian_bnb",
            "pinsker_can_authorize_crossing": False,
            "pinsker_lower_reference": float(pinsker["global_lower"]),
            "max_boxes_triggered": max_boxes_triggered,
            "queue_hash": global_queue_hash,
            "queue_parent_hash": prior_global_hash,
            "challengers": challenger_results,
            "boxes_evaluated": int(
                sum(item["boxes_evaluated"] for item in challenger_results.values())
            ),
            "incremental_boxes_from_parent": int(
                sum(item["incremental_boxes_from_parent"] for item in challenger_results.values())
            ),
            "boxes_active": int(
                sum(item["boxes_active"] for item in challenger_results.values())
            ),
            "boxes_pruned_objective": int(
                sum(item["boxes_pruned_objective"] for item in challenger_results.values())
            ),
            "boxes_pruned_infeasible": int(
                sum(item["boxes_pruned_infeasible"] for item in challenger_results.values())
            ),
            "boxes_split": int(
                sum(item["boxes_split"] for item in challenger_results.values())
            ),
            "wall_seconds_incremental": float(
                sum(item["wall_seconds_incremental"] for item in challenger_results.values())
            ),
            "cpu_seconds_incremental": float(
                sum(item["cpu_seconds_incremental"] for item in challenger_results.values())
            ),
        }
        prior_global_hash = global_queue_hash
        partial_challenger_results = {}
        mesh_start_boxes = {}
        if certified and not continue_after_certification_for_sensitivity:
            break
    final = mesh_results[next(reversed(mesh_results))]
    return {
        **final,
        "leader": leader,
        "pwin_validated_lower": pinsker["pwin_lower"],
        "pwin_validated_upper": pinsker["pwin_upper"],
        "pinsker_global_lower": float(pinsker["global_lower"]),
        "pinsker_lower_reference": float(pinsker["global_lower"]),
        "pinsker_can_authorize_crossing": False,
        "pinsker_challenger_lower": pinsker["challenger_lower"],
        "feasible_primal": feasible_uppers,
        "numeric_glr": numeric,
        "mesh_results": mesh_results,
        "validated_bins": int(validated_bins),
        "cdf_table_sha256": hashlib.sha256(DEFAULT_TABLE_PATH.read_bytes()).hexdigest(),
        "formula_id": FORMULA_ID,
        "proof_logic_tolerance": 0.0,
        "objective_slack": 0.0,
        "crossing_authorized_by": "full_known_gaussian_bnb",
    }
