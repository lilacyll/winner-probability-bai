from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Any
import numpy as np

# Retained to reproduce the source experiment's random streams.
PROTOCOL_NAMESPACE = "wpbai/normal-unknown/v2.2"


def derive_uint64(base_seed_id: int, namespace: str, index: int = 0) -> int:
    payload = (
        f"{PROTOCOL_NAMESPACE}\0{int(base_seed_id)}\0{namespace}\0{int(index)}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


@dataclass
class ArmwiseRewardStreams:
    base_seed_id: int
    mu: np.ndarray
    sigma: np.ndarray

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)
        if self.mu.shape != self.sigma.shape:
            raise ValueError("mu and sigma shapes differ")
        self.generators = [
            np.random.Generator(
                np.random.PCG64DXSM(derive_uint64(self.base_seed_id, "reward", arm))
            )
            for arm in range(len(self.mu))
        ]
        self.pull_indices = np.zeros(len(self.mu), dtype=np.int64)

    def draw(self, arm: int) -> tuple[float, int]:
        arm = int(arm)
        pull_index = int(self.pull_indices[arm])
        value = float(self.generators[arm].normal(self.mu[arm], self.sigma[arm]))
        self.pull_indices[arm] += 1
        return value, pull_index

    def state_dict(self) -> dict[str, Any]:
        return {
            "pull_indices": self.pull_indices.tolist(),
            "bit_generator_states": [g.bit_generator.state for g in self.generators],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        indices = np.asarray(state["pull_indices"], dtype=np.int64)
        if indices.shape != self.pull_indices.shape:
            raise ValueError("reward stream state arm count mismatch")
        for generator, generator_state in zip(self.generators, state["bit_generator_states"]):
            generator.bit_generator.state = generator_state
        self.pull_indices = indices


def oracle_generator(base_seed_id: int) -> np.random.Generator:
    return np.random.Generator(
        np.random.PCG64DXSM(derive_uint64(base_seed_id, "oracle_categorical"))
    )
