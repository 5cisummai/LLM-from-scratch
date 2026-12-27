from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class AttentionState:
    keys: Tensor
    values: Tensor


@dataclass(frozen=True)
class DeltaState:
    memory: Tensor
    history: Tensor


@dataclass(frozen=True)
class ModelCache:
    length: int
    layers: tuple[AttentionState | DeltaState, ...]
    num_iterations: int = 1
