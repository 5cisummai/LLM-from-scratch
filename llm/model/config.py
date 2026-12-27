"""Model sizes and architecture switches. All widths are per token unless noted."""
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path

import yaml

from llm.tokenizer import VOCAB_SIZE


@dataclass(frozen=True)
class AttentionConfig:
    n_heads: int
    n_kv_heads: int
    head_dim: int
    qk_norm: bool = True
    output_gate: bool = True
    position_encoding: str = "rope"


@dataclass(frozen=True)
class DeltaConfig:
    n_heads: int
    head_dim: int
    expand_v: float = 2.0
    conv_kernel_size: int = 4
    output_gate: bool = True
    position_encoding: str = "none"

    @property
    def value_dim(self):
        return int(self.head_dim * self.expand_v)


@dataclass(frozen=True)
class MTPConfig:
    enabled: bool = False
    num_heads: int = 1
    loss_weight: float = 0.1


@dataclass(frozen=True)
class RecurrenceConfig:
    prelude_layers: int
    core_layers: int
    coda_layers: int
    num_iterations: int = 3
    max_iterations: int = 5
    share_kv: bool = False


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d_model: int
    d_ff: int
    n_layers: int
    max_seq_len: int
    layer_pattern: tuple[str, ...]
    vocab_size: int = VOCAB_SIZE
    attention: AttentionConfig | None = None
    delta_net: DeltaConfig | None = None
    mtp: MTPConfig = field(default_factory=MTPConfig)
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02
    scale_residual: bool = True
    tie_embeddings: bool = True
    backend: str = "torch"

    recurrence: RecurrenceConfig | None = None

    def iterations(self, count=None):
        r = self.recurrence
        if count is None:
            return r.num_iterations if r else 1
        limit = r.max_iterations if r else 1
        if type(count) is not int or not 1 <= count <= limit:
            raise ValueError(f"Expected iterations between 1 and {limit}")
        return count

    def effective_layers(self, count=None):
        repeats = self.iterations(count) - 1
        return self.n_layers + (repeats * self.recurrence.core_layers if self.recurrence else 0)

    @classmethod
    def from_yaml(cls, path: str | Path):
        data = yaml.safe_load(Path(path).read_text())
        if not isinstance(data, dict) or not isinstance(data.get("layer_pattern"), list):
            raise ValueError("Expected a YAML mapping with a layer_pattern list")
        data["layer_pattern"] = tuple(data["layer_pattern"])
        for key, schema in (("attention", AttentionConfig), ("delta_net", DeltaConfig),
                            ("recurrence", RecurrenceConfig), ("mtp", MTPConfig)):
            if data.get(key) is not None:
                data[key] = schema(**data[key])
        return cls(**data)

    def __post_init__(self):
        for section in (self, self.attention, self.delta_net, self.mtp, self.recurrence):
            if section is None:
                continue
            for spec in fields(section):
                value = getattr(section, spec.name)
                if spec.type is int and (type(value) is not int or value < 1):
                    raise ValueError(f"{spec.name} must be a positive integer")
                if spec.type is bool and type(value) is not bool:
                    raise ValueError(f"{spec.name} must be true or false")
                if spec.type is float and (type(value) not in (int, float)
                                           or not isfinite(value) or value <= 0):
                    raise ValueError(f"{spec.name} must be finite and positive")
        r = self.recurrence
        if r:
            if r.prelude_layers + r.core_layers + r.coda_layers != self.n_layers:
                raise ValueError("Recurrence sections must sum to n_layers")
            if not r.num_iterations <= r.max_iterations <= 5:
                raise ValueError("Expected num_iterations <= max_iterations <= 5")
        if self.backend not in ("torch", "fla"):
            raise ValueError("backend must be torch or fla")
        if not self.layer_pattern or self.n_layers % len(self.layer_pattern):
            raise ValueError("layer_pattern must repeat evenly across n_layers")
        for kind in self.layer_pattern:
            if kind not in ("attention", "delta_net") or getattr(self, kind) is None:
                raise ValueError(f"Unknown or unconfigured layer: {kind}")
            cfg = getattr(self, kind)
            if cfg.position_encoding not in ("rope", "none"):
                raise ValueError("position_encoding must be rope or none")
            if cfg.position_encoding == "rope" and cfg.head_dim % 2:
                raise ValueError("RoPE requires an even head_dim")
        if self.attention and self.attention.n_heads % self.attention.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        d = self.delta_net
        if d and d.value_dim != d.head_dim * d.expand_v:
            raise ValueError("Expanded value dimension must be integral")
