"""Read training checkpoints without the optimizer state."""
from dataclasses import dataclass
from pathlib import Path

import torch

from llm.model import ModelConfig
from llm.model.config import AttentionConfig, DeltaConfig, MTPConfig, RecurrenceConfig


@dataclass(frozen=True)
class TrainingCheckpoint:
    path: Path
    step: int
    config: ModelConfig
    weights: dict
    settings: dict


def config_from_mapping(data):
    values = dict(data)
    values["layer_pattern"] = tuple(values["layer_pattern"])
    for key, schema in (("attention", AttentionConfig), ("delta_net", DeltaConfig),
                        ("recurrence", RecurrenceConfig), ("mtp", MTPConfig)):
        section = values.get(key)
        if isinstance(section, dict):
            values[key] = schema(**section)
    return ModelConfig(**values)


def load_training_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    try:
        settings = state["settings"]
        weights = {name: tensor.detach().cpu().contiguous()
                   for name, tensor in state["model"].items()}
        return TrainingCheckpoint(path, int(state["step"]),
                                  config_from_mapping(settings["model"]),
                                  weights, settings)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Not a training checkpoint: {path}") from error
