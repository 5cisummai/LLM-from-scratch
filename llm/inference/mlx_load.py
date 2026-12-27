"""Load a Hugging Face export into the MLX model."""
import json
from dataclasses import fields
from pathlib import Path

import mlx.core as mx

from llm.export.checkpoint import config_from_mapping
from llm.export.huggingface import CONFIG_FIELDS, MODEL_TYPE
from llm.model import ModelConfig

from .mlx_model import LanguageModel


def load_mlx(path):
    path = Path(path)
    config = read_config(path / "config.json")
    model = LanguageModel(config)
    model.load_weights(converted_weights(path / "model.safetensors", config))
    mx.eval(model.parameters())
    metadata = {}
    export_path = path / "export.json"
    if export_path.is_file():
        metadata = json.loads(export_path.read_text())
    return model, config, metadata


def read_config(path):
    data = json.loads(Path(path).read_text())
    if data.get("model_type") != MODEL_TYPE:
        raise ValueError(f"Expected model_type {MODEL_TYPE!r} in {path}")
    missing = CONFIG_FIELDS - data.keys() - {"recurrence"}
    if missing:
        raise ValueError(f"Export config is missing {sorted(missing)}")
    return config_from_mapping({key: data[key] for key in CONFIG_FIELDS if key in data})


def converted_weights(path, config: ModelConfig):
    weights = dict(mx.load(str(path)).items())
    converted = []
    for name, value in weights.items():
        if name.endswith("conv.conv.weight"):
            value = mx.transpose(value, (0, 2, 1))
        converted.append((name, value))
    if config.tie_embeddings:
        converted.append(("lm_head.weight", weights["embedding.weight"]))
    return converted
