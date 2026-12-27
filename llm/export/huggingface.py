"""Write and reload a Hugging Face style directory for this model."""
import json
import shutil
from dataclasses import asdict, fields
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from llm.identity import identity_for, model_card
from llm.model import LanguageModel, ModelConfig
from llm.tokenizer import REPO, REVISION

from .checkpoint import config_from_mapping, load_training_checkpoint

ARCHITECTURE = "ClubForCausalLM"
MODEL_TYPE = "club_llm"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
CONFIG_FIELDS = {field.name for field in fields(ModelConfig)}
BASE_0_RUN = "midtrain-100m-58k-b32-s1024"
V1_BASE_RUN = "midtrain-balanced-58k-b32-s1024"


def export_stage(checkpoint):
    run_dir = Path(checkpoint).parent
    config_path = run_dir / "config.json"
    run = read_json(config_path) if config_path.is_file() else {}
    stage = run.get("stage")
    if run_dir.name == "sft-v1" and Path(checkpoint).stem in {"epoch-1", "epoch-2"}:
        return f"sft-{Path(checkpoint).stem}"
    if run_dir.name == "dpo-pilot" and stage == "dpo":
        return "dpo-pilot"
    if stage == "distill" and run_dir.name == "distill-v1":
        return "distill-v1"
    if isinstance(stage, str) and stage:
        return stage
    if run_dir.name == V1_BASE_RUN:
        return "v1-base"
    if run_dir.name == BASE_0_RUN:
        return "base-0"
    if run.get("initialized_from") or run.get("init_from"):
        return run_dir.name
    return None



def export_huggingface(checkpoint, output, *, force=False):
    output = Path(output)
    prepare_output(output, force)
    trained = load_training_checkpoint(checkpoint)
    model = LanguageModel(trained.config)
    model.load_state_dict(trained.weights)
    save_file(export_weights(model), output / "model.safetensors")
    write_json(output / "config.json", huggingface_config(trained.config))
    write_json(output / "generation_config.json", generation_config(trained.config))
    copy_tokenizer(output)
    identity = identity_for(trained.config.name, model.parameter_count(), stage=export_stage(trained.path))
    write_json(output / "export.json", {
        "format": "huggingface",
        "step": trained.step,
        "source_checkpoint": trained.path.name,
        "tokenizer": {"repo": REPO, "revision": REVISION},
        **identity,
    })
    (output / "README.md").write_text(model_card(identity, trained.step))
    return output


def load_huggingface(path, *, backend=None):
    path = Path(path)
    config_data = read_json(path / "config.json")
    if config_data.get("model_type") != MODEL_TYPE:
        raise ValueError(f"Expected model_type {MODEL_TYPE!r} in {path / 'config.json'}")
    config = config_from_mapping({key: config_data[key] for key in CONFIG_FIELDS if key in config_data})
    if backend is not None:
        config = config_from_mapping({**asdict(config), "backend": backend})
    weights = load_file(path / "model.safetensors")
    model = LanguageModel(config)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    expected_missing = ["lm_head.weight"] if config.tie_embeddings else []
    if missing != expected_missing or unexpected:
        raise ValueError(f"Exported weights do not match the model: missing {missing}, unexpected {unexpected}")
    model.eval()
    metadata = read_json(path / "export.json") if (path / "export.json").is_file() else {}
    return model, config, metadata


def prepare_output(output, force):
    if output.exists() and any(output.iterdir()):
        if not force:
            raise FileExistsError(f"{output} already exists. Pass force=True to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


def export_weights(model):
    weights = {}
    for name, tensor in model.state_dict().items():
        if model.config.tie_embeddings and name == "lm_head.weight":
            continue
        weights[name] = tensor.detach().cpu().contiguous()
    return weights


def huggingface_config(config):
    payload = asdict(config)
    payload.update({
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        "torch_dtype": "float32",
        "tie_word_embeddings": config.tie_embeddings,
        "max_position_embeddings": config.max_seq_len,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 1,
    })
    return payload


def generation_config(config):
    return {
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 1,
        "max_length": config.max_seq_len,
    }


def copy_tokenizer(output):
    for name in TOKENIZER_FILES:
        source = hf_hub_download(REPO, name, revision=REVISION)
        shutil.copy2(source, output / name)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())
