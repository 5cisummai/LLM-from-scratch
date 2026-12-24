"""Run from the repository root with python -m scripts.count_parameters."""
from pathlib import Path

import torch

from llm.model import LanguageModel, ModelConfig


if __name__ == "__main__":
    with torch.device("meta"):
        for path in sorted(Path("configs/model").glob("*.yaml")):
            model = LanguageModel(ModelConfig.from_yaml(path))
            print(f"{path.stem:>6}  {model.parameter_count():>14,}")
