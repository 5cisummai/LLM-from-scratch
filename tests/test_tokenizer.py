import unittest
from pathlib import Path

import torch

from llm.model import LanguageModel, ModelConfig
from llm.tokenizer import get_tokenizer


class TokenizerTests(unittest.TestCase):
    def test_deepseek_v4(self):
        tokenizer = get_tokenizer()
        ids = tokenizer.encode("Hello, world!", bos=True, eos=True)
        self.assertEqual(ids, [0, 19923, 14, 2058, 3, 1])
        text = "π ≈ 3.14\n你好 👋"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text, bos=False, eos=False)), text)

    @torch.no_grad()
    def test_model_vocabulary(self):
        cfg = ModelConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs/model/tiny.yaml")
        tokenizer = get_tokenizer()
        ids = tokenizer.encode("Hello", bos=True, eos=True)
        ids.append(tokenizer.n_words - 1)
        output = LanguageModel(cfg)(torch.tensor([ids]))
        self.assertEqual(output.logits.shape, (1, len(ids), tokenizer.n_words))
