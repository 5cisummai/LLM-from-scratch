import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from llm.export.huggingface import export_huggingface
from llm.model import LanguageModel, ModelConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs/model"


def mlx_available():
    try:
        import mlx.core as mx
        mx.eval(mx.array(1.0))
        return True
    except Exception:
        return False


@unittest.skipUnless(mlx_available(), "MLX needs a Metal device")
class MlxTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.manual_seed(42)
        self.config = replace(ModelConfig.from_yaml(CONFIGS / "tiny.yaml"), vocab_size=128)
        self.torch_model = LanguageModel(self.config).eval()
        checkpoint = self.root / "latest.pt"
        torch.save({
            "step": 3,
            "settings": {"model": asdict(self.config)},
            "model": self.torch_model.state_dict(),
        }, checkpoint)
        self.export = self.root / "hf"
        with patch("llm.export.huggingface.copy_tokenizer"):
            export_huggingface(checkpoint, self.export)

    def test_looped_export_and_cached_logits(self):
        import mlx.core as mx
        from llm.inference.mlx_load import load_mlx
        from llm.model import RecurrenceConfig

        ids = torch.randint(128, (1, 7))
        for share in (False, True):
            config = replace(self.config, recurrence=RecurrenceConfig(1, 2, 1, share_kv=share),
                             layer_pattern=("delta_net", "delta_net", "attention", "attention"))
            reference = LanguageModel(config).eval()
            path = self.root / f"loop-{share}.pt"
            torch.save({"step": 1, "settings": {"model": asdict(config)},
                        "model": reference.state_dict()}, path)
            output = self.root / f"export-{share}"
            with patch("llm.export.huggingface.copy_tokenizer"):
                export_huggingface(path, output)
            model, _, _ = load_mlx(output)
            tokens = mx.array(ids.numpy())
            with torch.no_grad():
                expected = reference(ids, num_iterations=5).logits.numpy()
            first, cache = model(tokens[:, :4], use_cache=True, num_iterations=5)
            rest, _ = model(tokens[:, 4:], cache=cache)
            actual = np.array(mx.concatenate((first, rest), axis=1))
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

    def test_mlx_logits_match_pytorch(self):
        from llm.inference.mlx_load import load_mlx

        model, config, metadata = load_mlx(self.export)
        self.assertEqual(config.vocab_size, 128)
        self.assertEqual(metadata["step"], 3)
        ids = torch.randint(128, (1, 7))
        with torch.inference_mode():
            expected = self.torch_model(ids).logits.numpy()
        import mlx.core as mx
        logits, _ = model(mx.array(ids.numpy()))
        mx.eval(logits)
        actual = np.array(logits)
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
        np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))

    def test_mlx_cache_matches_full_forward(self):
        from llm.inference.mlx_load import load_mlx
        import mlx.core as mx

        model, _, _ = load_mlx(self.export)
        ids = mx.array(np.random.default_rng(0).integers(0, 128, size=(1, 7), dtype=np.int32))
        full, _ = model(ids)
        prefix, cache = model(ids[:, :3], use_cache=True)
        rest, cache = model(ids[:, 3:], cache=cache)
        mx.eval(full, prefix, rest)
        np.testing.assert_allclose(np.array(prefix), np.array(full)[:, :3], rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(np.array(rest), np.array(full)[:, 3:], rtol=2e-4, atol=2e-4)
        self.assertEqual(cache.length, 7)

    def test_loglikelihood_scores_a_continuation(self):
        from llm.evaluation.score import loglikelihood
        from llm.inference.mlx_load import load_mlx

        class TinyTokenizer:
            bos_id = 0

            def encode(self, text, bos, eos):
                ids = [3 + (ord(char) % 100) for char in text] or [4]
                return [0] + ids if bos else ids

        model, _, _ = load_mlx(self.export)
        total, greedy, tokens = loglikelihood(model, TinyTokenizer(), "Hello", " world")
        self.assertGreaterEqual(tokens, 1)
        self.assertLess(total, 0)
        self.assertIsInstance(greedy, bool)

    def test_repetition_penalty_demotes_seen_tokens(self):
        import mlx.core as mx
        from llm.inference.generate import sample

        logits = mx.array([0.2, 1.0, 0.9])
        self.assertEqual(sample(logits, 0, 0, 1), 1)
        self.assertEqual(sample(logits, 0, 0, 1, token_ids=[1], repetition_penalty=2), 2)
