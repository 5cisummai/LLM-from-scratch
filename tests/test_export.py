import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from llm.export.checkpoint import load_training_checkpoint
from llm.export.gguf import export_gguf
from llm.export.huggingface import export_huggingface, load_huggingface
from llm.model import LanguageModel, ModelConfig
from scripts.export import default_output, parser

CONFIGS = Path(__file__).resolve().parents[1] / "configs/model"


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.manual_seed(42)
        self.config = replace(ModelConfig.from_yaml(CONFIGS / "tiny.yaml"), vocab_size=128)
        self.model = LanguageModel(self.config)
        self.checkpoint = self.root / "latest.pt"
        torch.save({
            "step": 7,
            "settings": {"model": asdict(self.config)},
            "model": self.model.state_dict(),
        }, self.checkpoint)

    def test_load_training_checkpoint(self):
        trained = load_training_checkpoint(self.checkpoint)
        self.assertEqual(trained.step, 7)
        self.assertEqual(trained.config, self.config)
        self.assertIn("embedding.weight", trained.weights)

    def test_huggingface_round_trip_matches_logits(self):
        output = self.root / "hf"
        with patch("llm.export.huggingface.copy_tokenizer"):
            export_huggingface(self.checkpoint, output)
        self.assertTrue((output / "model.safetensors").is_file())
        self.assertTrue((output / "config.json").is_file())
        loaded, config, metadata = load_huggingface(output, backend="torch")
        self.assertEqual(config.vocab_size, 128)
        self.assertEqual(metadata["step"], 7)
        self.assertEqual(metadata["id"], "hybrid-tiny")
        self.assertTrue((output / "README.md").is_file())
        self.assertNotIn("lm_head.weight", load_file(output / "model.safetensors"))
        self.assertIs(loaded.embedding.weight, loaded.lm_head.weight)
        ids = torch.randint(128, (1, 6))
        with torch.inference_mode():
            expected = self.model(ids).logits
            actual = loaded(ids).logits
        torch.testing.assert_close(actual, expected)

    def test_existing_output_requires_force(self):
        output = self.root / "hf"
        output.mkdir()
        (output / "keep.txt").write_text("old")
        with patch("llm.export.huggingface.copy_tokenizer"):
            with self.assertRaises(FileExistsError):
                export_huggingface(self.checkpoint, output)
            export_huggingface(self.checkpoint, output, force=True)
        self.assertTrue((output / "config.json").is_file())
        self.assertFalse((output / "keep.txt").exists())

    def test_gguf_export_is_unavailable(self):
        with self.assertRaisesRegex(NotImplementedError, "DeltaNet"):
            export_gguf(self.checkpoint, self.root / "gguf")

    def test_cli_defaults(self):
        args = parser().parse_args([str(self.checkpoint)])
        self.assertEqual(args.format, "hf")
        self.assertEqual(default_output(self.checkpoint, "hf"), self.root / "hf")


if __name__ == "__main__":
    unittest.main()
