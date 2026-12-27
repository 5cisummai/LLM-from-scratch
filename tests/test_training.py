import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from llm.data.shards import TokenShards
from llm.tokenizer import REPO, REVISION
from llm.training.trainer import evaluate, learning_rate, restore, save_checkpoint, train
from scripts.train import parser


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        ids = np.arange(1000, dtype="<u4") % 120 + 2
        ids[::20], ids[19::20] = 0, 1
        self.ids = ids
        shards = []
        for i, chunk in enumerate(np.array_split(ids, 3)):
            name = f"{i}.bin"
            chunk.tofile(self.root / name)
            shards.append({"file": name, "tokens": len(chunk)})
        info = {"tokenizer": {"repo": REPO, "revision": REVISION}, "dtype": "<u4",
                "tokens": len(ids), "shards": shards}
        (self.root / "manifest.json").write_text(json.dumps(info))

    def test_shards_and_split(self):
        data = TokenShards(self.root, 8)
        self.assertEqual(data.split, 980)
        np.testing.assert_array_equal(data.read(330, 710), self.ids[330:710])
        for validation, lo, hi in [(False, 0, 980), (True, 980, 1000)]:
            with patch.object(data, "read", wraps=data.read) as read:
                batch = data.batch(16, torch.Generator(), "cpu", validation=validation)
                self.assertEqual(batch.shape, (16, 8))
                for call in read.call_args_list:
                    self.assertTrue(lo <= call.args[0] < call.args[1] <= hi)
        (self.root / "1.bin").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "shard size"):
            TokenShards(self.root, 8)

    def test_backend_change_resume_requires_opt_in(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        path = self.root / "checkpoint.pt"
        settings = {"device": "cpu", "model": {"backend": "torch", "width": 2}}
        save_checkpoint(path, 3, settings, model, optimizer, scaler)
        changed = {"device": "cpu", "model": {"backend": "fla", "width": 2}}
        with self.assertRaises(ValueError):
            restore(path, changed, model, optimizer, scaler)
        self.assertEqual(restore(path, changed, model, optimizer, scaler, True), 3)
        changed["model"]["width"] = 3
        with self.assertRaises(ValueError):
            restore(path, changed, model, optimizer, scaler, True)

    def test_validation_microbatches_match_full_batch(self):
        from dataclasses import replace
        from llm.model import LanguageModel, ModelConfig
        config = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128)
        model = LanguageModel(config)
        data = TokenShards(self.root, 8)
        args = parser().parse_args(["--batch-size", "4", "--eval-batches", "2", "--sample-tokens", "0", "--device", "cpu", "--precision", "fp32"])
        class Writer:
            def __init__(self): self.values = {}
            def add_scalar(self, key, value, step): self.values[key] = value
        full, micro = Writer(), Writer()
        evaluate(model, data, args, full, 1)
        args.eval_batch_size = 2
        from llm.training.trainer import validation_loss
        compiled_loss = torch.compile(validation_loss, backend="eager")
        evaluate(model, data, args, micro, 1, compiled_loss)
        self.assertAlmostEqual(full.values["val/loss"], micro.values["val/loss"], places=5)

    def test_schedule(self):
        rates = [learning_rate(i, 6, 2, 1.0) for i in range(1, 7)]
        self.assertEqual(rates[:2], [0.5, 1.0])
        self.assertAlmostEqual(rates[-1], 0.1)
        self.assertEqual(rates[1:], sorted(rates[1:], reverse=True))

    def run_training(self, name, *extra):
        args = parser().parse_args([
            "--run-dir", str(self.root / name), "--data", str(self.root),
            "--device", "cpu", "--steps", "4", "--warmup-steps", "2",
            "--seq-len", "8", "--batch-size", "1", "--grad-accum", "2",
            "--log-every", "1", "--sample-tokens", "0", "--eval-batches", "1", *extra])
        train(args)

    def test_looped_resume_and_validation(self):
        from dataclasses import replace
        from llm.model import ModelConfig, RecurrenceConfig

        small = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128,
                        layer_pattern=("delta_net", "delta_net", "attention", "attention"),
                        recurrence=RecurrenceConfig(1, 2, 1, share_kv=True))
        with patch("llm.training.trainer.ModelConfig.from_yaml", return_value=small), patch(
                "llm.training.trainer.VOCAB_SIZE", 128):
            self.run_training("loop", "--checkpoint-core", "--stop-after", "2")
            self.run_training("loop", "--checkpoint-core", "--resume")
            self.run_training("continuous")
        resumed = torch.load(self.root / "loop/latest.pt", weights_only=True)
        continuous = torch.load(self.root / "continuous/latest.pt", weights_only=True)
        for key, value in resumed["model"].items():
            torch.testing.assert_close(value, continuous["model"][key], rtol=0, atol=0)
        events = EventAccumulator(str(self.root / "loop/events")).Reload()
        for i in range(1, 6):
            self.assertEqual(events.Scalars(f"val/loss_iterations_{i}")[-1].step, 4)

    def test_compile_checkpoint_resume(self):
        from dataclasses import replace
        from llm.model import ModelConfig
        small = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128)
        real_compile = torch.compile
        with patch("llm.training.trainer.ModelConfig.from_yaml", return_value=small), \
                patch("llm.training.trainer.VOCAB_SIZE", 128), \
                patch("llm.training.trainer.torch.compile",
                      side_effect=lambda model: real_compile(model, backend="eager")):
            self.run_training("compiled", "--compile", "--stop-after", "2")
            self.run_training("compiled", "--resume")
        checkpoint = torch.load(self.root / "compiled/latest.pt", weights_only=True)
        self.assertEqual(checkpoint["step"], 4)
        self.assertIn("embedding.weight", checkpoint["model"])

    def test_extend_and_resume_extended_schedule(self):
        from dataclasses import replace
        from llm.model import ModelConfig
        small = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128)
        with patch("llm.training.trainer.ModelConfig.from_yaml", return_value=small), \
                patch("llm.training.trainer.VOCAB_SIZE", 128):
            self.run_training("extended")
            before = torch.load(self.root / "extended/latest.pt", weights_only=True)
            self.run_training("extended", "--resume", "--extend", "--steps", "7", "--stop-after", "6")
            mid = torch.load(self.root / "extended/latest.pt", weights_only=True)
            self.assertEqual(mid["schedule"]["start_step"], 4)
            self.assertEqual(mid["schedule"]["start_lr"], before["optimizer"]["param_groups"][0]["lr"])
            self.run_training("extended", "--resume", "--steps", "7")
            final = torch.load(self.root / "extended/latest.pt", weights_only=True)
            self.assertEqual(final["step"], 7)
            self.assertEqual(final["schedule"], mid["schedule"])
            self.assertAlmostEqual(final["optimizer"]["param_groups"][0]["lr"], 0.0001)

    def test_change_batch_and_token_accounting(self):
        from dataclasses import replace
        from llm.model import ModelConfig
        small = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128)
        with patch("llm.training.trainer.ModelConfig.from_yaml", return_value=small), \
                patch("llm.training.trainer.VOCAB_SIZE", 128):
            self.run_training("batch", "--stop-after", "2")
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                self.run_training("batch", "--resume", "--batch-size", "2")
            self.run_training("batch", "--resume", "--allow-batch-change", "--batch-size", "2", "--stop-after", "3")
            state = torch.load(self.root / "batch/latest.pt", weights_only=True)
            self.assertEqual(state["tokens_seen"], 64)
            self.run_training("batch", "--resume", "--batch-size", "2")
        state = torch.load(self.root / "batch/latest.pt", weights_only=True)
        self.assertEqual(state["tokens_seen"], 96)
        events = EventAccumulator(str(self.root / "batch/events")).Reload()
        self.assertEqual(max(events.Scalars("train/tokens"), key=lambda e: e.step).value, 96)

    def test_sequence_change_preserves_split_and_tokens(self):
        from dataclasses import replace
        from llm.model import ModelConfig
        small = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128)
        with patch("llm.training.trainer.ModelConfig.from_yaml", return_value=small), \
                patch("llm.training.trainer.VOCAB_SIZE", 128):
            self.run_training("longer", "--stop-after", "2")
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                self.run_training("longer", "--resume", "--seq-len", "12")
            with self.assertRaisesRegex(ValueError, "split is too small"):
                self.run_training("longer", "--resume", "--allow-seq-len-change", "--seq-len", "21")
            self.run_training("longer", "--resume", "--allow-seq-len-change", "--seq-len", "12", "--stop-after", "3")
            state = torch.load(self.root / "longer/latest.pt", weights_only=True)
            self.assertEqual(state["tokens_seen"], 56)
            self.assertEqual(state["settings"]["split"], 980)
            self.run_training("longer", "--resume", "--seq-len", "12")
        state = torch.load(self.root / "longer/latest.pt", weights_only=True)
        self.assertEqual(state["tokens_seen"], 80)

    def test_resume_and_events(self):
        # Keep this offline and avoid writing full-size optimizer states in tests.
        from dataclasses import replace
        from llm.model import ModelConfig
        small = replace(ModelConfig.from_yaml("configs/model/tiny.yaml"), vocab_size=128)
        with patch("llm.training.trainer.ModelConfig.from_yaml", return_value=small), \
                patch("llm.training.trainer.VOCAB_SIZE", 128):
            self.run_training("full")
            self.run_training("split", "--stop-after", "2")
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                self.run_training("split", "--resume", "--lr", "0.2")
            self.run_training("split", "--resume")
        full, resumed = [torch.load(self.root / name / "latest.pt", weights_only=True)
                         for name in ("full", "split")]
        for key in ("model", "optimizer", "rng"):
            torch.testing.assert_close(full[key], resumed[key], atol=0, rtol=0)
        events = EventAccumulator(str(self.root / "split/events")).Reload()
        self.assertEqual(sorted(e.step for e in events.Scalars("train/loss")), [1, 2, 3, 4])
        self.assertEqual(max(events.Scalars("train/tokens"), key=lambda e: e.step).value, 64)
        self.assertGreater(max(events.Scalars("val/perplexity"), key=lambda e: e.step).value, 1)
