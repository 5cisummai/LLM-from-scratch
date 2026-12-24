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
from llm.training.trainer import learning_rate, restore, save_checkpoint, train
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
        self.assertEqual([e.step for e in events.Scalars("train/loss")], [1, 2, 3, 4])
        self.assertEqual(events.Scalars("train/tokens")[-1].value, 64)
        self.assertGreater(events.Scalars("val/perplexity")[-1].value, 1)
