import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch

from llm.export.checkpoint import config_from_mapping
from llm.model import LanguageModel, ModelConfig, RecurrenceConfig
from llm.model.cache import AttentionState
from llm.model.recurrence import EFFORTS

CONFIGS = Path(__file__).resolve().parents[1] / "configs/model"


class RecurrenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.ids = torch.randint(64, (1, 7))
        self.config = replace(ModelConfig.from_yaml(CONFIGS / "tiny.yaml"), vocab_size=64,
                              layer_pattern=("delta_net", "delta_net", "attention", "attention"),
                              recurrence=RecurrenceConfig(1, 2, 1))

    def test_presets(self):
        with torch.device("meta"):
            for name, size, unit in (("300m", 299129896, 4), ("2b", 2132482432, 8)):
                cfg = ModelConfig.from_yaml(CONFIGS / f"{name}-looped.yaml")
                self.assertEqual(config_from_mapping(asdict(cfg)), cfg)
                self.assertEqual(LanguageModel(cfg).parameter_count(), size)
                self.assertEqual(cfg.effective_layers(), unit * 4)
                for i in range(1, 6):
                    self.assertEqual(cfg.effective_layers(i), unit * (i + 1))
        self.assertEqual(EFFORTS, dict(instant=1, minimal=1, low=2, medium=3, high=4, max=5))

    @torch.no_grad()
    def test_temporal_cache(self):
        for shared in (False, True):
            r = replace(self.config.recurrence, share_kv=shared)
            model = LanguageModel(replace(self.config, recurrence=r)).eval()
            for i in range(1, 6):
                full = model(self.ids, num_iterations=i).logits
                first = model(self.ids[:, :3], use_cache=True, num_iterations=i)
                middle = model(self.ids[:, 3:6], cache=first.cache)
                last = model(self.ids[:, 6:], cache=middle.cache)
                torch.testing.assert_close(torch.cat([first.logits, middle.logits, last.logits], 1), full)
                kv = [s for s in last.cache.layers if isinstance(s, AttentionState)]
                self.assertEqual(len(kv), 2 if shared else i + 1)
                self.assertEqual(len(last.cache.layers) - len(kv), i + 1)
                self.assertTrue(all(s.keys.size(2) == 7 for s in kv))
            with self.assertRaises(ValueError):
                model(self.ids, cache=last.cache, num_iterations=1)
            for invalid in (0, 6, True):
                with self.assertRaises(ValueError):
                    model(self.ids, num_iterations=invalid)

    def test_checkpoint_gradients(self):
        r = replace(self.config.recurrence, share_kv=True)
        model = LanguageModel(replace(self.config, recurrence=r))
        model(self.ids, labels=self.ids).loss.backward()
        expected = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        model(self.ids, labels=self.ids, checkpoint_core=True).loss.backward()
        for p, grad in zip(model.parameters(), expected):
            torch.testing.assert_close(p.grad, grad)
