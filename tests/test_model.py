import unittest
from importlib.util import find_spec
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from llm.model import LanguageModel, ModelConfig, MTPConfig
from llm.model.attention import GatedGQA
from llm.model.delta_net import GatedDeltaNet, delta_rule

CONFIGS = Path(__file__).resolve().parents[1] / "configs/model"


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        # Keep synthetic gradient tests small. Preset tests use the full vocabulary.
        self.config = replace(ModelConfig.from_yaml(CONFIGS / "tiny.yaml"), vocab_size=256)
        self.ids = torch.randint(256, (2, 9))

    def test_presets(self):
        with torch.device("meta"):
            for path in CONFIGS.glob("*.yaml"):
                model = LanguageModel(ModelConfig.from_yaml(path))
                self.assertEqual(model.config.vocab_size, 128_256)
                self.assertIs(model.embedding.weight, model.lm_head.weight)
                if path.stem == "3b":
                    self.assertEqual(model.parameter_count(), 3_239_987_528)
                    self.assertEqual(sum(isinstance(b.mixer, GatedDeltaNet) for b in model.layers), 21)
                    self.assertEqual(sum(isinstance(b.mixer, GatedGQA) for b in model.layers), 7)

    def test_delta_rule(self):
        # One scalar association. Write 2, decay to 1, then move halfway to 5.
        q = torch.ones(1, 2, 1, 1)
        v = torch.tensor([2., 5.]).view_as(q)
        beta = torch.tensor([1., 0.5]).view(1, 2, 1)
        y, memory = delta_rule(q, q, v, beta.log(), beta)
        torch.testing.assert_close(y.flatten(), torch.tensor([2., 3.]))
        self.assertEqual(memory.item(), 3.)

    @torch.no_grad()
    def test_causality_and_cache(self):
        alternate = replace(
            self.config, attention=replace(self.config.attention, position_encoding="none"),
            delta_net=replace(self.config.delta_net, position_encoding="rope", conv_kernel_size=1),
        )
        for cfg in (self.config, alternate):
            model = LanguageModel(cfg).eval()
            full = model(self.ids).logits
            prefix = model(self.ids[:, :3], use_cache=True)
            torch.testing.assert_close(prefix.logits, full[:, :3])
            middle = model(self.ids[:, 3:-1], cache=prefix.cache)
            last = model(self.ids[:, -1:], cache=middle.cache)
            self.assertEqual(last.cache.length, 9)
            torch.testing.assert_close(middle.logits, full[:, 3:-1])
            torch.testing.assert_close(last.logits, full[:, -1:])

    def test_mtp_loss_and_gradients(self):
        cfg = replace(self.config, mtp=MTPConfig(enabled=True), tie_embeddings=False)
        model = LanguageModel(cfg)
        self.assertIsNot(model.lm_head.weight, model.embedding.weight)
        labels = self.ids.clone()
        labels[:, 4] = -100
        result = model(self.ids, labels, return_mtp=True)
        main = F.cross_entropy(result.logits[:, :-1].transpose(1, 2), labels[:, 1:])
        draft = F.cross_entropy(result.mtp_logits[0][:, :-2].transpose(1, 2), labels[:, 2:])
        torch.testing.assert_close(result.loss, main + 0.1 * draft)
        result.loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertEqual(model(self.ids, torch.full_like(labels, -100)).loss.item(), 0)

    def test_attention_only_and_overfit(self):
        cfg = replace(self.config, layer_pattern=("attention",), delta_net=None, n_layers=1)
        model = LanguageModel(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        losses = []
        for _ in range(6):
            opt.zero_grad()
            loss = model(self.ids, self.ids).loss
            losses.append(loss.item())
            loss.backward()
            opt.step()
        self.assertLess(losses[-1], losses[0])

    def test_hybrid_bf16_training(self):
        model = LanguageModel(self.config)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        losses = []
        for _ in range(4):
            opt.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model(self.ids, self.ids).loss
            losses.append(loss.item())
            loss.backward()
            opt.step()
        self.assertLess(losses[-1], losses[0])

    def test_bad_config_and_length(self):
        with self.assertRaises(ValueError):
            replace(self.config, attention=replace(self.config.attention, n_kv_heads=3))
        with self.assertRaises(ValueError):
            replace(self.config, n_layers=5)
        with self.assertRaises(ValueError):
            LanguageModel(replace(self.config, max_seq_len=8))(self.ids)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "needs BF16 CUDA")
    @unittest.skipUnless(find_spec("fla"), "needs flash-linear-attention")
    def test_fla_parity(self):
        cfg = replace(self.config, delta_net=replace(self.config.delta_net, head_dim=64))
        reference = LanguageModel(cfg).cuda()
        fast = LanguageModel(replace(cfg, backend="fla")).cuda()
        fast.load_state_dict(reference.state_dict())
        ids = self.ids.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = reference(ids, ids)
            actual = fast(ids, ids)
        torch.testing.assert_close(actual.logits, expected.logits, atol=0.03, rtol=0.05)
        actual.loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in fast.parameters()))
