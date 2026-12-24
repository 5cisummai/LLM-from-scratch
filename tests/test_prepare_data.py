import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from llm.data.prepare import budgets, build, clean
from scripts.prepare_data import token_count


class FakeTokenizer:
    eos_id = 1

    def encode(self, text, *, bos, eos):
        return [0] + [100_000] * 199_998 + [1]


class PreparationTests(unittest.TestCase):
    def test_limits_and_weights(self):
        config = yaml.safe_load(Path("configs/data/pretrain.yaml").read_text())
        self.assertEqual(list(budgets(config, token_count("1M")).values()),
                         [450000, 200000, 150000, 100000, 50000, 50000])
        for size in ("1.5B", "10B", "1000001"):
            self.assertEqual(sum(budgets(config, token_count(size)).values()), token_count(size))
        for bad in (999999, 10000000001):
            with self.assertRaises(ValueError):
                budgets(config, bad)

    def test_clean(self):
        self.assertIsNone(clean("short"))
        self.assertIsNone(clean("a" * 100 + "\x00"))
        self.assertEqual(clean("    hello\r\n" * 20), ("    hello\n" * 20).rstrip())

    @patch("llm.data.prepare.get_tokenizer", return_value=FakeTokenizer())
    def test_pipeline(self, _):
        config = {"web": {"weight": 1}, "code": {"weight": 1, "licenses": ["mit"]}}

        def rows(source, seed):
            if "licenses" in source:
                yield "excluded" * 20, {"license": "unknown"}
                yield "shared\n" * 20, {"license": "mit"}
                for i in range(3):
                    yield "code" * 40 + str(i), {"license": "mit"}
            else:
                yield "short", {}
                yield "shared\r\n" * 20, {}
                for i in range(2):
                    yield "web" * 40 + str(i), {}

        with tempfile.TemporaryDirectory() as tmp, patch("llm.data.prepare.documents", rows):
            output = Path(tmp) / "run"
            build(config, 1_000_000, output, shard_size=350_000)
            result = json.loads((output / "manifest.json").read_text())
            self.assertEqual(result["stats"]["code"]["duplicates"], 1)
            self.assertEqual(result["stats"]["code"]["license_skipped"], 1)
            self.assertEqual(result["stats"]["web"]["filtered"], 1)
            self.assertEqual([s["tokens"] for s in result["shards"]], [350000, 350000, 300000])
            data = b"".join((output / s["file"]).read_bytes() for s in result["shards"])
            self.assertEqual(len(data), 4_000_000)
            self.assertEqual(struct.unpack_from("<II", data), (0, 100000))
            self.assertEqual(struct.unpack_from("<I", data, -4), (1,))
