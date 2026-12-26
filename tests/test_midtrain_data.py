import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from llm.data.midtrain import plan, build_midtrain
from llm.data.shards import TokenShards
from llm.tokenizer import REPO, REVISION
from scripts.prepare_midtrain import prepare


class FakeTokenizer:
    def decode(self, ids):
        return "test prose sample"

    def encode(self, text, *, bos, eos):
        i = int(text.rsplit(' ', 1)[-1])
        return [0] + [i] * 9998 + [1]


def fake_documents(source, seed):
    if 'licenses' in source:
        yield 'excluded '*20+'9999', {'license': 'no'}
    # Distinct fake documents independent of stream position.
    for i in itertools.count(source['start']):
        yield 'text '*25+str(i), {'license': 'mit'} if 'licenses' in source else {}


class MidtrainTests(unittest.TestCase):
    def test_default_plan(self):
        c = yaml.safe_load(Path('configs/data/midtrain.yaml').read_text())
        train, validation = plan(c, 100_000_000)
        self.assertEqual(sum(train.values()), 98_000_000)
        self.assertEqual(train['replay'], 14_700_000)
        self.assertEqual(sum(validation.values()), 2_000_000)
        self.assertNotIn('replay', validation)

    def test_pipeline(self):
        config = {'web': {'weight': 60, 'start': 2},
                  'code': {'weight': 25, 'start': 1000, 'licenses': ['mit']},
                  'replay': {'weight': 15, 'kind': 'original_train'}}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            original = root/'original'; original.mkdir()
            ids = np.concatenate([np.array([0]+[i]*9998+[1], dtype='<u4') for i in range(2, 52)])
            ids[:123456].tofile(original/'a.bin'); ids[123456:].tofile(original/'b.bin')
            manifest = {'dtype':'<u4','tokenizer':{'repo': REPO, 'revision': REVISION},
                        'tokens':len(ids), 'shards':[{'file':'a.bin','tokens':123456},
                        {'file':'b.bin','tokens':len(ids)-123456}]}
            raw = json.dumps(manifest).encode(); (original/'manifest.json').write_bytes(raw)
            chk = root/'base.pt'
            torch.save({'settings':{'split':480000,'manifest':hashlib.sha256(raw).hexdigest(),'seq_len':512}}, chk)
            with patch('llm.data.midtrain.documents', fake_documents), patch('llm.data.midtrain.get_tokenizer', return_value=FakeTokenizer()):
                a = root/'mid'; data = prepare(config, 1_000_000, a, original, chk)
                b = root/'mid2'; data2 = prepare(config, 1_000_000, b, original, chk)
                self.assertEqual(data, data2)
                self.assertEqual((a/'manifest.json').read_bytes(), (b/'manifest.json').read_bytes())
                for shard in data['shards']:
                    self.assertEqual((a/shard['file']).read_bytes(), (b/shard['file']).read_bytes())
                ts = TokenShards(a, 512)
                self.assertEqual(ts.split, 980000)
                self.assertEqual(ts.size, 1000000)
                self.assertGreater(data['stats']['train']['web']['duplicates'], 0)
                self.assertEqual(data['stats']['train']['code']['license_skipped'], 1)
                for line in (a/'replay.jsonl').read_text().splitlines():
                    row = json.loads(line)
                    self.assertLessEqual(row['stop'], 480000)
                    self.assertLessEqual(row['offset']+row['tokens'], ts.split)
                val = ts.read(ts.split, ts.size)
                self.assertTrue(np.all(np.isin(val, [0,1]) | (val>=52)))
                from scripts.verify_midtrain_data import verify
                with patch("scripts.verify_midtrain_data.get_tokenizer", return_value=FakeTokenizer()):
                    # Synthetic checkpoint for independent QA.
                    original_state = torch.load(chk, weights_only=True)
                    original_state["step"] = 60000
                    torch.save(original_state, chk)
                    result = verify(a, original, chk, samples=5)
                    self.assertEqual(result["replay_tokens"],147000)
                    self.assertEqual(result["base_step"],60000)
                with self.assertRaises(FileExistsError):
                    prepare(config, 1_000_000, a, original, chk)
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    build_midtrain(config, 1_000_000, root/'bad', original, 480000, 'wrong')
