import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np
import torch

from llm.model import LanguageModel, ModelConfig
from llm.tokenizer import REPO, REVISION
from llm.training.trainer import initialize_weights, train
from scripts.train import parser


class InitTests(unittest.TestCase):
    def test_weights_only_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root/'data'; data.mkdir()
            ids = np.tile(np.array([0]+list(range(2,20))+[1], dtype='<u4'), 100)
            ids.tofile(data/'tokens.bin')
            (data/'manifest.json').write_text(json.dumps(dict(dtype='<u4',tokens=len(ids),
                tokenizer=dict(repo=REPO,revision=REVISION),shards=[dict(file='tokens.bin',tokens=len(ids))])))
            small = replace(ModelConfig.from_yaml('configs/model/tiny.yaml'), vocab_size=128)
            original = LanguageModel(small)
            ckpt = root/'base.pt'
            torch.save(dict(step=60000, settings=dict(model=asdict(small),manifest='original'),
                            model=original.state_dict(), optimizer='must not load', rng='must not load'), ckpt)
            fresh = LanguageModel(small)
            meta = initialize_weights(ckpt, dict(model=asdict(small)), fresh)
            self.assertEqual(meta['step'],60000)
            for key, value in original.state_dict().items():
                torch.testing.assert_close(value, fresh.state_dict()[key], atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError,'same model'):
                initialize_weights(ckpt,dict(model=dict(asdict(small),d_model=999)),fresh)
            def run(*args):
                base = ['--data',str(data),'--run-dir',str(root/'run'),'--steps','2','--seq-len','8',
                        '--device','cpu','--sample-tokens','0','--eval-batches','1','--batch-size','1',*args]
                train(parser().parse_args(base))
            with patch('llm.training.trainer.ModelConfig.from_yaml', return_value=small), patch('llm.training.trainer.VOCAB_SIZE',128):
                run('--init-from',str(ckpt),'--stop-after','1')
                state = torch.load(root/'run/latest.pt',weights_only=True)
                self.assertEqual(state['step'],1)
                self.assertEqual(state['tokens_seen'],8)
                self.assertIsNone(state['schedule'])
                self.assertEqual(json.loads((root/'run/config.json').read_text())['initialized_from']['step'],60000)
                run('--resume')
                state = torch.load(root/'run/latest.pt',weights_only=True)
                self.assertEqual(state['step'],2)
                self.assertEqual(state['tokens_seen'],16)
                self.assertEqual(torch.load(ckpt,weights_only=True)['step'],60000)

    def test_flags_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            parser().parse_args(['--resume','--init-from','base.pt'])
