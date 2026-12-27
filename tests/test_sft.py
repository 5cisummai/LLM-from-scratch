import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from scripts.train_sft import (LanguageModel, collate, encode, get_tokenizer, parser, train)
from llm.model import ModelConfig
from llm.export.checkpoint import load_training_checkpoint


def fixture(folder):
    tok = get_tokenizer()
    manifest = {}
    for split, count in [('train', 5), ('validation', 1)]:
        records = []
        for i in range(count):
            msgs = [{'role': 'user', 'content': f'{i}+1?'},
                    {'role': 'assistant', 'content': ('Answer: ' if i % 2 else '') + str(i+1)}]
            if i == 1:
                msgs.insert(0, {'role': 'system', 'content': 'Be brief.'})
            records.append({'messages': msgs})
        raw = ''.join(json.dumps(r) + '\n' for r in records).encode()
        (folder / f'{split}.jsonl').write_bytes(raw)
        examples = [encode(r['messages'], tok) for r in records]
        manifest[split] = dict(rows=count, sha256=hashlib.sha256(raw).hexdigest(),
                               tokens=sum(len(x) for x, _ in examples),
                               assistant_tokens=sum(n for _, n in examples))
    (folder / 'manifest.json').write_text(json.dumps(manifest))


class SFTTest(unittest.TestCase):
    def test_mask(self):
        tok = get_tokenizer()
        rows = [encode([{'role': 'user', 'content': 'Hello'},
                        {'role': 'assistant', 'content': a}], tok) for a in ['Hi', 'How are you?']]
        ids, labels = collate(rows, 'cpu')
        for i, (x, n) in enumerate(rows):
            self.assertEqual(labels[i, :len(x)-n].unique().tolist(), [-100])
            self.assertEqual(labels[i, len(x)-n:len(x)].tolist(), x[-n:].tolist())
            self.assertEqual(labels[i, len(x)-1].item(), tok.eos_id)
            self.assertTrue((labels[i, len(x):] == -100).all())

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder)
            config = ModelConfig.from_yaml('configs/model/tiny.yaml')
            model = LanguageModel(config)
            base = folder / 'base.pt'
            torch.save(dict(settings=dict(model=asdict(config)), step=99, model=model.state_dict()), base)

            def run(name, *flags):
                train(parser().parse_args(['--device', 'cpu', '--checkpoint', str(base),
                      '--data', tmp, '--batch-size', '2', '--grad-accum', '2',
                      '--run-dir', str(folder / name), *flags]))

            run('full')
            run('paused', '--stop-after', '1')
            with self.assertRaises(ValueError):
                run('paused', '--resume', '--seed', '43')
            run('paused', '--resume')
            result = load_training_checkpoint(folder / 'paused/latest.pt')
            reference = load_training_checkpoint(folder / 'full/latest.pt')
            self.assertEqual(result.step, 2)
            self.assertTrue((folder / 'paused/best.pt').exists())
            for name, param in model.named_parameters():
                self.assertTrue(torch.equal(reference.weights[name], result.weights[name]), name)
                self.assertFalse(torch.equal(param, result.weights[name]), name)
