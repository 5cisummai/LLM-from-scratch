"""Serve a local text-generation playground for a trusted training checkpoint."""
import argparse
import json
import math
import sys
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from llm.model import LanguageModel, ModelConfig
from llm.model.config import AttentionConfig, DeltaConfig, MTPConfig
from llm.tokenizer import get_tokenizer

parser = argparse.ArgumentParser()
parser.add_argument('checkpoint', nargs='?', type=Path, default=ROOT / 'runs/100m-1b-42k/latest.pt')
parser.add_argument('--port', type=int, default=8765)
args = parser.parse_args()
if not args.checkpoint.is_file():
    parser.error(f'Checkpoint not found: {args.checkpoint}. Pass a checkpoint path to override the default.')
print('Loading checkpoint...', flush=True)
state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
c = dict(state['settings']['model'])
c['backend'] = 'torch'  # FLA is CUDA-only; the reference backend runs on the Mac.
c['layer_pattern'] = tuple(c['layer_pattern'])
for key, typ in [('attention', AttentionConfig), ('delta_net', DeltaConfig), ('mtp', MTPConfig)]:
    if c.get(key) is not None:
        c[key] = typ(**c[key])
config = ModelConfig(**c)
model = LanguageModel(config)
model.load_state_dict(state['model'])
model.eval()
step = state['step']
del state
print('Loading tokenizer...', flush=True)
tokenizer = get_tokenizer()
html = (Path(__file__).parent / 'index.html').read_bytes()

@torch.inference_mode()
def generate(data):
    prompt = data.get('prompt', '')
    if not isinstance(prompt, str) or len(prompt) > 20000:
        raise ValueError('Prompt must be text with at most 20,000 characters.')
    length = int(data.get('max_tokens', 64))
    temp = float(data.get('temperature', 0.8))
    top_k = int(data.get('top_k', 50))
    top_p = float(data.get('top_p', 0.95))
    if not (1 <= length <= 256 and math.isfinite(temp) and 0 <= temp <= 2 and 0 <= top_k <= config.vocab_size and math.isfinite(top_p) and 0 < top_p <= 1):
        raise ValueError('Invalid sampling settings.')
    ids = tokenizer.encode(prompt, bos=True, eos=False)
    if len(ids) + length > config.max_seq_len:
        raise ValueError('Prompt plus requested output exceeds the model context limit.')
    original = len(ids)
    x = torch.tensor([ids])
    cache = None
    for _ in range(length):
        output = model(x, cache=cache, use_cache=True)
        cache = output.cache
        logits = output.logits[0, -1].float()
        if temp == 0:
            token = logits.argmax().item()
        else:
            logits = logits / temp
            if top_k:
                threshold = torch.topk(logits, top_k).values[-1]
                logits[logits < threshold] = -torch.inf
            if top_p < 1:
                sorted_logits, indices = torch.sort(logits, descending=True)
                cumulative = sorted_logits.softmax(-1).cumsum(-1)
                remove = cumulative - sorted_logits.softmax(-1) >= top_p
                logits[indices[remove]] = -torch.inf
            token = torch.multinomial(logits.softmax(-1), 1).item()
        if token == tokenizer.eos_id:
            break
        ids.append(token)
        x = torch.tensor([[token]])
    return {'text': tokenizer.decode(ids[1:]), 'generated_tokens': len(ids)-original, 'step': step}

class Handler(BaseHTTPRequestHandler):
    def send(self, status, content, kind):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)
    def do_GET(self):
        if self.path == '/':
            self.send(200, html, 'text/html; charset=utf-8')
        elif self.path == '/status':
            self.send(200, json.dumps({'step': step}).encode(), 'application/json')
        else:
            self.send(404, b'Not found', 'text/plain')
    def do_POST(self):
        origin = self.headers.get('Origin', '')
        if self.path != '/generate' or origin not in (f'http://127.0.0.1:{args.port}', f'http://localhost:{args.port}'):
            self.send(403, b'Forbidden', 'text/plain')
            return
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 50000:
                raise ValueError('Invalid request size.')
            result = generate(json.loads(self.rfile.read(size)))
            self.send(200, json.dumps(result).encode(), 'application/json')
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send(400, json.dumps({'error': str(exc)}).encode(), 'application/json')

print(f'Checkpoint step {step:,}; listening on http://127.0.0.1:{args.port}', flush=True)
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
