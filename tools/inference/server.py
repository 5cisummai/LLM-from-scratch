"""Serve a local text-generation playground for an exported MLX model."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.inference import generate as generate_text
from llm.inference import load_mlx
from llm.identity import FIRST_LIGHT_V1_BASE, FIRST_LIGHT_SFT_EPOCH_2
from llm.tokenizer import get_tokenizer

SFT_MODEL = ROOT / 'runs/sft-v1/epoch-2'
parser = argparse.ArgumentParser()
parser.add_argument('model', nargs='?', type=Path, default=ROOT / 'runs/midtrain-balanced-58k-b32-s1024/hf')
parser.add_argument('--port', type=int, default=8765)
args = parser.parse_args()
if not (args.model / 'config.json').is_file() or not (args.model / 'model.safetensors').is_file():
    parser.error(f'Exported model not found: {args.model}. Pass an export directory to override the default.')
print('Loading MLX model...', flush=True)
model, _, metadata = load_mlx(args.model)
step = metadata.get('step')
display_name = metadata.get('display_name', FIRST_LIGHT_V1_BASE['display_name'])
model_id = metadata.get('id', FIRST_LIGHT_V1_BASE['id'])
sft = args.model.resolve() == SFT_MODEL.resolve()
if sft:
    display_name = FIRST_LIGHT_SFT_EPOCH_2['display_name']
    model_id = FIRST_LIGHT_SFT_EPOCH_2['id']
chat = sft or metadata.get('stage') == 'distill-v1'
print('Loading tokenizer...', flush=True)
tokenizer = get_tokenizer()
html = (Path(__file__).parent / 'index.html').read_bytes()

def generate(data):
    prompt = data.get('prompt', '')
    if chat:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Enter a question or instruction.')
        prompt = f'User: {prompt.strip()}\nAssistant:\n'
    text, generated_tokens = generate_text(
        model, tokenizer, prompt,
        max_tokens=int(data.get('max_tokens', 64)),
        temperature=float(data.get('temperature', 0.8)),
        top_k=int(data.get('top_k', 50)),
        top_p=float(data.get('top_p', 0.95)),
        repetition_penalty=float(data.get('repetition_penalty', 1.1)),
    )
    if chat:
        text = text.removeprefix(prompt)
    return {'text': text, 'generated_tokens': generated_tokens, 'step': step, 'backend': 'mlx',
            'display_name': display_name, 'id': model_id}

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
            self.send(200, json.dumps({'step': step, 'backend': 'mlx', 'display_name': display_name, 'id': model_id}).encode(), 'application/json')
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

label = f'{display_name} step {step:,}' if isinstance(step, int) else display_name
print(f'MLX model {label}; listening on http://127.0.0.1:{args.port}', flush=True)
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
