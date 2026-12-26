"""CPU-only preparation of the midtraining mix on the existing Modal volume."""
from pathlib import Path
import modal

from scripts.modal_train import image, volume

app = modal.App('club-llm-midtrain-data')


@app.function(image=image, volumes={'/storage': volume}, timeout=86400, cpu=4, memory=8192)
def prepare_data(tokens: str, original_data: str, checkpoint: str, seed: int, mix: str = "midtrain"):
    import os
    import sys
    import yaml
    os.chdir('/root/project')
    sys.path.insert(0, '/root/project')
    from scripts.prepare_data import token_count
    from scripts.prepare_midtrain import prepare
    count = token_count(tokens)
    if mix not in {'midtrain', 'midtrain-balanced'}:
        raise ValueError('Unknown midtraining mix')
    config = yaml.safe_load(Path(f'configs/data/{mix}.yaml').read_text())
    output = Path(f'/storage/data/{mix}-{count}-seed{seed}')
    prepare(config, count, output, Path(original_data), Path(checkpoint), seed)
    volume.commit()
    return str(output)


@app.local_entrypoint()
def main(tokens: str = '100M', original_data: str = '/storage/data/1000000000',
         checkpoint: str = '/storage/runs/100m-1b-42k/latest.pt', seed: int = 2718,
         hf_secret: str = '', mix: str = 'midtrain'):
    secrets = [modal.Secret.from_name(hf_secret, required_keys=['HF_TOKEN'])] if hf_secret else []
    print(prepare_data.with_options(secrets=secrets).remote(tokens, original_data, checkpoint, seed, mix))


@app.function(image=image, volumes={'/storage': volume}, timeout=1800, cpu=2, memory=4096)
def verify_data(data_path: str, original_data: str, checkpoint: str):
    import os
    import sys
    os.chdir('/root/project')
    sys.path.insert(0, '/root/project')
    from scripts.verify_midtrain_data import verify
    return verify(data_path, original_data, checkpoint)


@app.local_entrypoint()
def verify(data_path: str = '/storage/data/midtrain-100000000-seed2718',
           original_data: str = '/storage/data/1000000000',
           checkpoint: str = '/storage/runs/100m-1b-42k/latest.pt'):
    import json
    print(json.dumps(verify_data.remote(data_path, original_data, checkpoint), indent=2))


@app.function(image=image, volumes={'/storage': volume}, timeout=600, cpu=1, memory=2048)
def verify_checkpoint_file(path: str):
    import hashlib
    import torch
    p = Path(path)
    with p.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    state = torch.load(p, map_location='cpu', weights_only=True, mmap=True)
    return dict(step=state['step'], size=p.stat().st_size, sha256=digest,
                manifest=state['settings']['manifest'], split=state['settings']['split'],
                tokens_seen=state.get('tokens_seen'))


@app.local_entrypoint()
def verify_checkpoint(path: str = '/storage/runs/100m-1b-42k/checkpoint-58000.pt'):
    import json
    print(json.dumps(verify_checkpoint_file.remote(path), indent=2))
