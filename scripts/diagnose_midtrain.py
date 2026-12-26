"""Read-only diagnostic for actual checkpoint/export pairs; tiny overfit uses disposable weights."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch
from llm.export.checkpoint import load_training_checkpoint
from llm.model import LanguageModel, ModelConfig


def compare(a,b):
    a,b=np.asarray(a),np.asarray(b)
    diff=np.abs(a-b)
    return {'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),'rmse':float(np.sqrt(np.mean(diff**2))), 'top1_match':float((a.argmax(-1)==b.argmax(-1)).mean())}


def parity(checkpoint, export):
    import mlx.core as mx
    from llm.inference.mlx_load import load_mlx
    trained=load_training_checkpoint(checkpoint)
    model=LanguageModel(replace(trained.config,backend='torch')).eval()
    model.load_state_dict(trained.weights)
    mx_model,_,metadata=load_mlx(export)
    assert metadata['step']==trained.step
    # Real tokenized prose, then deliberately alter future tokens.
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(Path(export)/'tokenizer.json'))
    prose='Once upon a time, a young traveler wandered through a quiet forest. She found an old stone bridge, and on the other side, a village hidden in the mist. The villagers gathered to tell stories by the fire.'
    toks=[0]+tokenizer.encode(prose,add_special_tokens=False).ids
    ids=torch.tensor([toks]); m=mx.array(ids.numpy())
    cut=12
    changed=ids.clone(); changed[:,cut:]=torch.randint(2,trained.config.vocab_size,changed[:,cut:].shape,generator=torch.Generator().manual_seed(9))
    with torch.inference_mode():
        full=model(ids).logits.numpy(); prefix=model(ids[:,:cut],use_cache=True); rest=model(ids[:,cut:-1],cache=prefix.cache); last=model(ids[:,-1:],cache=rest.cache)
        cached=torch.cat([prefix.logits,rest.logits,last.logits],1).numpy()
        alt=model(changed).logits.numpy()
        training=model(ids,ids); direct=float(torch.nn.functional.cross_entropy(training.logits[:,:-1].reshape(-1, trained.config.vocab_size),ids[:,1:].reshape(-1)))
        loss=float(training.loss)
    ml_full,_=mx_model(m); ml_prefix,cache=mx_model(m[:,:cut],use_cache=True); ml_rest,cache=mx_model(m[:,cut:-1],cache=cache); ml_last,cache=mx_model(m[:,-1:],cache=cache); ml_changed,_=mx_model(mx.array(changed.numpy()))
    mx.eval(ml_full,ml_prefix,ml_rest,ml_last,ml_changed)
    result={'step':trained.step,'tokens':len(toks),'training_forward_vs_unlabeled':compare(training.logits.numpy(),full),'shifted_loss_abs_error':abs(loss-direct),'pytorch_causal_future_change':compare(alt[:,:cut],full[:,:cut]),'pytorch_cached':compare(cached,full),'mlx_cached':compare(np.concatenate([np.array(ml_prefix),np.array(ml_rest),np.array(ml_last)],1),np.array(ml_full)),'mlx_causal_future_change':compare(np.array(ml_changed)[:,:cut],np.array(ml_full)[:,:cut]),'mlx_vs_pytorch':compare(np.array(ml_full),full)}
    print(json.dumps(result,indent=2),flush=True)
    return result


def overfit():
    torch.manual_seed(11)
    c=replace(ModelConfig.from_yaml(Path('configs/model/tiny.yaml')),vocab_size=128)
    m=LanguageModel(c); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    # Arbitrary mappings: no numeric pattern predicts the target from the subject.
    objects=torch.randperm(32)+64
    xs=torch.tensor([[0,i+2,40,int(o),1] for i,o in enumerate(objects)])
    def evaluate():
        with torch.no_grad():
            out=m(xs,xs); pred=m(xs[:,:3]).logits[:,-1].argmax(-1); return float(out.loss),int((pred==xs[:,3]).sum())
    initial=evaluate()
    for i in range(250):
        opt.zero_grad(); loss=m(xs,xs).loss; loss.backward(); opt.step()
        if i in (49,99,149,199,249):
            new=evaluate()
            if new[1]==len(xs) and new[0]<1.0: break
    print(json.dumps({'synthetic_examples':len(xs),'updates':i+1,'initial_loss':initial[0],'initial_retrieval':initial[1],'final_loss':new[0],'final_retrieval':new[1]},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint'); p.add_argument('--export'); p.add_argument('--overfit',action='store_true'); a=p.parse_args(); torch.set_num_threads(4)
    if a.overfit: overfit()
    else: parity(a.checkpoint,a.export)
