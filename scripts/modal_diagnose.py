"""Short, read-only GPU parity check on the actual First Light base weights."""
import modal
from scripts.modal_train import image, volume
app=modal.App('first-light-fla-parity')

@app.function(image=image,gpu='L40S',cpu=2,memory=8192,timeout=420,volumes={'/storage':volume})
def diagnose():
    import sys,os,json,torch
    from dataclasses import replace
    os.chdir('/root/project');sys.path.insert(0,'/root/project')
    from llm.export.checkpoint import config_from_mapping
    from llm.model import LanguageModel
    from llm.model.rope import Rotary
    # Use mmap: only model tensors are read, no optimizer allocation on GPU.
    state=torch.load('/storage/runs/100m-1b-42k/checkpoint-58000.pt',map_location='cpu',weights_only=True,mmap=True)
    cfg=config_from_mapping(state['settings']['model'])
    ref=LanguageModel(replace(cfg,backend='torch')).cuda().eval();ref.load_state_dict(state['model'])
    fla=LanguageModel(replace(cfg,backend='fla')).cuda().eval();fla.load_state_dict(state['model']);del state
    def compare(a,b):
        a,b=a.float(),b.float();d=(a-b).abs()
        return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'rmse':float((d.square().mean()).sqrt()),'top1_match':float((a.argmax(-1)==b.argmax(-1)).float().mean())}
    torch.manual_seed(11); ids=torch.randint(2,cfg.vocab_size,(1,64),device='cuda');ids[:,0]=0
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        a=ref(ids).logits;b=fla(ids).logits
        p=fla(ids[:,:31],use_cache=True);r=fla(ids[:,31:-1],cache=p.cache);last=fla(ids[:,-1:],cache=r.cache)
        changed=ids.clone();changed[:,32:]=torch.randint(2,cfg.vocab_size,(1,32),device='cuda')
        changed_logits=fla(changed).logits
        labeled=fla(ids,ids)
        direct=torch.nn.functional.cross_entropy(labeled.logits[:,:-1].float().reshape(-1,cfg.vocab_size),ids[:,1:].reshape(-1))
        out={'step':58000,'short_fla_vs_reference':compare(a,b),'fla_cache':compare(b,torch.cat([p.logits,r.logits,last.logits],1)),'fla_causality':compare(b[:,:32],changed_logits[:,:32]),'fla_labeled_vs_unlabeled':compare(labeled.logits,b),'shifted_loss_abs_error':float((labeled.loss-direct).abs())}
        print('SHORT PARITY',json.dumps(out),flush=True)
        # Exercise positional offsets above the original 512-token context.
        long_ids=torch.randint(2,cfg.vocab_size,(1,1024),device='cuda');long_ids[:,0]=0
        full=fla(long_ids).logits[:,[0,511,512,513,767,1023]].contiguous()
        prefix=fla(long_ids[:,:513],use_cache=True); tail=fla(long_ids[:,513:],cache=prefix.cache)
        subset=torch.cat([prefix.logits[:,[0,511,512]],tail.logits[:,[0,254,510]]],1)
        print('LONG CACHE',json.dumps(compare(full,subset)),flush=True)
        q=torch.randn(1,1024,12,64,device='cuda'); k=q[:,:,:3]; rope=Rotary(64,cfg.rope_theta)
        q1,k1=rope(q,k,0); q2,k2=rope(q[:,513:],k[:,513:],513)
        print('ROPE OFFSET',float((q1[:,513:]-q2).abs().max()),float((k1[:,513:]-k2).abs().max()),flush=True)
    # Compile/eager comparison with actual labeled training path; no optimizer or state updates.
    fla.train(); torch._dynamo.reset(); compiled=torch.compile(fla)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        e=fla(ids,ids);c=compiled(ids,ids);print('COMPILED',json.dumps(compare(e.logits,c.logits)), 'LOSS ABS ERROR',float((e.loss-c.loss).abs()),flush=True)

@app.local_entrypoint()
def main(): diagnose.remote()
