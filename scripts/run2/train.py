"""PyTorch BF16 training, full-length memory probe, durable epoch checkpoints."""
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

from .common import *
from .prepare import tokenizer


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False


def model_for(root,mode,checkpoint=None):
    import torch
    from transformers import AutoModelForCausalLM
    cfg=read(Path(root)/'config.json')['parameters'];seed_all(cfg['SEED'])
    source=checkpoint/'model' if checkpoint and mode=='full' else Path(root)/'base'
    model=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,trust_remote_code=False,
           torch_dtype=torch.float32 if mode=='full' else torch.bfloat16,attn_implementation='sdpa')
    if mode=='lora':
        from peft import LoraConfig,get_peft_model,PeftModel
        if checkpoint:
            model=PeftModel.from_pretrained(model,checkpoint/'model',is_trainable=True,autocast_adapter_dtype=True)
        else:
            # PEFT all-linear covers every decoder linear layer (attention + MLP).
            # It excludes the tied output head; alpha/r=2 and dropout=.05 are declared assumptions.
            model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=64,lora_alpha=128,lora_dropout=.05,
                                  target_modules='all-linear',bias='none'))
        names=[n for n,p in model.named_parameters() if p.requires_grad]
        for suffix in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):
            require(any(suffix in n for n in names),'Missing all-linear LoRA target '+suffix)
    model.to('cuda');model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if mode=='lora':model.enable_input_require_grads()
    return model


def causal_loss(model,ids,labels,chunk=128):
    """Exact assistant token mean; checkpoint vocabulary projection to bound memory."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    base=model.get_base_model() if hasattr(model,'peft_config') else model
    hidden=base.model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
    targets=labels[:,1:];count=(targets!=-100).sum()
    require(int(count)>0,'No supervised targets')
    head=base.get_output_embeddings()
    def part(h,t):return F.cross_entropy(head(h).float().reshape(-1,base.config.vocab_size),t.reshape(-1),ignore_index=-100,reduction='sum')
    loss=hidden.new_zeros((),dtype=torch.float32)
    for start in range(0,targets.shape[1],chunk):
        h=hidden[:,start:start+chunk];t=targets[:,start:start+chunk]
        loss=loss+(checkpoint(part,h,t,use_reentrant=False) if torch.is_grad_enabled() else part(h,t))
    return loss/count


def optimizer_for(model,mode):
    import torch
    # 1e-4 is an explicitly chosen LoRA rate, not S1's full-model LR; no test tuning.
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5 if mode=='full' else 1e-4,
                            betas=(.9,.95),eps=1e-8,weight_decay=1e-4,foreach=False)


def fit_probe(root,mode):
    """Disposable longest-sequence forward/backward AND optimizer allocation."""
    import torch
    root=Path(root);assert_identity(root);rows=read(root/'data/train.json')+read(root/'data/development.json')
    longest=max(rows,key=lambda r:len(r['input_ids']))
    record={'mode':mode,'question_id':longest['id'],'tokens':len(longest['input_ids']),'discarded_probe_updates':1}
    started=time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats();model=model_for(root,mode);opt=optimizer_for(model,mode);model.train()
        x=torch.tensor([longest['input_ids']],device='cuda');y=torch.tensor([longest['labels']],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=causal_loss(model,x,y)
        require(bool(torch.isfinite(loss)),'Nonfinite probe loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize()
        record.update(status='fits',loss=float(loss),gradient_norm=float(norm),seconds=time.perf_counter()-started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      total_vram_bytes=torch.cuda.get_device_properties(0).total_memory)
        if record['peak_reserved_bytes']>=.97*record['total_vram_bytes']:
            record.update(status='insufficient_memory_headroom',error='Less than 3% free headroom')
    except torch.OutOfMemoryError as e:
        record.update(status='oom',error=str(e),seconds=time.perf_counter()-started)
    finally:
        atomic(root/'evidence'/('fit-'+mode+'.json'),record)
    print(json.dumps(record,indent=2),flush=True)
    if record.get('status')!='fits':raise SystemExit(42)


def load_checkpoint(root,epoch):
    p=Path(root)/'checkpoints'/f'epoch-{epoch}'
    require((p/'complete.json').is_file(),'Missing complete epoch checkpoint')
    manifest=read(p/'complete.json');require(manifest['identity']==identity(root),'Checkpoint run identity mismatch')
    for n,h in manifest['files'].items():require(sha(p/n)==h,'Checkpoint checksum failure: '+n)
    return p


def train_epoch(root,epoch):
    import numpy as np
    import torch
    root=Path(root);cfg=assert_identity(root);mode=read(root/'training_mode.json')['selected']
    destination=root/'checkpoints'/f'epoch-{epoch}'
    if (destination/'complete.json').exists():
        ck=load_checkpoint(root,epoch);atomic(root/'metrics'/f'epoch-{epoch}.json',read(ck/'metrics.json'))
        seal(root,f'train-{epoch}',[ck/'complete.json',root/'metrics'/f'epoch-{epoch}.json']);return
    previous=load_checkpoint(root,epoch-1) if epoch>1 else None
    rows=read(root/'data/train.json');dev=read(root/'data/development.json')
    windows=epoch_windows(rows,cfg['SEED'],epoch)
    if cfg['PILOT']:require(epoch==1,'Pilot is one 3-update training segment');windows=windows[:3]
    # Full mode retains five complete optimizer checkpoints: more than 60 GB may be necessary.
    required=(5-epoch+1)*22_000_000_000+5_000_000_000 if mode=='full' else 6_000_000_000
    require(shutil.disk_usage(root).free>required,f'Need {required/1e9:.1f} GB free to retain remaining complete checkpoints')
    model=model_for(root,mode,previous);opt=optimizer_for(model,mode)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda update:lr_factor(update,280))
    if previous:
        # Only this run's checksum-verified local optimizer state is loaded.
        state=torch.load(previous/'state.pt',map_location='cpu',weights_only=False)
        opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        require(state['updates']==(epoch-1)*56,'Resume update cursor differs')
        del state
    model.train();torch.cuda.reset_peak_memory_stats();started=time.perf_counter();total_loss=0.;targets=0;input_tokens=0
    attempt=str(time.time_ns());stepfile=root/'logs'/f'train-epoch-{epoch}-{attempt}.jsonl'
    for i,indices in enumerate(windows):
        start=time.perf_counter();opt.zero_grad(set_to_none=True)
        denominator=sum(rows[j]['targets'] for j in indices);mean=0.
        used_lr=opt.param_groups[0]['lr']
        for j in indices:
            r=rows[j];x=torch.tensor([r['input_ids']],device='cuda');y=torch.tensor([r['labels']],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=causal_loss(model,x,y)
            require(bool(torch.isfinite(loss)),'Nonfinite training loss; no row may be skipped')
            weight=r['targets']/denominator;(loss*weight).backward();mean+=float(loss.detach())*weight
            input_tokens+=len(r['input_ids'])
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();scheduler.step();torch.cuda.synchronize()
        total_loss+=mean*denominator;targets+=denominator
        append(stepfile,{'epoch':epoch,'step':i+1,'global_update':(epoch-1)*56+i+1,'ids':[rows[j]['id'] for j in indices],
                         'loss':mean,'targets':denominator,'lr':used_lr,'next_lr':opt.param_groups[0]['lr'],'gradient_norm':float(norm),'seconds':time.perf_counter()-start})
        print(json.dumps({'epoch':epoch,'update':i+1,'of':len(windows),'loss':mean,'lr':used_lr}),flush=True)
    train_seconds=time.perf_counter()-started
    model.eval();devsum=0.;devcount=0;devstarted=time.perf_counter()
    # Even pilot validates all 100 loss targets: denominator remains exactly 555,371.
    with torch.inference_mode():
        for r in dev:
            x=torch.tensor([r['input_ids']],device='cuda');y=torch.tensor([r['labels']],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=causal_loss(model,x,y)
            require(bool(torch.isfinite(loss)),'Nonfinite dev NLL')
            devsum+=float(loss)*r['targets'];devcount+=r['targets']
    dev_seconds=time.perf_counter()-devstarted
    require(devcount==555371,'Development denominator changed')
    expected=3 if cfg['PILOT'] else epoch*56
    require(scheduler.last_epoch==expected,'Optimizer/scheduler update count mismatch')
    destination=root/'checkpoints'/f'epoch-{epoch}';staging=destination.with_name(destination.name+'.incomplete')
    if staging.exists():shutil.rmtree(staging)
    staging.mkdir(parents=True)
    model.save_pretrained(staging/'model',safe_serialization=True,max_shard_size='2GB');tokenizer(root).save_pretrained(staging/'model')
    torch.save({'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'updates':expected,
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},staging/'state.pt')
    record={'epoch':epoch,'mode':mode,'pilot':cfg['PILOT'],'updates':expected,'epoch_updates':len(windows),
            'train_loss':total_loss/targets,'dev_nll':devsum/devcount,'dev_targets':devcount,'input_tokens':input_tokens,
            'supervised_targets':targets,'training_seconds':train_seconds,'dev_nll_seconds':dev_seconds,
            'training_tokens_per_second':input_tokens/train_seconds,'peak_vram_allocated':torch.cuda.max_memory_allocated(),
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
    atomic(staging/'metrics.json',record)
    atomic(staging/'complete.json',{'identity':identity(root),'files':{str(p.relative_to(staging)):sha(p) for p in staging.rglob('*') if p.is_file()}})
    require(not destination.exists(),'Epoch destination already exists');staging.rename(destination)
    atomic(root/'metrics'/f'epoch-{epoch}.json',record)
    seal(root,f'train-{epoch}',[destination/'complete.json',root/'metrics'/f'epoch-{epoch}.json'])
    print(json.dumps(record,indent=2),flush=True)


def export_epoch(root,epoch):
    """Merge only this epoch, verify BF16 rounding tolerance and persist dense export."""
    import torch
    from transformers import AutoModelForCausalLM
    root=Path(root);cfg=assert_identity(root);mode=read(root/'training_mode.json')['selected'];ck=load_checkpoint(root,epoch)
    out=root/'exports'/f'epoch-{epoch}';temp=out.with_name(out.name+'.incomplete')
    if (out/'export.json').exists():
        manifest=read(out/'export.json');require(manifest['identity']==identity(root),'Export identity mismatch')
        for name,h in manifest['files'].items():require(sha(out/name)==h,'Export checksum failure')
        atomic(root/'evidence'/f'export-{epoch}.json',manifest)
        seal(root,f'export-{epoch}',[out/'export.json',root/'evidence'/f'merge-{epoch}.json',root/'evidence'/f'export-{epoch}.json']);return
    if temp.exists():shutil.rmtree(temp)
    temp.mkdir(parents=True)
    t=tokenizer(root);dev=read(root/'data/development.json')[:3]
    probes=[t.apply_chat_template([{'role':'user','content':r['question']}],tokenize=False,add_generation_prompt=True)+'<|im_start|>think\n' for r in dev]
    if mode=='lora':
        # Reference = exact FP32 base + FP32 adapter. A BF16 forward pass differs from FP32 by ~5 logits
        # in this 28-layer model, so a BF16-vs-BF16 comparison with atol .25 can never pass.
        from peft import PeftModel
        model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(root/'base',local_files_only=True,
              trust_remote_code=False,torch_dtype=torch.float32,attn_implementation='sdpa'),ck/'model').to('cuda')
    else:model=model_for(root,mode,ck);model.gradient_checkpointing_disable()
    model.eval()
    # Three dev prompts, 16 final prompt positions each, full-vocabulary logits.
    before=[];ids=[]
    with torch.inference_mode():
        for s in probes:
            x=torch.tensor([t.encode(s,add_special_tokens=False)],device='cuda');ids.append(x)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mode!='lora'):v=model(x,use_cache=False,logits_to_keep=16).logits.float().cpu()
            before.append(v)
    if mode=='lora':
        # 1) Merge in FP32 and require exact-to-rounding agreement: this is what detects a broken merge.
        model=model.merge_and_unload(safe_merge=True);model.eval();merge_diffs=[]
        with torch.inference_mode():
            for x,a in zip(ids,before):
                b=model(x,use_cache=False,logits_to_keep=16).logits.float().cpu()
                merge_diffs.append(float((a-b).abs().max()));torch.testing.assert_close(a,b,atol=.05,rtol=1e-3)
    model.to(torch.bfloat16);model.eval();diffs=[];matches=[]
    with torch.inference_mode():
        for x,a in zip(ids,before):
            b=model(x,use_cache=False,logits_to_keep=16).logits.float().cpu()
            diffs.append(float((a-b).abs().max()));matches.append(float((a.argmax(-1)==b.argmax(-1)).float().mean()))
            if mode!='lora':torch.testing.assert_close(a,b,atol=.25,rtol=.02)
    # 2) BF16 cast (the dtype vLLM serves): bounded greedy agreement. The untrained base scores ~.63 here,
    #    so .90 still catches a lost adapter while tolerating BF16 near-ties.
    threshold=.90 if mode=='lora' else .95
    require(sum(matches)/len(matches)>=threshold,'Merge/cast changes too many greedy probe logits; halt before evaluation')
    record={'epoch':epoch,'mode':mode,'prompts':'first_three_held_out_development','positions_per_prompt':16,
            'atol':.25,'rtol':.02,'minimum_mean_argmax_agreement':threshold,'max_abs_differences':diffs,'argmax_agreement':matches,
            'precision':'bfloat16','bitwise_equality_claimed':False,'status':'passed'}
    if mode=='lora':record.update(reference='fp32 base + fp32 adapter, no autocast',merge_precision='float32',
            merge_atol=.05,merge_rtol=1e-3,merge_max_abs_differences=merge_diffs,
            bf16_note='max_abs_differences/argmax_agreement compare the BF16 export to the FP32 reference; no atol applied')
    model.save_pretrained(temp,safe_serialization=True,max_shard_size='2GB');t.save_pretrained(temp)
    atomic(root/'evidence'/f'merge-{epoch}.json',record)
    atomic(temp/'export.json',{'identity':identity(root),'epoch':epoch,'files':{p.name:sha(p) for p in temp.iterdir() if p.is_file()}})
    require(not out.exists(),'Export already exists');temp.rename(out)
    atomic(root/'evidence'/f'export-{epoch}.json',read(out/'export.json'))
    seal(root,f'export-{epoch}',[out/'export.json',root/'evidence'/f'merge-{epoch}.json',root/'evidence'/f'export-{epoch}.json'])
