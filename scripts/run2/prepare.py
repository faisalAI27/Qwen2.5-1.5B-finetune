"""Pinned acquisition and exact original split/token coverage before training."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import urllib.request

from .common import *

def preflight(root):
    import torch
    import psutil
    root=Path(root);cfg=assert_identity(root)
    require(platform.system()=='Linux' and platform.machine()=='x86_64','Use Linux x86_64 CUDA, not the Mac training directory')
    require(os.sys.version_info[:2]==(3,12),'Resolved environment requires Python 3.12')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expose exactly one CUDA GPU')
    require(torch.cuda.is_bf16_supported(),'BF16-capable GPU required (Ampere or newer)')
    require(shutil.disk_usage(root).free>=60_000_000_000,'At least 60 GB free disk required at preflight')
    pins={}
    for line in (root/'requirements-run2-linux.lock').read_text().splitlines():
        if '==' in line and not line.startswith('#'):
            n,v=line.split('==');pins[n]=v
    observed={n:importlib.metadata.version(n) for n in pins}
    require(all(observed[n].split('+')[0]==v for n,v in pins.items()),'Runtime package versions differ from pins')
    internet={}
    for url in ['https://huggingface.co','https://pypi.org/simple/']:
        with urllib.request.urlopen(url,timeout=30) as r:internet[url]=r.status
    gpu=subprocess.check_output(['nvidia-smi'],text=True)
    freeze=subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True)
    (root/'evidence').mkdir(exist_ok=True)
    (root/'evidence/nvidia-smi.txt').write_text(gpu)
    (root/'evidence/pip-freeze.txt').write_text(freeze)
    record={'gpu':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory,
            'cuda':torch.version.cuda,'python':platform.python_version(),'os':platform.platform(),'cpu':platform.processor(),
            'logical_cpus':psutil.cpu_count(),'physical_cpus':psutil.cpu_count(logical=False),'system_ram_bytes':psutil.virtual_memory().total,'free_disk_bytes':shutil.disk_usage(root).free,
            'internet':internet,'seed':cfg['SEED'],'split_seed':42,'packages':observed,
            'all_distributions':dict(sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions() if d.metadata.get('Name')))}
    atomic(root/'evidence/preflight.json',record);print(json.dumps(record,indent=2),flush=True)
    print(gpu,flush=True)
    atomic(root/'evidence/training-recipe.json',{'epochs':5,'effective_batch':16,'microbatch':1,'gradient_accumulation':16,
        'optimizer':'AdamW','betas':[.9,.95],'epsilon':1e-8,'weight_decay':1e-4,'warmup_updates':14,'total_updates':280,
        'lr_schedule':'linear warmup then cosine to zero','full_lr':1e-5,'lora_lr':1e-4,'lora_rank':64,'lora_alpha':128,
        'lora_dropout':.05,'lora_targets':'all decoder linear layers excluding output head','base_quantization':None,
        'forward_precision':'BF16 autocast','trainable_master_and_optimizer_precision':'FP32','gradient_clip_norm':1.,
        'attention':'PyTorch SDPA','gradient_checkpointing':'nonreentrant','loss_projection_chunk':128,'max_sequence_length':9216,
        'loss_reduction':'supervised-token mean over accumulation window','dev_target_tokens':555371,
        'primary_epoch':5,'pilot_updates':3,'evaluation_dtype':'BF16','seed':cfg['SEED'],'split_seed':42,'bootstrap_seed':42})
    seal(root,'preflight',[root/'evidence/preflight.json',root/'evidence/pip-freeze.txt'])

def tokenizer(root):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(Path(root)/'base',local_files_only=True,trust_remote_code=False)
    require(t.encode('<|im_start|>think\n',add_special_tokens=False)==[151644,26865,198],'Think marker token identity differs')
    require(t.encode('\n<|im_start|>answer\n',add_special_tokens=False)==[198,151644,9217,198],'Answer marker identity differs')
    t.pad_token='<|fim_pad|>';t.padding_side='right'
    return t

def prepare(root):
    from huggingface_hub import snapshot_download,hf_hub_download
    import pyarrow.parquet as pq
    from s1small.formatting import make_training_example
    from s1small.data import digest as original_digest
    root=Path(root);cfg=assert_identity(root);sources=read(root/'configs/sources.json')
    s=sources['model']
    snapshot_download(s['id'],revision=s['revision'],local_dir=root/'base',allow_patterns=['*.json','*.safetensors','*.txt'])
    s=sources['training_dataset']
    path=hf_hub_download(s['id'],'data/train-00000-of-00001.parquet',repo_type='dataset',revision=s['revision'],local_dir=root/'data/source')
    provenance=read(root/'manifests/data_provenance.json')
    expected=next(r['sha256'] for r in provenance['files'] if r['path'].endswith('.parquet'))
    require(sha(path)==expected,'s1K bytes differ from run 1')
    rows=pq.read_table(path).to_pylist();require(len(rows)==1000,'Original s1K count mismatch')
    t=tokenizer(root);eligible=read(root/'manifests/s1k_eligibility.json')
    require(len(eligible['train'])==896 and len(eligible['development'])==100 and len(eligible['exclusions'])==4,'Split mismatch')
    require(not ({r['id'] for r in eligible['train']} & {r['id'] for r in eligible['development']}),'Train/dev overlap')
    partitions={}
    for part in ('train','development'):
        out=[]
        for ref in eligible[part]:
            r=rows[ref['source_row']];require(original_digest(r)==ref['row_sha256'],'Source row changed')
            e=make_training_example(r,t,max_length=9216)
            require(e['input_ids'][-2:]==[151645,198],'EOS supervision missing')
            require(e['labels'][-2:]==[151645,198],'EOS is masked')
            out.append({'id':ref['id'],'question':r['question'],**e,'targets':sum(x!=-100 for x in e['labels'][1:])})
        partitions[part]=out
        atomic(root/'data'/(part+'.json'),out)
    dev_targets=sum(r['targets'] for r in partitions['development'])
    require(dev_targets==555371,'Development targets must exactly match run 1: 555,371')
    require(sum(r['targets'] for r in partitions['train'])==4926536,'Training targets differ')
    require(sum(len(r['input_ids']) for r in partitions['train'])==5066380,'Training input tokens differ')
    # No MATH-500 answer download here. Embedded question hashes remain sealed metadata.
    record={'train':896,'dev':100,'dev_targets':dev_targets,'max_tokens':max(len(r['input_ids']) for p in partitions.values() for r in p),
            'updates_per_epoch':len(epoch_windows(partitions['train'],cfg['SEED'],1)),'epochs':5,'total_updates':280,
            'original_split_seed':42,'training_seed':cfg['SEED'],'base_files':{p.name:sha(p) for p in (root/'base').glob('*') if p.is_file()},
            'truncated':0,'length_exclusions':0}
    atomic(root/'evidence/data.json',record)
    print(json.dumps(record,indent=2),flush=True)
    seal(root,'prepare',[root/'data/train.json',root/'data/development.json',root/'evidence/data.json'])
