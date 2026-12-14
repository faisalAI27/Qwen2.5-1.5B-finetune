"""CPU-only provenance, durable journals, budgets and scheduling helpers."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

CORE = ('A','B','C','D256','D512','D1024','D2048','E1','E2')
CONTROLS = ('B2_C','B2_D1024')
EOS = (151643,151645)
MARKER = 151644
NATURAL = 8192
ANSWER = 1536
ABSOLUTE = 12288
TIMEOUT = 900
MAX_CONTEXT = 16384

def require(ok, message):
    if not ok: raise ValueError(message)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def atomic(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(path)

def read(path):return json.loads(Path(path).read_text())

def append(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def journal(path):
    """Repair only a torn final write, keeping its bytes as explicit evidence."""
    path=Path(path)
    if not path.exists():return []
    rows=[];offset=0
    with path.open('rb') as f:
        while line:=f.readline():
            if not line.endswith(b'\n'):
                tail=path.with_name(path.name+'.torn-'+str(time.time_ns()))
                tail.write_bytes(line+f.read())
                with path.open('r+b') as w:w.truncate(offset)
                break
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as e:raise ValueError('Corrupt committed journal line: '+str(path)) from e
            offset=f.tell()
    return rows

def unique_rows(path, keys=('question_id','condition')):
    rows=journal(path);seen={}
    for r in rows:
        key=tuple(r[k] for k in keys)
        require(key not in seen,'Duplicate committed result '+str(key));seen[key]=r
    return seen

def identity(root):return read(Path(root)/'config.json')['identity']

def assert_identity(root):
    root=Path(root);cfg=read(root/'config.json')
    payload=read(root/'payload_manifest.json')
    for name,h in payload.items():require(sha(root/name)==h,'Payload changed: '+name)
    expected=digest({'parameters':cfg['parameters'],'payload':payload})
    require(cfg['identity']==expected,'Config changed; use a fresh RUN_NAME')
    return cfg['parameters']

def lr_factor(update, total=280):
    warm=math.ceil(total*.05)
    if update<warm:return update/max(1,warm)
    return .5*(1+math.cos(math.pi*min(1,(update-warm)/(total-warm))))

def epoch_windows(rows, seed, epoch):
    """Length grouping, all rows once, deterministic reshuffling of 16-row windows."""
    require(len(rows)==896,'Expected original 896 training rows')
    rng=random.Random(seed+1009*epoch)
    order=list(range(len(rows)));rng.shuffle(order)
    grouped=[]
    for pos in range(0,len(order),128):
        block=sorted(order[pos:pos+128],key=lambda i:len(rows[i]['input_ids']))
        grouped.extend([block[j:j+16] for j in range(0,len(block),16)])
    rng.shuffle(grouped)
    require(len(grouped)==56 and all(len(g)==16 for g in grouped),'Expected 56 updates/epoch')
    require(sorted(i for g in grouped for i in g)==list(range(896)),'Dropped/duplicated row')
    return grouped

def repetition_rate(tokens):
    """Declared diagnostic: an adjacent repeated block (8..64 tokens) 3+ times."""
    for n in (8,16,32,64):
        for i in range(0,len(tokens)-3*n+1):
            if tokens[i:i+n]==tokens[i+n:i+2*n]==tokens[i+2*n:i+3*n]:return True
    return False

def cutoff_trace(trace, cap):
    """Keep counted stop tokens if present; no stop can occur before the last token."""
    ids=list(trace['token_ids']); truncated=len(ids)>cap
    ids=ids[:cap]
    stop=ids[-1] if ids and ids[-1] in (*EOS,MARKER) else None
    return {**trace,'token_ids':ids,'stop_id':stop,'reason':'cap' if truncated or (len(ids)==cap and stop is None) else trace['reason'],
            'reused':True,'seconds':trace.get('token_elapsed_seconds',[])[cap-1] if truncated and len(trace.get('token_elapsed_seconds',[]))>=cap else trace['seconds'],
            'token_elapsed_seconds':trace.get('token_elapsed_seconds',[])[:cap],'limit':cap if truncated else trace.get('limit'),'source_token_sha256':digest(trace['token_ids'])}

def trace_context(prompt, segments, wait):
    context=list(prompt)
    for s in segments:
        if s['origin']=='injected':context.extend(s['token_ids'])
        else:
            ids=s['token_ids'];context.extend(ids[:-1] if ids and ids[-1] in (*EOS,MARKER) else ids)
    return context

def resolve_max_seqs(root, requested):
    path=Path(root)/'engine_policy.json'
    if path.exists():
        p=read(path);require(p['requested']==requested,'Changed batching policy');return p['selected']
    return requested

def stage_complete(root,name):
    p=Path(root)/'stages'/(name+'.json')
    if not p.exists():return False
    d=read(p);require(d['identity']==identity(root),'Stage belongs to another run')
    for n,h in d.get('artifacts',{}).items():require((Path(root)/n).is_file() and sha(Path(root)/n)==h,'Stage output changed: '+n)
    return d['status']=='complete'

def seal(root,name,paths=(),**extra):
    root=Path(root)
    atomic(root/'stages'/(name+'.json'),{'status':'complete','identity':identity(root),'artifacts':{str(Path(p).relative_to(root)):sha(p) for p in paths},**extra})
