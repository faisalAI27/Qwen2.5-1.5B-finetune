"""Stdlib-only packaging, usable even after environment/bootstrap failures."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile


def archive_files(root):
    excluded={'base','exports','.venv','__pycache__','.cache'}
    for directory,subdirs,filenames in os.walk(root):
        subdirs[:]=[n for n in subdirs if n not in excluded and not n.startswith('.') and not n.endswith('.incomplete')]
        for name in filenames:
            p=Path(directory)/name
            if p.relative_to(root).parts[0]=='data' and p.relative_to(root).as_posix()!='data/math500.json':continue
            if p.is_file() and not p.is_symlink():yield p


def package(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'.package.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        paths=[]
        for p in archive_files(root):
            rel=p.relative_to(root);parts=rel.parts
            if p.name in ('results.zip','results.zip.part','results.zip.sha256','archive-manifest.json') or p.name.startswith('.'):continue
            if p.suffix in ('.pyc',):continue
            if parts[0]=='checkpoints':
                # Include LoRA adapters + optimizer/scheduler; omit full dense weights/optimizer from the portable ZIP.
                epoch=root/parts[0]/parts[1];metrics=epoch/'metrics.json'
                if not metrics.exists():continue
                mode=json.loads(metrics.read_text())['mode']
                if mode=='full' and (p.suffix=='.safetensors' or p.name=='state.pt'):continue
                if '.incomplete' in str(rel):continue
            paths.append(p)
        manifest={'built_at_unix':time.time(),'state':json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {'state':'setup'},
            'files':[str(p.relative_to(root)) for p in paths],
            'exclusions':'Training data/base, dense BF16 exports, full-model weights and full optimizer states; these remain on the persistent volume. LoRA checkpoint state is included.',
            'resume_scope':'Full-mode training resume requires persistent-volume checkpoints; ZIP alone is not a full-mode training checkpoint.',
            'zip_checksum':'SHA-256 is in results.zip.sha256 alongside archive; a ZIP cannot contain its own final hash.'}
        (root/'archive-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');paths.append(root/'archive-manifest.json')
        tmp=root/'results.zip.part'
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
            for p in paths:
                # A running snapshot may capture a partial last log line; final archive is built after workers stop.
                z.write(p,str(p.relative_to(root)))
        tmp.replace(root/'results.zip');h=hashlib.sha256()
        with (root/'results.zip').open('rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        checksum=h.hexdigest();(root/'results.zip.sha256').write_text(checksum+'  results.zip\n')
        print(json.dumps({'results_zip':str(root/'results.zip'),'sha256':checksum,'files':len(paths),'state':manifest['state']}),flush=True)
        return checksum
