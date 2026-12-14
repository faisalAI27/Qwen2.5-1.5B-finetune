"""Detached resumable coordinator. Never downloads test questions before the format gate."""
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from .common import *
from .package import package


def telemetry(root,stop):
    while not stop.is_set():
        try:
            line=subprocess.check_output(['nvidia-smi','--query-gpu=power.draw,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()[0]
            vals=line.split(',');num=lambda s:float(s.strip()) if s.strip().replace('.','',1).isdigit() else None
            append(root/'logs/gpu-telemetry.jsonl',{'unix_time':time.time(),'watts':num(vals[0]),'utilization_percent':num(vals[1]),'memory_used_mib':num(vals[2]),'memory_total_mib':num(vals[3])})
        except Exception as e:append(root/'logs/telemetry-errors.jsonl',{'unix_time':time.time(),'error':str(e)})
        stop.wait(15)


class GenerationOOM(RuntimeError):
    pass


class Pipeline:
    def __init__(self,root):
        self.root=Path(root);self.cfg=assert_identity(root);self.python=self.root/'.venv/bin/python';self.session_start=time.time()
        self.env=os.environ.copy();self.env.update(PYTHONPATH=str(self.root/'src')+os.pathsep+str(self.root),MPLBACKEND='Agg',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1',OMP_NUM_THREADS='4')
        self.child=None
    def state(self,stage):
        atomic(self.root/'status.json',{'state':'running','stage':stage,'pid':os.getpid(),'session_start':self.session_start,'identity':identity(self.root),'updated_at':time.time()})
    def command(self,name,args,gpu=False,allow_failure=False):
        self.state(name);started=time.perf_counter();log=self.root/'logs'/(name+'-'+str(time.time_ns())+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        append(self.root/'logs/stage-events.jsonl',{'event':'start','kind':name.split('-')[0],'name':name,'unix_time':time.time(),'log':str(log.relative_to(self.root))})
        print('START',name,'log:',log,flush=True)
        rc=-1
        try:
            with log.open('wb',buffering=0) as f:
                self.child=subprocess.Popen(args,cwd=self.root,env=self.env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                rc=self.child.wait()
        except BaseException:
            if self.child and self.child.poll() is None:
                self.child.terminate()
                try:self.child.wait(timeout=30)
                except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
            raise
        finally:
            if self.child and self.child.returncode is not None:rc=self.child.returncode
            self.child=None
            seconds=time.perf_counter()-started
            append(self.root/'logs/stage-events.jsonl',{'event':'end','kind':name.split('-')[0],'name':name,'unix_time':time.time(),'seconds':seconds,'gpu_stage':gpu,'returncode':rc,'log':str(log.relative_to(self.root))})
            print('END',name,'returncode',rc,'seconds',round(seconds,2),flush=True)
        if rc and not allow_failure:
            print('\n'.join(log.read_text(errors='replace').splitlines()[-25:]),flush=True)
            raise RuntimeError(f'{name} failed ({rc}); inspect {log}. Resume uses completed stages and committed IDs.')
        return rc,log
    def worker(self,stage,epoch=1,mode=None,maxseq=None,allow_failure=False):
        name=stage+('-'+str(epoch) if stage in ('train','export','dev','base','adapted','curve') else '-'+mode if mode else '-'+str(maxseq) if maxseq else '')
        if not allow_failure and stage_complete(self.root,name):print('RESUME skip',name,flush=True);return 0,None
        args=[str(self.python),'-m','scripts.run2.worker',str(self.root),stage,'--epoch',str(epoch)]
        if mode:args+=['--mode',mode]
        if maxseq:args+=['--max-seqs',str(maxseq)]
        generation=stage in ('dev','base','adapted','curve')
        rc,log=self.command(name,args,gpu=stage in ('fit','train','export','engine-probe','dev','base','adapted','curve'),allow_failure=allow_failure or generation)
        if rc and generation and not allow_failure:
            message=log.read_text(errors='replace').lower()
            if any(s in message for s in ('out of memory','outofmemoryerror')):raise GenerationOOM(str(log))
            raise RuntimeError(f'{name} failed ({rc}); inspect {log}')
        return rc,log
    def bootstrap(self):
        if stage_complete(self.root,'environment'):return
        require(sys.platform.startswith('linux'),'Run this notebook on a Linux CUDA GPU host')
        require(sys.version_info[:2]==(3,12),'Use a Python 3.12 notebook kernel for these pins')
        require(shutil.disk_usage(self.root).free>=60_000_000_000,'At least 60 GB free required; full optimizer checkpoints may require 120 GB')
        gpu=subprocess.check_output(['nvidia-smi'],text=True);print(gpu,flush=True)
        raw={'python':sys.version,'disk_free_bytes':shutil.disk_usage(self.root).free,'nvidia_smi':gpu,
             'bootstrap_packages':dict(sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions() if d.metadata.get('Name')))}
        for url in ('https://huggingface.co','https://pypi.org/simple/'):
            with urllib.request.urlopen(url,timeout=30) as r:raw[url]=r.status
        atomic(self.root/'evidence/bootstrap-preflight.json',raw);print(json.dumps(raw,indent=2),flush=True)
        self.command('create-environment',[sys.executable,'-m','venv',str(self.root/'.venv')])
        self.command('install',[str(self.python),'-m','pip','install','--no-cache-dir','-r',str(self.root/'requirements-run2-linux.lock')])
        self.command('pip-check',[str(self.python),'-m','pip','check'])
        seal(self.root,'environment',[self.root/'requirements-run2.txt',self.root/'requirements-run2-linux.lock'])
    def select_training(self):
        target=self.root/'training_mode.json'
        if target.exists():return
        modes=['full','lora'] if self.cfg['TRAIN_MODE']=='auto' else [self.cfg['TRAIN_MODE']]
        attempts=[]
        for mode in modes:
            rc,log=self.worker('fit',mode=mode,allow_failure=True)
            attempts.append({'mode':mode,'returncode':rc,'log':str(log.relative_to(self.root))})
            if rc==0:
                atomic(target,{'selected':mode,'requested':self.cfg['TRAIN_MODE'],'attempts':attempts,'identity':identity(self.root)});return
            require(rc==42,'Fit failed for a reason other than memory; inspect '+str(log))
        raise RuntimeError('No requested training mode fits; choose a larger GPU. No examples shortened.')
    def select_engine(self):
        target=self.root/'engine_policy.json'
        if target.exists():
            require(read(target)['requested']==self.cfg['MAX_NUM_SEQS'],'Batch setting changed');return
        requested=self.cfg['MAX_NUM_SEQS']
        restart=self.root/'engine_restart.json'
        start=read(restart)['next_candidate'] if restart.exists() else requested
        candidates=list(dict.fromkeys([start]+[n for n in (32,16) if n<start]))
        attempts=[]
        for n in candidates:
            rc,log=self.worker('engine-probe',maxseq=n,allow_failure=True)
            attempts.append({'max_num_seqs':n,'returncode':rc,'log':str(log.relative_to(self.root))})
            if rc==0:
                atomic(target,{'requested':requested,'selected':n,'attempts':attempts,'dtype':'bfloat16','gpu_memory_utilization':self.cfg.get('GPU_MEMORY_UTILIZATION',.85),
                     'probe_model':'pinned base (same architecture/shapes/dtype as merged exports)','max_model_len':MAX_CONTEXT,
                     'fixed_for_all_conditions':True,'later_oom_policy':'Archive the entire scored evaluation namespace and replay all dev/test inference at the next smaller setting; retain training checkpoints',
                     'greedy_caveat':'Concurrent greedy results can vary with scheduling/batch size; prefix sharing fixes the pre-intervention trace, not all CUDA nondeterminism.'});return
            text=log.read_text(errors='replace').lower()
            require('less than desired gpu memory utilization' not in text,
                'Other programs (display, browser) hold GPU memory, so vLLM cannot reserve its share. Close them and re-run the launch cell, '
                'or set a lower GPU_MEMORY_UTILIZATION with a fresh RUN_NAME (a new run; the first probe happens before training). Log: '+str(log))
            require(any(s in text for s in ('out of memory','outofmemoryerror','cuda error: out of memory')),'Engine probe failed for a non-OOM reason: '+str(log))
        raise RuntimeError('vLLM capacity probes failed at all allowed batch sizes')
    def reset_evaluation(self,next_candidate=None):
        plan=self.root/'engine_restart.json'
        if next_candidate is not None:
            paths=['engine_policy.json','outputs','grades','analysis']
            paths += [str(p.relative_to(self.root)) for p in (self.root/'metrics').glob('dev-format-*.json')]
            paths += [str(p.relative_to(self.root)) for p in (self.root/'stages').glob('*.json')
                      if p.stem.split('-')[0] in ('dev','base','adapted','curve','grade','analyze')]
            atomic(plan,{'state':'pending','next_candidate':next_candidate,
                        'archive':'abandoned-evaluations/batch-'+str(read(self.root/'engine_policy.json')['selected'])+'-'+str(time.time_ns()),
                        'paths':paths,'reason':'Generation OOM; no mixed concurrency in primary results'})
        if not plan.exists() or read(plan)['state']!='pending':return
        record=read(plan);archive=self.root/record['archive']
        for name in record['paths']:
            source=self.root/name;destination=archive/name
            if source.exists():
                require(not destination.exists(),'Ambiguous interrupted evaluation reset: '+name)
                destination.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(source),str(destination))
        record['state']='complete';atomic(plan,record)
        print('OOM: archived all scored outputs; replaying inference with MAX_NUM_SEQS =',record['next_candidate'],flush=True)

    def run(self):
        self.reset_evaluation()
        self.bootstrap();self.worker('preflight');self.worker('prepare');self.select_training()
        while True:
            try:
                self.experiment();return
            except GenerationOOM:
                selected=read(self.root/'engine_policy.json')['selected']
                smaller=[n for n in (32,16) if n<selected]
                if not smaller:raise RuntimeError('Generation OOM at 16 sequences; use a larger GPU. Partial outputs preserved.')
                self.reset_evaluation(smaller[0])

    def experiment(self):
        # Probe vLLM on the base before any training so engine problems appear early.
        # Re-entered after an OOM reset, which removed engine_policy.json.
        self.select_engine()
        epochs=[1] if self.cfg['PILOT'] else range(1,6)
        for e in epochs:
            self.worker('train',e);self.worker('export',e)
            self.worker('dev',e);self.worker('curves')
        primary=1 if self.cfg['PILOT'] else 5
        self.worker('base',primary);self.worker('adapted',primary)
        if self.cfg['EVAL_ALL_EPOCHS'] and not self.cfg['PILOT']:
            for e in range(1,5):self.worker('curve',e)
        self.worker('grade');self.worker('analyze')


def main(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.pipeline.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('A pipeline is already running; inspect status.json',flush=True);return
        p=Pipeline(root);stop=threading.Event();thread=threading.Thread(target=telemetry,args=(root,stop),daemon=True)
        started=time.time();state='failed';failure=None
        def interrupted(signum,frame):raise KeyboardInterrupt('Termination requested')
        signal.signal(signal.SIGTERM,interrupted)
        append(root/'logs/sessions.jsonl',{'event':'start','unix_time':started,'pid':os.getpid()});thread.start()
        try:
            p.run();state='complete'
        except BaseException as e:
            failure=repr(e);traceback.print_exc()
        finally:
            stop.set();thread.join(timeout=15)
            append(root/'logs/sessions.jsonl',{'event':'end','unix_time':time.time(),'seconds':time.time()-started,'state':state})
            final={'state':state,'error':failure,'identity':identity(root),'finished_at':time.time(),'pid':os.getpid()}
            atomic(root/'status.json',final)
            # Best-effort plots/time summary must never prevent the stdlib archive.
            try:
                if p.python.exists():
                    for stage in ('curves','cost'):
                        subprocess.run([str(p.python),'-m','scripts.run2.worker',str(root),stage],cwd=root,env=p.env,timeout=180,check=False)
            except Exception:traceback.print_exc()
            finally:package(root)
        if state!='complete':raise SystemExit(1)

if __name__=='__main__':main(sys.argv[1])
