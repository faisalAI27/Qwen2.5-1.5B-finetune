"""One process per GPU stage: exit releases training/vLLM CUDA memory completely."""
import argparse
import asyncio
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stage');p.add_argument('--epoch',type=int,default=1)
    p.add_argument('--mode',default='lora');p.add_argument('--max-seqs',type=int,default=64);a=p.parse_args()
    from .common import assert_identity
    assert_identity(a.root)
    if a.stage in ('preflight','prepare'):
        from . import prepare
        getattr(prepare,a.stage)(a.root)
    elif a.stage in ('fit','train','export'):
        from . import train
        if a.stage=='fit':train.fit_probe(a.root,a.mode)
        elif a.stage=='train':train.train_epoch(a.root,a.epoch)
        else:train.export_epoch(a.root,a.epoch)
    elif a.stage=='engine-probe':
        from .inference import engine_probe
        engine_probe(a.root,a.max_seqs)
    elif a.stage in ('dev','base','adapted','curve'):
        from .inference import run
        asyncio.run(run(a.root,a.stage,a.epoch))
    elif a.stage in ('grade','analyze','curves','cost'):
        from . import analyze
        getattr(analyze,'cost_summary' if a.stage=='cost' else a.stage)(a.root)
    elif a.stage=='package':
        from .package import package
        package(a.root)
    else:raise ValueError('Unknown stage '+a.stage)

if __name__=='__main__':main()
