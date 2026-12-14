"""Frozen run-1 grader/statistics with new controls, throughput and failure diagnostics."""
import csv
import json
import os
from pathlib import Path
import time
from .common import *


def csv_file(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def grade(root):
    from s1small.grading import equivalent,grader_manifest
    root=Path(root);cfg=assert_identity(root);gold={r['id']:r['answer'] for r in read(root/'data/math500.json')}
    manifest=grader_manifest()
    manifest['run2_readout_override']='No injected answer label; unchanged extraction and equivalence functions.'
    atomic(root/'evidence/grader.json',manifest)
    paths=[root/'outputs/base.jsonl',root/'outputs/adapted.jsonl']+sorted((root/'outputs').glob('curve-*.jsonl'))
    for p in paths:
        require(p.exists(),'Missing generation journal '+str(p))
        out=root/'grades'/p.name;done=unique_rows(out)
        for key,r in unique_rows(p).items():
            if key in done:
                require(done[key]['raw_sha256']==digest(r),'Raw output changed after grading');continue
            g=equivalent(gold[r['question_id']],r['extracted_answer'])
            if not isinstance(g['is_correct'],bool):
                append(root/'logs/unresolved-grades.jsonl',{'key':key,**g})
                raise ValueError('Unresolved grader result; retained for retry, never counted wrong: '+str(key))
            append(out,{**r,**g,'raw_sha256':digest(r)});done[key]=r
        require(len(done)==len(unique_rows(p)),'Grade count differs')
    seal(root,'grade',[root/'grades'/p.name for p in paths])


def cost_summary(root):
    root=Path(root);cfg=read(root/'config.json')['parameters']
    events=journal(root/'logs/stage-events.jsonl')
    completed=[r for r in events if r.get('event')=='end']
    gpu_seconds=sum(r['seconds'] for r in completed if r.get('gpu_stage'))
    total_seconds=sum(r['seconds'] for r in completed)
    power=journal(root/'logs/gpu-telemetry.jsonl');energy=0.;covered=0.
    for a,b in zip(power,power[1:]):
        dt=b['unix_time']-a['unix_time']
        if 0<dt<=45 and a.get('watts') is not None and b.get('watts') is not None:
            energy+=dt*(a['watts']+b['watts'])/2;covered+=dt
    rows=[]
    for p in (root/'outputs').glob('*.jsonl'):rows.extend(journal(p))
    for p in (root/'abandoned-evaluations').glob('*/outputs/*.jsonl'):rows.extend(journal(p))
    eval_new=sum(r.get('incremental_generated_tokens',0) for r in rows)
    inference_seconds=sum(r['seconds'] for r in completed if r.get('kind') in ('dev','base','adapted','curve'))
    price=cfg['HOURLY_PRICE']
    sessions=journal(root/'logs/sessions.jsonl')
    rental_elapsed=sum(r.get('seconds',0) for r in sessions if r.get('event')=='end')
    active=read(root/'status.json') if (root/'status.json').exists() else {}
    if active.get('state')=='running' and active.get('session_start'):
        rental_elapsed+=time.time()-active['session_start']
    result={'gpu_stage_hours':gpu_seconds/3600,'completed_stage_hours':total_seconds/3600,
            'pipeline_observed_hours':rental_elapsed/3600,'hourly_price':price,
            'estimated_cost':rental_elapsed/3600*price if price is not None else None,
            'cost_scope':'Observed pipeline sessions through main completion/failure, including setup; excludes final archive/plot tail and idle time outside sessions; not provider billing',
            'gpu_hours_definition':'Wall time of GPU stages including load/prefill; not summed request latency or utilization-adjusted compute',
            'incremental_inference_tokens':eval_new,'inference_stage_seconds':inference_seconds,
            'inference_tokens_per_second':eval_new/inference_seconds if inference_seconds else None,
            'gpu_energy_kwh':energy/3_600_000 if covered else None,'energy_sampled_seconds':covered,
            'energy_scope':'Trapezoidal integration of nvidia-smi GPU board power only; not whole-system energy; gaps >45s omitted'}
    metrics=[read(p) for p in sorted((root/'metrics').glob('epoch-*.json'))]
    if metrics:
        training_seconds=sum(m['training_seconds'] for m in metrics)
        result['training_input_tokens_per_second']=sum(m['input_tokens'] for m in metrics)/training_seconds
        result['completed_optimizer_updates']=sum(m['epoch_updates'] for m in metrics)
    if cfg['PILOT'] and metrics:
        m=metrics[0];training=5*5066380/m['training_tokens_per_second']
        math_seconds=sum(r['seconds'] for r in completed if r.get('kind') in ('base','adapted'))
        dev_seconds=sum(r['seconds'] for r in completed if r.get('kind')=='dev')
        estimate=training+5*m['dev_nll_seconds']+5*dev_seconds+math_seconds*25
        if cfg['EVAL_ALL_EPOCHS']:estimate+=4*math_seconds*25  # conservative; optional dependency C also generated
        result['pilot_estimate']={'full_training_hours':training/3600,
            'full_pipeline_hours_excluding_setup_export_grading':estimate/3600,
            'estimated_cost_excluding_setup_export_grading':estimate/3600*price if price is not None else None,
            'evaluation_estimate_available':math_seconds>0,
            'warning':'Rough linear extrapolation from 3 updates / first 20 test questions; output lengths and batching may change substantially. If gate failed, evaluation time is missing.'}
    atomic(root/'analysis/time-cost-energy.json',result);print(json.dumps(result,indent=2),flush=True)
    return result


def curves(root):
    # Set before importing pyplot/matplotlib: avoids inherited notebook-inline backend failure.
    os.environ['MPLBACKEND']='Agg'
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'analysis';out.mkdir(exist_ok=True)
    rows=[read(p) for p in sorted((root/'metrics').glob('epoch-*.json'))]
    for r in rows:
        p=root/'metrics'/f"dev-format-{r['epoch']}.json"
        if p.exists():r.update(read(p))
    csv_file(out/'per-epoch.csv',rows)
    if rows:
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        ax[0].plot([r['epoch'] for r in rows],[r['train_loss'] for r in rows],'o-',label='train')
        ax[0].plot([r['epoch'] for r in rows],[r['dev_nll'] for r in rows],'o-',label='dev (555,371 targets)')
        ax[0].set(xlabel='Epoch',ylabel='Token mean NLL');ax[0].legend()
        for key in ('natural_delimiter_fraction','extractable_fraction','safety_ceiling_fraction'):
            valid=[r for r in rows if key in r]
            if valid:ax[1].plot([r['epoch'] for r in valid],[r[key] for r in valid],'o-',label=key.replace('_',' '))
        ax[1].set(xlabel='Epoch',ylabel='Fraction of 100 dev examples',ylim=(0,1));ax[1].legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/'per-epoch.png',dpi=160);plt.close(fig)
    return rows


def analyze(root):
    from s1small.metrics import summarize_condition,paired_comparison
    os.environ['MPLBACKEND']='Agg'
    import matplotlib.pyplot as plt
    root=Path(root);cfg=assert_identity(root);planned=20 if cfg['PILOT'] else 500
    records=journal(root/'grades/base.jsonl')+journal(root/'grades/adapted.jsonl')
    groups={c:[r for r in records if r['condition']==c] for c in (*CORE,*CONTROLS)}
    expected_ids={r['id'] for r in read(root/'data/math500.json')[:planned]}
    table1=[];summaries={}
    for c,rows in groups.items():
        require({r['question_id'] for r in rows}==expected_ids,'Planned MATH IDs differ: '+c)
        s=summarize_condition(rows,planned);require(s['complete'],'Incomplete full-denominator grades: '+c)
        s.update(condition=c,repetition_loop_rate=sum(r['repetition_loop'] for r in rows)/planned)
        summaries[c]=s;table1.append(s)
    table2=[];pairs={}
    comparisons=[('C',c) for c in CORE if c!='C']+[('B2_C','C'),('B2_D1024','D1024')]
    for ref,target in comparisons:
        p=paired_comparison(groups[ref],groups[target],seed=42,iterations=10000);pairs[ref+' -> '+target]=p
        table2.append({'reference':ref,'condition':target,'difference_pp':100*p['accuracy_difference'],
            'ci_low_pp':100*p['confidence_interval'][0],'ci_high_pp':100*p['confidence_interval'][1],
            'rescued':p['transitions']['wrong_to_right'],'spoiled':p['transitions']['right_to_wrong'],'pairs':p['planned_denominator']})
    out=root/'analysis';out.mkdir(exist_ok=True)
    csv_file(out/'table1.csv',table1);csv_file(out/'table2.csv',table2)
    atomic(out/'statistics.json',{'pilot':cfg['PILOT'],'denominator':planned,'summaries':summaries,'pairs':pairs,
        'primary_epoch':1 if cfg['PILOT'] else 5,'intervals':'Unadjusted descriptive 95% paired percentile intervals; no epoch selection'})
    names=list(CORE);x=list(range(len(names)))
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].bar(x,[summaries[c]['accuracy']*100 for c in names]);axes[0].set(ylabel='Accuracy (%)',ylim=(0,100))
    axes[1].bar(x,[summaries[c]['mean_total_generated_tokens'] for c in names]);axes[1].set(ylabel='Logical generated tokens (includes reused C)')
    for ax in axes:ax.set_xticks(x,names,rotation=45)
    fig.suptitle('PILOT — not a benchmark result' if cfg['PILOT'] else 'Run 2 — epoch 5, all 500 questions');fig.tight_layout()
    fig.savefig(out/'figure1-accuracy-cost.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5));core=table2[:8];y=list(range(len(core)))
    vals=[r['difference_pp'] for r in core]
    axes[0].errorbar(vals,y,xerr=[[v-r['ci_low_pp'] for v,r in zip(vals,core)],[r['ci_high_pp']-v for v,r in zip(vals,core)]],fmt='o')
    axes[0].axvline(0,color='gray');axes[0].set_yticks(y,[r['condition'] for r in core]);axes[0].set_xlabel('Accuracy difference vs C (pp); 95% paired CI')
    axes[1].barh([i-.2 for i in y],[r['rescued'] for r in core],height=.4,label='Rescued')
    axes[1].barh([i+.2 for i in y],[r['spoiled'] for r in core],height=.4,label='Spoiled');axes[1].set_yticks(y,[r['condition'] for r in core]);axes[1].legend()
    fig.tight_layout();fig.savefig(out/'figure2-paired-transitions.png',dpi=160);plt.close(fig)
    curves(root)
    learning=[]
    if cfg['EVAL_ALL_EPOCHS']:
        epochs=[1] if cfg['PILOT'] else range(1,6)
        for e in epochs:
            rows=groups['D1024'] if e==(1 if cfg['PILOT'] else 5) else [r for r in journal(root/'grades'/f'curve-{e}.jsonl') if r['condition']=='D1024']
            learning.append({'epoch':e,**summarize_condition(rows,planned)})
        csv_file(out/'descriptive-math-epoch-curve.csv',learning)
        fig,ax=plt.subplots();ax.plot([r['epoch'] for r in learning],[r['accuracy']*100 for r in learning],'o-')
        ax.set(xlabel='Epoch (epoch 5 fixed primary)',ylabel='D1024 MATH accuracy (%)',title='Descriptive only; no model selection')
        fig.tight_layout();fig.savefig(out/'descriptive-math-epoch-curve.png',dpi=160);plt.close(fig)
    cost_summary(root)
    print(json.dumps({'table1':table1,'table2':table2},indent=2),flush=True)
    seal(root,'analyze',[out/'table1.csv',out/'table2.csv',out/'statistics.json'])
