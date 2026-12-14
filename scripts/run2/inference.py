"""One saved C trajectory per question; durable, paired interventions without labels."""
import asyncio
import copy
from pathlib import Path
import time
import uuid

from .common import *
from .prepare import tokenizer


def prompt_ids(t,question,condition,templates):
    if condition in ('A','B'):
        messages=[{'role':'system','content':templates['system']},
                  {'role':'user','content':question+'\n\n'+templates['conditions'][condition]}]
        text=t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    else:
        text=t.apply_chat_template([{'role':'user','content':question}],tokenize=False,add_generation_prompt=True)+'<|im_start|>think\n'
    return t.encode(text,add_special_tokens=False)


class Engine:
    def __init__(self,root,model,max_seqs):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        cfg=read(Path(root)/'config.json')['parameters'];self.seed=cfg['SEED']
        # Default .85; a lower value leaves room for a desktop display on the same GPU.
        self.engine=AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(model),tokenizer=str(Path(root)/'base'),
            dtype='bfloat16',tensor_parallel_size=1,max_model_len=MAX_CONTEXT,max_num_seqs=max_seqs,
            gpu_memory_utilization=cfg.get('GPU_MEMORY_UTILIZATION',.85),enable_prefix_caching=True,enable_chunked_prefill=True,
            max_num_batched_tokens=8192,seed=self.seed,trust_remote_code=False))

    def close(self):
        self.engine.shutdown()

    async def generate(self,context,limit,stops,deadline):
        from vllm import SamplingParams
        require(limit>0 and len(context)+limit<=MAX_CONTEXT,'Invalid token/context budget')
        started=time.perf_counter();tokens=[];token_times=[];request=uuid.uuid4().hex;timed=False
        params=SamplingParams(temperature=0,top_p=1,max_tokens=limit,stop_token_ids=list(stops),
                              ignore_eos=True,skip_special_tokens=False,detokenize=False,seed=self.seed)
        async def consume():
            nonlocal tokens
            async for out in self.engine.generate(prompt={'prompt_token_ids':context},sampling_params=params,request_id=request):
                if out.outputs:
                    latest=list(out.outputs[0].token_ids)
                    token_times.extend([time.perf_counter()-started]*(len(latest)-len(tokens)));tokens=latest
        try:await asyncio.wait_for(consume(),timeout=max(.001,deadline-time.perf_counter()))
        except asyncio.TimeoutError:
            timed=True;await self.engine.abort(request)
        stop=tokens[-1] if tokens and tokens[-1] in stops else None
        reason='timeout' if timed else 'stop' if stop is not None else 'cap' if len(tokens)==limit else 'unexpected'
        require(reason!='unexpected','Engine ended early without declared stop')
        return {'origin':'model','token_ids':tokens,'stop_id':stop,'reason':reason,'seconds':time.perf_counter()-started,
                'reused':False,'limit':limit,'token_elapsed_seconds':token_times}


def decode(t,ids):
    # Preserve unmapped Qwen output-vocabulary entries exactly as run 1 did.
    limit=len(t)
    if all(i<limit for i in ids):return t.decode(ids,skip_special_tokens=False)
    text=[];pending=[]
    for i in ids:
        if i<limit:pending.append(i)
        else:
            text.append(t.decode(pending,skip_special_tokens=False));pending=[];text.append(f'<|unmapped_token_{i}|>')
    text.append(t.decode(pending,skip_special_tokens=False));return ''.join(text)


def visible(t,ids):
    # Same run-1 readout: remove only the emitted final stop, not arbitrary special tokens.
    return decode(t,ids[:-1] if ids and ids[-1] in (*EOS,MARKER) else ids)


async def output(engine,t,q,condition,templates,parent=None):
    from s1small.grading import extract_final_answer
    start=time.perf_counter();deadline=start+TIMEOUT
    prompt=prompt_ids(t,q['question'],condition,templates);segments=[];new_tokens=0;waits=0;natural=False
    header=t.encode('\n<|im_start|>answer\n',add_special_tokens=False)
    wait=t.encode('\nWait',add_special_tokens=False)
    def model_count():return sum(len(s['token_ids']) for s in segments if s['origin']=='model')
    def all_count():return sum(len(s['token_ids']) for s in segments)
    def control(ids):return {'origin':'injected','token_ids':ids,'seconds':0.,'reused':False,'reason':'control','stop_id':None}
    if condition in ('A','B'):
        a=await engine.generate(prompt,NATURAL+ANSWER,EOS,deadline);segments=[a];answer=a
        new_tokens=len(a['token_ids']);reasoning=[]
    else:
        if parent is None:
            r=await engine.generate(prompt,NATURAL,(*EOS,MARKER),deadline);r['phase']='reasoning';segments=[r]
            new_tokens+=len(r['token_ids'])
        else:
            require(parent['question_id']==q['id'],'Wrong C parent')
            require(parent['condition'] in ('C','B2_C'),'Interventions require a saved C parent')
            r=copy.deepcopy(parent['reasoning_segments'][0]);r['reused']=True
            r['source_token_sha256']=digest(parent['reasoning_segments'][0]['token_ids'])
            if condition.startswith('D') or condition=='B2_D1024':
                cap=1024 if condition=='B2_D1024' else int(condition[1:]);r=cutoff_trace(r,cap)
            segments=[r]
            deadline=start+max(0.,TIMEOUT-r['seconds'])
        if condition.startswith('E'):
            for _ in range(int(condition[1:])):
                # A Wait is eligible only at a genuine stop; cap/timeout never causes a Wait.
                last=segments[-1]
                if last['stop_id'] not in (*EOS,MARKER) or last['reason']=='timeout' or time.perf_counter()>=deadline:break
                remaining=min(NATURAL-model_count(),ABSOLUTE-all_count()-len(wait)-len(header)-ANSWER)
                if remaining<=0:break
                segments.append(control(wait));waits+=1
                context=trace_context(prompt,segments,wait)
                r=await engine.generate(context,min(NATURAL,remaining),(*EOS,MARKER),deadline)
                r['phase']='reasoning';segments.append(r);new_tokens+=len(r['token_ids'])
        reasoning=copy.deepcopy(segments)
        context=trace_context(prompt,segments,wait)
        # Structural phase control is retained, but no 'Answer:'/'Final Answer:' text is injected.
        # When the model emitted im_start, let it complete the header naturally.
        last=segments[-1];natural_candidate=last.get('stop_id')==MARKER
        if natural_candidate:
            context.append(MARKER)  # restore the generated stop token removed by trace_context
        else:
            segments.append(control(header));context.extend(header)
        remaining=min(ANSWER,ABSOLUTE-all_count())
        require(remaining>0,'Answer reservation exhausted')
        if last['reason']=='timeout' or time.perf_counter()>=deadline:
            answer={'origin':'model','token_ids':[],'stop_id':None,'reason':'timeout','seconds':0.,'reused':False,'limit':remaining}
        else:answer=await engine.generate(context,remaining,(*EOS,MARKER),deadline)
        answer['phase']='answer';segments.append(answer);new_tokens+=len(answer['token_ids'])
        # Full learned delimiter requires preceding newline, im_start, and generated 'answer\n'.
        prefix=last['token_ids']
        # Newline may share a BPE token with preceding punctuation (e.g. '.\n').
        natural=bool(natural_candidate and decode(t,prefix[:-1]).endswith('\n')
                     and answer['token_ids'][:2]==[9217,198])
    answer_ids=answer['token_ids']
    if natural:answer_ids=answer_ids[2:]
    extraction=extract_final_answer(visible(t,answer_ids))
    generated=[i for s in segments if s['origin']=='model' for i in s['token_ids']]
    reason_phase=sum(len(s['token_ids']) for s in reasoning if s['origin']=='model') if reasoning else None
    reason_tokens=sum(len(s['token_ids'])-int(s['stop_id'] in (*EOS,MARKER)) for s in reasoning if s['origin']=='model') if reasoning else None
    logical_seconds=sum(s['seconds'] for s in segments)
    result={'question_id':q['id'],'condition':condition,'status':'ok','prompt_token_ids':prompt,'prompt':decode(t,prompt),'prompt_sha256':digest(decode(t,prompt)),'prompt_token_sha256':digest(prompt),
            'raw_text':decode(t,[i for s in segments for i in s['token_ids']]),
            'raw_generated_answer':decode(t,answer['token_ids']),
            'segments':segments,'reasoning_segments':reasoning,'generated_token_ids':generated,
            'total_generated_tokens':len(generated),'reasoning_tokens':reason_tokens,'reasoning_phase_generated_tokens':reason_phase,'injected_tokens':all_count()-model_count(),
            'incremental_generated_tokens':new_tokens,'latency_seconds':logical_seconds,
            'incremental_latency_seconds':time.perf_counter()-start,'latency_definition':'shared request scheduling; C prefix time charged logically, D uses recorded time-to-prefix when truncated; incremental wall time separate',
            'stop_reason':answer['reason'],'natural_delimiter':natural,'forced_wait_count':waits,
            'timed_out':any(s['reason']=='timeout' for s in segments),'answer_cap_hit':answer['reason']=='cap' if reasoning else None,
            'reasoning_cap_hit':any(s['reason']=='cap' for s in reasoning) if reasoning else None,
            'safety_cap_hit':(any(s['reason']=='cap' for s in reasoning) and not condition.startswith('D') and condition!='B2_D1024')
                or (not reasoning and answer['reason']=='cap') or all_count()>=ABSOLUTE,
            'early_reasoning_eos':bool(reasoning and reasoning[0]['stop_id'] in EOS),
            'repetition_loop':repetition_rate(generated),'answer_label_injected':False,**extraction}
    require(all_count()<=ABSOLUTE,'Absolute safety ceiling exceeded')
    require(reason_phase is None or reason_phase<=NATURAL,'Cumulative reasoning ceiling exceeded')
    if parent is not None:
        first=result['reasoning_segments'][0]['token_ids'];original=parent['reasoning_segments'][0]['token_ids']
        require(first==original[:len(first)],'Paired prefix diverged')
        if condition.startswith('E'):require(first==original,'E first segment differs from C')
        result['parent_C_sha256']=digest(parent);result['prefix_match']=True
    return result


def math_questions(root):
    import urllib.request,json
    root=Path(root);cfg=assert_identity(root);epoch=1 if cfg['PILOT'] else 5
    require(stage_complete(root,f'dev-{epoch}'),'MATH-500 is sealed until dev format gate passes')
    path=root/'data/math500.json'
    if not path.exists():
        s=read(root/'configs/sources.json')['test_dataset']
        with urllib.request.urlopen(f"https://huggingface.co/datasets/{s['id']}/resolve/{s['revision']}/test.jsonl",timeout=120) as response:
            raw=[__import__('json').loads(line) for line in response if line.strip()]
        rows=[{'id':r['unique_id'],'question':r['problem'],'answer':r['answer']} for r in raw]
        refs=read(root/'manifests/math500_questions.json')['rows']
        require(len(rows)==500 and len({r['id'] for r in rows})==500,'MATH-500 row count mismatch')
        require({r['id']:digest(r['question']) for r in rows}=={r['id']:r['question_sha256'] for r in refs},'MATH questions differ from run 1')
        byid={r['id']:r for r in rows};rows=[byid[r['id']] for r in refs];atomic(path,rows)
    saved=read(path);refs=read(root/'manifests/math500_questions.json')['rows']
    require(len(saved)==500 and {r['id']:digest(r['question']) for r in saved}=={r['id']:r['question_sha256'] for r in refs},'Saved MATH questions differ from frozen manifest')
    atomic(root/'evidence/math500.json',{'dataset':read(root/'configs/sources.json')['test_dataset'],'sha256':sha(path),'rows':500})
    return saved[:20] if cfg['PILOT'] else saved


async def run_group(root,engine,t,rows,conditions,path,namespace):
    root=Path(root);cfg=assert_identity(root);done=unique_rows(path);templates=read(root/'configs/prompts/baseline_v1.json')
    selected=read(root/'engine_policy.json')['selected'];sem=asyncio.Semaphore(selected)
    expected={(q['id'],c) for q in rows for c in conditions}
    require(set(done)<=expected,'Journal contains unexpected IDs/conditions')
    for r in done.values():
        require(r['identity']==identity(root) and r['max_num_seqs']==selected and r['namespace']==namespace,'Resume identity/policy/namespace mismatch')
    for condition in conditions:
        async def one(q):
            key=(q['id'],condition)
            if key in done:
                r=done[key];require(r['identity']==identity(root) and r['max_num_seqs']==selected,'Resume policy mismatch');return
            parent=done.get((q['id'],'B2_C' if condition=='B2_D1024' else 'C')) if condition.startswith(('D','E')) or condition=='B2_D1024' else None
            if condition.startswith(('D','E')) or condition=='B2_D1024':require(parent is not None,'C dependency missing')
            async with sem:
                r=await output(engine,t,q,condition,templates,parent)
                r.update(identity=identity(root),max_num_seqs=selected,namespace=namespace)
                append(path,r);done[key]=r
                print(json.dumps({k:r[k] for k in ('question_id','condition','total_generated_tokens','incremental_latency_seconds','extraction_status')}),flush=True)
        await asyncio.gather(*(one(q) for q in rows))
    require(all((q['id'],c) in done for c in conditions for q in rows),'Incomplete generation matrix')
    return [done[(q['id'],c)] for c in conditions for q in rows]


async def run(root,stage,epoch):
    root=Path(root);cfg=assert_identity(root);t=tokenizer(root);selected=read(root/'engine_policy.json')['selected']
    model=root/'base' if stage=='base' else root/'exports'/f'epoch-{epoch}'
    engine=Engine(root,model,selected)
    try:
        if stage=='dev':
            rows=read(root/'data/development.json')  # all 100, including pilot; no test leakage
            path=root/'outputs'/f'dev-{epoch}.jsonl'
            results=await run_group(root,engine,t,rows,['C'],path,f'dev-{epoch}')
            # Every epoch is measured, but only the fixed primary epoch gates MATH-500: an
            # early epoch that has not learned the delimiter yet must not stop the 5-epoch run.
            primary=1 if cfg['PILOT'] else 5;metrics=root/'metrics'/f'dev-format-{epoch}.json'
            record={'epoch':epoch,'denominator':len(results),'natural_delimiter_fraction':sum(r['natural_delimiter'] for r in results)/len(results),
                    'extractable_fraction':sum(r['extracted_answer'] is not None for r in results)/len(results),
                    'safety_ceiling_fraction':sum(r['safety_cap_hit'] for r in results)/len(results),
                    'primary_epoch':primary,'gate':'enforced before MATH-500' if epoch==primary else f'diagnostic only; enforced at epoch {primary}'}
            artifacts=[path,metrics];override=root/'format_gate_override.json'
            if epoch==primary and record['natural_delimiter_fraction']==0 and override.exists():
                record['gate_override']=read(override);artifacts.append(override)
            atomic(metrics,record);print(json.dumps(record),flush=True)
            if epoch==primary:
                require(record['natural_delimiter_fraction']>0 or override.exists(),
                    'FAIL: zero naturally emitted learned delimiters at the primary epoch; MATH-500 stays sealed. '
                    'Training is kept. To evaluate this model anyway, run the optional override cell, then re-run the launch cell.')
            elif record['natural_delimiter_fraction']==0:
                print(f'NOTE: epoch {epoch} emitted no natural delimiter on dev; recorded, training continues.',flush=True)
            seal(root,f'dev-{epoch}',artifacts);return
        rows=math_questions(root)
        conditions=['A','B','B2_C','B2_D1024'] if stage=='base' else ['C','D1024'] if stage=='curve' else list(CORE[2:])
        path=root/'outputs'/(f'curve-{epoch}.jsonl' if stage=='curve' else stage+'.jsonl')
        await run_group(root,engine,t,rows,conditions,path,stage+f'-epoch-{epoch}')
        seal(root,f'{stage}-{epoch}',[path])
    finally:
        engine.close()


def engine_probe(root,selected):
    """Select batch capacity before committing any evaluated output; never mix policies.

    Runs on the pinned base before training: merged exports have identical architecture,
    shapes and BF16 dtype, so memory is the same, and a vLLM problem surfaces in minutes."""
    root=Path(root);t=tokenizer(root)
    async def probe():
        e=Engine(root,root/'base',selected)
        try:
            rows=read(root/'data/development.json')
            # Long prefill with actual in-vocabulary dev tokens; these are capacity probes, not scored outputs.
            ids=max(rows,key=lambda r:len(r['input_ids']))['input_ids']
            async def one():return await e.generate(ids,8,EOS,time.perf_counter()+TIMEOUT)
            results=await asyncio.gather(*(one() for _ in range(selected)))
            require(all(r['reason']!='timeout' for r in results),'Capacity probe timed out')
        finally:
            e.close()
    asyncio.run(probe())
