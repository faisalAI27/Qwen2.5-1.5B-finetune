"""CPU/static tests only. Synthetic engine output is never reported as model evidence."""
import asyncio
import base64
import contextlib
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.run2.common import *
from scripts.run2.inference import output,run_group


def fixture(root,pilot=True):
    params={'PILOT':pilot,'SEED':42,'TRAIN_MODE':'auto','MAX_NUM_SEQS':64,'EVAL_ALL_EPOCHS':False,'HOURLY_PRICE':.4}
    atomic(root/'payload_manifest.json',{})
    atomic(root/'config.json',{'identity':digest({'parameters':params,'payload':{}}),'parameters':params})
    atomic(root/'engine_policy.json',{'requested':64,'selected':64})
    atomic(root/'configs/prompts/baseline_v1.json',read(ROOT/'configs/prompts/baseline_v1.json'))
    return params


class FakeTokenizer:
    def __len__(self):return 151665
    def apply_chat_template(self,messages,**kwargs):return 'baseline' if len(messages)>1 else 'structured'
    def encode(self,text,**kwargs):
        return {'\n<|im_start|>answer\n':[198,151644,9217,198],'\nWait':[198,99],
                'baseline':[1],'structured<|im_start|>think\n':[2]}.get(text,[2])
    def decode(self,ids,skip_special_tokens=False):
        return ''.join({23:'Answer: 2',9217:'answer',198:'\n',151644:'' if skip_special_tokens else '<|im_start|>',
                       151645:'' if skip_special_tokens else '<|im_end|>'}.get(i,'x') for i in ids)


class FakeEngine:
    def __init__(self,stop=MARKER,cap=False):self.calls=[];self.stop=stop;self.cap=cap
    def close(self):pass
    async def generate(self,context,limit,stops,deadline):
        self.calls.append((list(context),limit,tuple(stops),deadline))
        if context==[2] or context[-1]==99:
            ids=[70]*limit if self.cap else list(range(100,700))+[198,self.stop]
        elif context==[1]:ids=[23,151645]
        elif context[-1]==MARKER:ids=[9217,198,23,151645]
        else:ids=[23,151645]
        assert len(ids)<=limit
        stop=ids[-1] if ids[-1] in stops else None
        return {'origin':'model','token_ids':ids,'stop_id':stop,'reason':'stop' if stop else 'cap','seconds':.25,
                'reused':False,'limit':limit,'token_elapsed_seconds':[.25*(i+1)/len(ids) for i in range(len(ids))]}


class Contracts(unittest.TestCase):
    def test_epoch_coverage_and_schedule(self):
        rows=[{'input_ids':[1]*(i%10+1)} for i in range(896)]
        a=epoch_windows(rows,42,1);b=epoch_windows(rows,42,2)
        self.assertNotEqual(a,b);self.assertEqual(a,epoch_windows(rows,42,1))
        self.assertEqual(sorted(i for group in a for i in group),list(range(896)))
        self.assertEqual(lr_factor(0),0);self.assertEqual(lr_factor(14),1);self.assertEqual(lr_factor(280),0)
        self.assertTrue(all(lr_factor(i)>=lr_factor(i+1) for i in range(14,280)))

    def test_journal_torn_and_committed_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'out.jsonl';append(p,{'question_id':'x','condition':'C'})
            with p.open('ab') as f:f.write(b'{"partial')
            self.assertEqual(len(unique_rows(p)),1);self.assertTrue(list(Path(d).glob('*.torn-*')))
            append(p,{'question_id':'x','condition':'C'})
            with self.assertRaisesRegex(ValueError,'Duplicate'):unique_rows(p)
            p.write_text('{bad}\n')
            with self.assertRaisesRegex(ValueError,'Corrupt committed'):journal(p)

    def test_config_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root);assert_identity(root)
            c=read(root/'config.json');c['parameters']['PILOT']=False;atomic(root/'config.json',c)
            with self.assertRaisesRegex(ValueError,'Config changed'):assert_identity(root)

    def test_counterfactual_prefix_and_budget(self):
        async def scenario():
            t=FakeTokenizer();engine=FakeEngine();q={'id':'x','question':'q'}
            templates=read(ROOT/'configs/prompts/baseline_v1.json')
            c=await output(engine,t,q,'C',templates)
            self.assertTrue(c['natural_delimiter']);self.assertEqual(c['extracted_answer'],'2')
            before=len(engine.calls);d=await output(engine,t,q,'D256',templates,c)
            self.assertEqual(len(engine.calls)-before,1)  # only an answer, no second reasoning trajectory
            self.assertEqual(d['reasoning_segments'][0]['token_ids'],c['reasoning_segments'][0]['token_ids'][:256])
            self.assertEqual(d['reasoning_tokens'],256);self.assertTrue(d['reasoning_cap_hit']);self.assertFalse(d['safety_cap_hit'])
            self.assertLess(d['reasoning_segments'][0]['seconds'],c['reasoning_segments'][0]['seconds'])
            for name,n in [('E1',1),('E2',2)]:
                e=await output(engine,t,q,name,templates,c)
                self.assertEqual(e['reasoning_segments'][0]['token_ids'],c['reasoning_segments'][0]['token_ids'])
                self.assertEqual(e['forced_wait_count'],n)
                self.assertLessEqual(e['total_generated_tokens']+e['injected_tokens'],ABSOLUTE)
                self.assertEqual(e['incremental_generated_tokens'],e['total_generated_tokens']-c['reasoning_phase_generated_tokens'])
            self.assertFalse(d['answer_label_injected'])
        asyncio.run(scenario())

    def test_eos_does_not_pass_delimiter_gate_and_cap_never_waits(self):
        async def scenario():
            q={'id':'x','question':'q'};templates=read(ROOT/'configs/prompts/baseline_v1.json');t=FakeTokenizer()
            c=await output(FakeEngine(stop=151645),t,q,'C',templates)
            self.assertFalse(c['natural_delimiter']);self.assertEqual(c['extracted_answer'],'2')
            engine=FakeEngine(cap=True);c=await output(engine,t,q,'C',templates)
            e=await output(engine,t,q,'E2',templates,c)
            self.assertEqual(e['forced_wait_count'],0);self.assertTrue(c['safety_cap_hit'])
        asyncio.run(scenario())

    def test_wait_has_cumulative_8192_reasoning_budget(self):
        async def scenario():
            t=FakeTokenizer();templates=read(ROOT/'configs/prompts/baseline_v1.json');q={'id':'x','question':'q'}
            engine=FakeEngine();c=await output(engine,t,q,'C',templates)
            trace=c['reasoning_segments'][0];trace['token_ids']=[70]*8000+[198,MARKER]
            trace['token_elapsed_seconds']=[.25]*len(trace['token_ids']);c['reasoning_phase_generated_tokens']=len(trace['token_ids'])
            capped=FakeEngine(cap=True)
            e=await output(capped,t,q,'E2',templates,c)
            self.assertEqual(e['reasoning_phase_generated_tokens'],8192)
            self.assertEqual(e['forced_wait_count'],1);self.assertTrue(e['safety_cap_hit'])
            self.assertEqual(capped.calls[0][1],190)
        asyncio.run(scenario())

    def test_natural_delimiter_accepts_newline_merged_with_punctuation(self):
        from transformers import AutoTokenizer
        t=AutoTokenizer.from_pretrained(ROOT/'data/raw/tokenizer',local_files_only=True)
        prefix=t.encode('Done.\n<|im_start|>',add_special_tokens=False)
        self.assertNotEqual(prefix[-2],198)  # newline is merged into punctuation in the real Qwen tokenizer
        class BoundaryEngine(FakeEngine):
            async def generate(self,context,limit,stops,deadline):
                r=await super().generate(context,limit,stops,deadline)
                if limit==NATURAL:r['token_ids']=prefix
                else:r['token_ids']=t.encode('answer\nAnswer: 2<|im_end|>',add_special_tokens=False)
                r['stop_id']=r['token_ids'][-1];r['reason']='stop'
                return r
        q={'id':'x','question':'Compute 1+1.'}
        r=asyncio.run(output(BoundaryEngine(),t,q,'C',read(ROOT/'configs/prompts/baseline_v1.json')))
        self.assertTrue(r['natural_delimiter']);self.assertEqual(r['extracted_answer'],'2')

    def test_generation_resume_skips_finished_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root);p=root/'outputs/test.jsonl';engine=FakeEngine()
            rows=[{'id':str(i),'question':'q'} for i in range(3)]
            async def scenario():
                first=await run_group(root,engine,FakeTokenizer(),rows,['C','D256','E2'],p,'synthetic')
                calls=len(engine.calls);second=await run_group(root,engine,FakeTokenizer(),rows,['C','D256','E2'],p,'synthetic')
                self.assertEqual(first,second);self.assertEqual(calls,len(engine.calls));self.assertEqual(len(journal(p)),9)
            with contextlib.redirect_stdout(io.StringIO()):asyncio.run(scenario())

    def test_zero_delimiter_gate_blocks_math(self):
        import scripts.run2.inference as inference
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root);atomic(root/'data/development.json',[{'id':str(i),'question':'q'} for i in range(100)])
            with patch.object(inference,'tokenizer',return_value=FakeTokenizer()),patch.object(inference,'Engine',return_value=FakeEngine(stop=151645)),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'zero naturally emitted'):asyncio.run(inference.run(root,'dev',1))
            self.assertEqual(len(journal(root/'outputs/dev-1.jsonl')),100)
            with self.assertRaisesRegex(ValueError,'sealed'):inference.math_questions(root)
            self.assertFalse((root/'data/math500.json').exists())

    def test_full_run_gates_only_primary_epoch_and_records_override(self):
        import scripts.run2.inference as inference
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root,pilot=False);atomic(root/'data/development.json',[{'id':str(i),'question':'q'} for i in range(100)])
            with patch.object(inference,'tokenizer',return_value=FakeTokenizer()),patch.object(inference,'Engine',return_value=FakeEngine(stop=151645)),contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(inference.run(root,'dev',1))  # early epoch: recorded, never stops training
                self.assertTrue(stage_complete(root,'dev-1'))
                early=read(root/'metrics/dev-format-1.json')
                self.assertEqual(early['natural_delimiter_fraction'],0);self.assertIn('diagnostic',early['gate'])
                with self.assertRaisesRegex(ValueError,'zero naturally emitted'):asyncio.run(inference.run(root,'dev',5))
                self.assertFalse(stage_complete(root,'dev-5'))
                with self.assertRaisesRegex(ValueError,'sealed'):inference.math_questions(root)
                atomic(root/'format_gate_override.json',{'reason':'synthetic test'})
                asyncio.run(inference.run(root,'dev',5))  # resumes committed IDs, then passes with recorded override
            self.assertTrue(stage_complete(root,'dev-5'));self.assertEqual(len(journal(root/'outputs/dev-5.jsonl')),100)
            self.assertEqual(read(root/'metrics/dev-format-5.json')['gate_override'],{'reason':'synthetic test'})
            self.assertIn('format_gate_override.json',read(root/'stages/dev-5.json')['artifacts'])

    def test_engine_probe_runs_on_base_before_any_training(self):
        from unittest.mock import MagicMock,call
        from scripts.run2.driver import Pipeline
        import scripts.run2.inference as inference
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root,pilot=False);p=Pipeline(root);order=MagicMock()
            with patch.object(p,'select_engine',order.engine),patch.object(p,'worker',order.worker):p.experiment()
            self.assertEqual(order.mock_calls[0][0],'engine')
            self.assertEqual(order.mock_calls[1],call.worker('train',1))
            atomic(root/'data/development.json',[{'id':'x','question':'q','input_ids':[1,2,3]}])
            with patch.object(inference,'tokenizer',return_value=FakeTokenizer()),patch.object(inference,'Engine',return_value=FakeEngine()) as engine:
                inference.engine_probe(root,16)
            self.assertEqual(engine.call_args.args[1],root/'base')

    def test_failure_archive_has_diagnostics_not_weights(self):
        from scripts.run2 import driver
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root);(root/'base').mkdir();(root/'base/weights.safetensors').write_bytes(b'not real weights')
            with patch.object(driver.Pipeline,'run',side_effect=RuntimeError('synthetic failure')),patch.object(driver,'telemetry'),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):driver.main(root)
            self.assertEqual(read(root/'status.json')['state'],'failed')
            with zipfile.ZipFile(root/'results.zip') as z:
                self.assertIsNone(z.testzip());self.assertIn('status.json',z.namelist());self.assertNotIn('base/weights.safetensors',z.namelist())
            self.assertEqual((root/'results.zip.sha256').read_text().split()[0],sha(root/'results.zip'))

    def test_oom_replay_archives_whole_evaluation_not_training(self):
        from scripts.run2.driver import Pipeline
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root)
            atomic(root/'checkpoints/epoch-1/metrics.json',{'keep':'training checkpoint'})
            for name in ('dev-1','base-1','adapted-1','grade','analyze','train-1','export-1'):
                atomic(root/'stages'/(name+'.json'),{'status':'synthetic'})
            append(root/'outputs/adapted.jsonl',{'question_id':'x','condition':'C'})
            atomic(root/'metrics/dev-format-1.json',{'denominator':100})
            p=Pipeline(root)
            with contextlib.redirect_stdout(io.StringIO()):p.reset_evaluation(32);p.reset_evaluation()
            self.assertFalse((root/'outputs').exists());self.assertFalse((root/'stages/dev-1.json').exists())
            self.assertTrue((root/'stages/train-1.json').exists());self.assertTrue((root/'stages/export-1.json').exists())
            self.assertTrue((root/'checkpoints/epoch-1/metrics.json').exists())
            plan=read(root/'engine_restart.json');self.assertEqual(plan['next_candidate'],32)
            self.assertTrue((root/plan['archive']/'outputs/adapted.jsonl').exists())
            fake_log=root/'probe.log';fake_log.write_text('ok')
            with patch.object(p,'worker',return_value=(0,fake_log)) as worker:
                p.select_engine();self.assertEqual(worker.call_args.kwargs['maxseq'],32)
            self.assertEqual(read(root/'engine_policy.json')['selected'],32)

    def test_notebook_payload_matches_sources_and_cells_compile(self):
        nb=read(ROOT/'notebooks/run2_s1_training_evaluation_A2000.ipynb')
        import ast
        packed=None
        for i,c in enumerate(nb['cells']):
            if c['cell_type']!='code':continue
            source=''.join(c['source']);compile(source,f'cell-{i}','exec')
            for node in ast.parse(source).body:
                if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id=='PAYLOAD_B64' for n in node.targets):packed=base64.b64decode(ast.literal_eval(node.value))
        # The A2000 notebook is the one that ran. Its metadata payload hash predates the hand-applied
        # merge-check fix, so compare the embedded files themselves with the repository sources.
        self.assertIsNotNone(packed)
        payload=json.loads(gzip.decompress(packed))
        for name,data in payload.items():
            decoded=base64.b64decode(data)
            if name!='scripts/__init__.py':self.assertEqual(decoded,(ROOT/name).read_bytes(),name)
            if name.endswith('.py'):compile(decoded,name,'exec')


class TrainingMath(unittest.TestCase):
    def test_optimizer_scheduler_resume_and_adapter_merge(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from peft import LoraConfig,get_peft_model
        from scripts.run2.train import causal_loss,optimizer_for
        torch.manual_seed(9);torch.set_num_threads(2)
        cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=48,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64)
        model=get_peft_model(Qwen2ForCausalLM(cfg),LoraConfig(task_type='CAUSAL_LM',r=4,lora_alpha=8,lora_dropout=0,target_modules='all-linear'))
        names=[n for n,p in model.named_parameters() if p.requires_grad]
        for suffix in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):
            self.assertTrue(any(suffix in n for n in names))
        opt=optimizer_for(model,'lora');sch=torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
        x=torch.randint(0,64,(1,15));y=x.clone();y[:,:4]=-100
        def step(m,o,s):
            m.train();o.zero_grad();loss=causal_loss(m,x,y,4);loss.backward();o.step();s.step()
        for _ in range(3):step(model,opt,sch)
        resumed=copy.deepcopy(model);opt2=optimizer_for(resumed,'lora');sch2=torch.optim.lr_scheduler.LambdaLR(opt2,lr_factor)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.pt';torch.save({'optimizer':opt.state_dict(),'scheduler':sch.state_dict()},path)
            state=torch.load(path,weights_only=False);opt2.load_state_dict(state['optimizer']);sch2.load_state_dict(state['scheduler'])
        step(model,opt,sch);step(resumed,opt2,sch2)
        self.assertEqual(sch.last_epoch,4);self.assertEqual(sch.state_dict(),sch2.state_dict())
        for p,q in zip(model.parameters(),resumed.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
        model.eval()
        with torch.no_grad():before=model(x).logits;merged=model.merge_and_unload(safe_merge=True);after=merged(x).logits
        torch.testing.assert_close(before,after,atol=1e-6,rtol=1e-5)

    def test_chunked_loss_matches_native_loss_and_gradients(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from scripts.run2.train import causal_loss
        torch.manual_seed(7);torch.set_num_threads(2)
        cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=48,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,tie_word_embeddings=True)
        a=Qwen2ForCausalLM(cfg);b=copy.deepcopy(a);a.train();b.train()
        x=torch.randint(0,64,(1,19));y=x.clone();y[:,:7]=-100
        native=a(input_ids=x,labels=y,use_cache=False).loss;custom=causal_loss(b,x,y,chunk=4)
        torch.testing.assert_close(custom,native);native.backward();custom.backward()
        for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(na,nb);torch.testing.assert_close(pa.grad,pb.grad,atol=1e-6,rtol=1e-5)
        # Native checkpointed transformer recomputation plus chunked head remains differentiable.
        b.zero_grad();b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        loss=causal_loss(b,x,y,chunk=4);loss.backward()
        torch.testing.assert_close(loss,native)

    def test_exact_frozen_data_denominator(self):
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        from s1small.formatting import make_training_example
        source=ROOT/'data/raw/s1k/data/train-00000-of-00001.parquet'
        if not source.exists():self.skipTest('Local pinned s1K unavailable; notebook enforces runtime check')
        rows=pq.read_table(source).to_pylist();t=AutoTokenizer.from_pretrained(ROOT/'data/raw/tokenizer',local_files_only=True)
        eligible=read(ROOT/'manifests/s1k_eligibility.json');counts={};maximum=0
        for split in ('train','development'):
            targets=0;inputs=0
            for ref in eligible[split]:
                r=rows[ref['source_row']];self.assertEqual(digest(r),ref['row_sha256'])
                e=make_training_example(r,t,max_length=9216)
                self.assertEqual(e['labels'][-2:],[151645,198])
                self.assertTrue(all(v==-100 for v in e['labels'][:e['prompt_tokens']]))
                self.assertEqual(e['labels'][e['prompt_tokens']:],e['input_ids'][e['prompt_tokens']:])
                targets+=sum(v!=-100 for v in e['labels'][1:]);inputs+=len(e['input_ids']);maximum=max(maximum,len(e['input_ids']))
            counts[split]=(len(eligible[split]),targets,inputs)
        self.assertEqual(counts['train'],(896,4926536,5066380));self.assertEqual(counts['development'][0:2],(100,555371));self.assertEqual(maximum,9109)


class AnalysisIntegration(unittest.TestCase):
    def test_twenty_question_matrix_grade_analysis_package(self):
        from scripts.run2.analyze import grade,analyze
        from scripts.run2.package import package
        from s1small.grading import grader_manifest
        try:grader_manifest()
        except (ImportError,ValueError) as e:self.skipTest(str(e))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root);rows=[{'id':str(i),'question':'q','answer':'2'} for i in range(20)]
            atomic(root/'data/math500.json',rows)
            async def scenario():
                for name,conditions in [('base',['A','B','B2_C','B2_D1024']),('adapted',list(CORE[2:]))]:
                    await run_group(root,FakeEngine(),FakeTokenizer(),rows,conditions,root/'outputs'/(name+'.jsonl'),'SYNTHETIC_TEST_ONLY')
            with contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(scenario());grade(root);analyze(root);package(root)
            report=read(root/'analysis/statistics.json');self.assertEqual(report['denominator'],20)
            self.assertEqual(len(report['summaries']),11)
            self.assertTrue(all(r['complete'] and r['accuracy']==1 for r in report['summaries'].values()))
            self.assertEqual(sum(len(journal(p)) for p in (root/'grades').glob('*.jsonl')),220)
            self.assertTrue((root/'analysis/figure1-accuracy-cost.png').exists())
            self.assertTrue((root/'analysis/figure2-paired-transitions.png').exists())
            before=sha(root/'grades/base.jsonl')
            with contextlib.redirect_stdout(io.StringIO()):grade(root)
            self.assertEqual(before,sha(root/'grades/base.jsonl'))

if __name__=='__main__':unittest.main()
