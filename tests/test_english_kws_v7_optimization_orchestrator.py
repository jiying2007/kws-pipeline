"""Constructed process-contract tests: never fit or predict any model."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "research" / "english_kws_v7" / "ordered_posterior" / "run_optimization_audit.py"
spec=importlib.util.spec_from_file_location('audit_orchestrator_under_test',PATH)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Contracts(unittest.TestCase):
    def exercise(self,fail=None):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root=Path(temporary.name);planpath=root/'PLAN.json';planpath.write_text('{}')
        plan={'parallel_workers':3,'maximum_seconds':5400}
        original={'splits':[{'name':f'split-{i}','kind':'parent','test':[i]} for i in range(9)]}
        originals={'COMPLETED.json':{'oof144_candidate':{}}}
        base=SimpleNamespace(BASELINE_LIMIT='fixture')
        seen=[];active=set();peak=[0];evaluated=[]
        class Child:
            def __init__(self,args,**kwargs):
                self.name=args[args.index('--split')+1];self.pid=len(seen)+100
                self.ticks=0;self.stopped=False
                folder=Path(args[args.index('--output')+1]);folder.mkdir()
                (folder/'model.npz').write_bytes(b'constructed process fixture, not a model')
                (folder/'RETURNED.json').write_text('{}')
                seen.append(self);active.add(self.name);peak[0]=max(peak[0],len(active))
            def poll(self):
                if self.stopped:return -15
                self.ticks+=1
                if self.ticks<2:return None
                active.discard(self.name)
                return 1 if self.name==fail else 0
            def terminate(self):self.stopped=True;active.discard(self.name)
            def kill(self):self.terminate()
            def wait(self,timeout=None):self.stopped=True;active.discard(self.name);return -15
        def evaluation(*args):
            self.assertEqual(len(seen),9)
            self.assertFalse(active)
            evaluated.append(True)
            # Scientific failure does not stop scheduling or choose a checkpoint.
            reports=[{'split':s['name'],'kind':'parent','model_sha256':'a'*64,'fit':{'converged':False}} for s in original['splits']]
            return reports,{}, {}, {'all_development_gates':False}
        output=root/'result'
        with patch.object(m,'context',return_value=(plan,original,base,planpath,{'optimization_audit.py':root/'worker.py'},originals)), \
             patch.object(m.subprocess,'Popen',Child),patch.object(m.time,'sleep'),patch.object(m,'evaluate',side_effect=evaluation):
            if fail:
                with self.assertRaisesRegex(ValueError,'worker technical failure'):
                    m.execute(planpath,'a'*64,output)
            else:m.execute(planpath,'a'*64,output)
        return output,seen,peak[0],evaluated
    def test_all_nine_without_outcome_selection(self):
        output,seen,peak,evaluated=self.exercise()
        self.assertEqual([x.name for x in seen],[f'split-{i}' for i in range(9)])
        self.assertEqual(peak,3);self.assertEqual(evaluated,[True])
        complete=json.loads((output/'COMPLETED.json').read_text())
        self.assertEqual(complete['actual_new_fits'],9)
        self.assertFalse(complete['development_progress'])
        self.assertFalse(complete['product_qualification'])
    def test_technical_failure_prevents_any_heldout_evaluation(self):
        output,seen,peak,evaluated=self.exercise(fail='split-2')
        self.assertEqual(len(seen),3);self.assertLessEqual(peak,3)
        self.assertFalse(evaluated);self.assertFalse((output/'COMPLETED.json').exists())
        self.assertFalse(json.loads((output/'FAILED.json').read_text())['automatic_retry'])
    def test_exclusive_write_preserves_original_return(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'RETURNED.json';m.write(p,{'first':True})
            with self.assertRaises(FileExistsError):m.write(p,{'first':False})
            self.assertEqual(m.read(p),{'first':True})
    def test_duplicate_and_nonfinite_plan_json_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'PLAN.json'
            for text in ('{"fits":9,"fits":8}','{"number":NaN}'):
                p.write_text(text)
                with self.assertRaises(ValueError):m.read(p)

if __name__=='__main__':unittest.main()
