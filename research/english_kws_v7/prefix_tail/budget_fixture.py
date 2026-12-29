"""Full 96-step per-arm random feature wiring test; absolutely not speech training."""
from __future__ import annotations
import ast,copy,hashlib,json,math,sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import torch
from contract import verified_schedule
from test_contract import fixture,bind
from paired_loss import paired_loss

def h(b):return hashlib.sha256(b).hexdigest()
def tensor_state(model):
    digest=hashlib.sha256()
    for k,p in model.state_dict().items():
        digest.update(k.encode());digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
def build_upstream(path):
    raw=Path(path).read_bytes()
    tree=ast.parse(raw);nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='build_model']
    if len(nodes)!=1:raise ValueError("exact upstream builder")
    def need(ok,reason):
        if not ok:raise ValueError(reason)
    namespace={'need':need,'PARAMETERS':43876}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['build_model'],h(raw),h(ast.dump(nodes[0],include_attributes=False).encode())
def pointers(model):return {p.data_ptr() for p in model.parameters()}
def schedule(candidate):
    # Constructed metadata fixture; real admission cannot be manufactured by this.
    return verified_schedule(**bind(*fixture(candidate)))
def make_inputs(s,candidate,seed):
    torch.manual_seed(seed)
    ids=sorted({m['id'] for x in s['steps'] for m in x['members']})
    ff={i:torch.rand(35,40) for i in ids} # arbitrary fixture tensors, not audio
    a=torch.cat(list(ff.values()),dim=0);mean=a.mean(0);scale=a.std(0,unbiased=False).clamp_min(1e-5)
    def gain(x,g):
        return torch.log1p(torch.expm1(x)*g*g)
    arrays=[];digests=[]
    for row in s['steps']:
        x=torch.stack([(gain(ff[m['id']],row['gain'])-mean)/scale for m in row['members']])
        assert x.shape==(4,35,40)
        arrays.append(x);digests.append(h(x.contiguous().numpy().tobytes()))
    return arrays,digests
def run_arm(model,other,s,arrays,digests,seed,arm,weight):
    before_other=tensor_state(other);before=tensor_state(model)
    opt=torch.optim.AdamW(model.parameters(),lr=0.00012,weight_decay=0.001)
    trace=[];calls=0;rows=0;frames=0
    for step,(row,x,dig) in enumerate(zip(s['steps'],arrays,digests)):
        if row['logical_step']!=step or h(x.contiguous().numpy().tobytes())!=dig:raise ValueError("input schedule mismatch")
        torch.manual_seed(seed+step);model.train()
        opt.zero_grad(set_to_none=True)
        logits=model(x).unsqueeze(0);calls+=1
        lengths=torch.full((1,4),x.shape[1],dtype=torch.long)
        z=paired_loss(logits,lengths,arm=arm,auxiliary_weight=weight,margin=0.5)
        z.total.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True))
        if not math.isfinite(norm):raise ValueError("nonfinite fixture gradient")
        opt.step();rows+=4;frames+=int(lengths.sum())
        trace.append({'step':step,'input_sha256':dig,'gain':row['gain'],'primary':float(z.primary.detach()),'aux':float(z.auxiliary.detach()),'total':float(z.total.detach()),'grad_norm':norm})
    after=tensor_state(model)
    if calls!=96 or rows!=384 or frames!=384*35 or after==before or tensor_state(other)!=before_other:
        raise ValueError("fixture budget/isolation")
    return {'arm':arm,'weight':weight,'logical_updates':96,'packed_model_calls':calls,'row_presentations':rows,'valid_frames':frames,'other_model_unchanged':True,
            'initial_sha':before,'final_sha':after,'trace':trace}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--upstream-source',default=str(HERE.parents[2]/'training'/'english_kws_dual_track_v7_train.py'))
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    build,source_hash,ast_hash=build_upstream(args.upstream_source)
    report={'scope':'RANDOM FEATURE FIXTURE ONLY - no PCM files, no real trained weight, no external source, no promotion','source_sha':source_hash,'builder_ast_sha':ast_hash,'torch':torch.__version__,'candidates':{}}
    for c,seed in [('MERO',804),('VOSEN',805)]:
        s=schedule(c);arrays,digests=make_inputs(s,c,seed)
        torch.manual_seed(seed);baseline=build(torch)
        aux=copy.deepcopy(baseline)
        assert not pointers(baseline)&pointers(aux) and tensor_state(baseline)==tensor_state(aux)
        # A zero-weight control compares the identical starting model and RNG
        # for one actual optimizer step, including dropout and clipping.
        m=copy.deepcopy(baseline);n=copy.deepcopy(baseline)
        opts=[torch.optim.AdamW(z.parameters(),lr=.00012,weight_decay=.001) for z in (m,n)]
        for arm,z,opt in zip(('baseline','auxiliary'),(m,n),opts):
            torch.manual_seed(seed+10000);z.train();opt.zero_grad(set_to_none=True)
            r=paired_loss(z(arrays[0]).unsqueeze(0),torch.full((1,4),35),arm=arm,auxiliary_weight=0.,margin=.5)
            r.total.backward();torch.nn.utils.clip_grad_norm_(z.parameters(),5.0,error_if_nonfinite=True);opt.step()
        if tensor_state(m)!=tensor_state(n):raise ValueError("zero weight update parity")
        a=run_arm(baseline,aux,s,arrays,digests,seed+10000,'baseline',0.)
        b=run_arm(aux,baseline,s,arrays,digests,seed+10000,'auxiliary',.25)
        if a['initial_sha']!=b['initial_sha'] or a['final_sha']==b['final_sha'] or [z['input_sha256'] for z in a['trace']]!=[z['input_sha256'] for z in b['trace']]:
            raise ValueError("paired isolation/input binding/gradient distinction")
        report['candidates'][c]={'same_fixture_schedule_sha':s['schedule_sha256'],'same_initial_parameters':True,'disjoint_storage':True,'zero_weight_first_update_exact':True,'arms':[a,b]}
    p=Path(args.output)
    with p.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({'scope':report['scope'],'candidates':{c:{'zero_weight_first_update_exact':v['zero_weight_first_update_exact'],'arms':[{k:r[k] for k in ('arm','logical_updates','packed_model_calls','row_presentations','valid_frames','other_model_unchanged')} for r in v['arms']]} for c,v in report['candidates'].items()}},indent=2))
if __name__=='__main__':main()
