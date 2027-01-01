"""Role-shared physical placement with paired PCM, identical seam-only controls.
Full sentence arm is independent TTS, not the splice rendered as a sentence.
No target or human recordings."""
import sys,json,glob,hashlib,collections
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent
sys.path[:0]=[str(R/'v1310_kitten'),str(R/'v1319_lexical/deps'),str(R/'v1347_reciprocal')]
from native import encode,style_row
from data import bodyspan,INV
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
A=R/'v1317_new_roots/assets/piper';B=R/'v1310_kitten/assets';VOC=J(B/'vocab.json')
F={
'TRAIN':[
('dell','yell','D EH1 L','Y EH1 L'),('pest','test','P EH1 S T','T EH1 S T'),('dock','rock','D AA1 K','R AA1 K'),('den','pen','D EH1 N','P EH1 N'),
('pit','pet','P IH1 T','P EH1 T'),('cot','cut','K AA1 T','K AH1 T'),('bat','but','B AE1 T','B AH1 T'),('lock','luck','L AA1 K','L AH1 K'),
('sap','sack','S AE1 P','S AE1 K'),('lap','lack','L AE1 P','L AE1 K'),('mob','mop','M AA1 B','M AA1 P'),('web','wed','W EH1 B','W EH1 D')],
'CAL':[
('fox','box','F AA1 K S','B AA1 K S'),('fist','fast','F IH1 S T','F AE1 S T'),('rag','rat','R AE1 G','R AE1 T'),
('bun','dun','B AH1 N','D AH1 N'),('bog','big','B AA1 G','B IH1 G'),('sag','sat','S AE1 G','S AE1 T')],
'LOCKED':[
('cash','dash','K AE1 SH','D AE1 SH'),('hog','hag','HH AA1 G','HH AE1 G'),('fog','fop','F AA1 G','F AA1 P'),
('sun','fun','S AH1 N','F AH1 N'),('peg','pig','P EH1 G','P IH1 G'),('wig','wit','W IH1 G','W IH1 T')]
}
C={'TRAIN':[('say','S EY1','again','AH0 G EH1 N'),('tell','T EH1 L','now','N AW1')],
'CAL':[('please say','P L IY1 Z|S EY1','once','W AH1 N S'),('repeat','R IH0 P IY1 T','today','T AH0 D EY1')],
'LOCKED':[('now say','N AW1|S EY1','slowly','S L OW1 L IY0'),('please tell','P L IY1 Z|T EH1 L','tomorrow','T AH0 M AA1 R OW2')]}
# Equal-length body slot is global across words/roles, independent random offsets.
SLOT=32000
def place(pre,body,post,startgap,offset):
    if offset+len(body)>SLOT:raise ValueError(('slot overflow',offset,len(body)))
    slot=np.zeros(SLOT,np.int16);slot[offset:offset+len(body)]=body
    z=np.concatenate([np.zeros(3200,np.int16),pre,np.zeros(startgap,np.int16),slot,post,np.zeros(3200,np.int16)])
    s=3200+len(pre)+startgap
    return z,(s,s+SLOT),(s+offset,s+offset+len(body))
def check_words():
    old=set()
    for f in glob.glob(str(R/'v13*/manifest.json'))+glob.glob(str(R/'v13*/*renders.json')):
        if Path(f).parent==P:continue
        try:
            for r in J(Path(f)).get('rows',[]):
                if isinstance(r.get('body'),str):old.add(r['body'])
                old.update(x for x in r.get('words',[])if isinstance(x,str))
        except (ValueError,AttributeError,TypeError):pass
    w=[v for fs in F.values() for a in fs for v in a[:2]]
    if len(set(w))!=len(w)or old&set(w):raise ValueError(('word overlap',sorted(old&set(w))))
    return len(old)
def main():
    import onnxruntime as ort
    from piper_tts import PiperVoice
    checked=check_words()
    if sha(A/'piper.onnx')!='10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195' or sha(A/'piper.json')!='b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3':raise ValueError('Piper identity')
    v=J(B/'model-blobs.json');mp=B/'kitten_tts_2_pico_en.onnx';meta={r['rfilename']:r for r in v['siblings']}
    if v['sha']!='a5632deac7d92f6178db814d933eba746a97f2dc'or sha(mp)!=meta[mp.name]['lfs']['sha256']:raise ValueError('Kitten identity')
    O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    M=ort.InferenceSession(str(mp),O,providers=['CPUExecutionProvider']);PV=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));PM=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider']);voice=np.load(B/'voices_en.npz')
    renders={};render_receipts=[]
    def render(root,source,phrase,parts,bi):
        k=root,source,phrase,tuple(tuple(x)for x in parts)
        if k in renders:return renders[k]
        if root=='kitten':
            ids,_,sym=encode(parts,VOC);x,ds=M.run(None,dict(input_ids=ids,style=style_row(voice[source],ids),speed=np.array([1.],np.float32)));hop=600;ratio=2/3;up,down=2,3;ids=ids[0].tolist()
        else:
            s=PV.phonemize(phrase.capitalize()+'.'); 
            if len(s)!=1:raise ValueError('phrase')
            s=s[0];sym=''.join(s);ids=PV.phonemes_to_ids(s);inp=np.array([ids],np.int64)
            x,ds=PM.run(None,dict(input=inp,input_lengths=np.array([len(ids)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([source],np.int64)));hop=256;ratio=320/441;up,down=320,441
        y=np.clip(np.rint(resample_poly(x.reshape(-1).astype(float)*.75*32768,up,down)),-32768,32767).astype(np.int16)
        s,q=bodyspan(root,dict(parts=parts,body_index=bi,symbols=sym,ids=ids,duration=ds.reshape(-1).tolist(),hop=hop,ratio=ratio))
        render_receipts.append(dict(root=root,source=source,phrase=phrase,parts=parts,sha=H(y),samples=len(y),nominal_span=s,nominal_qualified=q))
        renders[k]=(y,s,q);return renders[k]
    rows=[];audio={};pairs=[];rng=np.random.default_rng(1348);i=0
    for split,fs in F.items():
        srcs={'piper':[640,641]if split=='TRAIN'else [642]if split=='CAL'else [643],'kitten':['edith','frank']if split=='TRAIN'else ['eleanor']}
        for fam,(w0,w1,p0,p1)in enumerate(fs):
            qs=[p0.split(),p1.split()];diff=[j for j,(a,b)in enumerate(zip(*qs))if a!=b]
            if len(qs[0])!=len(qs[1])or len(diff)!=1:raise ValueError('not minimal pair')
            for root,sources in srcs.items():
                for source in sources:
                    for car,(pre,pp,post,po)in enumerate(C[split]):
                        preparts=[x.split()for x in pp.split('|')];postparts=[po.split()]
                        a=render(root,source,pre,preparts,0)[0];b=render(root,source,post,postparts,0)[0]
                        gap=int(rng.integers(160,1601));off=int(rng.integers(160,961));body=[];full=[]
                        for role,w in enumerate((w0,w1)):
                            body.append(render(root,source,w,[qs[role]],0)[0])
                            full.append(render(root,source,pre+' '+w+' '+post,preparts+[qs[role]]+postparts,len(preparts)))
                        # Equal slot placement for both roles; no per-role trim or threshold.
                        plain=[place(a,x,b,gap,off)for x in body];L=max(len(x[0])for x in full)+6400
                        xx=[np.pad(x[0],(3200,L-3200-len(x[0])))for x in full]
                        erased=[x[0].copy()for x in plain]
                        for z,(_,slot,_) in zip(erased,plain):z[slice(*slot)]=0
                        if not np.array_equal(*erased):raise ValueError('seam-only role signal')
                        grp=dict(pair=i,split=split,root=root,source=str(source),family=fam,carrier=car,words=[w0,w1],qs=qs,contrast=diff[0],intent=split=='TRAIN'or fam<3,slot=plain[0][1],offset=off,gap=gap)
                        for mode,raw,spans in [('splice',[x[0]for x in plain],[x[2]for x in plain]),('intact',xx,[[s[0]+3200,s[1]+3200]for _,s,_ in full]),('seam',erased,[x[2]for x in plain])]:
                            for role,x in enumerate(raw):
                                key=f'{i}|{mode}|{role}';audio[key]=x;rows.append(dict(grp,key=key,mode=mode,role=role,span=spans[role],samples=len(x),pcm_sha=H(x),nominal_qualified=full[role][2]if mode=='intact'else None))
                        pairs.append(grp);i+=1
            print(split,fam,'pairs',i,flush=True)
    out=P/'audio.npz';np.savez_compressed(out,**audio)
    (P/'manifest.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,families=F,carriers=C,prior_words_checked=checked,audio_sha=sha(out),render_receipts=render_receipts),separators=(',',':'))+'\n')
    print('actual renders',len(renders),'pairs',i,'PCM',len(rows),flush=True)
if __name__=='__main__':main()
