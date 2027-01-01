"""Report native stochastic generator nodes and actual same-ID PCM differences."""
from pathlib import Path
import json,hashlib,onnx,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;f=R/'v1310_kitten/assets/kitten_tts_2_pico_en.onnx'
J=lambda p:json.loads(p.read_text())
def main():
 m=onnx.load(f);g=[dict(name=x.name,op=x.op_type,seed=[a.f for a in x.attribute if a.name=='seed'])for x in m.graph.node if 'Random' in x.op_type or 'Dropout'in x.op_type];r=[x for x in J(P/'kitten-align.json')['rows']if x['split']=='TRAIN'];v=[x['max_abs_lsb_if_same_length']for x in r if x['max_abs_lsb_if_same_length']is not None]
 out=dict(graph_sha=hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),stochastic_nodes=g,actual_rerenders=len(r),exact=int(sum(x['raw_parity']for x in r)),same_length=int(sum(x['raw_samples']==x['old_samples']for x in r)),max_lsb=max(v),median_per_clip_max_lsb=float(np.median(v)),scope='Unseeded RandomNormalLike in pinned graph; same-ID actual PCM differs. Reuse preserved raw bytes; not a claim that every difference is solely random noise.')
 (P/'random-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
