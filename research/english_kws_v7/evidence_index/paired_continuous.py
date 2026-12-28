"""Explicit continuous full-phone supervision and matched flow budgets."""
import hashlib
import numpy as np

def full_path(spans,rows):
    if not spans:raise ValueError('empty stream')
    path=[];end=-1
    for s in spans:
        if s['start']<end or s['clipend']<=s['start'] or s['end']<s['clipend']:raise ValueError('overlapping or invalid spans')
        r=rows[s['source_id']]
        if r.get('partition')!='dev':raise ValueError('held or target source in training')
        paths=r['hubert_paths']
        if len(paths)!=1 or not paths[0]or any(type(x)is not int or x<=0 for x in paths[0]):raise ValueError('ambiguous or invalid sequence')
        path.extend(paths[0]);end=s['end']
    return path

def match_flows(a,b):
    if len(a)!=len(b) or not a:raise ValueError('unmatched flow count')
    for q,r in zip(a,b):
        if q['key'][2:]!=r['key'][2:] or q['layout']!=r['layout'] or q['blocks']!=r['blocks'] or q['full_path']!=r['full_path']:raise ValueError('semantic flow mismatch')
        if q['pcm_sha']==r['pcm_sha']:raise ValueError('same continuous PCM')
    return list(zip(a,b))

def fixed_layout_schedule(family_count,steps,seed):
    if family_count<2 or steps<1:raise ValueError('invalid budget')
    rng=np.random.default_rng(seed);u=rng.random((steps,2));layout=rng.integers(0,4,(steps,2))
    return (np.floor(u*family_count).astype(int)*4)+layout,hashlib.sha256(layout.tobytes()).hexdigest()
