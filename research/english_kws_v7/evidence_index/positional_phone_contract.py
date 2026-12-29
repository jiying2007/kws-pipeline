"""Explicit phone-position contract for renderer and observer token spans.
Separation of linguistic intent, requested renderer tokens, and observer hypotheses.
Neither a render receipt nor token equality validates the acoustic pronunciation.
"""
import hashlib,json,wave
from pathlib import Path

def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def compile_positions(phones,renderer_inventory,observer_inventory,renderer_revision,observer_revision):
    """Each position explicitly names word/syllable/phone, stress and token symbols.
    Renderer spans may include stress or boundary tokens but phone IPA is separate.
    Output IDs derived from pinned inventories; joins must be complete and ordered.
    """
    if not phones or not renderer_revision or not observer_revision:raise ValueError('missing contract or revision')
    result=[];prev=None;rt=[];ot=[]
    for p in phones:
        key=tuple(p['position']);ipa=p['ipa'];stress=p['stress'];rs=p['renderer_symbols'];os=p['observer_symbols']
        if len(key)!=3 or any(not isinstance(i,int) or isinstance(i,bool) or i<0 for i in key)or prev is not None and key<=prev:raise ValueError('invalid ordered position')
        if prev is None and key!=(0,0,0):raise ValueError('first position')
        if prev is not None:
            if key[0]==prev[0] and key[1]==prev[1] and key[2]!=prev[2]+1:raise ValueError('phone ordinal gap')
            if key[:2]!=prev[:2] and key[2]!=0:raise ValueError('syllable starts at phone zero')
            if key[0]==prev[0] and key[1]>prev[1]+1:raise ValueError('syllable gap')
            if key[0]>prev[0] and (key[0]!=prev[0]+1 or key[1:]!=(0,0)):raise ValueError('word gap')
        if not isinstance(ipa,str)or not ipa or stress not in (None,0,1,2)or isinstance(stress,bool):raise ValueError('explicit IPA/stress required')
        if not rs or not os:raise ValueError('empty token span')
        # Every role token must be provided by explicit versioned mapping. For the two ambiguous vowel symbols, direct observer mapping cannot be substituted.
        if ipa in ('ʌ','ə') and os!=[ipa]:raise ValueError('ambiguous vowel mapped to wrong observer symbol')
        if ipa in ('ʌ','ə') and (rs.count(ipa)!=1 or any(x in ('ʌ','ə') and x!=ipa for x in rs)):raise ValueError('ambiguous vowel mapped to wrong renderer symbol')
        if ipa=='ə' and stress in (1,2):raise ValueError('stressed schwa incompatible with this US English contract')
        try:ri=[renderer_inventory[x]for x in rs];oi=[observer_inventory[x]for x in os]
        except KeyError as e:raise ValueError('unmapped native token')from e
        if any(not isinstance(i,int)or isinstance(i,bool)or i<0 or (i==0 and x!='_')for x,i in zip(rs,ri))or any(not isinstance(i,int)or isinstance(i,bool)or i<=0 for i in oi):raise ValueError('invalid native ID')
        v=dict(position=list(key),ipa=ipa,stress=stress,renderer_symbols=list(rs),observer_symbols=list(os),renderer_ids=ri,observer_ids=oi,renderer_span=[len(rt),len(rt)+len(ri)],observer_span=[len(ot),len(ot)+len(oi)])
        rt+=ri;ot+=oi;result.append(v);prev=key
    contract=dict(renderer_revision=renderer_revision,observer_revision=observer_revision,positions=result,renderer_ids=rt,observer_ids=ot)
    return dict(contract,contract_sha256=digest(contract))

def check_render_receipt(contract,actual_ids,style_sha,declared_rate,wav_path):
    if not isinstance(style_sha,str)or len(style_sha)!=64:raise ValueError('missing style digest')
    b={k:v for k,v in contract.items()if k!='contract_sha256'}
    if digest(b)!=contract['contract_sha256'] or list(actual_ids)!=contract['renderer_ids']:raise ValueError('ordered renderer input mismatch')
    with wave.open(str(wav_path),'rb')as f:
        rate=f.getframerate();width=f.getsampwidth();channels=f.getnchannels();frames=f.getnframes();pcm=f.readframes(frames)
    if rate!=declared_rate or width!=2 or channels!=1 or len(pcm)!=frames*2:raise ValueError('WAV receipt mismatch')
    return dict(contract_sha256=contract['contract_sha256'],style_sha256=style_sha,wav_sha256=hashlib.sha256(Path(wav_path).read_bytes()).hexdigest(),pcm_sha256=hashlib.sha256(pcm).hexdigest(),wav_rate=rate,frames=frames)

def compare_intent(left,right,position):
    """Check exactly one linguistically explicit position changed, not arbitrary token count."""
    a=left['positions'];b=right['positions'];key=list(position)
    if left['renderer_revision']!=right['renderer_revision']or left['observer_revision']!=right['observer_revision']or len(a)!=len(b):raise ValueError('unmatched contracts')
    if [x['position']for x in a]!=[x['position']for x in b]:raise ValueError('position mismatch')
    changed=[x['position']for x,y in zip(a,b)if (x['ipa'],x['stress'],x['renderer_symbols'],x['observer_symbols'])!=(y['ipa'],y['stress'],y['renderer_symbols'],y['observer_symbols'])]
    if changed!=[key]:raise ValueError('not a single requested contrast')
    if any(x['stress']!=y['stress'] for x,y in zip(a,b)):raise ValueError('stress mismatch in phone-only contrast')
    return True
