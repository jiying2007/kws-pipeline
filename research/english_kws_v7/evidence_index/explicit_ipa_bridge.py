"""Deterministic, explicit IPA-to-inventory bridge for diagnostic observations.
No inferred allophones, silent deletion, or acceptance-policy changes.
"""
import unicodedata

def map_explicit_ipa(text,inventory,aliases,ignored=(' ','ˈ','ˌ','.')):
    if not isinstance(text,str)or not text:raise ValueError('empty IPA')
    inv={unicodedata.normalize('NFC',k):v for k,v in inventory.items()}
    if len(inv)!=len(inventory)or len(set(inv.values()))!=len(inv):raise ValueError('ambiguous inventory')
    ali={unicodedata.normalize('NFC',k):unicodedata.normalize('NFC',v)for k,v in aliases.items()}
    if len(ali)!=len(aliases)or any(not k or v not in inv or inv[v]<=0 for k,v in ali.items()):raise ValueError('bad alias')
    keys=sorted(set(ali)|{k for k,v in inv.items()if v>0},key=lambda k:(-len(k),k))
    text=unicodedata.normalize('NFC',text);position=0;out=[]
    while position<len(text):
        if text[position]in ignored:position+=1;continue
        k=next((k for k in keys if text.startswith(k,position)),None)
        if k is None:raise ValueError('unmapped IPA at position '+str(position))
        s=ali.get(k,k);out.append(dict(span=[position,position+len(k)],source_symbol=k,native_symbol=s,native_id=inv[s]));position+=len(k)
    if not out:raise ValueError('no phone symbols')
    return out

def syllabic_nasal_counterfactual(canonical_path,vowel_id,nasal_id,syllabic_id,position):
    """Return separate diagnostic variants; never mutate canonical or union them into acceptance."""
    y=list(canonical_path);i=position if position>=0 else len(y)+position
    if min(vowel_id,nasal_id,syllabic_id)<=0 or len({vowel_id,nasal_id,syllabic_id})!=3 or not 0<=i<len(y)-1 or y[i:i+2]!=[vowel_id,nasal_id]:raise ValueError('wrong vowel/nasal span')
    return dict(canonical=y,diagnostic_syllabic=y[:i]+[syllabic_id]+y[i+2:],diagnostic_vowel_deletion=y[:i]+y[i+1:])
