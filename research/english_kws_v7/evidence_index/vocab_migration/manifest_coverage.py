"""Manifest-only coverage by lexical path and source root; no phonetic truth claim."""
import collections
from vocab_migration import PHONES,normalized_phone
def coverage(rows):
    template={};sources=collections.defaultdict(set);roots=collections.defaultdict(set);body=collections.defaultdict(set);entire=collections.defaultdict(set);pos=collections.defaultdict(lambda:collections.defaultdict(set));grams=collections.defaultdict(set);boundary=collections.defaultdict(set)
    for r in rows:
        split=r['split'];parts=[tuple(normalized_phone(p)for p in x)for x in r['parts']];i=r['body_index']
        if not 0<=i<len(parts)or any(not x or not set(x)<=set(PHONES)for x in parts):raise ValueError('unknown/missing phone')
        word=parts[i];seq=sum(parts,());a=sum(map(len,parts[:i]));b=a+len(word);key=(split,tuple(parts),i)
        template[key]=1;sources[split].add(r['source']);roots[split].add(r['root']);body[split].add(word);entire[split].add(seq)
        for j,t in enumerate(word):
            pos[split]['initial'if j==0 else 'final'if j==len(word)-1 else 'medial'].add(t)
            if j==0 and len(word)==1:pos[split]['final'].add(t)
        grams[split].update(word[j:j+3]for j in range(len(word)-2))
        boundary[split].update(seq[j:j+3]for j in range(len(seq)-2)if j<a<j+3 or j<b<j+3)
    out={}
    for s in sorted(body):
        p=set().union(*pos[s].values());out[s]=dict(templates=sum(k[0]==s for k in template),origins=sum(r['split']==s for r in rows),distinct_body_paths=len(body[s]),distinct_sentence_paths=len(entire[s]),body_phones=sorted(p),missing_body_phones=sorted(set(PHONES)-p),all_phones=sorted({q for z in entire[s]for q in z}),position={k:sorted(v)for k,v in pos[s].items()},internal_trigrams=len(grams[s]),carrier_boundary_trigrams=len(boundary[s]),root_count=len(roots[s]),source_count=len(sources[s]))
    if 'train'in body and 'held'in body:
        out['transfer']=dict(held_full_body_in_train_sentences=sum(any(w==z[i:i+len(w)]for z in entire['train']for i in range(len(z)-len(w)+1))for w in body['held']),held_body_paths=len(body['held']),held_internal_trigram_covered=len(grams['held']&grams['train']),held_internal_trigrams=len(grams['held']),held_boundary_trigram_covered=len(boundary['held']&boundary['train']),held_boundary_trigrams=len(boundary['held']),shared_roots=len(roots['train']&roots['held']),shared_sources=len(sources['train']&sources['held']))
    return out
