"""Exact same-family, new-voice isolated PCM stress, not independent renderer."""
import re
def validate_voice_stress(old,new,voice,other_hashes=()):
    if not old or not new:raise ValueError('empty source')
    by={q['i']:q for q in old if q['partition']=='held'}
    if len(by)!=len(new) or len({q['historical']for q in new})!=len(new) or set(by)!={q['historical']for q in new}:raise ValueError('held identity mismatch')
    hashes={q['pcm_sha']for q in old}|set(other_hashes);ids=set();keys=('lane','group','condition','partition','source','arpa','token_ids','stress','hubert_paths','reference_paths')
    for q in new:
        a=by[q['historical']]
        if q['i'] in ids or q['voice']!=voice or q['voice']==a['voice'] or any(q[k]!=a[k]for k in keys):raise ValueError('voice experiment changed phonetic contract')
        h=q['pcm_sha']
        if not isinstance(h,str)or re.fullmatch('[0-9a-f]{64}',h) is None or h in hashes:raise ValueError('PCM collision')
        hashes.add(h);ids.add(q['i'])
    return dict(held_originals=len(by),fresh_pcm=len(new),same_acoustic_root=True)
