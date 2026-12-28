"""Cross-source phonetic identity, split integrity, and new PCM checks."""
import re
def validate_split(old,new,expected_split,expected_source,old_hashes,voice_by_split):
    by={q['i']:q for q in old if q['partition']in expected_split}
    if len(by)!=len(new)or set(by)!={q['historical']for q in new}:raise ValueError('source coverage or split mismatch')
    seen=set(old_hashes);ids=set()
    for q in new:
        b=by[q['historical']]
        if q['partition'] not in expected_split or q['partition'] not in voice_by_split or q['source']!=expected_source or str(q['voice'])!=str(voice_by_split[q['partition']]):raise ValueError('source/voice split changed')
        if any(q[k]!=b[k]for k in ('partition','lane','group','condition','arpa','hubert_paths','reference_paths')):raise ValueError('phonetic identity changed')
        h=q['pcm_sha']
        if not isinstance(h,str)or re.fullmatch('[0-9a-f]{64}',h) is None or h in seen or q['i']in ids:raise ValueError('PCM or ID collision')
        seen.add(h);ids.add(q['i'])
    return dict(rows=len(new),dev=sum(q['partition']=='dev'for q in new),held=sum(q['partition']=='held'for q in new))
