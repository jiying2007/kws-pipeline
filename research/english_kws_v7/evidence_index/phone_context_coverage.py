"""Count ordinary transcript phone contexts, never acoustic correctness."""
def phone_contexts(sequences):
    phones=set();bigrams=set();onsets=set();offsets=set()
    for s in sequences:
        s=tuple(s)
        if not s:raise ValueError("empty phone sequence")
        phones.update(s);bigrams.update(zip(s,s[1:]));onsets.add(s[0]);offsets.add(s[-1])
    return dict(phones=phones,bigrams=bigrams,onsets=onsets,offsets=offsets)

def coverage_delta(base,added,held):
    a=phone_contexts(base);b=phone_contexts(added);c=phone_contexts(held)
    return {k:dict(base=len(a[k]),expanded=len(a[k]|b[k]),new=len(b[k]-a[k]),held_total=len(c[k]),held_base_intersection=len(c[k]&a[k]),held_expanded_intersection=len(c[k]&(a[k]|b[k]))) for k in a}
