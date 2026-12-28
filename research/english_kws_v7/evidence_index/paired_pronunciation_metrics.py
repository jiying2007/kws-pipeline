"""Paired canonical-vs-alternative pronunciation diagnostics.

Only exact matching identities, fixed canonical denominator and frozen
alternative-count contracts are compared. Neither label contract establishes
acoustic truth or training admission.
"""
from collections import Counter

def _status(q):
    if any(type(q.get(k)) is not int or q[k]<0 for k in ('errors','min_errors','refs','alternatives')):
        raise ValueError('invalid counts')
    if q['refs']<1 or q['alternatives']<1 or q['min_errors']>q['errors']:
        raise ValueError('invalid reference contract')
    if type(q.get('strict')) is not bool or type(q.get('canonical_strict')) is not bool:
        raise ValueError('invalid exact flag')
    if q['strict']!=(q['min_errors']==0) or q['canonical_strict']!=(q['errors']==0):
        raise ValueError('inconsistent exact flag')
    if q['alternatives']==1 and q['min_errors']!=q['errors']:
        raise ValueError('one alternative cannot change errors')
    return 'canonical' if q['canonical_strict'] else 'alternate_only' if q['strict'] else 'neither'

def paired_contract_metrics(a,b):
    """Aggregate paired outputs without hiding disappeared rows or rank reversals.

    This expects externally hash-bound references. Equal reference lengths and
    alternative counts cannot prove the reference sequences themselves equal.
    No scoring thresholds or labels are selected on either arm.
    """
    def by_id(rows):
        out={}
        for q in rows:
            k=q.get('sha')
            if not isinstance(k,str) or not k or k in out:
                raise ValueError('missing or duplicate clip identity')
            _status(q)
            out[k]=q
        return out
    aa,bb=by_id(a),by_id(b)
    if not aa or aa.keys()!=bb.keys():
        raise ValueError('paired identity mismatch')
    rows=[]
    for k,u in aa.items():
        v=bb[k]
        if any(u.get(f)!=v.get(f) for f in ('word','cohort','refs','alternatives')):
            raise ValueError('reference or cohort mismatch')
        rows.append((u,v))
    return dict(rows=len(rows),refs=sum(u['refs'] for u,v in rows),
        a_canonical=sum(u['errors'] for u,v in rows),b_canonical=sum(v['errors'] for u,v in rows),
        a_min=sum(u['min_errors'] for u,v in rows),b_min=sum(v['min_errors'] for u,v in rows),
        canonical_wins=sum(v['errors']<u['errors'] for u,v in rows),
        canonical_losses=sum(v['errors']>u['errors'] for u,v in rows),
        minimum_wins=sum(v['min_errors']<u['min_errors'] for u,v in rows),
        minimum_losses=sum(v['min_errors']>u['min_errors'] for u,v in rows),
        opposite_rank_rows=sum((v['errors']-u['errors'])*(v['min_errors']-u['min_errors'])<0 for u,v in rows),
        status_transitions=dict(Counter(_status(u)+'->'+_status(v) for u,v in rows)))
