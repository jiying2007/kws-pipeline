"""Enumerate a fixed, bounded cross-token pronunciation contract.

This is not a phoneme recognizer or a learned crosswalk. Unrecognized symbols
and excessive path counts fail closed; no paths are chosen by acoustic scores.
"""
import itertools

def native_phone_paths(references, mapping, units, *, cap=4096):
    if type(cap) is not int or cap<1:
        raise ValueError('invalid cap')
    if not references:
        raise ValueError('empty reference set')
    paths=set()
    for ref in references:
        if not ref:
            raise ValueError('empty reference')
        slots=[];n=1
        for phone in ref:
            opts=mapping.get(phone)
            if not opts or any(not a for a in opts):
                raise ValueError('missing or empty phone mapping')
            try:
                opts=tuple(tuple(units[k] for k in a) for a in opts)
            except KeyError as exc:
                raise ValueError('unsupported native token') from exc
            if any(type(i) is not int or i<=0 for a in opts for i in a):
                raise ValueError('invalid or blank mapped token')
            if len(set(opts))!=len(opts):
                raise ValueError('duplicate mapping option')
            n*=len(opts)
            if n>cap:
                raise ValueError('path cap exceeded')
            slots.append(opts)
        paths.update(tuple(i for a in p for i in a) for p in itertools.product(*slots))
        if len(paths)>cap:
            raise ValueError('path cap exceeded')
    return sorted(paths)
