"""Weak publisher phonetic trace projection: no acoustic qualification.
Conventional glyph normalization and explicit rhotic decomposition only;
never silently drop unsupported phones or relax protected identity.
"""
ALIASES={'ɚ':('ə','ɹ'),'g':('ɡ',),'ʤ':('d͡ʒ',),'ʧ':('t͡ʃ',)}
PROTECTED=('ɹ','m','v','b','s','z')

def publisher_path(ipa,units,reference_paths,frames):
    if not ipa or not reference_paths or type(frames) is not int or frames<1:
        raise ValueError('missing publisher evidence')
    try:
        path=[units[k] for p in ipa for k in ALIASES.get(p,(p,))]
        protected=[units[k] for k in PROTECTED]
    except KeyError as exc:
        raise ValueError('unsupported native token') from exc
    if any(type(k) is not int or k<=0 for k in path):
        raise ValueError('blank or invalid token')
    counts=tuple(path.count(k) for k in protected)
    if counts not in {tuple(tuple(y).count(k) for k in protected) for y in reference_paths}:
        raise ValueError('protected identity mismatch')
    if len(path)+sum(a==b for a,b in zip(path,path[1:]))>frames:
        raise ValueError('unreachable publisher path')
    return path
