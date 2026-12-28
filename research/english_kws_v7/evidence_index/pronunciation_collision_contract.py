"""Separate lexical collision, technical native intervention and strict-foil eligibility.

No phonetic truth is inferred from spelling, token changes or waveform identity.
A STRICT_NEGATIVE_CANDIDATE still needs all existing full-word acceptance gates.
"""
import re

def _paths(paths):
    if not isinstance(paths,(list,tuple)) or not paths:return None
    try:
        out=set()
        for p in paths:
            if not isinstance(p,(list,tuple)) or not p or any(type(t) not in (int,str) or (type(t)is str and not t) for t in p):
                return None
            out.add(tuple(p))
        return out
    except TypeError:
        return None

def _native(seq):
    return _paths([seq]) is not None

def _digest(d):
    return isinstance(d,str) and re.fullmatch(r'[0-9a-f]{64}',d) is not None

def foil_classification(*, kind, accepted_paths, foil_paths, actual_target_tokens,
                        actual_foil_tokens, target_pcm_sha, foil_pcm_sha,
                        possible_collision, exact_native_intervention,
                        verified_acoustic_difference, verified_complete_nonhomophone):
    """Paths must already be pinned to the applicable dialect profile.

    Explicit engineered interventions are intentionally never strict negatives.
    If an actual PCM or native token sequence collides, no decision can be
    rescued by a different spelling or caller assertion of acoustic support.
    """
    if kind not in ('natural','engineered'):raise ValueError('unknown foil kind')
    flags=(possible_collision,exact_native_intervention,verified_acoustic_difference,verified_complete_nonhomophone)
    if any(type(v)is not bool for v in flags):raise ValueError('explicit boolean evidence required')
    a,b=_paths(accepted_paths),_paths(foil_paths)
    if not (_digest(target_pcm_sha)and _digest(foil_pcm_sha)and _native(actual_target_tokens)and _native(actual_foil_tokens)):
        return 'UNQUALIFIED'
    same_pcm=target_pcm_sha==foil_pcm_sha
    same_tokens=tuple(actual_target_tokens)==tuple(actual_foil_tokens)
    if same_pcm or same_tokens or possible_collision or (a is not None and b is not None and bool(a&b)):
        return 'COLLISION' if kind=='natural' else 'UNQUALIFIED'
    if a is None or b is None:return 'UNQUALIFIED'
    if kind=='engineered':
        return 'TECHNICAL_CONTRAST_ONLY' if exact_native_intervention and verified_acoustic_difference else 'UNQUALIFIED'
    if verified_acoustic_difference and verified_complete_nonhomophone:
        return 'STRICT_NEGATIVE_CANDIDATE'
    return 'UNQUALIFIED'
