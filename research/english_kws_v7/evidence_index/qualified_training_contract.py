"""Dataset qualification and calibration safety contracts."""
import math,re
def phone_identity(path):
    return tuple(re.sub(r'[012]$','',p) for p in path)
def pronunciation_inventory(lines):
    """Canonical lexical key with all distinct segmental variants; stress-only variants collapse."""
    result={}
    for line in lines:
        parts=line.strip().split()
        if not parts or parts[0].startswith(';') or len(parts)<2:continue
        word=re.sub(r'\(\d+\)$','',parts[0].lower())
        q=phone_identity(parts[1:])
        if not q:continue
        result.setdefault(word,set()).add(q)
    return result
def natural_label_state(inventory,word,explicit=None):
    """Natural text is unresolved when multiple segmental paths exist; explicit phoneme feed distinct."""
    variants=inventory.get(word.lower(),set())
    if explicit is not None:return 'EXPLICIT_FEED' if phone_identity(explicit) in variants else 'EXPLICIT_NONLEXICAL'
    if not variants:return 'UNKNOWN'
    return 'UNAMBIGUOUS' if len(variants)==1 else 'UNRESOLVED_VARIANT'
def hard_ctc_weight(arm,supported):
    if arm not in ('intent','qualified','margin'):raise ValueError('unknown arm')
    return int(arm=='intent' or bool(supported))
def conservative_floor(old,negatives):
    if not math.isfinite(old):raise ValueError('invalid original floor')
    if not negatives or any(not math.isfinite(x) and x!=-math.inf for x in negatives):raise ValueError('invalid calibration')
    m=max(negatives)
    return old if m==-math.inf else max(old,math.nextafter(m,math.inf))
def normalized_margin(expected_loss,alternative_loss,margin=.2):
    if margin<0 or not all(map(math.isfinite,(expected_loss,alternative_loss,margin))):raise ValueError('invalid loss')
    return max(0.,margin+expected_loss-alternative_loss)
