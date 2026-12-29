"""Independent-family claim gate. Unsupported evidence never votes.

This is a research diagnostic, not a replacement for the complete wake gate.
The caller must establish observer competence on independent ordinary controls.
"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Observation:
    family: str
    qualified: bool
    positive_paths: tuple
    counter_paths: tuple
    positive_margin: float
    counter_margin: float

def supporting_families(rows):
    support=set()
    rejected=set()
    for row in rows:
        if not isinstance(row.family,str) or not row.family:
            raise ValueError("missing observer family")
        p={tuple(x) for x in row.positive_paths}
        n={tuple(x) for x in row.counter_paths}
        qualified=(row.qualified is True and bool(p) and bool(n) and not (p & n)
                   and isfinite(row.positive_margin) and isfinite(row.counter_margin))
        if not qualified:
            continue
        if row.positive_margin > 0 and row.counter_margin < 0:
            support.add(row.family)
        else:
            rejected.add(row.family)
    return frozenset(support - rejected)

def admit_claim(rows):
    return len(supporting_families(rows)) >= 2

def admit_complete(claims, required, original_complete):
    """Never relax original complete-word gate, or omit required claims."""
    required=tuple(required)
    if not required or len(set(required)) != len(required):
        raise ValueError("invalid claim inventory")
    return original_complete is True and all(
        k in claims and admit_claim(claims[k]) for k in required)
