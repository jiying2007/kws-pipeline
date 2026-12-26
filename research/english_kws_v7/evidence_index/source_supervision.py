"""Evidence-scoped ordinary synthetic supervision, not a data release gate."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PairSupervision:
    weak_pair: bool
    exact_rows: tuple[bool, bool]

def qualify_ordinary_pair(*, ordinary: bool, left_relative: bool,
                          right_relative: bool, left_strict, right_strict):
    """Require both independent observers for the respective supervision.

    Qualification is relative to observers, not proof of human pronunciation.
    Individual full sequence eligibility is separate from pair ranking.
    Never admit target/near diagnostic material.
    """
    if any(type(x) is not bool for x in (ordinary,left_relative,right_relative)):
        raise ValueError("explicit boolean evidence required")
    if len(left_strict)!=2 or len(right_strict)!=2 or any(type(x) is not bool for x in (*left_strict,*right_strict)):
        raise ValueError("two row-level strict observations required per observer")
    if not ordinary:
        return PairSupervision(False,(False,False))
    return PairSupervision(left_relative and right_relative,tuple(a and b for a,b in zip(left_strict,right_strict)))
