"""Training-only ordinary query qualification. Observer agreement is evidence,
not proof of pronunciation; the caller must freeze scope and model identities.
"""
from dataclasses import dataclass
@dataclass(frozen=True)
class Evidence:
    teacher_exact:bool
    teacher_relative:bool
    independent_exact:bool
    independent_relative:bool
    third_relative:bool
    omission_teacher_exact:bool
    omission_independent_exact:bool
    omission_independent_gate:bool
    omission_third_gate:bool
def qualify(e):
    if not isinstance(e,Evidence) or any(type(v)is not bool for v in e.__dict__.values()):raise ValueError('explicit boolean evidence required')
    return e.teacher_exact and e.teacher_relative and e.independent_exact and e.independent_relative and e.third_relative and not any((e.omission_teacher_exact,e.omission_independent_exact,e.omission_independent_gate,e.omission_third_gate))
def complete_family(roles):
    if set(roles)!={0,1} or any(type(v)is not bool for v in roles.values()):raise ValueError('both ordinary contrast roles required')
    return roles[0]and roles[1]
