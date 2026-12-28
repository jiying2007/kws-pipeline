"""Physical availability for aligned feature distillation at 16 kHz."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Clock:
    first: int
    hop: int
    def __post_init__(self):
        if self.first <= 0 or self.hop <= 0: raise ValueError("invalid clock")
    def at(self,k):
        if k < 0: raise ValueError("negative tick")
        return self.first+self.hop*k
    def count(self,available):
        return max(0,(available-self.first)//self.hop+1)
    def first_at_or_after(self,available):
        return max(0,(available-self.first+self.hop-1)//self.hop)
TEACHER=Clock(2520,320)
STUDENT=Clock(560,320)
def delay_ticks(teacher=TEACHER,student=STUDENT):
    if teacher.hop != student.hop: raise ValueError("requires equal hops")
    return student.first_at_or_after(teacher.first)
def aligned_count(samples,teacher_rows,student_rows,teacher=TEACHER,student=STUDENT):
    if min(samples,teacher_rows,student_rows)<0: raise ValueError("negative support")
    d=delay_ticks(teacher,student)
    return max(0,min(teacher_rows,teacher.count(samples),student_rows-d,student.count(samples)-d))
