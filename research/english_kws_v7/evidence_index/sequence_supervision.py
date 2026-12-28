"""Sequence-level teacher weak-label objective for a causal CTC student.
Teacher sequence is supervision, not a noncausal input or phonetic truth.
"""
import numpy as np
from numpy_native_trainability import ctc_loss_gradient

def mixed_sequence_gradient(logp,intent,teacher=None,teacher_weight=.25):
    if not np.isfinite(teacher_weight) or not 0<=teacher_weight<=1:raise ValueError('teacher weight')
    a=tuple(intent)
    loss,g=ctc_loss_gradient(logp,a);loss/=len(a);g/=len(a)
    if teacher is None or teacher_weight==0 or tuple(teacher)==a:return loss,g
    b=tuple(teacher);l,h=ctc_loss_gradient(logp,b)
    return (1-teacher_weight)*loss+teacher_weight*l/len(b),(1-teacher_weight)*g+teacher_weight*h/len(b)
