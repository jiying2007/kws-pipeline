"""Causal noise-relative speech endpoint; fixed-size prior noise history, no labels."""
from collections import deque
from dataclasses import dataclass
import math
from causal_energy_endpoint import EnergyEndpoint
@dataclass
class AdaptiveEndpoint:
    hang_blocks:int=10
    high_margin:float=9.
    low_margin:float=4.
    warm_blocks:int=25
    history_blocks:int=100
    def __post_init__(self):
        if not 0<self.low_margin<self.high_margin or not 0<self.warm_blocks<=self.history_blocks:
            raise ValueError("invalid floor")
        self.history=deque(maxlen=self.history_blocks)
        self.det=EnergyEndpoint(hang_blocks=self.hang_blocks)
        self.floor=-90.
    def step(self,dbfs):
        if not math.isfinite(dbfs):raise ValueError("invalid energy")
        if len(self.history)<self.warm_blocks:
            self.history.append(dbfs)
            self.det.clock+=self.det.block
            return None
        self.floor=sorted(self.history)[int(.2*(len(self.history)-1))]
        self.det.high_dbfs=max(-75.,self.floor+self.high_margin)
        self.det.low_dbfs=max(-81.,self.floor+self.low_margin)
        # Only nonspeech blocks selected using *prior* history update background.
        idle=self.det.start is None
        v=self.det.step(dbfs)
        if idle and dbfs<self.det.high_dbfs:self.history.append(dbfs)
        return v

class PriorFragmentEndpoint:
    """One alternate bounded start per causal endpoint, never a future audio read.

    Unconditionally preserve endpoint clock. Combine at most two adjacent
    fragments when their energy support gap is small. Use original endpoint
    scores separately; this alternate alone is not a detector.
    """
    def __init__(self,hang_blocks=10,gap_blocks=8,max_blocks=180):
        self.det=AdaptiveEndpoint(hang_blocks=hang_blocks)
        self.previous=None
        self.gap=gap_blocks*320
        self.maxlen=max_blocks*320
    def step(self,dbfs):
        v=self.det.step(dbfs)
        if v is None:return None
        lo,cut,last,reason=v
        prev=self.previous;self.previous=v
        if prev is not None and lo-prev[2]<=self.gap and cut-prev[0]<=self.maxlen:
            return prev[0],cut,last,'union'
        return v
