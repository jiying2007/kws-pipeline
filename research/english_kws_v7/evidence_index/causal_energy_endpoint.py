"""Sample-clock causal energy segmentation; no registered labels or cuts in detector."""
from dataclasses import dataclass
import math
@dataclass
class EnergyEndpoint:
    block: int=320
    high_dbfs: float=-42.
    low_dbfs: float=-48.
    start_blocks: int=2
    hang_blocks: int=10
    pre_blocks: int=6
    min_blocks: int=6
    max_blocks: int=180
    def __post_init__(self):
        if min(self.block,self.start_blocks,self.hang_blocks,self.pre_blocks,self.min_blocks,self.max_blocks)<=0 or self.low_dbfs>=self.high_dbfs or self.max_blocks<self.min_blocks:
            raise ValueError("invalid geometry")
        self.clock=0;self.high_run=0;self.low_run=0;self.start=None;self.onset=None
    def step(self,dbfs):
        if not math.isfinite(dbfs):raise ValueError("invalid energy")
        self.clock+=self.block
        if self.start is None:
            self.high_run=self.high_run+1 if dbfs>=self.high_dbfs else 0
            if self.high_run>=self.start_blocks:
                self.onset=self.clock-self.start_blocks*self.block
                self.start=max(0,self.onset-self.pre_blocks*self.block);self.low_run=0
            return None
        self.low_run=self.low_run+1 if dbfs<self.low_dbfs else 0
        long=(self.clock-self.onset)>=self.max_blocks*self.block
        if self.low_run>=self.hang_blocks or long:
            result=(self.start,self.clock,self.clock-self.low_run*self.block,'max'if long else'silence')
            spoken=result[2]-self.onset
            self.start=self.onset=None;self.high_run=self.low_run=0
            return result if spoken>=self.min_blocks*self.block else None
        return None
