"""Raw log-Mel history. Store pre-clip rows so local/history floors are independent."""
import numpy as np
class RawMelRing:
    def __init__(self,raw):
        raw=np.asarray(raw,dtype=np.float32)
        if raw.shape!=(1,1,76,32) or not np.isfinite(raw).all():
            raise ValueError("expected 76 completed raw rows")
        self.rows=raw.copy()
    def append(self,raw):
        raw=np.asarray(raw,dtype=np.float32)
        if raw.shape!=(1,1,2,32) or not np.isfinite(raw).all():
            raise ValueError("expected 2 newly completed rows")
        self.rows=np.concatenate([self.rows[:,:,2:],raw],axis=2)
    def clip(self,history):
        tail=self.rows[:,:,-24:]
        ref=self.rows if history else tail
        return np.maximum(tail,ref.max(axis=(1,2,3),keepdims=True)-80)
