"""Same 128D input slots for each ablation; no target geometry, no future frame."""
import numpy as np
def controls(stereo,avg_log,arm):
 if stereo.ndim!=2 or stereo.shape[1]!=128 or avg_log.shape!=stereo[:,:32].shape:raise ValueError("shape")
 if arm=='dual':return np.ascontiguousarray(stereo)
 if arm=='power':return np.concatenate((stereo[:,:64],np.zeros_like(stereo[:,64:])),1)
 a=stereo[:,:32]if arm=='raw'else avg_log if arm=='avg'else None
 if a is None:raise ValueError("arm")
 return np.concatenate((a,a,np.zeros_like(a),np.zeros_like(a)),1)
