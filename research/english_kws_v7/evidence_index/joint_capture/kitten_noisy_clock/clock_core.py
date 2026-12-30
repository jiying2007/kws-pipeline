"""Preserve clean observer physical release clock when replaying an existing noisy PCM."""
import numpy as np
def matched_release(mixed,original_samples,left=3200,right_min=2560,release=5120):
 if original_samples<=0 or left<0 or right_min<0 or release<=0:raise ValueError('invalid clock')
 a=np.asarray(mixed)
 if a.ndim!=1 or len(a)<left+original_samples+right_min:raise ValueError('insufficient received samples')
 clk=((original_samples+left+right_min+release-1)//release)*release
 return np.pad(a[:clk],(0,max(0,clk-len(a)))),clk
