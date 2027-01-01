"""Causal log-mel and query class condition. No full-utterance normalization."""
import numpy as np
SR=16000;HOP=160;WIN=400;FFT=512;MELS=40
def mel(x):return 2595*np.log10(1+x/700)
def hz(x):return 700*(10**(x/2595)-1)
freq=np.arange(FFT//2+1)*SR/FFT;points=hz(np.linspace(mel(60),mel(7600),MELS+2))
BANK=np.maximum(0,np.minimum((freq[None]-points[:-2,None])/(points[1:-1,None]-points[:-2,None]),(points[2:,None]-freq[None])/(points[2:,None]-points[1:-1,None])))
WINFUN=np.hanning(WIN)
def extract(pcm):
 if pcm.ndim!=1 or pcm.dtype!=np.int16:raise ValueError('pcm')
 n=len(pcm)//HOP
 if n<1:return np.empty((0,MELS),np.float32)
 x=np.pad(pcm.astype(np.float64)/32768,(WIN-HOP,0));win=np.lib.stride_tricks.sliding_window_view(x,WIN)[::HOP][:n]
 pow=np.abs(np.fft.rfft(win*WINFUN,FFT,axis=-1))**2
 return np.log(np.maximum(pow@BANK.T,1e-10)).astype(np.float32)
def query(base,suffix):
 p=suffix[0].rstrip('012');idx=('T','D','S','Z','IH').index(p);c=base[-1].rstrip('012')
 cls=0 if c in ('P','B','T','D','K','G')else 1 if c in ('M','N','NG')else 2 if c in ('S','Z','SH','ZH','F','V','TH','DH','HH')else 3
 q=np.zeros(9,np.float32);q[idx]=1;q[5+cls]=1;return q
def window(x,end,length=64):
 if end<1 or end>len(x):raise ValueError('end')
 a=max(0,end-length);z=x[a:end]
 return np.pad(z,((length-len(z),0),(0,0))).astype(np.float32)
