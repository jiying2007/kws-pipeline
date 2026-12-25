"""Incremental 16 kHz PCM feature/causal native model reference.
No processing state reset between chunks, padding only on explicit final flush.
"""
import numpy as np
from numpy_pcm_fbank import mel80
from numpy_native_trainability import logsoftmax,sigmoid

class PCM40Stream:
    def __init__(self):
        self.pcm=np.empty(0,dtype=np.int16);self.frames=np.empty((0,40),dtype=np.float32);self.closed=False
    def push(self,pcm):
        if self.closed:raise ValueError('closed PCM stream')
        x=np.asarray(pcm)
        if x.ndim!=1 or x.dtype!=np.int16:raise ValueError('expected mono PCM16')
        self.pcm=np.concatenate((self.pcm,x))
        if len(self.pcm)>=400:
            f=mel80(self.pcm);self.pcm=self.pcm[160*len(f):].copy()
            self.frames=np.concatenate((self.frames,f.reshape(-1,40,2).mean(2)))
        n=(len(self.frames)//4)*4;v=self.frames[:n].reshape(-1,160).copy();self.frames=self.frames[n:].copy()
        return v
    def flush(self):
        if self.closed:raise ValueError('closed PCM stream')
        self.closed=True
        if not len(self.frames):return np.empty((0,160),np.float32)
        return np.pad(self.frames,((0,4-len(self.frames)),(0,0))).reshape(1,160)

class NativeNumpyStream:
    def __init__(self,model):
        self.p=model.p;self.H=len(self.p['conv.bias']);self.D=self.p['conv.weight'].shape[1]
        self.history=np.zeros((2,self.D));self.h=np.zeros(self.H)
    def push(self,x):
        a=np.asarray(x,dtype=np.float64)
        if a.ndim!=2 or a.shape[1]!=self.D or not np.isfinite(a).all():raise ValueError('bad native stream frames')
        if not len(a):return np.empty((0,len(self.p['out.bias'])))
        p=self.p;H=self.H;z=np.concatenate((self.history,a))
        windows=np.stack([z[i:i+len(a)] for i in range(3)],-1).reshape(len(a),-1)
        c=np.maximum(windows@p['conv.weight'].reshape(H,-1).T+p['conv.bias'],0)
        ip=c@p['gru.weight_ih_l0'].T+p['gru.bias_ih_l0'];out=[]
        for v in ip:
            q=self.h@p['gru.weight_hh_l0'].T+p['gru.bias_hh_l0']
            r=sigmoid(v[:H]+q[:H]);u=sigmoid(v[H:2*H]+q[H:2*H]);n=np.tanh(v[2*H:]+r*q[2*H:])
            self.h=(1-u)*n+u*self.h;out.append(self.h.copy())
        self.history=z[-2:].copy()
        return logsoftmax(np.array(out)@p['out.weight'].T+p['out.bias'])
