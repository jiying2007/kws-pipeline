"""Locally available CMU Flite shared library, actual text synthesis + Segment/SylStructure receipt."""
from pathlib import Path
import ctypes as C, tempfile,wave,hashlib
import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction
P=Path('/usr/lib/x86_64-linux-gnu');LIB=P/'libflite.so.2.2'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
class Flite:
    def __init__(self):
        self.lib=C.CDLL(str(LIB),mode=C.RTLD_GLOBAL);self.lib.flite_init();self.voices={};self.assets={str(LIB.name):sha(LIB)}
        p=C.c_void_p;s=C.c_char_p
        for attr,name,args,ret in (
                ('synth','flite_synth_text',[s,p],p),('rel','utt_relation',[p,s],p),('head','relation_head',[p],p),('next','item_next',[p],p),
                ('string','item_feat_string',[p,s],s),('number','item_feat_float',[p,s],C.c_float),('as_','item_as',[p,s],p),('parent','item_parent',[p],p),
                ('wave','utt_wave',[p],p),('save','cst_wave_save_riff',[p,s],C.c_int),('delete','delete_utterance',[p],None)):
            f=getattr(self.lib,name);f.argtypes=args;f.restype=ret;setattr(self,attr,f)
        for name in ('rms','slt','awb','kal16'):
            path=P/f'libflite_cmu_us_{name}.so.2.2';v=C.CDLL(str(path));reg=getattr(v,'register_cmu_us_'+name);reg.argtypes=[s];reg.restype=p
            self.voices[name]=(v,reg(None));self.assets[path.name]=sha(path)
        for name in ('libflite_usenglish.so.2.2','libflite_cmulex.so.2.2'):
            self.assets[name]=sha(P/name)
    def render(self,text,voice):
        u=self.synth(text.encode(),self.voices[voice][1]);assert u
        try:
            x=self.head(self.rel(u,b'Segment'));last=0.;out=[]
            while x:
                sym=self.string(x,b'name').decode();end=float(self.number(x,b'end'));a=self.as_(x,b'SylStructure');p=self.parent(a)if a else None;w=self.parent(p)if p else None;word=self.string(w,b'name').decode()if w else None
                assert end>=last;out.append([last,end,sym,word]);last=end;x=self.next(x)
            with tempfile.TemporaryDirectory()as tmp:
                fp=Path(tmp)/'sample.wav';assert self.save(self.wave(u),str(fp).encode())==0
                with wave.open(str(fp))as f:
                    rate=f.getframerate();assert f.getnchannels()==1 and f.getsampwidth()==2;y=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').copy()
            if rate!=16000:
                ratio=Fraction(16000,rate);y=np.clip(np.rint(resample_poly(y.astype(float),ratio.numerator,ratio.denominator)),-32768,32767).astype(np.int16)
            return y,out,rate
        finally:self.delete(u)
