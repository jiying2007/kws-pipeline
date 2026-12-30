import ctypes as C,itertools,os,unittest
from pathlib import Path
import numpy as np
from episode_rearm import Episode
from ctc_consume import Consume
P=Path(__file__).resolve().parent;EL=os.environ.get('EPISODE_LIB',str(P/'libepisode.so'));CL=os.environ.get('CONSUME_LIB',str(P/'libconsume.so'));K=Consume(CL)
def oracle(p,q,b,last,G,prior):
    p=np.asarray(p,np.float64);p=p/p.sum(1,keepdims=True);prior=np.asarray(prior,np.float64);prior/=prior.sum();out=0.
    for prv,w0 in enumerate(prior):
        for a in itertools.product(range(p.shape[1]),repeat=len(p)):
            e=[(t,c)for t,c in enumerate(a)if c!=b and c!=(prv if t==0 else a[t-1])]
            for i in range(len(e)-len(q)+1):
                z=e[i:i+len(q)]
                if [c for _,c in z]==list(q) and z[-1][0]>=len(p)-last and all(t-s-1<=G for (s,_),(t,_)in zip(z,z[1:])):
                    out+=w0*np.prod([p[t,c]for t,c in enumerate(a)]);break
    return out
def reference(rows,n,group):
    armed=[True]*len(rows[0]);lows=[0]*len(armed);out=[]
    for x in rows:
        candidates=[i for i,v in enumerate(x)if v>=0 and armed[i]]
        w=max(candidates,key=lambda i:(x[i],-i))if candidates else -1
        why=[0 if v<0 else 3 if i==w else 2 if i in candidates else 1 for i,v in enumerate(x)]
        out.append((w,why))
        for i,v in enumerate(x):
            high=any(a>=0 for a in x)if group else v>=0
            if high:armed[i]=False;lows[i]=0
            else:lows[i]+=1;armed[i]=armed[i]or lows[i]>=n
    return out
class Tests(unittest.TestCase):
    def test_consume_exact(self):
        rng=np.random.default_rng(11)
        for b in (0,2):
            for q in ([1],[1,1],[1,2 if b==0 else 0],[1,2 if b==0 else 0,1]):
                p=rng.random((5,3),dtype=np.float32);prior=rng.random(3,dtype=np.float32)
                for G,last in itertools.product((0,1,4),(1,3,5)):
                    self.assertAlmostEqual(K.mass(p,q,b,last,G,1,prior),oracle(p,q,b,last,G,prior),places=12)
    def test_preserve_raw(self):
        p=np.eye(3,dtype=np.float32)[[1,2]]
        self.assertEqual(K.mass(p,[1,2],0,2,24,1),1.)
        self.assertEqual(K.mass(p,[1,2],0,2,24,1,np.array([0.,1.,0.])),0.)
        p=np.eye(3,dtype=np.float32)[[0,1,2]]
        self.assertEqual(K.mass(p,[1,2],0,3,24,1,np.array([0.,1.,0.])),1.)
        for bad in ([0,0,0],[1,-1,1],[1,np.nan,1],[1,2]):
            with self.assertRaises(ValueError):K.mass(p,[1,2],0,3,24,1,bad)
    def test_episode_exhaustive(self):
        values=list(itertools.product((-1.,0.,1.),repeat=2))
        for rows in itertools.product(values,repeat=4):
            for n,group in itertools.product((1,2),(0,1)):
                e=Episode(EL,2,n,2560,group);got=[]
                for i,x in enumerate(rows):
                    w,z=e.step((i+1)*2560,x);got.append((w,z.tolist()))
                self.assertEqual(got,reference(rows,n,group))
    def test_clock_and_bad_row_atomic(self):
        e=Episode(EL,2,1,10,0);self.assertEqual(e.step(10,[1,1])[0],0)
        for t,x in [(2**64+20,[-1,-1]),(20.5,[-1,-1]),(30,[-1,-1]),(20,[float('nan'),-1]),(10,[-1,-1])]:
            with self.assertRaises(ValueError):e.step(t,x)
        with self.assertRaises(ValueError):Episode(EL,2,2**32+1,10,0)
        self.assertEqual(e.step(20,[1,1])[0],-1)
        self.assertEqual(e.step(30,[-1,1])[0],-1)
        self.assertEqual(e.step(40,[1,1])[0],0)
if __name__=='__main__':unittest.main()
