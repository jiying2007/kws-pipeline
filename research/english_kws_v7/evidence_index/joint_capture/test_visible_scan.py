import ctypes as C,itertools,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
class TestScan(unittest.TestCase):
 def test_exact_arbitrary_blank_prefix(self):
  rng=np.random.default_rng(1293);p=np.ascontiguousarray(rng.dirichlet([2,3,1],size=8),np.float32);q=np.array([[0,0],[0,1],[1,0]],np.uint16);l=np.array([2,2,2],np.uint16);g=np.array([0,0,1],np.uint16);norm=np.array([2,2,2],np.uint16);w=np.array([1280,1920],np.int32);lags=np.array([0,320],np.int32);center=200;samples=2560
  def exact(a,target):
   z=0
   for seq in itertools.product(range(3),repeat=len(a)):
    lab=[v for i,v in enumerate(seq)if v!=2 and (not i or v!=seq[i-1])]
    if lab==target:z+=np.prod(a[np.arange(len(a)),seq].astype(float))
   return np.log(z)/2 if z else -1000
  want=np.full(2,-1000.);wb=np.full(2,-1)
  for i,lag in enumerate(lags):
   for j,width in enumerate(w):
    end=samples-lag;start=end-width;ix=(center+np.arange(len(p))*320>=start)&(center+np.arange(len(p))*320<end)
    for k,v in enumerate(q):
     z=exact(p[ix],v.tolist())
     if z>want[g[k]]:want[g[k]]=z;wb[g[k]]=i*len(w)+j
  for opt in ('-O0','-O2'):
   with tempfile.TemporaryDirectory() as td:
    so=Path(td)/'x.so';subprocess.run(['gcc','-std=c11','-shared','-fPIC','-Wall','-Wextra','-Werror',opt,str(P/'visible_scan.c'),'-lm','-o',str(so)],check=True)
    fn=C.CDLL(str(so)).kws_visible_scan;fn.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_int,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p]
    def run(p):
     o=np.empty(2);b=np.empty(2,np.int32);assert fn(p.ctypes.data,len(p),3,2,q.ctypes.data,2,l.ctypes.data,g.ctypes.data,norm.ctypes.data,3,2,center,samples,w.ctypes.data,len(w),lags.ctypes.data,len(lags),o.ctypes.data,b.ctypes.data)==0
     return o,b
    o,b=run(p);np.testing.assert_allclose(o,want,atol=1e-10);np.testing.assert_array_equal(b,wb)
    pp=np.concatenate([p,p]);oo,bb=run(pp);np.testing.assert_array_equal(oo,o);np.testing.assert_array_equal(bb,b)
if __name__=='__main__':unittest.main()
