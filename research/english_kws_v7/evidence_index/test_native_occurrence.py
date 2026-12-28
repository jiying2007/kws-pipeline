import unittest,tempfile,numpy as np
from pathlib import Path
from native_occurrence import compile_native,Runner
from ctc_occurrence import occurrence_curve
class NativeOccurrenceTests(unittest.TestCase):
 def test_batch(self):
  with tempfile.TemporaryDirectory()as td:
   r=Runner(compile_native(Path(td)/'libocc.so'))
   for C in (3,43,127):
    x=np.random.default_rng(C).normal(size=(100,C));q=[(1,2),(2,2)];np.testing.assert_allclose(r.curve(x,q),occurrence_curve(x,q),atol=1e-12,rtol=1e-12)
 def test_literal(self):
  with tempfile.TemporaryDirectory()as td:
   r=Runner(compile_native(Path(td)/'libocc.so'));x=np.zeros((2,4));self.assertEqual(r.probability(x,[(1,1)]),0)
if __name__=='__main__':unittest.main()
