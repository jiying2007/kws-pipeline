import unittest,importlib.util
HAS=importlib.util.find_spec('onnx')is not None
if HAS:
 import onnx
 from onnx import helper,TensorProto
 from onnx_residual_mask import mask_residuals
@unittest.skipUnless(HAS,'optional onnx research dependency')
class ResidualMaskTests(unittest.TestCase):
 def sample(self):
  x=helper.make_tensor_value_info('x',TensorProto.FLOAT,[1]);y=helper.make_tensor_value_info('y',TensorProto.FLOAT,[1]);w=helper.make_tensor('w',TensorProto.FLOAT,[1],[2.])
  n=[helper.make_node('Mul',['x','w'],['f'],name='f'),helper.make_node('Sub',['f','x'],['d'],name='d'),helper.make_node('Mul',['d','w'],['s'],name='s'),helper.make_node('Add',['x','s'],['y'],name='b')]
  return helper.make_model_gen_version(helper.make_graph(n,'g',[x],[y],[w]),opset_imports=[helper.make_opsetid('',17)])
 def test_mask_contract(self):
  m=self.sample();n=mask_residuals(m,['b']);self.assertEqual(len(m.graph.input),1);self.assertEqual(len(n.graph.input),2);self.assertEqual([q.name for q in n.graph.input],['x','residual_mask']);self.assertEqual(n.graph.output[0].name,'y')
  if importlib.util.find_spec('onnxruntime')is not None:
   import numpy as np,onnxruntime as ort
   s=ort.InferenceSession(n.SerializeToString(),providers=['CPUExecutionProvider'])
   v=np.array([2.],np.float32)
   np.testing.assert_array_equal(s.run(None,{'x':v,'residual_mask':np.array([1.],np.float32)})[0],[6.])
   np.testing.assert_array_equal(s.run(None,{'x':v,'residual_mask':np.array([0.],np.float32)})[0],[2.])
 def test_invalid(self):
  for names in ([],['f'],['b','b'],['unknown']):
   with self.assertRaises(ValueError):mask_residuals(self.sample(),names)
if __name__=='__main__':unittest.main()
