import unittest,importlib.util
HAS=importlib.util.find_spec('onnx')is not None
if HAS:
 import onnx
 from onnx import helper,TensorProto
 from onnx_residual_prune import prune_residuals
@unittest.skipUnless(HAS,'optional onnx research dependency')
class ResidualPruneTests(unittest.TestCase):
 def model(self):
  x=helper.make_tensor_value_info('x',TensorProto.FLOAT,[1]);y=helper.make_tensor_value_info('y',TensorProto.FLOAT,[1]);w=helper.make_tensor('w',TensorProto.FLOAT,[1],[2.])
  nodes=[helper.make_node('Mul',['x','w'],['f'],name='f'),helper.make_node('Sub',['f','x'],['d'],name='d'),helper.make_node('Mul',['d','w'],['s'],name='s'),helper.make_node('Add',['x','s'],['h'],name='bypass'),helper.make_node('Identity',['h'],['y'],name='output')]
  return helper.make_model(helper.make_graph(nodes,'residual',[x],[y],[w]),opset_imports=[helper.make_opsetid('',17)])
 def test_exact_structure(self):
  m=self.model();z=prune_residuals(m,['bypass']);self.assertEqual([n.op_type for n in z.graph.node],['Identity','Identity']);self.assertEqual(len(z.graph.initializer),0);self.assertEqual(z.graph.output[0].name,'y');self.assertEqual(len(m.graph.node),5)
 def test_reject_invalid(self):
  with self.assertRaises(ValueError):prune_residuals(self.model(),['f'])
  with self.assertRaises(ValueError):prune_residuals(self.model(),['bypass','bypass'])
 def test_if_capture(self):
  m=self.model();g=m.graph
  cond=helper.make_tensor('cond',TensorProto.BOOL,[],[True]);g.initializer.append(cond)
  b=helper.make_tensor_value_info('out',TensorProto.FLOAT,[1])
  left=helper.make_graph([helper.make_node('Identity',['h'],['out'])],'left',[],[b])
  right=helper.make_graph([helper.make_node('Identity',['x'],['out'])],'right',[],[b])
  g.node[-1].CopyFrom(helper.make_node('If',['cond'],['y'],name='output',then_branch=left,else_branch=right))
  z=prune_residuals(m,['bypass']);self.assertEqual([n.op_type for n in z.graph.node],['Identity','If'])
  self.assertEqual([u.name for u in z.graph.initializer],['cond'])
 def test_noop(self):
  m=self.model();z=prune_residuals(m,[]);self.assertEqual([n.SerializeToString()for n in m.graph.node],[n.SerializeToString()for n in z.graph.node])
if __name__=='__main__':unittest.main()
