import unittest
try:
 import onnx
except ImportError:
 onnx=None
from onnx_intermediate import extract,free_variables
@unittest.skipIf(onnx is None,'optional ONNX dependency')
class OnnxIntermediateTests(unittest.TestCase):
 def fixture(self):
  from onnx import helper as h,TensorProto as T
  x=h.make_tensor_value_info('x',T.FLOAT,[1]);c=h.make_tensor_value_info('cond',T.BOOL,[]);z=h.make_tensor_value_info('z',T.FLOAT,[1])
  a=h.make_tensor('a',T.FLOAT,[1],[2]);unused=h.make_tensor('unused',T.FLOAT,[1],[99])
  def branch(op):
   v=h.make_tensor_value_info('y',T.FLOAT,[1]);return h.make_graph([h.make_node(op,['x','a'],['y'])],op,[],[v])
  m=h.make_model(h.make_graph([h.make_node('If',['cond'],['mid'],then_branch=branch('Add'),else_branch=branch('Sub')),h.make_node('Add',['mid','unused'],['z'])],'test',[x,c],[z],[a,unused]),opset_imports=[h.make_opsetid('',18)]);onnx.checker.check_model(m);return m
 def test_nested_capture(self):
  m=self.fixture();g=extract(m,'mid',['x','cond'],[1]);self.assertEqual([a.name for a in g.graph.initializer],['a']);self.assertEqual(len(g.graph.node),1);self.assertEqual(m.graph.output[0].name,'z')
  for a in g.graph.node[0].attribute:self.assertEqual(free_variables(a.g),{'x','a'})
 def test_unresolved(self):
  with self.assertRaises(ValueError):extract(self.fixture(),'mid',['cond'],[1])
 def test_invalid(self):
  for output,inputs in [('missing',['x','cond']),('mid',['x','x','cond']),('mid',['x','cond','bad'])]:
   with self.assertRaises(ValueError):extract(self.fixture(),output,inputs,[1])
if __name__=='__main__':unittest.main()
