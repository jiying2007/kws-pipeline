import unittest,onnx
from onnx import helper as h,TensorProto as T
from patch import patch
def fixture():
 x=h.make_tensor_value_info('x',T.FLOAT,[1,1,3]);y=h.make_tensor_value_info('out',T.FLOAT,[1,1,3]);axis=h.make_tensor('axis',T.INT64,[],[2]);n=[h.make_node('Ceil',['x'],['d']),h.make_node('CumSum',['d','axis'],['out']),h.make_node('ReduceSum',['d'],['sum'])]
 return h.make_model(h.make_graph(n,'test',[x],[y],[axis]),opset_imports=[h.make_opsetid('',13)])
class Test(unittest.TestCase):
 def test_output_only(self):
  m=fixture();before=[n.SerializeToString()for n in m.graph.node];patch(m,'d');self.assertEqual(before,[n.SerializeToString()for n in m.graph.node]);self.assertEqual([x.name for x in m.graph.output],['out','d'])
  with self.assertRaises(ValueError):patch(m,'d')
 def test_bad_duration(self):
  with self.assertRaises(ValueError):patch(fixture(),'out')
if __name__=='__main__':unittest.main()
