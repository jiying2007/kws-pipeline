"""Expose existing Piper duration tensor without changing graph computation."""
import onnx
from onnx import helper,TensorProto
def patch(m,duration='/Ceil_output_0'):
 producers=[n for n in m.graph.node if duration in n.output]
 if len(producers)!=1 or producers[0].op_type!='Ceil':raise ValueError('not verified duration rounding')
 consumers=[n.op_type for n in m.graph.node if duration in n.input]
 if 'CumSum' not in consumers or 'ReduceSum' not in consumers:raise ValueError('not verified duration consumers')
 if any(o.name==duration for o in m.graph.output):raise ValueError('already exposed')
 m.graph.output.append(helper.make_tensor_value_info(duration,TensorProto.FLOAT,['batch',1,'tokens']))
 onnx.checker.check_model(m)
 return m
if __name__=='__main__':
 import sys,hashlib
 m=onnx.load(sys.argv[1]);patch(m);onnx.save(m,sys.argv[2]);print('duration output exported',sys.argv[2])
