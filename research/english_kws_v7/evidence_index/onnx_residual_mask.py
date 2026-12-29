"""Insert external float32 residual masks without changing retained classifier.
Dynamic mask is for sensitivity only: it computes all layers and saves no runtime.
"""
import onnx
from onnx import helper,TensorProto
def mask_residuals(model,names,mask_name='residual_mask'):
    m=onnx.ModelProto();m.CopyFrom(model);g=m.graph
    names=tuple(names)
    if not names or len(set(names))!=len(names)or mask_name in {x.name for x in g.input}:raise ValueError('invalid mask declaration')
    by={x:n for n in g.node for x in n.output if x};selected=set(names);reached=set();new=[]
    existing={x for n in g.node for x in (*n.input,*n.output)}|{x.name for x in g.initializer}
    if mask_name in existing:raise ValueError('mask name collision')
    for n in g.node:
        if n.name not in selected:new.append(n);continue
        if n.op_type!='Add'or len(n.input)!=2 or len(n.output)!=1:raise ValueError('not residual Add')
        src,d=n.input;mul=by.get(d)
        if mul is None or mul.op_type!='Mul'or len(mul.input)!=2:raise ValueError('not scaled residual')
        sub=by.get(mul.input[0])
        if sub is None or sub.op_type!='Sub'or len(sub.input)!=2 or sub.input[1]!=src:raise ValueError('not f(x)-x')
        idx=names.index(n.name);prefix=mask_name+'_'+str(idx);ii=prefix+'_index';ss=prefix+'_scalar';yy=prefix+'_delta'
        if any(k in existing for k in (ii,ss,yy)):raise ValueError('mask tensor collision')
        g.initializer.append(helper.make_tensor(ii,TensorProto.INT64,[],[idx]))
        new.append(helper.make_node('Gather',[mask_name,ii],[ss],axis=0,name=prefix+'_gather'))
        new.append(helper.make_node('Mul',[d,ss],[yy],name=prefix+'_mul'))
        node=onnx.NodeProto();node.CopyFrom(n);node.input[1]=yy;new.append(node);reached.add(n.name)
    if reached!=selected:raise ValueError('unknown residual')
    g.input.append(helper.make_tensor_value_info(mask_name,TensorProto.FLOAT,[len(names)]))
    del g.node[:];g.node.extend(new);onnx.checker.check_model(m);return m
