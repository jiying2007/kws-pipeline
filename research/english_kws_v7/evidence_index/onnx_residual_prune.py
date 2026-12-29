"""Prune explicit x + scale*(f(x)-x) residual branches while retaining model outputs.
Graph surgery only, not an accuracy or deployment claim.
"""
import onnx
from onnx import helper,AttributeProto

def _dependencies(node):
    deps={v for v in node.input if v}
    for a in node.attribute:
        if a.type==AttributeProto.GRAPH:deps.update(_free(a.g))
        elif a.type==AttributeProto.GRAPHS:
            for graph in a.graphs:deps.update(_free(graph))
    return deps

def _free(graph):
    # ONNX control-flow subgraphs can capture ancestor tensors implicitly.
    local={v.name for v in graph.input}|{v.name for v in graph.initializer}|{v for n in graph.node for v in n.output if v}
    local|={v.values.name for v in graph.sparse_initializer}
    used={v.name for v in graph.output}
    for n in graph.node:used.update(_dependencies(n))
    return used-local

def prune_residuals(model,names):
    m=onnx.ModelProto();m.CopyFrom(model);g=m.graph
    if len(set(names))!=len(names):raise ValueError('duplicate bypass')
    by_output={x:n for n in g.node for x in n.output if x};by_name={n.name:n for n in g.node if n.name}
    for name in names:
        n=by_name.get(name)
        if n is None or n.op_type!='Add' or len(n.input)!=2 or len(n.output)!=1:raise ValueError('not explicit residual Add')
        src,delta=n.input;mul=by_output.get(delta)
        if mul is None or mul.op_type!='Mul' or len(mul.input)!=2:raise ValueError('not scaled residual')
        sub=by_output.get(mul.input[0])
        if sub is None or sub.op_type!='Sub' or len(sub.input)!=2 or sub.input[1]!=src:raise ValueError('not f(x)-x residual')
        new=helper.make_node('Identity',[src],list(n.output),name=name+'/PrunedIdentity')
        n.CopyFrom(new)
    need={x.name for x in g.output};keep=[]
    for n in reversed(g.node):
        if any(v in need for v in n.output):
            keep.append(n);need.update(_dependencies(n))
    keep=list(reversed(keep));used={v for n in keep for v in (*n.input,*n.output) if v}|need
    inits=[i for i in g.initializer if i.name in used]
    vals=[v for v in g.value_info if v.name in used]
    del g.node[:];g.node.extend(keep);del g.initializer[:];g.initializer.extend(inits);del g.value_info[:];g.value_info.extend(vals)
    onnx.checker.check_model(m)
    return m
