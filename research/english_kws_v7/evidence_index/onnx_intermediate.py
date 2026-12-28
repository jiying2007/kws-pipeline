"""Dependency-closed ONNX extraction including lexical captures in control flow."""
def free_variables(graph):
    """Names read in a graph but defined in an enclosing scope."""
    import onnx
    local={x.name for x in graph.input}|{x.name for x in graph.initializer}|{x.values.name for x in graph.sparse_initializer}
    local.update(v for n in graph.node for v in n.output if v)
    uses={v for n in graph.node for v in n.input if v}|{v.name for v in graph.output}
    for n in graph.node:
        for a in n.attribute:
            if a.type==onnx.AttributeProto.GRAPH:
                uses.update(free_variables(a.g))
            elif a.type==onnx.AttributeProto.GRAPHS:
                for g in a.graphs: uses.update(free_variables(g))
    return uses-local

def extract(model, output_name, input_names, output_shape):
    """Preserve original node order and recursively resolve control-flow dependencies."""
    import copy
    import onnx
    from onnx import helper, TensorProto
    m=copy.deepcopy(model);g=m.graph
    producers={v:i for i,n in enumerate(g.node) for v in n.output if v}
    init={x.name for x in g.initializer}; inputs={x.name for x in g.input}
    if g.sparse_initializer: raise ValueError("sparse top-level initializers unsupported")
    if output_name not in producers: raise ValueError("unknown output")
    if len(input_names)!=len(set(input_names)) or not set(input_names)<=inputs: raise ValueError("invalid input contract")
    needed=set();nodes=set();pending=[output_name]
    while pending:
        v=pending.pop()
        if v in needed: continue
        needed.add(v)
        if v in init or v in input_names: continue
        if v not in producers: raise ValueError("unresolved dependency: "+v)
        i=producers[v]
        if i in nodes: continue
        nodes.add(i);n=g.node[i];pending.extend(x for x in n.input if x)
        for a in n.attribute:
            if a.type==onnx.AttributeProto.GRAPH: pending.extend(free_variables(a.g))
            elif a.type==onnx.AttributeProto.GRAPHS:
                for sg in a.graphs: pending.extend(free_variables(sg))
    if not set(input_names)<=needed:raise ValueError("unused declared input")
    def keep(seq,pred):
        vals=[copy.deepcopy(x) for i,x in enumerate(seq) if pred(i,x)];del seq[:];seq.extend(vals)
    keep(g.node,lambda i,n:i in nodes)
    keep(g.initializer,lambda i,x:x.name in needed)
    keep(g.input,lambda i,x:x.name in input_names)
    keep(g.value_info,lambda i,x:x.name in needed and x.name!=output_name)
    del g.output[:];g.output.append(helper.make_tensor_value_info(output_name,TensorProto.FLOAT,output_shape))
    onnx.checker.check_model(m)
    return m
