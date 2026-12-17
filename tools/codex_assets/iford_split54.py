"""Pack two normalizations onto one cached primary, keeping the original nine logits."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper as nh
from tools.codex_assets.iford_probe54 import r


def pack(parent,alternate):
    base,alt = [onnx.load_model_from_string(x) for x in (parent,alternate)]
    if base.graph.node!=alt.graph.node:
        raise ValueError("topology drift")
    weights = {w.name:nh.to_array(w) for w in base.graph.initializer}
    other = {w.name:nh.to_array(w) for w in alt.graph.initializer}
    if weights.keys()!=other.keys():
        raise ValueError("weight mismatch")
    for name,x in weights.items():
        y = other[name]
        if name in ("words_w","words_b"):
            if x.shape!=y.shape or x.shape[0]!=3 or not np.array_equal(x[[0,2]],y[[0,2]]):
                raise ValueError("unexpected output change")
            base.graph.initializer.append(nh.from_array(y[1:2],"greet_"+name))
        elif not np.array_equal(x,y):
            raise ValueError("shared backbone changed")
    word = next(n for n in base.graph.node if n.name=="words")
    extra = onnx.NodeProto()
    extra.CopyFrom(word)
    extra.name = extra.output[0] = "greeting54"
    extra.input[1:] = ["greet_words_w","greet_words_b"]
    index = next(i for i,n in enumerate(base.graph.node) if n.name=="logits")
    base.graph.node[index].input.append(extra.name)
    base.graph.node.insert(index,extra)
    base.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 10
    onnx.checker.check_model(base,full_check=True)
    return base.SerializeToString()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    old = r.GRAPH.with_name("word31.onnx").read_bytes()
    new = (args.root/"partial0.onnx").read_bytes()
    merged = pack(old,new)
    nets = [r.old.npu_ptq.session(x) for x in (old,new,merged)]
    rng = np.random.default_rng(54)
    states = [np.zeros(n.get_inputs()[1].shape,np.float32) for n in nets]
    maximum = 0.
    for _ in range(512):
        x = rng.normal(size=(1,32,1,2)).astype(np.float32)
        values,states = zip(*(net.run(None,dict(features=x,history=s)) for net,s in zip(nets,states)))
        for a,b in ((values[0],values[2][:,:9]),(values[1][:,1],values[2][:,9]),
                    (states[0],states[2]),(states[1],states[2])):
            np.testing.assert_allclose(a,b,atol=2e-5,rtol=2e-5)
            maximum = max(maximum,float(np.max(np.abs(a-b))))
    print("512 steps",maximum)
    if not args.dry_run:
        with (args.root/"split.onnx").open("xb") as f:
            f.write(merged)


if __name__=="__main__":
    main()
