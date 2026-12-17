"""Lower the cached dual-head network to S02 spatial operators and verify feedback."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.iford_word_replay import network, cached, HISTORY, DILATIONS


def lower(torch, net):
    import onnx
    from onnx import helper as h, numpy_helper, TensorProto as t
    nodes, weights = [], []

    def op(kind, name, *args, **kw):
        nodes.append(h.make_node(kind, list(args), [name], name=name, **kw))
        return name

    def cut(source, name, start, end, axis=3):
        keys = []
        for field, value in zip(("start","end","axis"),(start,end,axis)):
            keys.append(name+"_"+field)
            weights.append(h.make_tensor(keys[-1], t.INT64, [1], [value]))
        return op("Slice",name,source,*keys)

    def conv(source, name, layer, dilation=1):
        w,b = name+"_w",name+"_b"
        weights.append(numpy_helper.from_array(layer.weight.detach().numpy()[:,:,None,:], w))
        weights.append(numpy_helper.from_array(layer.bias.detach().numpy(), b))
        return op("Conv",name,source,w,b,kernel_shape=[1,layer.kernel_size[0]],strides=[1,1],
                  dilations=[1,dilation],pads=[0,0,0,0],group=layer.groups)

    def temporal(win, tag, layer):
        d = layer.dilation[0]
        if d>2:
            taps = [cut(win,tag+str(j),j*d,j*d+2) for j in range(layer.kernel_size[0])]
            win = op("Concat",tag+"packed",*taps,axis=3)
        return conv(win,tag+"conv",layer,min(2,d))

    width = net.stem[0].out_channels
    x = op("Relu","stem",conv("features","embed",net.stem[0]))
    state = []
    offset = 0
    for d, block in zip(DILATIONS,net.blocks):
        tag = f"d{d}_"
        buf = cut("history",tag+"past",offset,offset+2*d)
        offset += 2*d
        win = op("Concat",tag+"window",buf,x,axis=3)
        state.append(cut(win,tag+"next",2,2*d+2))
        if hasattr(block,"short"):
            left = temporal(cut(win,tag+"left",0,width//2,1),tag+"short_",block.short)
            right = temporal(cut(win,tag+"right",width//2,width,1),tag+"long_",block.long)
            hidden = op("Concat",tag+"merge",left,right,axis=1)
            projection = block.out
        else:
            hidden = temporal(win,tag,block[0])
            projection = block[2]
        y = op("Relu",tag+"relu",hidden)
        x = op("Relu",tag+"out",op("Add",tag+"sum",x,conv(y,tag+"projection",projection)))
    if hasattr(net.words,"repeat"):
        base = cut(conv(x,"base",net.words.base),"first",0,2,1)
        hidden = op("Relu","repeat_relu",conv(x,"repeat_in",net.words.repeat[0]))
        repeat = conv(hidden,"repeat_out",net.words.repeat[2])
        words = op("Concat","words",base,repeat,axis=1)
    else:
        words = conv(x,"words",net.words)
    op("Concat","logits",words,conv(x,"phones",net.phones),axis=1)
    op("Concat","next",*state,axis=3)

    def port(name, channels, width):
        return h.make_tensor_value_info(name,t.FLOAT,[1,channels,1,width])
    graph = h.make_graph(nodes,"stream",[port("features",32,2),port("history",width,HISTORY)],
                         [port("logits",3+net.phones.out_channels,2),port("next",width,HISTORY)],weights)
    model = h.make_model(graph,opset_imports=[h.make_opsetid("",11)],ir_version=7)
    onnx.checker.check_model(model,full_check=True)
    return model.SerializeToString()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--mixed",action="store_true")
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--repeat-head",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    import torch
    from tools.codex_assets.npu_ptq import session
    torch.set_num_threads(1)
    torch.manual_seed(1212)
    from tools.codex_assets.iford_factorial import backbone
    net = backbone(torch,"mixed" if a.mixed else "tcn",a.width,a.repeat_head).eval()
    net.load_state_dict(torch.load(a.weights,weights_only=True,map_location="cpu"))
    step = cached(torch,net)
    graph = lower(torch,net)
    sim = session(graph)
    with torch.no_grad():
        state = torch.zeros(1,a.width,HISTORY)
        actual = state.numpy()[:,:,None,:]
        for _ in range(200):
            f = torch.randn(1,32,2)
            logits,state = step(f,state)
            y,actual = sim.run(None,{"features":f.numpy()[:,:,None,:],"history":actual})
            for expected,test in ((logits,y),(state,actual)):
                torch.testing.assert_close(expected,torch.from_numpy(test[:,:,0,:]),atol=.0002,rtol=.0002)
    if not a.dry_run:
        a.output.write_bytes(graph)


if __name__ == "__main__":
    main()
