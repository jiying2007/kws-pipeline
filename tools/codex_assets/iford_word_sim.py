"""S02 cached stream parity and research calibration on training examples only."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"training")]
from tools.codex_assets import npu_pair as pair, npu_ptq, npu_iford
from tools.codex_assets.iford_word_replay import detect, HISTORY


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--mixed",action="store_true",help="21-convolution mixed backbone")
    p.add_argument("--phase", choices=("float","fixed","qdq","offline"), required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prefix",type=int,help="limit simulator parity to N initial blocks, no calibration")
    a = p.parse_args()
    import numpy as np
    import torch
    from frontend import features
    torch.set_num_threads(1)
    model = a.root/("word31_"+a.phase+".sim")
    if a.prefix is not None and a.prefix<1:
        p.error("positive block count required")
    report = a.root/(a.phase+(f"-first{a.prefix}" if a.prefix else "")+".json")
    graph = (a.root/"word31.onnx").read_bytes()
    session = npu_ptq.session(graph)
    channels = session.get_outputs()[0].shape[1]
    if channels not in (9,11):
        raise ValueError("unsupported stream output")
    if a.phase!="qdq":
        import calibrator_custom as sdk
        sdk.set_soc_version("iford")
        if sdk.utils.get_sdk_version()!="S02":
            raise ValueError("need S02")
        if a.phase=="offline":
            model = a.root/"word35.img"
            sim = sdk.offline_simulator(str(model),input_config=str(ROOT/"configs/research/iford-word.ini"),
                                        show_log=False)
        else:
            sim = getattr(sdk,a.phase+"_simulator")(str(model),show_log=False)
    groups,_ = pair.corpus(ROOT/"build/data-publish/kws-data-20260930")

    def run(rows, calibration=False):
        pcm = bytes(23040).join(row[2] for row in rows)+bytes(23040)
        raw = torch.frombuffer(bytearray(pcm+bytes(-len(pcm)%1280)),dtype=torch.int16).float()/32768
        frames = features(torch.nn.functional.pad(raw,(80,0))).numpy()
        state = np.zeros((1,1,HISTORY,session.get_inputs()[1].shape[1]),np.float32)
        ref = state.copy()
        feeds, logits, expected, errors = [], [], [], []
        for i in range(0,len(frames),2):
            if a.prefix and i//2>=a.prefix:
                break
            block = frames[i:i+2][None,None]
            y,h = session.run(None,dict(features=block.transpose(0,3,1,2),history=ref.transpose(0,3,1,2)))
            ref = h.transpose(0,2,3,1).copy()
            if calibration:
                feeds.append((block,state))
                state = ref
                continue
            if a.phase=="qdq":
                out,state = [v.transpose(0,2,3,1).copy() for v in sim.run(None,dict(
                    features=block.transpose(0,3,1,2),history=state.transpose(0,3,1,2)))]
            else:
                sim.set_input(0,block)
                sim.set_input(1,state)
                sim.invoke()
                out,state = [sim.get_output(j).copy() for j in (0,1)]
            if state.shape!=ref.shape or out.shape!=(1,1,2,channels):
                raise ValueError("unexpected S02 layout")
            errors.append(float(np.max(np.abs(state-ref))))
            logits.append(out[0,0])
            expected.append(y[0,:,0].T)
        if calibration:
            return feeds
        x,y = map(np.concatenate,(logits,expected))
        def events(v):
            if channels==11:
                from tools.codex_assets.iford_eval55 import split_pairs
                from tools.codex_assets.iford_word_budget import replay
                return replay(split_pairs(torch.from_numpy(v)),(50,70))
            return detect(torch.from_numpy(v[:,:3]).softmax(1).tolist(),.5)
        changed = np.flatnonzero(x[:,:3].argmax(1)!=y[:,:3].argmax(1))
        return dict(blocks=len(errors),pcm=pair.sha(pcm),state_error=max(errors),
                    logit_error=float(np.abs(x-y).max()),actual=events(x),reference=events(y),
                    changed=len(changed),first_changed_frame=int(changed[0]) if len(changed) else None,
                    block_state_errors=errors,block_logit_errors=np.abs(x-y).reshape(-1,2*channels).max(1).tolist())

    if a.phase=="qdq":
        if a.prefix:
            p.error("QDQ comparison requires complete calibration streams")
        model = a.root/"word31.qdq.onnx"
        if a.dry_run:
            return
        if model.exists() or report.exists():
            p.error("fresh QDQ output required")
        feeds = [dict(features=x.transpose(0,3,1,2),history=h.transpose(0,3,1,2))
                 for x,h in run(groups["train"],True)]
        import onnx
        # The SDK import stays at opset 11. Only the host per-channel QDQ
        # graph uses opset 13, where DequantizeLinear supports axis.
        updated = onnx.version_converter.convert_version(onnx.load_from_string(graph),13)
        qgraph = updated.SerializeToString()
        upgraded = npu_ptq.session(qgraph)
        for example in feeds:
            for old,new in zip(session.run(None,example), upgraded.run(None,example)):
                np.testing.assert_allclose(old,new,atol=1e-6,rtol=1e-6)
        extra = 2 if any(n.name=="repeat_out" for n in updated.graph.node) else 0
        npu_ptq.quantize(qgraph,feeds,model,expected_convs=(21 if a.mixed else 15)+extra)
        sim = npu_ptq.session(model.read_bytes())
    result = run(groups["development_a"]+groups["development_b"])
    result.update(model=pair.sha(model.read_bytes()),graph=pair.sha(graph))
    print({k:v for k,v in result.items() if not k.startswith("block_")},flush=True)
    if not a.dry_run:
        with report.open("x") as f:
            json.dump(result,f,allow_nan=False)
    if a.phase=="float":
        if max(result["state_error"],result["logit_error"])>.001 or result["actual"]!=result["reference"] or result["changed"]:
            raise ValueError("float parity failed")
        if not a.dry_run and not a.prefix:
            feeds = run(groups["train"],True)
            npu_iford.calibrate(sdk,model,a.root/"word31_fixed.sim",feeds,ROOT/"configs/research/iford-word.ini")


if __name__=="__main__":
    main()
