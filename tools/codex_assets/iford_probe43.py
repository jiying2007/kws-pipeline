"""Compare synthetic-only board probe, R1 C, cached ONNX and offline S02."""
import argparse
import json
from pathlib import Path
import numpy as np


def decision_trace(posteriors, outputs, word):
    """Hold the board classifier fixed to isolate the posterior path."""
    from tools.codex_assets.iford_fusion43 import sequence_scores
    if np.any(outputs < 0) or np.any(outputs > 1.0001):
        raise ValueError("invalid board scores")
    scores = {}
    for key, probabilities in posteriors.items():
        path = sequence_scores(probabilities.reshape(-1, 10, 5))
        joint = np.sqrt(path * outputs[:, :2])
        if key == "board" and not np.allclose(joint, outputs[:, 2:], atol=1e-5):
            raise ValueError("board joint score mismatch")
        scores[key] = float(joint[:, word-1].max())
    return scores


def compare(root,blob):
    if len(blob)!=16*4054*4:
        raise ValueError("expected two 80-frame synthetic probes")
    values=np.frombuffer(blob,"<f4").reshape(2,8,4054)
    if not np.isfinite(values).all():
        raise ValueError("non-finite board output")
    result=[]
    for k,row in enumerate(values,1):
        source=np.load(root/f"probe{k}.npz")
        x=row[:,:4000].reshape(80,400)
        board=row[:,4000:4050].reshape(80,5)
        if np.any(board<0) or np.any(board.sum(1)>1.0001):
            raise ValueError("invalid board probability")
        ref,onnx,sim=[source[key] for key in ("reference","onnx","s02")]
        metrics={}
        for key,left,right in (("features",source["features"],x),("fp_onnx",ref,onnx),
                               ("onnx_s02",onnx,sim),("s02_board",sim,board)):
            diff=np.abs(left-right)
            metrics[key]=dict(peak=float(diff.max()),mean=float(diff.mean()),
                              frames_gt_01=int((diff.max(1)>.1).sum()))
        fixed = decision_trace(dict(fp=ref, onnx=onnx, s02=sim, board=board), row[:,4050:], k)
        result.append(dict(word=k,metrics=metrics,sequence_word=row[:,4050:].tolist(),
                           fixed_head_peak=fixed,
                           board=board.tolist(),fp=ref.tolist(),onnx=onnx.tolist(),s02=sim.tolist()))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--board",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    result=compare(a.root,a.board.read_bytes())
    for row in result:
        print(row["word"],row["metrics"],row["fixed_head_peak"])
    if not a.dry_run:
        if not a.output:
            p.error("need --output")
        with a.output.open("x") as f:
            json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
