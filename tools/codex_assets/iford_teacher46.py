"""Frozen Mandarin CTC Zipformer encoder targets. Only the training split is read."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets import iford_temporal45 as base

DIGEST = "e291b9c468b651e2697caa09bc684326c3addc6a019e78eb537cfd1a8248ca07"


def session(model):
    import onnx
    import onnxruntime as ort
    if sha256(model.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("unexpected CTC checkpoint")
    graph = onnx.load(model)
    graph.graph.output.append(onnx.helper.make_tensor_value_info(
        "/Transpose_1_output_0",onnx.TensorProto.FLOAT,[1,"frames","width"]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def encode(net, wave):
    import kaldi_native_fbank as knf
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(16000,wave.tolist())
    bank.input_finished()
    x = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
    n,h = net.run(["log_probs_len","/Transpose_1_output_0"],
                  {"x":x[None], "x_lens":np.array([len(x)],dtype=np.int64)})
    if not 0 < n[0] <= h.shape[1] or not np.isfinite(h).all():
        raise ValueError("invalid teacher output")
    return torch.from_numpy(h[0,:n[0]].copy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","package","root"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    net = session(a.model)
    root = base.inc.ROOT
    rows = base.teacher.word.training_data(torch,a.package,root/"build/iford-model21/research")
    info = json.loads((root/"build/iford-teacher32/targets/teachers.json").read_text())
    if [r[-1] for r in rows] != info["pcm"] or info["digest"]!=base.PIN:
        raise ValueError("training split changed")
    values = {}
    for i,row in enumerate(rows):
        values[row[-1]] = encode(net,row[0])
        if i%100==0:
            print(i,values[row[-1]].shape,flush=True)
        if a.dry_run:
            return
    # Fit PCA on training rows only, preserving the auxiliary projection width.
    x = torch.cat(list(values.values())).double()
    mean = x.mean(0)
    x -= mean
    _,axes = torch.linalg.eigh(x.T@x)
    projection = axes[:,-320:]
    hidden = {k:((v.double()-mean)@projection).float() for k,v in values.items()}
    with (a.root/"large-teacher.pt").open("xb") as f:
        torch.save(dict(digest=DIGEST,hidden=hidden),f)


if __name__=="__main__":
    main()
