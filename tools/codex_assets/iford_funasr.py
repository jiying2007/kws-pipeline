"""Host-only full-clip greedy CTC reference with pinned FunASR FSMN weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.iford_bench import inputs, summary
from tools.codex_assets.iford_continuous import BLOCK, TAIL

PINS = {
    "fun-am.mvn.dim80_l2r2": "0555549dd2df36a0d36ca1057b54e5f16d355a574903a0151cfdce59b9df0578",
    "fun-basetrain_fsmn_4e_l10r2_250_128_fdim80_t2599.pt": "d30ed4bd0da3b94ebd2f4859aff245bac8d2d320012044570d79d1b95cda5119",
    "fun-inference_fsmn_4e_l10r2_250_128_fdim80_t2599.yaml": "d0e59ccf122b4679496679b2954b227a57625c859e850397ee878eb9f2c55eae",
    "fun-tokens_2599.txt": "33db42b824dbef866953e6c123293da316872d1fc06e04bc8fdced47d26d8a08"
}


def fsmn(torch, x, params):
    F = torch.nn.functional

    def affine(y, name):
        prefix = "encoder."+name+".linear."
        return F.linear(y, params[prefix+"weight"], params.get(prefix+"bias"))

    x = affine(affine(x, "in_linear1"), "in_linear2").relu()
    for i in range(4):
        layer = f"fsmn.{i}."
        v = affine(x, layer+"linear").T[None]
        key = "encoder."+layer+"fsmn_block.conv_"
        left = F.conv1d(F.pad(v, (9,0)), params[key+"left.weight"].squeeze(3), groups=128)
        right = F.conv1d(F.pad(v, (0,2))[:,:,1:], params[key+"right.weight"].squeeze(3), groups=128)
        x = affine((v+left+right)[0].T, layer+"affine").relu()
    return affine(affine(x,"out_linear1"), "out_linear2")


def features(torch, pcm, shift, scale):
    import kaldi_native_fbank as knf
    import numpy as np
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 80
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(16000, np.frombuffer(pcm, "<i2").astype(np.float32).tolist())
    bank.input_finished()
    x = torch.from_numpy(np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)]))
    index = torch.arange(0,len(x),3)[:,None] + torch.arange(-2,3)
    return (x[index.clamp(0,len(x)-1)].reshape(-1,400)+shift)*scale


def path_score(probs, ids):
    """Best ordered four-token path with CTC blanks or a repeated frame label."""
    import numpy as np
    if not ids or any(a == b for a,b in zip(ids,ids[1:])):
        raise ValueError("needs distinct adjacent tokens")
    state = np.zeros(len(ids)+1)
    state[0] = 1.
    best = 0.
    for row in probs[:, [0]+ids]:
        state[1:] = np.maximum(state[:-1]*row[1:], state[1:]*np.maximum(row[0],row[1:]))
        best = max(best,state[-1])
    return float(best**(1/len(ids)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--suite", choices=["mixed","speech","transfer","repeat"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    import torch
    torch.set_num_threads(1)
    files = [a.root/name for name in PINS]
    for path in files:
        if sha256(path.read_bytes()).hexdigest() != PINS[path.name]:
            raise ValueError("model identity mismatch")
    shift, scale = [torch.tensor([float(z) for z in line.split("[")[1].split("]")[0].split()])
                    for line in files[0].read_text().splitlines() if line.startswith("<LearnRateCoef>")]
    params = torch.load(files[1], weights_only=True, map_location="cpu")
    tokens = files[3].read_text().splitlines()
    raw, spans, names = inputs(a.suite, ROOT/"build/iford-audit29")
    if a.dry_run:
        return
    events = []
    words = ["你好小窝", "小窝小窝"]
    paths = [[tokens.index(c) for c in word] for word in words]
    scores = []
    for start,end,_,_ in spans:
        pcm = raw[start*BLOCK:(end-TAIL)*BLOCK]
        y = fsmn(torch, features(torch, pcm, shift, scale), params)
        probs = y.softmax(1).numpy()
        scores.append([path_score(probs, path) for path in paths])
        ids = torch.unique_consecutive(y.argmax(-1)).tolist()
        text = "".join(tokens[i] if i in (1027,1401,1462,2093) else "_" for i in ids if i)
        for k,word in enumerate(words,1):
            events.extend([(start,k)]*text.count(word))
    out = dict(protocol="offline greedy CTC, block denotes clip start only",
               metrics=summary(events,spans,names), clips=events, pins=PINS, slots=spans)
    out["scores"] = scores
    out["path"] = {}
    for th in (.05, .1, .2, .3):
        found = [(s[0], row.index(max(row))+1) for s,row in zip(spans,scores) if max(row)>=th]
        out["path"][th] = summary(found,spans,names)
    a.output.write_text(json.dumps(out))
    print(out["metrics"], [(k,v["hits"],v["false_events"]) for k,v in out["path"].items()])


if __name__ == "__main__":
    main()
