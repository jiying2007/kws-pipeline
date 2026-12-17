"""Export and replay the cached 40 ms whole-word detector. Research only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets.iford_word_stream import network, DILATIONS, HISTORY
from tools.codex_assets import iford_continuous as replay


def cached(torch, model):
    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = model

        def forward(self, frames, state):
            m = self.encoder
            x = m.stem(frames)
            updated = []
            for buf, block in zip(state.split([2*d for d in DILATIONS], 2), m.blocks):
                window = torch.cat((buf, x), 2)
                updated.append(window[:, :, 2:])
                x = (x + block(window)).relu()
            logits = torch.cat((m.words(x), m.phones(x)), 1)
            return logits, torch.cat(updated, 2)
    return Step().eval()


def detect(scores, threshold):
    # Two consecutive 20 ms frames, 600 ms refractory interval across both words.
    events, blocks = [], []
    previous = 0
    ready = 0
    for i, row in enumerate(scores):
        word = 1 if row[1] > row[2] else 2
        if row[word] < threshold or row[word] <= row[0]:
            word = 0
        if word and word == previous and i >= ready:
            events.append(word)
            blocks.append(i//2)
            ready = i + 30
        previous = word
    return dict(events=events, hit_blocks=blocks, confirm_blocks=[])


def scores(torch, session, model, raw):
    from frontend import features
    import numpy as np
    x = torch.frombuffer(bytearray(raw), dtype=torch.int16).float()/32768
    # 80 samples carried before the first 40 ms of new PCM.
    frames = features(torch.nn.functional.pad(x, (80, 0))).T.contiguous()[None]
    state = np.zeros((1, model.stem[0].out_channels, HISTORY), np.float32)
    logits = []
    for chunk in frames.split(2, 2):
        out, state = session.run(None, {"frames": chunk.numpy(), "state": state})
        logits.append(torch.from_numpy(out))
    result = torch.cat(logits, 2)
    if not torch.isfinite(result).all():
        raise ValueError("invalid model output")
    # Independent full-utterance reference, including cold start at each layer.
    hidden = model.stem(frames)
    for d, block in zip(DILATIONS, model.blocks):
        hidden = (hidden + block(torch.nn.functional.pad(hidden, (2*d, 0)))).relu()
    ref = torch.cat((model.words(hidden), model.phones(hidden)), 1)
    torch.testing.assert_close(result, ref, atol=2e-4, rtol=2e-4)
    return result[0, :3].T.softmax(1).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    # espeak must be initialized once per process.
    p.add_argument("--suite", choices=("repeat", "mixed", "speech", "transfer"), required=True)
    p.add_argument("--baseline", type=Path, default=ROOT/"build/iford-audit29")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    import torch
    from tools.codex_assets.npu_ptq import session
    torch.set_num_threads(1)
    from tools.codex_assets.iford_factorial import backbone
    meta = json.loads((a.model/"train.json").read_text())
    width = meta.get("width", 64)
    model = backbone(torch, meta.get("backbone", "tcn"), width, meta.get("repeat_head", False)).eval()
    model.load_state_dict(torch.load(a.model/"word.pt", map_location="cpu", weights_only=True))
    train = set(meta["pcm"])
    if a.dry_run:
        return
    a.output.mkdir(parents=True)
    path = a.output/"step.onnx"
    torch.onnx.export(cached(torch, model), (torch.zeros(1, 32, 2), torch.zeros(1, width, HISTORY)),
                      path, input_names=["frames", "state"], output_names=["logits", "next"],
                      opset_version=13)
    engine = session(path.read_bytes())
    report = dict(sha256=sha256(path.read_bytes()).hexdigest(), suites={})
    c = replay.c
    suite = a.suite
    if suite in ("repeat", "mixed"):
        samples = list(getattr(c, suite+"_probes")(c.stress.evaluation.probes()))
    else:
        samples = list(c.speech_probes(transfer=suite=="transfer"))
    raw, spans = replay.pack(samples)
    baseline = json.loads((a.baseline/(suite+".json")).read_text())
    if [list(s) for s in spans] != baseline["slots"]:
        raise ValueError("baseline PCM or order changed")
    overlap = sum(s[3] in train for s in spans)
    data = raw + bytes(replay.TAIL*replay.BLOCK)
    import numpy as np
    quiet = np.rint(np.frombuffer(data, "<i2")*.25).astype("<i2").tobytes()
    for key, stream in (("continuous", data), ("quarter_gain", quiet)):
        control = baseline["results"][key]
        with torch.no_grad():
            probs = scores(torch, engine, model, stream)
        entry = dict(baseline=control["metrics"], training_overlap=overlap, curve={})
        for threshold in (.5, .7, .9, .95, .99):
            rows = replay.split(detect(probs, threshold), spans)
            m = replay.metrics(rows)
            entry["curve"][threshold] = m
            if threshold == .5:
                entry["rows"] = rows
        report["suites"][suite+"_"+key] = entry
        print(suite, key, overlap, [(v["hits"], v["false_events"]) for v in entry["curve"].values()])
    (a.output/"report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
