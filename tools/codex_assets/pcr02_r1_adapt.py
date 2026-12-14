"""Host-only R1 residual CTC study. Never serialize hidden states or weights."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from .pcr02_r1_paths import KEEP, reviewed, parse_replay
    from .pcr02_r1_motor import prepare, render
    from .pcr02_qivw_pair import inputs
    from .pcr02_r1_scenes import load, verified, SOURCES
else:
    from pcr02_r1_paths import KEEP, reviewed, parse_replay
    from pcr02_r1_motor import prepare, render
    from pcr02_qivw_pair import inputs
    from pcr02_r1_scenes import load, verified, SOURCES

MODEL = "63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4"
TRAIN = "235dcba221eb7810a1179123afaf139924e949350d4718c22dd262c7fc1af421"
LABELS = {"你好小窝": (1, 2, 3, 4), "小窝小窝": (3, 4, 3, 4),
          "窝小窝": (4, 3, 4), "你好你好": (1, 2, 1, 2)}


def corpus(root):
    raw = verified(root / "software-closure-20260928/qwen3-train/manifest.jsonl", TRAIN)
    rows = list(map(json.loads, raw.splitlines()))
    train, stress = [], []
    for group, i, word, pcm, verdict in reviewed(root):
        if group == "train" and verdict == "accepted":
            row = rows[i]
            if sha256(pcm).hexdigest() != row["pcm_sha256"] or word != (row["keyword_id"] or 0):
                raise ValueError("Train identity mismatch")
            train.append((i, row["speaker_id"], LABELS[row["text"]], pcm))
        elif group not in ("train", "scene-derived") and not word:
            stress.append(("stress_" + verdict, 0, pcm))
    voices = {v for _, v, _, _ in train}
    clean, scenes = load(root)
    raw = verified(root / SOURCES[0][0] / "references.jsonl", SOURCES[0][1])
    ids = {r["clean_sha256"]: r["speaker_id"] for r in map(json.loads, raw.splitlines())
           if r["scene_id"] == "far_motor"}
    cases = []
    for key, (word, pcm) in clean.items():
        suffix = "_seen" if ids[key] in voices else "_unseen"
        cases.extend([("clean" + suffix, word, pcm),
                      ("far" + suffix, word, scenes["far_motor"][key])])
    if len(train) != 19 or len(stress) != 36 or len(voices) != 3:
        raise ValueError("Review set changed")
    if {p for _, _, _, p in train}.intersection(p for _, _, p in cases + stress):
        raise ValueError("Train PCM leakage")
    return train, cases + stress


def padded(pcm, ms=0):
    return bytes(32 * (600 + ms)) + pcm + bytes(8000)


def run(exe, pcm, mode=None, prefix=b"", *, expected_model=MODEL):
    proc = subprocess.run([exe] + ([mode] if mode else []), input=prefix + pcm,
                          capture_output=True, check=True, timeout=15)
    if b" model=" + expected_model.encode() + b" " not in proc.stderr:
        raise ValueError("Unexpected replay model")
    if mode == "--adapt" and b"R1_STUDY_ADAPTED" not in proc.stderr.splitlines():
        raise ValueError("Missing study marker")
    return parse_replay(proc, pcm), proc


def classifier(torch, raw):
    offset = 88 + 390474 * 4
    def take(dtype, count):
        nonlocal offset
        tensor = torch.frombuffer(raw, dtype=dtype, count=count, offset=offset).double()
        offset += count * torch.empty((), dtype=dtype).element_size()
        return tensor
    q = take(torch.int8, 2601 * 140).view(2601, 140)
    offset += 4
    scales = take(torch.float64, 2601)
    bias = take(torch.float32, 2601)
    precise = take(torch.float32, 5 * 140).view(5, 140)
    if offset != len(raw):
        raise ValueError("Unexpected head size")
    return q, scales, bias, precise


def features(torch, head, probe, pcm):
    _, proc = run(probe, pcm, "--features")
    rows = [list(map(float, line.split()[1:])) for line in proc.stderr.splitlines()
            if line.startswith(b"R1_STUDY ")]
    data = torch.tensor(rows, dtype=torch.float64)
    if data.shape != ((len(pcm)//2 - 720)//480 + 1, 146) or not data.isfinite().all():
        raise ValueError(f"Unexpected projection frames {data.shape} for {len(pcm)} bytes")
    x, keep = data[:, :140], data[:, 140:145]
    q, scales, bias, precise = head
    scores = (x @ q.T) * scales + bias
    scores[:, list(KEEP)] = -torch.inf
    torch.testing.assert_close(x @ precise.T + bias[list(KEEP)], keep, atol=1e-8, rtol=0)
    torch.testing.assert_close(scores.amax(1), data[:, 145], atol=1e-8, rtol=0)
    # No target uses an outside class. Preserve their total softmax mass.
    base = torch.cat((keep, scores.logsumexp(1, keepdim=True)), 1)
    return torch.cat((x, torch.ones_like(x[:, :1])), 1), base


def fit(torch, samples, anchors=(), *, wo_only=False):
    pad = torch.nn.utils.rnn.pad_sequence
    x = pad([a for a, _, _ in samples])
    base = pad([b for _, b, _ in samples])
    targets = torch.tensor([i for _, _, seq in samples for i in seq])
    lengths = torch.tensor([len(a) for a, _, _ in samples])
    sizes = torch.tensor([len(seq) for _, _, seq in samples])
    delta = torch.zeros((2, 141), dtype=torch.float64, requires_grad=True)
    # Single tensor Adam, independent of optional torch.compile dependencies.
    m, v = torch.zeros_like(delta), torch.zeros_like(delta)
    history = []
    if anchors:
        anchor_x = torch.cat([a for a, _, _ in anchors])
        anchor_base = torch.cat([b for _, b, _ in anchors])
        teacher = anchor_base.log_softmax(1)
    for step in range(41):
        delta.grad = None
        change = x @ delta.T
        logits = torch.cat((base[:, :, :3], base[:, :, 3:5] + change, base[:, :, 5:]), 2)
        loss = torch.nn.functional.ctc_loss(logits.log_softmax(2), targets, lengths, sizes)
        if not loss.isfinite():
            raise ValueError("Nonfinite CTC")
        if step in (0, 40):
            history.append(float(loss.detach()))
        if step < 40:
            objective = loss + 0.05 * change.square().sum() / lengths.sum()
            if anchors:
                student = anchor_base.clone()
                student[:, 3:5] += anchor_x @ delta.T
                # Sum frame KL per clip, including the unpadded final frames.
                kl = torch.nn.functional.kl_div(student.log_softmax(1), teacher,
                                              reduction="sum", log_target=True)
                objective = objective + kl / len(anchors)
            objective.backward()
            with torch.no_grad():
                if wo_only:
                    delta.grad[0].zero_()
                m.mul_(0.9).add_(delta.grad, alpha=0.1)
                v.mul_(0.999).addcmul_(delta.grad, delta.grad, value=0.001)
                denom = (v / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8
                delta.addcdiv_(m, denom, value=-0.002 / (1 - 0.9 ** (step + 1)))
    buf = delta.detach().numpy().astype("<f8").tobytes()
    return buf, {"ctc": history, "sha256": sha256(buf).hexdigest(), "views": len(samples)}


def compare(word, old, new):
    if not word:
        return Counter(total=1, base_trigger=int(bool(old)), trigger=int(bool(new)),
                       added=int(bool(new) and not old), removed=int(bool(old) and not new))
    a, b = old == [word], new == [word]
    return Counter(total=1, base_hit=int(a), hit=int(b), gain=int(b and not a),
                   loss=int(a and not b), wrong_multiple=int(bool(new) and not b))


def experiment(args, raw, train, cases):
    import torch
    if sys.byteorder != "little":
        raise ValueError("Requires little-endian host")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    head = classifier(torch, bytearray(raw))
    samples, original = [], []
    for i, _, seq, pcm in train:
        views = render(pcm, 76000 + i)
        for view in (pcm, views["room"], views["room_motor"]):
            samples.append((*features(torch, head, args.probe, padded(view)), seq))
        original.append(samples[-3])
    heads, stats = {}, {}
    for name, batch in (("clean", original), ("augmented", samples)):
        heads[name], stats[name] = fit(torch, batch)
    results = defaultdict(Counter)

    def evaluate(job):
        group, word, clip, ms = job
        pcm = clip if group == "no_tail" else padded(clip, ms)
        old, ref = run(args.baseline, pcm)
        if ms == 0:
            _, zero = run(args.probe, pcm, "--adapt", bytes(282 * 8))
            if zero.stdout != ref.stdout:
                raise ValueError("Zero residual changed replay")
        return {f"{name}/{group}/{word}": compare(word, old, run(args.probe, pcm, "--adapt", buf)[0])
                for name, buf in heads.items()}

    jobs = ((g, w, p, ms) for g, w, p in cases
            for ms in ((0,) if g == "no_tail" else range(0, 30, args.step)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for record in pool.map(evaluate, jobs):
            for k, counts in record.items():
                results[k].update(counts)
    return {"torch": torch.__version__, "fit": stats, "paired": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "baseline", "probe"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(1, 10, 30), default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cross", action="store_true",
                        help="Use K2 room cross and unpadded SDK protocol instead of scene pairs")
    args = parser.parse_args()
    raw = verified(args.model, MODEL)
    train, cases = corpus(args.root)
    if args.cross:
        _, grid = prepare(args.root, 0, cross_k2=True)
        cases = [(f"room_{i}", w, views["room_motor"]) for i, _, w, views in grid]
        cases += [("no_tail", w, pcm) for w, pcm in inputs(args.root).values()]
        if {p for _, _, _, p in train}.intersection(p for _, _, p in cases):
            raise ValueError("Train PCM leakage")
    def hashes():
        return {k: sha256(getattr(args, k).read_bytes()).hexdigest() for k in ("baseline", "probe")}
    report = dict(train=len(train), cases=len(cases), step=args.step, binaries=hashes(),
                  unique_pcm=len({p for _, _, p in cases}), cross=args.cross,
                  dry_run=args.dry_run, model=MODEL)
    if not args.dry_run:
        report.update(experiment(args, raw, train, cases))
        if hashes() != report["binaries"]:
            raise ValueError("Replay changed during study")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
