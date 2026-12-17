"""Pinned PCR02 continuous host benchmark. No microphone access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_continuous as r


def keywords(config, tokens):
    paths = {}
    for word in config["words"]:
        seq = tuple(t for ch in word for t in config["lexicon"][ch].split())
        if not seq or seq in paths or not set(seq) <= tokens or any(
                not c.isalpha() for c in word):
            raise ValueError("unknown or duplicate pronunciation")
        paths[seq] = word
    return "".join(" ".join(seq)+" @"+word+"\n" for seq, word in paths.items())


def inputs(suite, baseline, scenario="normal"):
    c = r.c
    if suite in ("human", "human-full"):
        from tools.codex_assets.pcr02_r1_stress import load
        groups,pcm = load(ROOT/"build/himia-hardneg-20260928")
        samples = []
        for i,keys in enumerate(groups.values()):
            count = 20 if suite=="human" else len(keys)
            audio = b"".join(pcm[keys[j*len(keys)//count]] for j in range(count))
            samples.append((str(i),0,audio))
        del pcm
    elif suite in ("repeat", "mixed"):
        samples = list(getattr(c, suite+"_probes")(c.stress.evaluation.probes()))
    else:
        samples = list(c.speech_probes(transfer=suite=="transfer"))
    _, spans = r.pack(samples)
    if [list(s) for s in spans] != json.loads((baseline/(suite+".json")).read_text())["slots"]:
        raise ValueError("PCM, labels or boundaries changed")
    if scenario == "reverse":
        samples.reverse()
    elif scenario == "alternate":
        by_word = [[s for s in samples if s[1]==k] for k in (1,2)]
        if not by_word[0] or len(by_word[0])!=len(by_word[1]):
            raise ValueError("need balanced positive labels")
        samples = [s for pair in zip(*by_word) for s in pair]
    elif scenario == "gapless":
        if any(k>0 for _,k,_ in samples):
            raise ValueError("gapless is a negative-event count only")
        data = b"".join(s[2] for s in samples)
        return (data+bytes(-len(data)%r.BLOCK+r.TAIL*r.BLOCK),
                [(0,(len(data)+r.BLOCK-1)//r.BLOCK+r.TAIL,0,sha256(data).hexdigest())],["joined"])
    elif scenario == "silence":
        name, label, pcm = samples[0]
        samples[0] = (name,label,bytes(320000)+pcm)
    elif scenario=="quarter":
        import numpy as np
        samples = [(name,k,np.rint(np.frombuffer(pcm,"<i2")*.25).astype("<i2").tobytes())
                   for name,k,pcm in samples]
    elif scenario not in ("normal","phase"):
        raise ValueError("unknown scenario")
    raw, spans = r.pack(samples)
    data = raw + bytes(r.TAIL*r.BLOCK)
    if scenario=="phase":
        # Shift the whole stream, not just the first clip.
        data = bytes(320)+raw+bytes((r.TAIL+1)*r.BLOCK-320)
        spans[-1] = (spans[-1][0],spans[-1][1]+1,*spans[-1][2:])
    return data, spans, [s[0] for s in samples]


def sherpa(model, config, raw, threshold, score, blanks, paths, starts=()):
    import sherpa_onnx as so
    import numpy as np
    tokens = model/"tokens.txt"
    spec = keywords(config, {line.split()[0] for line in tokens.read_text().splitlines()})
    epoch = 12 if "wenetspeech" in model.name else 13
    files = {k: str(model/f"{k}-epoch-{epoch}-avg-2-chunk-16-left-64.onnx")
             for k in ("encoder", "decoder", "joiner")}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"words.txt"
        path.write_text(spec)
        engine = so.KeywordSpotter(tokens=str(tokens), **files, keywords_file=str(path),
                                   num_threads=1, max_active_paths=paths, keywords_score=score,
                                   keywords_threshold=threshold, num_trailing_blanks=blanks)
    stream = engine.create_stream()
    events = []
    t = time.process_time()
    for i, chunk in enumerate(np.frombuffer(raw, "<i2").reshape(-1, 640)):
        if i and i in starts:
            stream = engine.create_stream()
        stream.accept_waveform(16000, chunk.astype(np.float32)/32768)
        while engine.is_ready(stream):
            engine.decode_stream(stream)
            word = engine.get_result(stream)
            if word:
                events.append((i, config["words"].index(word)+1, engine.timestamps(stream)))
                engine.reset_stream(stream)
    return dict(blocks=events, cpu_s=time.process_time()-t, version=so.__version__,
                model={k:sha256(Path(v).read_bytes()).hexdigest()
                       for k,v in dict(files,tokens=tokens).items()},
                keywords=spec, threshold=threshold, score=score, blanks=blanks, paths=paths)


def summary(events, spans, names):
    rows = r.split(dict(events=[e[1] for e in events], hit_blocks=[e[0] for e in events],
                        confirm_blocks=[]), spans)
    result = r.c.summarize(rows)
    result["wrong_multiple"] = sum(bool(i["events"]) and i["events"] != [i["label"]]
                                   for i in rows if i["label"] > 0)
    for kind in ("conversation", "near"):
        result[kind] = sum(len(i["events"]) for i,n in zip(rows,names)
                           if kind in n and i["label"] <= 0)
    return result


def ordered_scores(phones, limit=80):
    """Causal subsequence score, separate state per position even for repeated syllables."""
    import numpy as np
    result = np.zeros((len(phones),2))
    for k, ids in enumerate(((1,2,3,4),(3,4,3,4))):
        state = np.zeros(5)
        state[0] = 1
        for i,row in enumerate(phones):
            advance = state[:-1]*row[list(ids)]
            # Exponential time penalty, e^-1 after 'limit' skipped frames.
            state[1:] = np.maximum(advance, state[1:]*row[0]*np.exp(-1/limit))
            result[i,k] = state[-1]**.25
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, default=ROOT/"build/iford-audit29")
    p.add_argument("--config", type=Path, default=ROOT/"configs/research/iford-words.json")
    p.add_argument("--suite", choices=["repeat","mixed","transfer","speech","human","human-full"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sherpa", type=Path, nargs="+", default=[])
    p.add_argument("--students", type=Path, nargs="+", default=[])
    p.add_argument("--thresholds", type=float, nargs="+", default=[.1,.25,.5])
    p.add_argument("--score", type=float, default=1.)
    p.add_argument("--blanks", type=int, default=1)
    p.add_argument("--paths", type=int, default=4)
    p.add_argument("--compare-heads", action="store_true")
    p.add_argument("--curve",action="store_true",help="whole-word development curve, not deployment thresholds")
    p.add_argument("--pairs",action="store_true",help="retain adjacent frame peaks for per-word calibration")
    p.add_argument("--qdq",type=Path,help="quantized packed graph for feedback comparison")
    p.add_argument("--scenario", choices=("normal","reverse","alternate","gapless","quarter",
                                         "phase","silence"),default="normal")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.output.exists() or not (a.sherpa or a.students):
        p.error("fresh output and models required")
    if a.qdq and len(a.students)!=1:
        p.error("QDQ comparison requires one matching FP32 control")
    if a.suite.startswith("human") and (a.students or a.scenario!="normal"):
        p.error("speaker-isolated protocol requires sherpa and normal input")
    import torch
    torch.set_num_threads(1)
    raw, spans, names = inputs(a.suite, a.baseline, a.scenario)
    config = json.loads(a.config.read_text())
    if config["words"] != ["你好小窝", "小窝小窝"]:
        p.error("unexpected benchmark label order")
    report = dict(slots=spans, names=names, pcm=sha256(raw).hexdigest(), models={},scenario=a.scenario)
    for path in a.sherpa:
        keywords(config, {line.split()[0] for line in (path/"tokens.txt").read_text().splitlines()})
    if a.dry_run:
        return
    for path in a.sherpa:
        for th in a.thresholds:
            starts = {s[0] for s in spans} if a.suite.startswith("human") else set()
            result = sherpa(path, config, raw, th, a.score, a.blanks, a.paths, starts)
            result["metrics"] = summary(result["blocks"], spans, names)
            report["models"][path.name+"-"+str(th)] = result
    if a.students:
        from tools.codex_assets.iford_word_replay import detect
        from tools.codex_assets.iford_factorial import backbone
        from frontend import features
        f = features(torch.nn.functional.pad(
            torch.frombuffer(bytearray(raw), dtype=torch.int16).float()/32768, (80,0))).T[None]
        with torch.no_grad():
            for path in a.students:
                meta = json.loads((path/"train.json").read_text())
                width = meta.get("width",64)
                model = backbone(torch,meta.get("backbone","tcn"),width,meta.get("repeat_head",False)).eval()
                model.load_state_dict(torch.load(path/"word.pt", map_location="cpu", weights_only=True))
                from tools.codex_assets.iford_word_stream import DILATIONS
                x = model.stem(f)
                for d, block in zip(DILATIONS, model.blocks):
                    x = (x + block(torch.nn.functional.pad(x, (2*d,0)))).relu()
                probs = model.words(x)[0].T.softmax(1).tolist()
                det = detect(probs, .5)
                events = list(zip(det["hit_blocks"], det["events"]))
                report["models"][path.name] = dict(blocks=events, metrics=summary(events, spans, names),
                    model=sha256((path/"word.pt").read_bytes()).hexdigest())
                if a.pairs:
                    from tools.codex_assets.iford_word_budget import candidates
                    report["models"][path.name]["pairs"] = candidates(probs)
                if a.qdq:
                    import numpy as np
                    from tools.codex_assets.npu_ptq import session
                    from tools.codex_assets.iford_word_stream import HISTORY
                    graph = a.qdq.read_bytes()
                    if path.name!="B400-1212":
                        from tools.codex_assets.iford_word_ipu import lower
                        record = json.loads((a.qdq.parent/"qdq.json").read_text())
                        if (record["model"]!=sha256(graph).hexdigest() or
                                record["graph"]!=sha256(lower(torch,model)).hexdigest()):
                            raise ValueError("QDQ graph does not match control")
                    engine = session(graph)
                    state = np.zeros((1,width,1,HISTORY),dtype=np.float32)
                    chunks = []
                    for chunk in f.split(2,2):
                        out,state = engine.run(None,dict(features=chunk.numpy()[:,:,None,:],history=state))
                        chunks.append(out[0,:3,0].T)
                    scores = torch.from_numpy(np.concatenate(chunks)).softmax(1)
                    if not torch.isfinite(scores).all():
                        raise ValueError("nonfinite QDQ")
                    changed = np.flatnonzero(scores.argmax(1).numpy()!=np.argmax(probs,axis=1))
                    q = detect(scores.tolist(),.5)
                    hits = list(zip(q["hit_blocks"],q["events"]))
                    report["models"]["qdq"] = dict(blocks=hits,metrics=summary(hits,spans,names),
                        graph=sha256(graph).hexdigest(),changed=len(changed),
                        first_changed=int(changed[0]) if len(changed) else None)
                    if a.pairs:
                        report["models"]["qdq"]["pairs"] = candidates(scores.tolist())
                if a.curve:
                    curve = {}
                    for percent in range(30,100):
                        hit = detect(probs,percent/100)
                        curve[percent] = summary(list(zip(hit["hit_blocks"],hit["events"])),spans,names)
                    report["models"][path.name]["curve"] = curve
                if a.compare_heads:
                    import numpy as np
                    phone = ordered_scores(model.phones(x)[0].T.softmax(1).numpy())
                    word = np.array(probs)[:,1:]
                    # Shared-head check only. A score in [0.5,0.9) needs a
                    # matching path in the preceding 400 ms, no future context.
                    recent = np.lib.stride_tricks.sliding_window_view(
                        np.pad(phone, ((19,0),(0,0))), 20, axis=0).max(-1)
                    gated = np.where((word>=.9) | (recent>=.1), word, 0.)
                    det = detect(np.column_stack([np.zeros(len(gated)),gated]),.5)
                    events = list(zip(det["hit_blocks"], det["events"]))
                    report["models"][path.name+"-conditional"] = dict(
                        blocks=events, metrics=summary(events, spans, names))
                    for mode, values in (("sequence",phone), ("joint",np.sqrt(phone*word))):
                        for threshold in (.05,.1,.2):
                            det = detect(np.column_stack([np.zeros(len(values)), values]), threshold)
                            events = list(zip(det["hit_blocks"], det["events"]))
                            report["models"][f"{path.name}-{mode}-{threshold}"] = dict(
                                blocks=events, metrics=summary(events, spans, names))
    report["host_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.output.write_text(json.dumps(report, ensure_ascii=False))
    print([(k,v["metrics"]["hits"],v["metrics"]["false_events"]) for k,v in report["models"].items()])


if __name__ == "__main__":
    main()
