"""Offline two-stage PCR02 replay. Synthetic clip tails are explicit."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_verify as verify, npu_r9_stress as stress
from tools.codex_assets.iford_capacity import variants, summarize, delta
from tools.codex_assets.iford_fsmn import checked


def student_graph(directory, *, capacity=False):
    raw = (directory/"pair.json").read_bytes()
    source = json.loads(raw)
    report = json.loads((directory/"dense/ptq.json").read_bytes())
    recipe = source["recipe"]
    if capacity:
        if recipe.get("channels") not in (96, 128, 192) or recipe.get("width") != 1:
            raise ValueError("expected a wide host experiment")
    elif recipe.get("strategy") not in ("fsmn", "voice-ctc", "wo-contrast", "six") or recipe.get("channels", 64) != 64:
        raise ValueError("expected FSMN student")
    if (source["catalog_sha256"] != stress.pair.CATALOG or
            report["pair_sha256"] != stress.pair.sha(raw)
            or report["calibration_split"] != "train" or report["stride"] != 1
            or not report["packed"] or report["float_head"]):
        raise ValueError("expected train-calibrated dense QDQ graph")
    stress.pair.bound(directory/"ctc.onnx", source["arms"]["ctc"]["graph_sha256"])
    if recipe.get("strategy") == "six":
        if recipe.get("classes") != ["blank", "ni", "hao", "xiao", "wo", "other"]:
            raise ValueError("unexpected six-class order")
        stress.pair.bound(directory/"dense/ctc.packed.onnx", report["arms"]["ctc"]["fp32_sha256"])
    return stress.pair.bound(directory/"dense/ctc.qdq.onnx", report["arms"]["ctc"]["sha256"])


def student_image(directory, build):
    """Bind the S02 build to the calibrated student and the offline run."""
    student_graph(directory)
    manifest = json.loads((build/"artifacts.json").read_bytes())
    offline = json.loads(checked(build/"offline.json", manifest["offline.json"]))
    packed = directory/"dense/ctc.packed.onnx"
    ptq = json.loads((directory/"dense/ptq.json").read_bytes())
    reference = ptq["arms"]["ctc"]["fp32_sha256"]
    checked(packed, reference)
    six = json.loads((directory/"pair.json").read_bytes())["recipe"].get("strategy") == "six"
    if (offline.get("feature_frames", 2), offline.get("classes", 5)) != ((13, 6) if six else (2, 5)):
        raise ValueError("unexpected student image tensor layout")
    if (manifest["ctc.packed.onnx"] != reference or offline["reference"] != reference
            or offline["phase"] != "offline" or offline["catalog"] != stress.pair.CATALOG
            or offline["model"] != manifest["compact.img"] or not offline["results"]):
        raise ValueError("student image does not match offline replay")
    checked(stress.evaluation.npu_iford.CONFIG, offline["config"])
    image = build/"compact.img"
    checked(image, offline["model"])
    return image


def repeat_probes(probes):
    """Amplitude dip and tempo variation on evaluation sources, never teacher-aligned."""
    import torch
    import torch.nn.functional as F
    seen = set()
    for name, label, pcm in probes:
        if label != 2 or (name not in ("original", "full") and not name.endswith("_tail_0")):
            continue
        digest = hashlib.sha256(pcm).digest()
        if digest in seen:
            continue
        seen.add(digest)
        x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
        active = (x.abs() > x.abs().max()*.06).nonzero().flatten()
        if not len(active):
            raise ValueError("empty repeat probe")
        start, end = int(active[0]), int(active[-1])
        a = start+(end-start)//5
        b = start+(end-start)//2
        if b-a<2:
            raise ValueError("short repeat probe")
        weak = x.clone()
        weak[a:b] *= 1-.93*torch.hann_window(b-a, periodic=False)
        for speed in (92,100,112):
            y = F.interpolate(weak[None,None], size=round(len(x)*100/speed),
                              mode="linear", align_corners=False)
            yield f"dip{speed}_{name}", 2, y.round().short().numpy().tobytes()


def speech_probes(*, extra=False, training=False, holdout=False, contrast=False, unseen=False,
                  substitutions=False, transfer=False, reserve57=False):
    """Fixed offline Mandarin synthesis. No microphone or device audio."""
    import torch
    import torch.nn.functional as F
    scripts = {
        "conversation": ("今天晚上吃什么，家里还有菜吗", "快递放门口就行，谢谢你",
                         "你到家了吗，我还在路上", "周末一起出去走走好不好",
                         "把电视声音关小一点", "我去接孩子，你先做饭吧",
                         "窗户还开着，等会儿要下雨", "刚才谁打的电话，你听到了吗",
                         "明天早上八点钟出发", "这件衣服有点小，我再换一件",
                         "厨房的灯怎么还没关", "你先忙，我一会儿再过来"),
        "near": ("小猫小窝", "小狗小窝", "小王小窝", "小吴小窝", "小窝小猫",
                 "笑我笑我", "小吴小吴", "小王小王", "你好小吴", "你好小王",
                 "小朋友笑我", "这个小窝真暖和"),
    }
    if extra:
        scripts = {
            "k1": ("你好小窝", "你好，小窝"),
            "k2": ("小窝小窝", "小窝，小窝"),
            "conversation": ("你把书放到桌上吧", "小朋友回家了", "把门关一下",
                             "下午还要开会", "今天早点休息", "我来收拾厨房"),
            "near": ("小锅小锅", "小窝小屋", "小屋小窝", "你好小屋", "你好小郭", "叫我叫我"),
        }
    if substitutions and not training:
        raise ValueError("substitutions are training-only")
    if sum((extra, training, holdout, contrast, unseen, transfer, reserve57)) > 1:
        raise ValueError("training and evaluation voices must be disjoint")
    if reserve57:
        scripts = {"k1": ("你好小窝", "你好，小窝"), "k2": ("小窝小窝", "小窝，小窝"),
                   "conversation": ("麻烦把窗帘拉开一点", "我们晚点再聊吧"),
                   "near": ("你好小波", "小兔小窝", "小猪小窝", "小树小窝")}
    if transfer:
        scripts = {"k1": ("你好小窝", "你好，小窝"), "k2": ("小窝小窝", "小窝，小窝"),
                   "near": ("小屋小窝", "小木小窝", "小谷小窝", "小红小窝",
                            "小风小窝", "小胡小窝", "小果小窝", "小乐小窝",
                            "小米小窝", "小鱼小屋", "小朱小屋", "小可小窝")}
    if unseen:
        scripts = {"near": ("小鹿小窝", "小兔小窝", "小菇小窝", "小朵小窝",
                            "小龙小窝", "小福小窝", "小牛小窝", "小布小窝",
                            "小路小窝", "小树小窝", "小虎小窝", "小猴小窝")}
    if contrast:
        # Challenge a decoder that might mistake two xiao onsets for a full word.
        scripts = {"near": ("小小窝", "小，小窝", "小鸟小窝", "小鱼小窝",
                            "小罗小窝", "小多小窝", "小河小窝", "小火小窝",
                            "小白小窝", "小熊小窝", "小周小窝", "小猪小窝")}
    if holdout:
        scripts = {
            "k1": ("你好小窝", "你好，小窝"),
            "k2": ("小窝小窝", "小窝，小窝"),
            "conversation": ("先把衣服收起来", "外面的雨停了", "帮我把书放好",
                             "你下班了吗", "今天我们早点出门", "等一下我来开门"),
            "near": ("你好小莫", "你好小周", "小锅小窝", "小窝小锅", "小屋小屋", "找我找我"),
        }
    if training:
        scripts = {
            "k1": ("你好小窝", "你好，小窝"),
            "k2": ("小窝小窝", "小窝，小窝"),
            "near": ("小沃小波", "小波小窝", "小窝小五", "小五小窝",
                     "你好小波", "你好小五", "小窝", "你好你好"),
            "conversation": ("小鸟飞走了", "今晚一起看电影", "再帮我一下", "下楼去取东西"),
        }
    if substitutions:
        scripts["replace"] = ("小花小窝", "小湖小窝", "小书小窝", "小苏小窝",
                              "小蓝小窝", "小竹小窝", "小雪小窝", "小东小窝")
    engine = c.CDLL("libespeak-ng.so.1")
    rate = engine.espeak_Initialize(2, 0, None, 0)  # synchronous retrieval
    if rate <= 0:
        raise RuntimeError("eSpeak NG unavailable")
    chunks = []

    @c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
    def collect(ptr, size, events):
        if ptr and size > 0:
            chunks.append(c.string_at(ptr, size*2))
        return 0

    try:
        engine.espeak_SetSynthCallback(collect)
        voices = (b"cmn+m3", b"cmn+f3") if extra else (b"cmn",)
        rates = (155, 185, 215) if extra else (145, 190, 225)
        if training:
            voices = (b"cmn+m1", b"cmn+f1", b"cmn+m4", b"cmn+f4")
            rates = (150, 180, 210)
        if holdout:
            voices = (b"cmn+m2", b"cmn+f2")
            rates = (165, 200)
        if contrast:
            voices = (b"cmn+m2", b"cmn+f2")
            rates = (160, 205)
        if unseen:
            voices = (b"cmn+m2", b"cmn+f2")
            rates = (170, 195)
        if transfer:
            voices = (b"cmn+m5", b"cmn+f5")
            rates = (157, 188, 208)
        if reserve57:
            voices = (b"cmn+m6", b"cmn+m7")
            rates = (173, 213)
        for voice, speed in ((v, s) for v in voices for s in rates):
            if speed == rates[0] and engine.espeak_SetVoiceByName(voice):
                raise RuntimeError("missing Mandarin voice")
            if engine.espeak_SetParameter(1, speed, 0):
                raise RuntimeError("bad synthesis rate")
            for kind, sentences in scripts.items():
                for i, sentence in enumerate(sentences):
                    chunks.clear()
                    text = sentence.encode()
                    if engine.espeak_Synth(text, c.c_size_t(len(text)+1), 0, 1, 0, 1, None, None) or not chunks:
                        raise RuntimeError("synthesis failed")
                    x = torch.frombuffer(bytearray(b"".join(chunks)), dtype=torch.int16).float()
                    if not x.abs().max():
                        raise ValueError("silent speech probe")
                    y = F.interpolate(x[None,None], size=round(len(x)*16000/rate),
                                      mode="linear", align_corners=False)
                    prefix = voice.decode()+"_" if voice!=b"cmn" else ""
                    label = {"k1": 1, "k2": 2}.get(kind, 0)
                    yield f"{prefix}{kind}_{speed}_{i}", label, y.round().short().numpy().tobytes()
    finally:
        engine.espeak_Terminate()


def proposal_onsets(scores, other):
    """Five-way onset posterior before timing checks, never a wake probability."""
    import numpy as np
    tokens = scores.argmax(1)
    starts = np.flatnonzero((tokens != 0) & (tokens != np.r_[0, tokens[:-1]]))
    return [[int(i), int(tokens[i]), float(1 / np.exp(scores[i] - scores[i].max()).sum()),
             bool(other[i])] for i in starts]


def greedy_words(ids):
    """CTC collapse and word presence only. No timing, score or routing rules."""
    path = []
    previous = 0
    for token in ids:
        if token and token != previous:
            path.append(int(token))
        previous = token
    return [i for i, word in enumerate(([1,2,3,4], [3,4,3,4]), 1)
            if any(path[j:j+4] == word for j in range(len(path)-3))]


def select_cases(samples, indices):
    if indices is None:
        return samples
    if (not indices or len(set(indices)) != len(indices) or min(indices) < 0
            or max(indices) >= len(samples)):
        raise ValueError("expected unique zero-based sample indices")
    return [samples[i] for i in indices]


def mixed_probes(probes):
    """Additional development perturbations. Same speakers as the original suite."""
    import torch
    import torch.nn.functional as F
    for index, (name, label, pcm) in enumerate(probes):
        if name.endswith("_tail_250"):
            continue
        x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
        for rate in (94, 106):
            size = round(len(x)*100/rate)
            y = F.interpolate(x[None, None], size=size, mode="linear", align_corners=False)[0, 0]
            rng = torch.Generator().manual_seed(73000+index*2+int(rate>100))
            noise = torch.randn(size+8, generator=rng)
            noise = F.avg_pool1d(noise[None, None], 9, stride=1)[0, 0]
            signal = y + noise*(y.norm()/(10**.9*noise.norm()))
            yield f"mixed{rate}_{name}", label, signal.round().clamp(-32768, 32767).short().numpy().tobytes()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "lib", "image"):
        p.add_argument("--"+name, required=True, type=Path)
    first_stage = p.add_mutually_exclusive_group()
    first_stage.add_argument("--first-image", type=Path, help="Run 1212 in S02 instead of host QDQ")
    first_stage.add_argument("--student", type=Path, help="Local FSMN-distilled student directory")
    first_stage.add_argument("--capacity", type=Path, help="Host only, 96/128/192-channel QDQ directory")
    first_stage.add_argument("--student-ipu", type=Path, nargs=2, metavar=("STUDENT", "BUILD"),
                             help="Replay the matching compiled student in S02")
    p.add_argument("--cases", type=int, nargs="+", help="Zero-based positions in the selected suite")
    p.add_argument("--ablate-lib", type=Path, action="append", default=[],
                   help="Additional decoder for identical input and cached network outputs")
    p.add_argument("--also-direct", action="store_true", help="Paired single-stage control")
    p.add_argument("--float-student", action="store_true", help="Replay the matching packed FP32 graph with --student")
    p.add_argument("--trace-onsets", action="store_true", help="Include frame, token, onset score, competitor flag")
    p.add_argument("--suite", choices=["smoke", "pair", "all", "mixed", "speech", "repeat", "voices", "holdout", "contrast", "unseen", "transfer"], default="pair")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--strict", action="store_true", help="Require FSMN for every event")
    modes.add_argument("--direct-only", action="store_true", help="Only the configured CTC direct path")
    modes.add_argument("--periodic-only", action="store_true", help="Only FSMN every 600 ms and at clip end")
    p.add_argument("--thresholds", nargs=4, type=int, default=[60,50,60,50],
                   help="Direct K1 K2 then verifier K1 K2, integer percent")
    p.add_argument("--also-thresholds", nargs=4, type=int, action="append", default=[],
                   help="Replay another threshold preset on the same networks and decoder")
    args = p.parse_args(argv)
    presets = [args.thresholds] + args.also_thresholds
    if any(not 50 <= v <= 100 for preset in presets for v in preset):
        p.error("thresholds must be 50..100")
    if len(set(map(tuple, presets))) != len(presets):
        p.error("duplicate threshold preset")
    if not args.output and not args.dry_run:
        p.error("need --output")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    w = verify.Window(args.package, args.lib)
    student = student_graph(args.student) if args.student else None
    if args.float_student:
        if not args.student:
            p.error("--float-student requires --student")
        report = json.loads((args.student/"dense/ptq.json").read_bytes())
        student = stress.pair.bound(args.student/"dense/ctc.packed.onnx",
                                    report["arms"]["ctc"]["fp32_sha256"])
    if args.capacity:
        student = student_graph(args.capacity, capacity=True)
    bridge = stress.evaluation.pair.Bridge(stress.vote.R7/"bridge.so")
    if args.first_image:
        checked(args.first_image, "108f624c0d7ae9ab94eca2296aaeef1c17814f6f381f5b2775fce4de0d600d95")
    elif args.student_ipu:
        args.first_image = student_image(*args.student_ipu)
    directory=args.student or (args.student_ipu[0] if args.student_ipu else None)
    six=bool(directory and json.loads((directory/"pair.json").read_bytes())["recipe"].get("strategy")=="six")
    if six!=hasattr(w.lib,"six_stream"):
        p.error("student and decoder class count mismatch")
    if args.suite == "repeat":
        samples = list(repeat_probes(stress.evaluation.probes()))
    elif args.suite == "transfer":
        samples = list(speech_probes(transfer=True))
    elif args.suite in ("contrast", "unseen"):
        samples = list(speech_probes(contrast=args.suite=="contrast", unseen=args.suite=="unseen"))
    elif args.suite in ("speech", "voices", "holdout"):
        samples = list(speech_probes(extra=args.suite=="voices", holdout=args.suite=="holdout"))
    elif args.suite == "mixed":
        samples = list(mixed_probes(stress.evaluation.probes()))
    elif args.suite == "all":
        probes = list(stress.evaluation.probes())
        samples = probes+list(stress.challenge())+list(variants(probes))
    else:
        samples = list(stress.evaluation.npu_pcm.corpus(ROOT/"build/data-publish/kws-data-20260930"))
        if args.suite == "smoke":
            samples = samples[:3]
    samples = select_cases(samples, args.cases)
    if args.dry_run:
        print(len(samples), hashlib.sha256(args.image.read_bytes()).hexdigest())
        return
    mode = 3 if args.periodic_only else 2 if args.direct_only else int(args.strict)
    if args.also_direct and (mode or not hasattr(w.lib,"cascade_ablation_version")):
        p.error("--also-direct requires normal cascade mode and an ablation library")
    if mode>=2 and (not hasattr(w.lib,"cascade_ablation_version") or w.lib.cascade_ablation_version()!=1):
        p.error("rebuild the host library for ablations")
    run = None if args.direct_only else verify.simulator(args.image, True)
    if args.first_image:
        import calibrator_custom as sdk
        if args.direct_only:
            sdk.set_soc_version("iford")
            if sdk.utils.get_sdk_version() != "S02":
                raise ValueError("wrong SDK")
        first = sdk.offline_simulator(str(args.first_image.resolve()),
                    input_config=str(stress.evaluation.npu_iford.CONFIG), show_log=False)

        def stage_one(x):
            state = np.zeros((1, 1, 254, 64), np.float32)
            out = []
            for v, n in stress.evaluation.npu_iford.frames(x,11 if six else 0):
                first.set_input(0, v)
                first.set_input(1, state)
                first.invoke()
                out.append(first.get_output(0).copy()[0, 0, :n])
                state = first.get_output(1).copy()
                if not np.isfinite(state).all():
                    raise ValueError("nonfinite state")
            return np.concatenate(out)
    else:
        first = stress.npu_ptq.session(student if student is not None else stress.pair.bound(
            stress.vote.MODELS[0]/"dense/ctc.qdq.onnx", stress.evaluation.pair.MODELS["1212"][0]))

        def stage_one(x):
            return stress.npu_ptq.replay(first, x)
    def cached(fn):
        if not (args.ablate_lib or args.also_direct or args.also_thresholds) or fn is None:
            return fn
        memory={}
        def evaluate(data):
            key=(data.shape, data.dtype.str, hashlib.sha256(data.tobytes()).digest())
            if key not in memory:
                memory[key]=fn(data).copy()
            return memory[key]
        return evaluate
    stage_one,run=cached(stage_one),cached(run)
    import copy
    for lib in [args.lib]+args.ablate_lib:
        variant=copy.copy(args)
        variant.lib=lib
        if lib!=args.lib:
            variant.output=args.output.with_name(lib.stem+"-"+args.output.name)
        window=w if lib==args.lib else verify.Window(args.package,lib)
        if six!=hasattr(window.lib,"six_stream"):
            raise ValueError("incompatible ablation")
        replay_suite(variant,window,bridge,samples,mode,stage_one,run,student,six)
    for preset in args.also_thresholds:
        variant=copy.copy(args)
        variant.thresholds=preset
        variant.output=args.output.with_name("-".join(map(str,preset))+"-"+args.output.name)
        replay_suite(variant,w,bridge,samples,mode,stage_one,run,student,six)
    if args.also_direct:
        variant=copy.copy(args)
        variant.output=args.output.with_name("single-"+args.output.name)
        replay_suite(variant,w,bridge,samples,2,stage_one,None,student,six)


def replay_suite(args,w,bridge,samples,mode,stage_one,run,student,six):
    import numpy as np
    tail = hasattr(w.lib, "cascade_replay_tail")
    extra = [c.POINTER(c.c_uint)] if tail else []
    callback = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_int16), c.c_size_t, c.c_uint,
                           c.POINTER(c.c_uint8), c.POINTER(c.c_float), *extra)
    ptr = np.ctypeslib.ndpointer
    decode = w.lib.window_scored_tail if tail else w.lib.window_scored
    replay = w.lib.cascade_replay_tail if tail else w.lib.cascade_replay_scored
    decode.argtypes = [ptr(np.float32, flags="C_CONTIGUOUS"), c.c_size_t,
                       c.POINTER(c.c_uint8), c.POINTER(c.c_float), *extra]
    replay.argtypes = [ptr(np.int16), c.c_size_t, ptr(np.float32, flags="C_CONTIGUOUS"),
        c.c_size_t, callback, ptr(np.uint8), ptr(np.uint8), c.c_int, ptr(np.float32), ptr(np.float32)]
    compete = hasattr(w.lib, "cascade_replay_competition")
    if compete:
        signature = replay.argtypes + [ptr(np.uint8)]
        replay = w.lib.cascade_replay_competition
        replay.argtypes = signature
    limits = np.array(args.thresholds, np.float32)/100
    rows, base = [], []
    for name, label, pcm in samples:
        # 720 ms simulated silence and up to one block of alignment for BOTH paths.
        raw = pcm + bytes(23040+(-len(pcm))%1280)
        x = np.frombuffer(raw, "<i2")
        features = np.ascontiguousarray(bridge.features(raw), dtype=np.float32)
        scores = np.ascontiguousarray(stage_one(features), dtype=np.float32)
        if scores.shape != (len(x)//320-1, 6 if six else 5) or not np.isfinite(scores).all():
            raise ValueError("bad stage one output")
        ids = np.zeros(len(scores)-1, np.uint8)
        original = greedy_words(scores[:-1].argmax(1))
        changed = 0
        other = np.zeros_like(ids)
        if six:
            classify = w.lib.six_stream
            classify.argtypes = [ptr(np.float32), c.c_size_t, ptr(np.uint8)]
            classify.restype = None
            classify(scores, len(ids), other)
            changed = int(other.sum())
            scores = np.ascontiguousarray(scores[:,:5])
        elif compete:
            if features.shape != (len(scores), 32):
                raise ValueError("feature shape mismatch")
            classify = w.lib.competition_stream
            classify.argtypes = [ptr(np.float32), ptr(np.float32), c.c_size_t, ptr(np.uint8)]
            classify.restype = c.c_uint
            changed = classify(features, scores, len(ids), other)
        if bridge.lib.r4_decode(scores[:-1], len(ids), ids):
            raise ValueError("baseline decode failed")
        base.append(dict(label=label, events=ids[ids!=0].tolist()))
        calls, failed, margins = [], [], []

        @callback
        def confirm(data, n, mask, out, values, *prefix):
            try:
                v, frames = w.features(c.string_at(data, n*2))
                y = np.ascontiguousarray(run(v)[:frames], dtype=np.float32)
                if decode(y, frames, out, values, *prefix):
                    raise ValueError("bad verifier logits")
                events = [(i,out[i]) for i in range(frames) if out[i]]
                top = np.partition(y, -2, axis=1)
                margins.append([(int(i), int(y[i].argmax()), float(top[i,-1]-top[i,-2]))
                                for i in np.flatnonzero(y.argmax(1))])
                calls.append((mask, frames, events))
                return frames
            except Exception as error:
                failed.append(str(error))
                return -1

        hits = np.zeros(len(x)//640, np.uint8)
        checks = np.zeros_like(hits)
        confidence = np.zeros(len(hits), np.float32)
        rc = replay(x, len(x), scores, len(scores), confirm, hits, checks,
                                         mode, limits, confidence, *([other] if compete else []))
        if not np.isfinite(confidence).all() or np.any((hits != 0) != (confidence > 0)):
            raise ValueError("bad confidence")
        if rc or failed or len(calls) != np.count_nonzero(checks):
            raise ValueError(("cascade failed", failed))
        rows.append(dict(name=name, label=label, pcm=hashlib.sha256(pcm).hexdigest(),
                         greedy=greedy_words(np.where(other,5,scores[:-1].argmax(1))),
                         original_greedy=original, competition_frames=changed,
                         baseline=base[-1]["events"], events=hits[hits!=0].tolist(),
                         confidence=confidence[hits!=0].tolist(),
                         confirm_blocks=np.flatnonzero(checks).tolist(),
                         hit_blocks=np.flatnonzero(hits).tolist(), calls=calls, margins=margins))
        if args.trace_onsets:
            rows[-1]["proposal_onsets"] = proposal_onsets(scores[:-1], other)
    result = dict(strict=args.strict, thresholds=args.thresholds, first="S02" if args.first_image else "QDQ",
                  image=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                  baseline=summarize(base), cascade=summarize(rows), delta=delta(base, rows),
                  checks=sum(len(r["calls"]) for r in rows))
    result.update(suite=args.suite, cases=args.cases, tail_retry=tail)
    result["greedy"] = summarize([dict(label=r["label"], events=r["greedy"]) for r in rows])
    result["original_greedy"] = summarize([dict(label=r["label"], events=r["original_greedy"]) for r in rows])
    result["competition"] = compete
    result["classes"] = 6 if six else 5
    result["library_sha256"] = stress.pair.sha(args.lib.read_bytes())
    result["mode"] = ("cascade", "strict", "direct", "periodic")[mode]
    if args.first_image:
        result["first_sha256"] = hashlib.sha256(args.first_image.read_bytes()).hexdigest()
    if args.student_ipu:
        result["first"] = "student-S02"
    if student is not None:
        result["first"] = ("student-FP32" if args.float_student else
                           "capacity-QDQ" if args.capacity else "student-QDQ")
        result["student_sha256"] = stress.pair.sha(student)
    print(result, flush=True)
    with args.output.open("x") as f:
        json.dump(dict(result, rows=rows), f)


if __name__ == "__main__":
    main()
