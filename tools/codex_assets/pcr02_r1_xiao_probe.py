"""Compare a fixed XIAO residual on host and ARM. Noncommercial research only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import pcr02_r1_band_fit as fit
    from . import pcr02_r1_paced as timing
else:
    import pcr02_r1_band_fit as fit
    import pcr02_r1_paced as timing


def check_marker(stderr, samples, candidate, keep_wo=False):
    check_projections(stderr, (samples-720)//480+1, candidate, keep_wo)


def check_projections(stderr, count, candidate, keep_wo):
    markers = [s for s in stderr.splitlines() if s.startswith(b"XIAO_PROBE")]
    expected = [f"XIAO_PROBE {fit.XIAO_SHA} {count}".encode()] if candidate else []
    if keep_wo and candidate:
        expected.insert(0, b"XIAO_PROBE_KEEP_WO 1")
        if keep_wo == "support3":
            expected.insert(0, b"XIAO_PROBE_SUPPORT 3")
    if markers != expected:
        raise ValueError("Unexpected XIAO residual identity or frame count")


def replay(command, audio, candidate, keep_wo=False, *, sdk=False):
    proc = subprocess.run([*command, "--live-delivery"], input=audio, capture_output=True,
                          timeout=180, check=True)
    model = (sha256(f"pcr02-xiao-support3-v1:{fit.MODEL}:{fit.XIAO_SHA}".encode()).hexdigest()
             if sdk else fit.MODEL)
    if fit.band.identity(proc) != (model, fit.PACK):
        raise ValueError("Unexpected model or pack")
    check_marker(proc.stderr, len(audio)//2, candidate and not sdk, keep_wo)
    ids, ends = fit.soak.field.observed_delivery(proc, len(audio)//2, "block")
    return proc.stdout, list(zip(ids, ends))


def cases(root, ff):
    groups, pcm = fit.soak.load(root/"himia-hardneg-20260928")
    probes = [(k, data) for k, data in fit.soak.development_clips(root) if k]
    mixed, targets = fit.soak.assemble([pcm[n] for names in groups.values() for n in names], probes)
    del pcm
    if sha256(mixed).hexdigest() != fit.nb.CLEAN["mixed"]:
        raise ValueError("Unexpected mixed stream")
    for name, indices in (("linear", (37, 67)), ("alaw", (6, 49))):
        data = fit.nb.narrowband(ff, mixed, name == "linear")
        if sha256(data).hexdigest() != fit.band.EXPECTED[name]:
            raise ValueError("Wrong conversion")
        for i in indices:
            word, start, stop = targets[i]
            left = start//1920*1920-96000
            yield f"{name}_{i}", data[2*left:2*(stop+32000)], (word, start-left, stop-left)
    for (_, i, _, phase), audio, _ in fit.pause.cases(root, True):
        if i == 1 and phase in (357, 358, 359):
            yield f"near_{phase}", audio, None


def synthetic(root, ff):
    probes = [(k, data) for k, data in fit.soak.development_clips(root) if k]
    for i in (37, 67, 6, 49):
        word, audio = probes[i]
        band = fit.nb.narrowband(ff, audio, linear=i in (37, 67))
        for ms in (600, 610, 620):
            yield f"clip_{i}_{ms}", bytes(32*ms)+band+bytes(16000), (word, 16*ms, 16*ms+len(band)//2)
    for (_, i, _, phase), audio, _ in fit.pause.cases(root, True):
        if i == 1 and phase == 358:
            yield "near_358", audio, None


def latency(root, ff):
    word, raw = fit.soak.development_clips(root)[76]
    for mode, digest in (("linear", "6997eec438e3efea132f36c37cb04d153226b6225c49a427c980cee2e80e5924"),
                         ("alaw", "d5d8310034db2d27d02ec4ca87d1b9e1abeaf23c3ca9211fdcea36276cb318e6")):
        audio = fit.nb.narrowband(ff, raw, mode == "linear")
        if word != 1 or sha256(audio).hexdigest() != digest:
            raise ValueError("Changed latency control")
        for j in (8, 9):
            start = 9600+40*j
            yield f"{mode}_76_{j}", bytes(2*start)+audio+bytes(16000), (word, start, start+len(audio)//2)


def joined(root, ff):
    clips = {name: data for name, data, _ in synthetic(root, ff)}
    lag = next(data for name, data, _ in latency(root, ff) if name == "alaw_76_8")
    parts = [clips["clip_6_620"], clips["clip_49_620"], clips["near_358"], lag]*2
    stream = b"".join(parts)
    if sha256(stream).hexdigest() != "10c290378f4d813ff42bbccd38c1721eaea705e151020914b2209c68d85d8a65":
        raise ValueError("Changed board stream")
    yield "joined", stream, None
    # Preserve the feature grid and delivery grid, removing preceding speech.
    for i in (1, 4):
        pad = sum(map(len, parts[:i]))//2 % 1920
        yield f"reset_{i}", bytes(pad*2)+parts[i], None


def joined_expected(name, candidate, keep_wo):
    support = candidate and keep_wo == "support3"
    if name == "reset_1":
        return [(2, 40320)] if support else []
    if name == "reset_4":
        return [(1, 33280)] if support else []
    if name != "joined":
        raise ValueError("Unknown stream control")
    events = [(1, 172160), (1, 360960)]
    if candidate:
        events.extend([(1, 32000), (2, 277120)])
    if support:
        events.extend([(2, 88320), (1, 221440)])
    return sorted(events, key=lambda event: event[1])


def check_bursts(lines, wait, expected, stats):
    stops = (45, 133, 264, 341, 428, 559)
    period = 40000000
    events = expected.splitlines()
    if len(lines) != len(stops) or len(events) != len(stops):
        raise ValueError("Incomplete repeated stalls")
    result = []
    for seq, limit, line, event in zip(stops, (*stops[1:], 590), lines, events):
        match = re.fullmatch(rb"burst seq=(\d+) depth=(\d+) resume_ns=(\d+) hit_seq=(\d+) "
                             rb"delay_ns=(\d+) caught_seq=(\d+) catch_ns=(\d+)\n", line)
        if not match:
            raise ValueError("Missing or invalid recovery")
        start, depth, resume, hit, delay, caught, elapsed = map(int, match.groups())
        delta = (caught-seq-wait)*period
        due = (seq+1+wait)*period
        sample = json.loads(event)["end_sample"]
        earliest = max(due+resume, (hit+1)*period) - sample*62500
        if (start != seq or hit != seq+4 or not wait <= depth <= stats["high"]
                or not seq <= caught < limit or not delta <= resume+elapsed <= delta+period
                or not 0 <= earliest <= delay
                or delay > stats["max_event_ns"]):
            raise ValueError("Inconsistent recovery counters")
        result.append(dict(seq=seq, depth=depth, resume_ns=resume, hit_seq=hit,
                           delay_ns=delay, earliest_ns=earliest, excess_ns=delay-earliest,
                           caught_seq=caught, catch_ns=elapsed))
    if max(r["delay_ns"] for r in result) != stats["max_event_ns"]:
        raise ValueError("Wrong peak callback delay")
    return result


def check_paced(proc, record, cap, wait, expected, bursts=False):
    if bursts:
        if cap != 20 or wait not in (0, 10, 18):
            raise ValueError("Unknown repeated stall scenario")
    elif (cap, wait) not in ((16, 0), (16, 10), (16, 18), (20, 0), (20, 18)):
        raise ValueError("Unknown queue experiment")
    rows = record.splitlines(keepends=True)
    if bursts:
        traces = rows[-8:-2]
        del rows[-8:-2]
    lost = 16 if wait > cap else 0
    rc = 3 if lost else 0
    marker = f"stall cap={cap} seq={45 if bursts else 133} count={wait} ring_bytes={cap*1304}\n".encode()
    if (proc.returncode != rc or len(rows) < 4 or rows[-1] != f"result={rc}\n".encode()
            or rows[-2] != marker or not expected or b"".join(rows[:-4]) != expected):
        raise ValueError("Different queue, exit status or events")
    stats = timing.counters(rows[-4])
    metrics = timing.metrics(subprocess.CompletedProcess([], rc, expected, rows[-3]),
                             stats, (fit.MODEL, fit.PACK))
    if (stats["frames"] != 590 or stats["consumed"] != 590-lost or stats["dropped"] != lost
            or stats["resets"] != int(bool(lost)) or stats["events"] != len(expected.splitlines())
            or not max(1, min(wait, cap)) <= stats["high"] <= cap or stats["elapsed_ns"] < 23600000000
            or stats["completion_late"] > stats["consumed"] or not 0 < metrics["feed_cpu_ns"] <= stats["cpu_ns"]
            or stats["max_finish_ns"] < stats["max_wait_ns"]
            or stats["max_wait_ns"]+stats["max_jitter_ns"] < wait*40000000):
        raise ValueError("Unexpected queue accounting")
    # Reset at block 150 after processing blocks 0..133, skipping 134..149.
    segments = (134, 440) if lost else (590,)
    frames = sum((n*640-720)//480+1 for n in segments)
    check_projections(proc.stderr, frames, True, "support3")
    report = dict(stats=stats, metrics=metrics, exit=rc, event_sha256=sha256(expected).hexdigest())
    if bursts:
        report["bursts"] = check_bursts(traces, wait, expected, stats)
    return report


def paced_reference(paths):
    audio = next(joined(paths["root"], paths["ffmpeg"]))[1][:590*1280]
    def reference(data):
        return replay([paths["host"]], data, True, "support3")[0]
    full = reference(audio)
    split = reference(audio[:133*1280]) + reference(audio[150*1280:])
    if len(full.splitlines()) != 6 or len(split.splitlines()) != 5:
        raise ValueError("Unexpected reference event count")
    return audio, full, split


def verify_board(info, record, artifacts, audio, full, split, *, bursts=False):
    """Check an independent board record against host replay, without device access."""
    cap, wait = info["cap"], info["wait"]
    if type(cap) is not int or cap not in (16, 20) or type(wait) is not int:
        raise ValueError("Invalid board scenario")
    if (info["program_sha256"] != artifacts["arm_bursts" if bursts else f"arm{cap}"] or
            info["pcm_sha256"] != sha256(audio).hexdigest() or
            info["record_sha256"] != sha256(record).hexdigest()):
        raise ValueError("Board artifact mismatch")
    if type(info["exit"]) is not int:
        raise ValueError("Invalid probe exit")
    proc = subprocess.CompletedProcess([], info["exit"], b"", info["markers"].encode("ascii"))
    return check_paced(proc, record, cap, wait, split if wait > cap else full, bursts)


def paced_cases(paths, emu, bursts=False):
    audio, full, split = paced_reference(paths)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/"input.pcm"
        source.write_bytes(audio)
        def measure(job):
            arch, cap, wait = job
            exe = paths[arch+("_bursts" if bursts else str(cap))]
            out = Path(tmp)/f"{arch}-{cap}-{wait}"
            cmd = emu if arch == "arm" else []
            proc = subprocess.run([*cmd, exe, "--stall", "45" if bursts else "133", str(wait), "--record", source, out],
                                  timeout=90, capture_output=True)
            return out.name, check_paced(proc, out.read_bytes(), cap, wait, split if wait > cap else full, bursts)
        cases = ((20, 0), (20, 10), (20, 18)) if bursts else ((16, 0), (16, 10), (16, 18), (20, 0), (20, 18))
        jobs = [(arch, cap, wait) for arch in ("host", "arm") for cap, wait in cases]
        with ThreadPoolExecutor(max_workers=4) as pool:
            return dict(pool.map(measure, jobs))


def sweep(paths, keep_wo=False, jobs=1):
    """Pair isolated clips across one 480-sample feature hop, on host only."""
    clips = fit.soak.development_clips(paths["root"])
    report = {}
    for mode in ("raw", "linear", "alaw"):
        def measure(item):
            i, (word, raw) = item
            data = raw if mode == "raw" else fit.nb.narrowband(paths["ffmpeg"], raw, mode == "linear")
            row = dict(index=i, word=word, digest=sha256(data).hexdigest(), phases=[])
            for offset in range(0, 480, 40):
                start = 9600 + offset
                pcm = bytes(2*start) + data + bytes(16000)
                targets = [(word, start, start+len(data)//2)] if word else []
                pair = []
                for key in ("baseline", "host"):
                    events = replay([paths[key]], pcm, key == "host", keep_wo)[1]
                    hits, extras = fit.soak.callback_score(events, targets, len(pcm)//2)
                    pair.append((hits.get(0), extras))
                row["phases"].append(pair)
            return row
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            report[mode] = list(pool.map(measure, enumerate(clips)))
    return report


def continuous(paths, keep_wo):
    clips = fit.soak.development_clips(paths["root"])
    stream, targets = bytearray(), []
    for word, audio in clips:
        start = len(stream)//2
        stream.extend(audio)
        if word:
            targets.append((word, start, len(stream)//2))
        stream.extend(bytes(16000))
    result = {}
    for mode in ("raw", "linear", "alaw"):
        pcm = bytes(stream)
        if mode != "raw":
            pcm = fit.nb.narrowband(paths["ffmpeg"], pcm, mode == "linear")
        row = dict(digest=sha256(pcm).hexdigest(), samples=len(pcm)//2)
        for key in ("baseline", "host"):
            events = replay([paths[key]], pcm, key == "host", keep_wo)[1]
            row[key] = fit.soak.callback_score(events, targets, len(pcm)//2)
        result[mode] = row
    return result


def long_pair(paths, keep_wo, jobs):
    groups, pcm = fit.soak.load(paths["root"]/"himia-hardneg-20260928")
    negatives = [pcm[n] for names in groups.values() for n in names]
    probes = [(w, d) for w, d in fit.soak.development_clips(paths["root"]) if w]
    def evaluate(key, audio, targets):
        def verify(proc, samples):
            if fit.band.identity(proc) != (fit.MODEL, fit.PACK):
                raise ValueError("Unexpected long-stream model or pack")
            check_marker(proc.stderr, samples, key == "host", keep_wo)
        result = fit.soak.run(paths[key], audio, targets, feed_only=True, validate_run=verify)
        hits, extra = fit.soak.callback_score(result.pop("callbacks"), targets, len(audio)//2)
        result.update(delivered=hits, extra_delivery=extra)
        return result

    report = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {}
        for name, cases, expected in (("negative", [], fit.band.NEGATIVE),
                                      ("mixed", probes, fit.band.EXPECTED)):
            raw, targets = fit.soak.assemble(negatives, cases)
            for mode, digest in {"raw": fit.nb.CLEAN[name], **expected}.items():
                audio = raw if mode == "raw" else fit.nb.narrowband(paths["ffmpeg"], raw, mode == "linear")
                if sha256(audio).hexdigest() != digest:
                    raise ValueError("Changed long-stream input")
                tag = name+"_"+mode
                report[tag] = dict(samples=len(audio)//2, pcm=digest, targets=len(targets))
                for key in ("baseline", "host"):
                    pending[tag, key] = pool.submit(evaluate, key, audio, targets)
        for (tag, key), task in pending.items():
            report[tag][key] = task.result()
    return report


def summarize(rows):
    summary = {}
    for word in (0, 1, 2):
        selected = [r for r in rows if r["word"] == word]
        counts = dict(clips=len(selected), gains=0, losses=0)
        for side, key in enumerate(("baseline", "candidate")):
            hits = [sum(p[side][0] is not None for p in r["phases"]) for r in selected]
            counts[key] = dict(hits=sum(hits), stable=hits.count(12),
                               variable=sum(0 < h < 12 for h in hits),
                               extras=sum(len(p[side][1]) for r in selected for p in r["phases"]))
        for row in selected:
            for (old, _), (new, _) in row["phases"]:
                counts["gains"] += old is None and new is not None
                counts["losses"] += old is not None and new is None
        summary[word] = counts
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "ffmpeg", "host", "baseline", "arm", "arm-baseline", "qemu", "rootfs"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--sdk-host", type=Path, help="Additional installed selective SDK replay")
    p.add_argument("--sdk-arm", type=Path, help="Additional installed ARM selective SDK replay")
    p.add_argument("--bursts", action="store_true", help="Repeat the 20-slot stall before each callback")
    probe = p.add_mutually_exclusive_group()
    probe.add_argument("--keep-wo", action="store_true", help="Require the separate WO-preserving probe")
    probe.add_argument("--support", dest="keep_wo", action="store_const", const="support3",
                       help="Require WO protection and selective XIAO support")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=1, help="Host sweep or soak workers")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="Separate synthetic-only phase controls")
    mode.add_argument("--latency", action="store_true", help="Verify four delayed WO deliveries")
    mode.add_argument("--joined", action="store_true", help="Verify repeated board stream and phase-matched reset controls")
    mode.add_argument("--paced", action="store_true", help="Audit 16/20-slot sibling probes on host and ARM QEMU")
    mode.add_argument("--board", nargs=2, type=Path, metavar=("META", "RECORD"),
                      help="Offline check of board marker JSON and original paced --record file")
    mode.add_argument("--host-stream", action="store_true", help="Host only, 130 clips with 500 ms gaps, no resets")
    mode.add_argument("--host-soak", action="store_true", help="Host only, paired HI-MIA-CW negative and mixed streams")
    mode.add_argument("--host-sweep", action="store_true", help="Host only, all 130 clips at 12 offsets")
    args = p.parse_args()
    if args.sdk_host or args.sdk_arm:
        if not (args.sdk_host and args.sdk_arm and args.keep_wo == "support3") or any(
                (args.paced, args.board, args.host_soak, args.host_sweep, args.host_stream)):
            p.error("SDK comparison requires both SDK replays and --support in paired replay mode")
    if args.bursts and not (args.paced or args.board):
        p.error("--bursts requires --paced or --board")
    if args.joined and not args.keep_wo:
        p.error("--joined requires --keep-wo or --support")
    paths = {k: v.resolve(strict=True) for k, v in vars(args).items() if isinstance(v, Path)}
    if args.paced or args.board:
        if args.keep_wo != "support3":
            p.error("--paced and --board require --support")
        for arch in ("host", "arm"):
            if args.bursts:
                paths[arch+"_bursts"] = paths[arch].with_name("r1_xiao_bursts").resolve(strict=True)
                continue
            for cap, name in ((16, "r1_xiao_paced"), (20, "r1_xiao_paced20")):
                paths[arch+str(cap)] = paths[arch].with_name(name).resolve(strict=True)
    def hashes():
        return {k: sha256(v.read_bytes()).hexdigest() for k, v in paths.items()
                if k not in ("root", "rootfs")}
    before = hashes()
    if len(set(before.values())) != len(before):
        p.error("Expected distinct executables")
    emu = [paths["qemu"], "-cpu", "max", "-L", paths["rootfs"]]
    report = dict(artifacts=before, checked=False, cases={})
    if args.board:
        meta, record = args.board
        info = json.loads(meta.read_text(encoding="utf-8"), object_pairs_hook=fit.soak.field.pair.unique_keys)
        data = record.read_bytes()
        if not args.dry_run:
            report["board"] = verify_board(info, data, before, *paced_reference(paths), bursts=args.bursts)
            report["checked"] = True
    elif args.paced:
        if not args.dry_run:
            report["paced"] = paced_cases(paths, emu, args.bursts)
            report["checked"] = True
    elif args.host_soak:
        if not args.dry_run:
            report["soak"] = long_pair(paths, args.keep_wo, args.jobs)
            report["checked"] = True
    elif args.host_stream:
        if not args.dry_run:
            report["stream"] = continuous(paths, args.keep_wo)
            report["checked"] = True
    elif args.host_sweep:
        if not args.dry_run:
            report["host_sweep"] = sweep(paths, args.keep_wo, args.jobs)
            report["summary"] = {m: summarize(rows) for m, rows in report["host_sweep"].items()}
            report["checked"] = True
    elif not args.dry_run:
        source, count = cases, 7
        if args.joined:
            source, count = joined, 3
        elif args.latency:
            source, count = latency, 4
        elif args.synthetic:
            source, count = synthetic, 13
        for name, pcm, target in source(paths["root"], paths["ffmpeg"]):
            row = dict(pcm=sha256(pcm).hexdigest())
            for variant, host, arm in (("baseline", "baseline", "arm_baseline"),
                                       ("candidate", "host", "arm")):
                candidate = variant == "candidate"
                result = replay([paths[host]], pcm, candidate, args.keep_wo)
                if result != replay([*emu, paths[arm]], pcm, candidate, args.keep_wo):
                    raise ValueError(f"ARM differs for {name}/{variant}")
                if candidate and args.sdk_host:
                    for key, prefix in (("sdk_host", []), ("sdk_arm", emu)):
                        if result != replay([*prefix, paths[key]], pcm, True, sdk=True):
                            raise ValueError(f"Installed {key} differs for {name}")
                    row["sdk_equal"] = True
                events = result[1]
                if args.joined:
                    if events != joined_expected(name, candidate, args.keep_wo):
                        raise ValueError(f"Unexpected joined delivery: {name}/{variant} {events}")
                elif args.latency:
                    expected = 33920 if candidate and not args.keep_wo else 32000
                    if events != [(1, expected)]:
                        raise ValueError(f"Unexpected delivery: {name}/{variant} {events}")
                elif target and (candidate or args.synthetic):
                    hits, extra = fit.soak.callback_score(events, [target], len(pcm)//2)
                    if extra or (not hits and not args.synthetic):
                        raise ValueError(f"Unexpected target outcome: {name}")
                elif events:
                    raise ValueError(f"Unexpected event: {name}/{variant}")
                row[variant] = events
            report["cases"][name] = row
        if len(report["cases"]) != count:
            raise ValueError("Incomplete recovery or near-word set")
        if args.synthetic:
            for key in ("clip_6_620", "clip_49_620"):
                row = report["cases"][key]
                if row["baseline"] or not row["candidate"]:
                    raise ValueError("Missing synthetic recovery")
        report["checked"] = True
    if before != hashes():
        raise ValueError("Programs changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
