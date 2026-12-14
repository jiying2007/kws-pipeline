"""Research only. Test an offline second K2 read at doubled speed and pitch."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_slow as slow, pcr02_r1_xiao_probe as xiao
else:
    import pcr02_r1_slow as slow, pcr02_r1_xiao_probe as xiao


def decimate(pcm, filtered):
    """Five-tap binomial low-pass with zero extension, then keep even samples."""
    import numpy as np
    if not pcm or len(pcm) % 2:
        raise ValueError("Invalid PCM16")
    a = np.frombuffer(pcm, "<i2")
    if not filtered:
        return a[::2].tobytes()
    # Chunk with two samples of overlap on each side to bound temporary storage.
    out = bytearray()
    step = 1 << 19
    for i in range(0, len(a), step):
        end = min(i + step, len(a))
        block = np.pad(a[max(i-2, 0):end+2], (max(2-i, 0), max(end+2-len(a), 0)))
        y = np.convolve(block, np.array([1, 4, 6, 4, 1], dtype=np.int32), "valid")
        out.extend((y[::2] // 16).astype("<i2").tobytes())
    return bytes(out)


def verdict(word, initial, retry):
    if initial:
        return "unchanged" if initial == [word] else "existing_extra"
    if retry != [2]:
        return "ignored" if retry else "quiet"
    return "gain" if word == 2 else "false"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--negative-stream", action="store_true")
    modes.add_argument("--negative-window", type=int, metavar="CALLBACK",
                       help="Inspect a doubled-speed callback index in a phase-aligned local window")
    modes.add_argument("--slow-controls", action="store_true",
                       help="Slow non-target and K1 clips to test for spurious K2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    artifacts = [args.sdk.resolve(strict=True), args.ffmpeg.resolve(strict=True)]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in artifacts]

    def run(audio):
        return xiao.replay([artifacts[0]], audio, True, sdk=True)[1]

    report = dict(artifacts=hashes())
    if args.negative_stream or args.negative_window is not None:
        groups, pcm = xiao.fit.soak.load(args.root / "himia-hardneg-20260928")
        stream, _ = xiao.fit.soak.assemble([pcm[n] for names in groups.values() for n in names], [])
        del pcm
        if sha256(stream).hexdigest() != "02bbc0d1fd70aaf52cb6752a866b97a329b684ee6ca2a0392711fd4414cf5717":
            raise ValueError("Unexpected negative stream")
        if args.negative_window is not None:
            target = 2 * args.negative_window
            left = target // 3840 * 3840 - 192000
            if left < 0 or target + 32000 > len(stream)//2 or target % 1280:
                parser.error("Expected interior full-block callback")
            local = stream[2*left:2*(target+32000)]
            report.update(left=left, pcm=sha256(local).hexdigest())
            if not args.dry_run:
                report["offsets_ms"] = {}
                for i in range(0, 60, 5):
                    audio = bytes(32*i) + local
                    report["offsets_ms"][i] = [run(audio), run(decimate(audio, False)),
                                                run(decimate(audio, True))]
        for mode in (("raw", "filtered") if args.negative_stream else ()):
            audio = decimate(stream, mode == "filtered")
            report[mode] = dict(samples=len(audio)//2, pcm=sha256(audio).hexdigest())
            if not args.dry_run:
                report[mode]["callbacks"] = run(audio)
    else:
        subset = slow.sources(args.root)
        cases = list(slow.development_clips(args.root))
        if Counter(w for w, _ in cases) != {0: 60, 1: 35, 2: 35}:
            raise ValueError("Unexpected coverage")
        if args.slow_controls:
            inputs = []
            sources = [(i, w, p) for i, (w, p) in enumerate(cases) if w != 2]
        else:
            inputs = [("original", i, w, audio) for i, (w, audio) in enumerate(cases)]
            sources = [(i, 2, p) for i, p, review in subset if review == "accepted"]
        for i, word, pcm in sources:
            for label in ("80", "64"):
                pcm = slow.transform(pcm, 80, artifacts[1])
                inputs.append((label, i, word, pcm))
        report["clips"] = len(inputs)

        def evaluate(item):
            label, i, word, pcm = item
            rows = []
            for offset in (0, 10, 20):
                audio = bytes(32*offset) + pcm + bytes(32000)
                initial = [w for w, _ in run(audio)]
                row = [label, i, word, offset, initial]
                for filtered in (False, True):
                    retry = [] if initial else [w for w, _ in run(decimate(audio, filtered))]
                    row.append(verdict(word, initial, retry))
                rows.append(row)
            return rows

        if not args.dry_run:
            with ThreadPoolExecutor(max_workers=4) as pool:
                report["rows"] = [row for group in pool.map(evaluate, inputs) for row in group]
            report["summary"] = {}
            for label, _, word, _, _, raw, filtered in report["rows"]:
                group = report["summary"].setdefault(f"{label}/K{word}", [Counter(), Counter()])
                group[0][raw] += 1
                group[1][filtered] += 1
    if hashes() != report["artifacts"]:
        raise ValueError("Changed executable")
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
