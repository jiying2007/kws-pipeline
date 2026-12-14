"""Materialize the pinned 3/4 WO study as a private noncommercial research pack."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

if __package__:
    from . import pcr02_r1_fold as fold, pcr02_r1_tempo_fit as fit
else:
    import pcr02_r1_fold as fold
    import pcr02_r1_tempo_fit as fit

ROW = "4b9afd69af12a6194f244cb9b7e9c69647850b27c3d645b468930b9f5be0cc8c"
SOURCE = "94224eac53be0d8ec6fd8c2986b07ca4f8753a4d701bbc58f6d1cf7e2531b224"
PACK = "a2fc9e28f17649f6174b94c71ca68edb2bda019032f9857d2045e6923ec539da"
STUDY = "5a9045d04bee6c691e576534e00fda7d585620866d788c8bc81ef4a7402dc4c7"


def materialize(base, model, row):
    if [sha256(b).hexdigest() for b in (base, model, row)] != [fold.BASE, fold.FOLDED, ROW]:
        raise ValueError("Unexpected source, folded model or WO row")
    fp, output = bytearray(base), bytearray(model)
    # The folded head has only two modified rows. Restore their precise
    # values before applying the new WO update to the authenticated FP32 source.
    for i in (1462, 2093):
        start, bias = 4*(390474+i*140), 4*(754614+i)
        exact = len(output)-560*(5-fold.a.KEEP.index(i))
        packed_bias = len(output)-2800-2601*4+4*i
        fp[start:start+560] = output[exact:exact+560]
        fp[bias:bias+4] = output[packed_bias:packed_bias+4]
    if sha256(fp).hexdigest().encode() != output[24:88]:
        raise ValueError("Folded source identity mismatch")
    original = fit.project(model, bytes(2256))
    delta = [x-y for x, y in zip(struct.unpack("<141f", row), struct.unpack("<141f", original))]
    fold.merge_row(fp, output, 2093, delta)
    output[24:88] = sha256(fp).hexdigest().encode()
    if output[24:88] != SOURCE.encode() or sha256(output).hexdigest() != PACK:
        raise ValueError("Unexpected candidate identity")
    return output


def verify_replay(root, study, ffmpeg, rows, row, replay):
    def check(job):
        pcm = job[-1]
        expected = fit.invoke(study, pcm, row)
        _, proc = fold.a.run(replay, pcm, "--live-delivery", expected_model=PACK)
        if fit.s.t.identity(proc) != (PACK, fit.s.t.PACK):
            raise ValueError("Wrong candidate identity")
        words, ends = fit.feed.field.observed_delivery(proc, len(pcm)//2, "block")
        bounds = [line for line in proc.stderr.splitlines() if line.startswith(b"R1_BOUNDS ")]
        if expected != (proc.stdout, list(zip(words, ends)), bounds):
            raise ValueError("Packed replay differs from study")
        return 1

    before = sha256(replay.read_bytes()).hexdigest()
    with ThreadPoolExecutor(4) as pool:
        count = sum(pool.map(check, fit.schedule(root, rows, ffmpeg)))
    if count != 414 or sha256(replay.read_bytes()).hexdigest() != before:
        raise ValueError("Incomplete or changed replay")
    return dict(replay=before, matched=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "model", "study", "ffmpeg", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-replay", type=Path, help="Check packed host replay against fitted row")
    args = parser.parse_args()
    if sys.byteorder != "little" or args.output.is_symlink() or args.output.exists():
        parser.error("Expected little-endian host and unused destination")
    base = fold.a.verified(args.root/"r1-input-3656b28/model.f32le", fold.BASE)
    model = fold.a.verified(args.model, fold.FOLDED)
    study, ffmpeg = args.study.resolve(strict=True), args.ffmpeg.resolve(strict=True)
    fold.a.verified(study, STUDY)
    ffmpeg_id = sha256(ffmpeg.read_bytes()).hexdigest()
    checks = {}
    if not args.dry_run:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        rows = [r for r in fold.a.corpus(args.root)[0] if r[2][0] in (3, 4)]
        models, _, _ = fit.train(torch, model, study, rows, ffmpeg)
        row = fit.blend(fit.project(model, bytes(2256)), models["slow"], 6)
        output = materialize(base, model, row)
        if args.verify_replay:
            checks = verify_replay(args.root, study, ffmpeg, rows, row, args.verify_replay.resolve(strict=True))
        fold.a.verified(study, STUDY)
        fold.a.verified(ffmpeg, ffmpeg_id)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(output)
        fold.a.verified(args.output, PACK)
    print(json.dumps(dict(expected_package=PACK, expected_source=SOURCE, ffmpeg=ffmpeg_id,
                          written=not args.dry_run, **checks)))


if __name__ == "__main__":
    main()
