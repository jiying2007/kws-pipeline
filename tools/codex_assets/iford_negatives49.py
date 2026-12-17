"""Add only ASR-reviewed training-speaker HI-MIA confusables to temporal training."""
import io
import json
import tarfile
import wave
from pathlib import Path
import numpy as np
from tools.codex_assets import iford_temporal45 as tp
from tools.codex_assets.pcr02_r1_stress import verify


def accepted():
    root = tp.inc.ROOT / "build/himia-hardneg-20260928"
    archive = root / "source-bundles/himia-cw-data.tgz"
    split = root / "speaker-split.json"
    manifest = root / "real-hardneg-accepted.jsonl"
    verify(archive, "5de169ac1931a0eab46546c477965edad23069f0a2c0c4eb14e798814f83c91a")
    verify(split, "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1")
    verify(manifest, "c07e20ed42cec67f9f8e38b4c037294679be0766b15e619ac1593284b78af5d1")
    partition = json.loads(split.read_text())
    wanted = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        name = Path(row["audio"]).name
        speaker = name.split("_")[0]
        if ("himia-" + speaker != row["speaker_id"] or speaker not in partition["train_speakers"]
                or speaker in partition["holdout_speakers"] or row["keyword_id"] is not None
                or row["kind"] != "confusable"):
            raise ValueError("invalid negative split")
        wanted["16k_wav_file/" + name] = row["file_sha256"]
    if len(wanted) != 119:
        raise ValueError("unexpected negative count")
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if member.name not in wanted:
                continue
            if not member.isfile() or member.size > 2**20:
                raise ValueError("invalid wave member")
            raw = source.extractfile(member).read()
            if tp.sha256(raw).hexdigest() != wanted.pop(member.name):
                raise ValueError("negative hash mismatch")
            with wave.open(io.BytesIO(raw), "rb") as wav:
                if wav.getparams()[:3] != (1, 2, 16000):
                    raise ValueError("invalid wave format")
                yield wav.readframes(wav.getnframes())
    if wanted:
        raise ValueError("missing negatives")


def append(data, package):
    torch = tp.torch
    window = tp.inc.Window(package, tp.inc.LIB)
    fp, _ = tp.inc.runners(window, False)
    rows = []
    for pcm in accepted():
        _, q, h = map(np.asarray, zip(*tp.inc.collect(window, fp, pcm+bytes(14400))))
        rows.append(tp.history(torch.from_numpy(tp.features(q, h))))
    x = torch.cat(rows)
    print("negative clips/windows", len(rows), len(x), flush=True)
    return tuple(torch.cat((a, x if i == 0 else a.new_zeros((len(x), *a.shape[1:]))))
                 for i, a in enumerate(data))
