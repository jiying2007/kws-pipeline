"""Research only. Mine train-speaker confusables with the frozen round 34 detector."""
import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
import sys
import tarfile
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"training")]
from tools.codex_assets.npu_pair import bound
from tools.codex_assets.iford_factorial import backbone, HISTORY

WEIGHTS = "583252d2abaecee696ddd5ca0f0bf200d9b35737de25b7cfe2aac8967926ab3a"


def train_audio(root):
    split = json.loads(bound(root/"speaker-split.json","d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1"))
    speakers = set(split["train_speakers"])
    if len(speakers)!=20 or speakers.intersection(split["holdout_speakers"]):
        raise ValueError("speaker leakage")
    folder = root/"source-bundles"
    source = folder/"himia-cw-data.tgz"
    digest = sha256()
    with source.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            digest.update(b)
    if digest.hexdigest()!="5de169ac1931a0eab46546c477965edad23069f0a2c0c4eb14e798814f83c91a":
        raise ValueError("archive drift")
    resource = bound(folder/"himia-cw-resource.tgz","8628c75e6ec534a9458229d5ac5267e696b953b5f905c26f889187f6de1ee4e4")
    with tarfile.open(fileobj=io.BytesIO(resource)) as t:
        texts = dict(line.split("\t",1) for line in t.extractfile("transcription.txt").read().decode().splitlines())
    seen = set()
    with tarfile.open(source,"r|gz") as t:
        for row in t:
            name = Path(row.name).name
            spk = name.split("_")[0]
            if spk not in speakers or name not in texts or not row.isfile():
                continue
            if name in seen:
                raise ValueError("duplicate utterance")
            seen.add(name)
            if not texts[name].strip() or any(w in texts[name] for w in ("小窝","小我","小沃","小蜗")):
                continue
            with wave.open(io.BytesIO(t.extractfile(row).read())) as f:
                if f.getparams()[:3]!=(1,2,16000):
                    raise ValueError("bad PCM")
                yield spk,f.readframes(f.getnframes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    import torch
    from frontend import features
    torch.set_num_threads(1)
    path = ROOT/"build/iford-repeat34/all1212/word.pt"
    net = backbone(torch,"mixed").eval()
    net.load_state_dict(torch.load(io.BytesIO(bound(path,WEIGHTS)),weights_only=True,map_location="cpu"))
    records = []
    with torch.no_grad():
        for speaker,pcm in train_audio(ROOT/"build/himia-hardneg-20260928"):
            signal = torch.frombuffer(bytearray(pcm),dtype=torch.int16).float()/32768
            if not 1600<=len(signal)<=160000:
                continue
            x = features(torch.nn.functional.pad(signal,(80,3200))).T
            prob = net(torch.nn.functional.pad(x,(HISTORY,0))[None])[0,:3].softmax(0)
            peaks = prob[1:].unfold(1,2,1).amin(2).amax(1).tolist()
            records.append((speaker,sha256(pcm).hexdigest(),peaks,signal))
            if a.dry_run:
                return
    if len(set(r[0] for r in records))!=20:
        raise ValueError("incomplete speakers")
    a.output.mkdir(parents=True)
    torch.save([r[3] for r in records],a.output/"speech.pt")
    meta = dict(model=WEIGHTS,rows=[r[:3] for r in records],
                digest=sha256((a.output/"speech.pt").read_bytes()).hexdigest())
    (a.output/"index.json").write_text(json.dumps(meta))
    print(len(records),sum(len(r[3]) for r in records)/16000,sum(max(r[2])>=.5 for r in records))


if __name__=="__main__":
    main()
