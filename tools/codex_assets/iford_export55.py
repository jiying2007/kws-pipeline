"""Fold one independently trained output into a nine-channel compatibility candidate."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import torch

from tools.codex_assets.iford_train55 import init,lower


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--dual",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    src = args.root/("anchor2346" if args.dual else "frozen1212")
    trained,base = init()
    trained.load_state_dict(torch.load(src/"word.pt",weights_only=True))
    info = json.loads((src/"train.json").read_text())
    if not info["frozen"] or sha256(lower(torch,trained)).hexdigest()!=info["graph"]:
        raise ValueError("wrong frozen checkpoint")
    for key,v in base.state_dict().items():
        if not key.startswith("phones.") and not torch.equal(v,trained.state_dict()[key]):
            raise ValueError("parent mismatch")
    # The nine-channel version changes the denominator for both words.
    with torch.no_grad():
        for layer,new,phone in zip(base.words.parameters(),trained.phones.parameters(),base.phones.parameters()):
            if args.dual:
                new[:6].copy_(phone)
                new[7].copy_(torch.lerp(layer[2],new[7],.25))
            else:
                layer[1].lerp_(new[6],.25)
    graph = lower(torch,trained if args.dual else base)
    if not args.dry_run:
        root = args.root/("dual" if args.dual else "compat")
        root.mkdir()
        with (root/"word31.onnx").open("xb") as f:
            f.write(graph)


if __name__=="__main__":
    main()
