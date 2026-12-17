"""Compare primary-only candidates on identical PCM, without the verifier."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path

from tools.codex_assets import iford_replay45 as r
from tools.codex_assets.iford_word_budget import candidates, replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.dry_run and not a.output:
        p.error("need output")
    nets = {name:r.old.npu_ptq.session(path.read_bytes()) for name,path in
            (("previous",r.GRAPH.with_name("word31.onnx")),("candidate",a.model))}
    result = {}
    for suite in ("repeat","mixed","speech","transfer","playback"):
        if suite in ("speech","transfer"):
            with ProcessPoolExecutor(1,mp_context=get_context("spawn")) as worker:
                batch = worker.submit(r.old.load_suite,suite).result(timeout=120)
        else:
            batch = r.old.inputs(suite)
        for name,raw,spans,names in batch:
            with r.np.load(r.ROOT/f"build/iford-gate45/{name}.npz") as cache:
                if r.sha256(raw).hexdigest()!=str(cache["pcm"]):
                    raise ValueError("input changed")
            result[name] = {}
            for key,net in nets.items():
                pairs = candidates(r.old.primary(net,raw)[0])
                result[name][key] = {str(limits):r.metrics(replay(pairs,limits),spans,names)
                                     for limits in ((40,40),(50,70))}
            print(name,result[name],flush=True)
    if not a.dry_run:
        with a.output.open("x") as f:
            json.dump(result,f)


if __name__=="__main__":
    main()
