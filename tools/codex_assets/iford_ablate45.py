"""Replay field-motivated score floors against the frozen Gate45 development cache."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.codex_assets import iford_replay45 as replay


def sweep(root):
    reference = json.loads((root/"selected.json").read_text())
    nets = [json.loads((root/f).read_text()) for f in ("control.json", "continuous/seed2.json")]
    for suite in ("repeat", "speech", "transfer", "playback", "mixed"):
        cache = json.loads((replay.BASE/f"s02{suite}.json").read_text())["results"]
        for name, src in cache.items():
            with np.load(root/f"{name}.npz") as d:
                if str(d["pcm"]) != src["pcm"]:
                    raise ValueError("input mismatch")
                base, rescue = [dict(json.loads(str(d[key]))) for key in ("fixed", "rescue")]
                spans, names = [json.loads(str(d[key])) for key in ("spans", "names")]
                q, h, t, seq = [d[key] for key in ("q", "h", "t", "seq")]
                stream = replay.proposals(t, np.sqrt(seq*d["word"]), (.60, .70))
                short, word = [replay.temporal.predict(net, q, h) for net in nets]
                extra = replay.proposals(t, np.sqrt(d["peaks"]*short), .70)
                extra.update(replay.proposals(t, word, .999))
                extra.update(replay.proposals(t, seq, .70))
                extra.update(rescue)
            requests = src["runs"]["gate42"]["requests"]
            soft = {b: src["scores"][str(b)][1] for b in requests
                    if not max(src["scores"][str(b)][0])}
            for kind, limits in (("base", (1, 1)), ("seq", (.45, .16)),
                                 ("soft", (.21, .33)), ("soft", (.75, .49)),
                                 ("seq", (.45, .70))):
                proposals = {}
                if kind == "seq":
                    proposals = replay.proposals(t, seq, limits)
                elif kind == "soft" and soft:
                    proposals = replay.proposals(list(soft), np.asarray(list(soft.values())), limits)
                proposals.update(extra)
                events = replay.old.combine(base, stream, proposals)
                row = replay.metrics(events, spans, names)
                if kind == "base" and row != reference[name]:
                    raise ValueError(("baseline drift", name))
                print(name, kind, limits, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="all evaluations are read-only")
    sweep(parser.parse_args().root)
