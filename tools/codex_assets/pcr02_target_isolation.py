"""Verify target PCM and original-source isolation between fit and evaluation streams."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .pcr02_field_pair import stream_targets
from .pcr02_operating_point import digest
from .pcr02_qivw_pair import unique_keys


def load_manifest(path):
    raw = path.read_bytes()
    document = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(document, dict):
        raise ValueError("manifest requires a JSON object")
    rows = document.get("records", document.get("rows"))
    if not isinstance(rows, dict) or not rows:
        raise ValueError("manifest requires a nonempty records or rows object")
    normalized = {}
    for name, row in rows.items():
        audio = Path(row["external_pcm"])
        if not audio.is_absolute():
            audio = path.parent / audio
        normalized[name] = dict(row, external_pcm=audio)
    return normalized, sha256(raw).hexdigest()


def audit(training, evaluation, provenance):
    """Hash every labeled target and its same-clock PCM ancestors."""
    by_pcm = {}
    for rows in (training, evaluation, provenance):
        for name, row in rows.items():
            pcm = digest(row["pcm_sha256"], "PCM")
            prior = by_pcm.setdefault(pcm, row)
            keys = ("samples", "targets", "source_pcm_sha256")
            if any(prior.get(key) != row.get(key) for key in keys):
                raise ValueError(f"ambiguous target mapping for {name}")

    @lru_cache(maxsize=None)
    def target_hashes(pcm):
        row = by_pcm[pcm]
        samples = row["samples"]
        if type(samples) is not int or samples <= 0:
            raise ValueError("invalid PCM sample count")
        targets = () if row["targets"] == [] else stream_targets(row["targets"], samples)
        audio = Path(row["external_pcm"]).read_bytes()
        if len(audio) != 2 * samples or sha256(audio).hexdigest() != pcm:
            raise ValueError("PCM content or sample count differs from manifest")
        return tuple(sha256(audio[2 * start:2 * end]).hexdigest() for _, start, end in targets)

    @lru_cache(maxsize=None)
    def source_chain(pcm):
        chain = [pcm]
        current = by_pcm[pcm]
        while current.get("source_pcm_sha256") is not None:
            parent = digest(current["source_pcm_sha256"], "source PCM")
            if parent in chain or parent not in by_pcm:
                raise ValueError("cyclic or missing original PCM provenance")
            origin = by_pcm[parent]
            if origin["targets"] != current["targets"] or origin["samples"] != current["samples"]:
                raise ValueError("original PCM provenance changes target boundaries")
            chain.append(parent)
            current = origin
        return tuple(chain)

    def measure(rows):
        identities = defaultdict(set)
        appearances = Counter()
        streams = set()
        for name, row in rows.items():
            pcm = row["pcm_sha256"]
            chain = source_chain(pcm)
            streams.update(chain)
            locations = zip(*(target_hashes(value) for value in chain))
            for index, hashes in enumerate(locations):
                appearances[row["targets"][index][0]] += 1
                for value in hashes:
                    identities[value].add((name, index))
        if not appearances:
            raise ValueError("both manifests require positive target labels")
        return identities, appearances, streams

    train_index, train_counts, train_streams = measure(training)
    eval_index, eval_counts, eval_streams = measure(evaluation)
    cross_stream = sorted(train_streams & eval_streams)
    overlap = sorted(train_index.keys() & eval_index.keys())
    train_hits = {location for value in overlap for location in train_index[value]}
    eval_hits = {location for value in overlap for location in eval_index[value]}
    return dict(schema="kws-pcr02-target-isolation-v1", valid=not (cross_stream or overlap),
                target_counts=dict(train=train_counts, evaluation=eval_counts),
                overlapping_source_streams=len(cross_stream), overlapping_target_identities=len(overlap),
                overlapping_targets=dict(train=len(train_hits), evaluation=len(eval_hits)),
                affected_streams=dict(train=sorted({n for n, _ in train_hits}), evaluation=sorted({n for n, _ in eval_hits})))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="fit manifest with raw PCM paths and sample bounds")
    parser.add_argument("--train-group", action="append", help="include only rows in a named fit group")
    parser.add_argument("--evaluation", type=Path, required=True, help="evaluation manifest with the same format")
    args = parser.parse_args(argv)
    try:
        training, train_hash = load_manifest(args.train)
        evaluation, eval_hash = load_manifest(args.evaluation)
        selected = {name: row for name, row in training.items()
                    if not args.train_group or row.get("group") in args.train_group}
        report = audit(selected, evaluation, training)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    report.update(train_manifest_sha256=train_hash, evaluation_manifest_sha256=eval_hash,
                  train_groups=args.train_group or [])
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
