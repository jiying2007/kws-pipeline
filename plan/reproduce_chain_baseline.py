#!/usr/bin/env python3
"""Reproduce an IFORD chain baseline on the unified harness.

  python3 plan/reproduce_chain_baseline.py \
      --ref-dir build/iford-gate49 \
      --report-template build/iford-gate56/chain-{suite}-calibrated.json \
      --variant old_cal --out-dir build/baseline-56 --target-far 0.10

Exports frozen slots, converts every suite's chain events, cross-checks the
per-suite IFORD metrics, and writes baseline-reproduction.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for folder in ("eval", "plan"):
    path = ROOT / folder
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import iford_chain_adapter as ca  # noqa: E402
import iteration_report as ir  # noqa: E402
import score_events as se  # noqa: E402
import extract_iford_spans as spans_tool  # noqa: E402


def iford_style_counts(events: list, spans: list[list]) -> dict:
    hits = {1: 0, 2: 0}
    negative_events = 0
    wrong_or_multiple = 0
    for _start, _end, label, _pcm in spans:
        words = [int(word) for block, word in events
                 if _start <= int(block) < _end]
        if label > 0:
            if words == [label]:
                hits[int(label)] = hits.get(int(label), 0) + 1
            elif words:
                wrong_or_multiple += 1
        else:
            negative_events += len(words)
    return {
        "hits_1": hits.get(1, 0),
        "hits_2": hits.get(2, 0),
        "negative_events": negative_events,
        "wrong_or_multiple": wrong_or_multiple,
    }


def event_confidences(npz_path: pathlib.Path, events: list,
                      expected_pcm: str | None = None) -> list[float]:
    """Two-frame primary-stage softmax score for each event (IFORD candidates())."""
    import numpy as np

    with np.load(npz_path, allow_pickle=True) as src:
        z = np.asarray(src["z"], dtype=np.float64)
        pcm = str(src["pcm"])
    if expected_pcm is not None and pcm != expected_pcm:
        raise ValueError(f"{npz_path}: PCM drift vs frozen slot table")
    highest_block = max((int(item[0]) for item in events), default=-1)
    if z.ndim != 2 or z.shape[1] < 3 or 2 * highest_block + 1 >= z.shape[0]:
        raise ValueError(f"{npz_path}: logits shape {z.shape} cannot cover events")
    logits = z[:, :3] - z[:, :3].max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    scores: list[float] = []
    for item in events:
        block, word = int(item[0]), int(item[1])
        scores.append(
            float(min(probs[2 * block, word], probs[2 * block + 1, word]))
            if word in (1, 2) else 0.0
        )
    return scores


def reproduce(ref_dir: pathlib.Path, report_template: str, variant: str,
              out_dir: pathlib.Path, target_far: float = 0.10,
              suites: tuple[str, ...] = spans_tool.SUITES,
              pre_ms: float = 150.0, post_ms: float = 500.0,
              logits_template: str | None = None,
              logits_variant: str | None = None) -> dict:
    out_dir = pathlib.Path(out_dir)
    span_data = spans_tool.extract_all(pathlib.Path(ref_dir), out_dir / "spans",
                                       suites)
    refs_all: list[dict] = []
    dets_all: list[dict] = []
    cross_check: dict = {}
    for suite in suites:
        report_path = pathlib.Path(report_template.format(suite=suite))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        node = report
        if variant not in node and suite in node and isinstance(node[suite], dict):
            node = node[suite]
        events = ca.select_events(node, variant=variant)
        spans = span_data[suite]["slots"]
        actual = iford_style_counts(events, spans)
        declared = list(node[variant]["metrics"][:4]) if variant in node else None
        expected = {
            "hits_1": declared[0] if declared else None,
            "hits_2": declared[1] if declared else None,
            "negative_events": declared[2] if declared else None,
            "wrong_or_multiple": declared[3] if declared else None,
        }
        if any(value is not None and value != actual[key]
               for key, value in expected.items()):
            raise ValueError(
                f"{suite}: IFORD report metrics {expected} != converted {actual}"
            )
        scores = None
        if logits_template is not None:
            logits_path = pathlib.Path(
                logits_template.format(suite=suite,
                                       variant=logits_variant or variant)
            )
            scores = event_confidences(logits_path, events,
                                       span_data[suite].get("pcm"))
        refs, dets, meta = ca.convert_events(
            events, spans, suite=suite, prefix="baseline", confidences=scores
        )
        ca.write_outputs(out_dir / suite, refs, dets, meta)
        refs_all.extend(refs)
        dets_all.extend(dets)
        cross_check[suite] = {
            "report": str(report_path),
            "variant": variant,
            "events": len(events),
            "iford_metrics": actual,
            "harness_expected": len([row for row in refs if row["expected"]]),
            "harness_detections": len(dets),
            "confidence_source": meta["confidence_source"],
            "logits": str(logits_template.format(
                suite=suite, variant=logits_variant or variant
            )) if logits_template is not None else None,
        }

    se.write_jsonl(out_dir / "references.jsonl", refs_all)
    se.write_jsonl(out_dir / "detections.jsonl", dets_all)
    summary, _, _ = ir._evaluate(refs_all, dets_all, pre_ms, post_ms)
    result = {
        "schema": "kws-baseline-reproduction-v1",
        "kind": "iford-chain",
        "variant": variant,
        "report_template": report_template,
        "reference_dir": str(ref_dir),
        "target_far_per_hour": target_far,
        "cross_check": cross_check,
        "summary": summary,
        "selected": {
            "threshold": 1.0,
            "worst_keyword_frr": summary["worst_keyword_frr"],
            "negative_far_per_hour": summary["negative_recording_far_per_hour"],
        },
        "limitations": [
            ("confidences from frozen primary-stage two-frame softmax; "
             "second-stage verifier scores unavailable")
            if logits_template is not None else
            "chain replay stores no per-event confidence: single operating point, no threshold curve",
            "chain replay stores no word-end timing: latency_ms is not meaningful",
            "chain replay is host reconstruction, not real-time board CPU/RSS evidence",
            "development suites were reused for tuning; FAR/hour uses compressed replay exposure",
        ],
    }
    (out_dir / "baseline-reproduction.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", required=True)
    parser.add_argument("--report-template", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-far", type=float, default=0.10)
    parser.add_argument("--suites", default=",".join(spans_tool.SUITES))
    parser.add_argument("--logits-template", default=None,
                        help="optional npz template, e.g. gate56/{variant}-{suite}.npz")
    parser.add_argument("--logits-variant", default=None,
                        help="override the variant used in --logits-template")
    args = parser.parse_args(argv)
    suites = tuple(item.strip() for item in args.suites.split(",") if item.strip())
    result = reproduce(pathlib.Path(args.ref_dir), args.report_template,
                       args.variant, pathlib.Path(args.out_dir),
                       args.target_far, suites,
                       logits_template=args.logits_template,
                       logits_variant=args.logits_variant)
    summary = result["summary"]
    print(json.dumps({
        "variant": result["variant"],
        "slots": summary["slices"].get("scenario", {}),
        "expected": summary["expected"],
        "matched": summary["matched"],
        "false_rejects": summary["false_rejects"],
        "false_accepts": summary["false_accepts"],
        "frr": summary["frr"],
        "worst_keyword_frr": summary["worst_keyword_frr"],
        "negative_far_per_hour": summary["negative_recording_far_per_hour"],
        "negative_far_upper95_per_hour":
            summary["negative_recording_far_upper_95_per_hour"],
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
