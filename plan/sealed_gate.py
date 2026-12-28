#!/usr/bin/env python3
"""One-shot gate for the SEALED evaluation split.

"SEALED is used once" is enforced here rather than left as prose: a gate can
only be consumed after arming it with a manifest digest, and a consumed gate
cannot be re-armed or consumed a second time. Commit the state file alongside
the final report so git history is the audit trail.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "plan" / "sealed-use.json"

SCHEMA = "kws-sealed-use-v1"
CHECK_SCHEMA = "kws-sealed-gate-check-v1"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def identity(path) -> dict:
    data = pathlib.Path(path).read_bytes()
    return {
        "path": pathlib.Path(path).as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def load_state(state_path=DEFAULT_STATE) -> dict | None:
    path = pathlib.Path(state_path)
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema") != SCHEMA:
        raise ValueError(f"unexpected sealed state schema: {state.get('schema')}")
    return state


def write_state(state: dict, state_path=DEFAULT_STATE) -> None:
    path = pathlib.Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def init(manifest, operator=None, state_path=DEFAULT_STATE) -> dict:
    manifest_id = identity(manifest)
    state = load_state(state_path)
    if state is not None:
        if state.get("status") != "ARMED":
            raise ValueError("sealed gate already consumed; re-arming is forbidden")
        if state["manifest"]["sha256"] != manifest_id["sha256"]:
            raise ValueError("sealed manifest changed after arming")
        return state
    state = {
        "schema": SCHEMA,
        "status": "ARMED",
        "manifest": manifest_id,
        "operator": operator,
        "armed_at": _utc_now(),
        "history": [],
    }
    write_state(state, state_path)
    return state


def check(manifest=None, state_path=DEFAULT_STATE) -> dict:
    state = load_state(state_path)
    errors: list[str] = []
    if state is None:
        status = "NOT_ARMED"
        errors.append("sealed gate is not armed")
    else:
        status = state.get("status")
        if status != "ARMED":
            errors.append(f"sealed gate status is {status}, not ARMED")
        if manifest is not None and status == "ARMED":
            if identity(manifest)["sha256"] != state["manifest"]["sha256"]:
                errors.append("manifest digest differs from armed manifest")
    return {
        "schema": CHECK_SCHEMA,
        "ok": not errors,
        "status": status,
        "errors": errors,
    }


def consume(report, commit=None, state_path=DEFAULT_STATE) -> dict:
    result = check(state_path=state_path)
    if not result["ok"]:
        raise ValueError("cannot consume sealed gate: " + "; ".join(result["errors"]))
    state = load_state(state_path)
    state["status"] = "CONSUMED"
    state["history"].append({
        "report": identity(report),
        "commit": commit,
        "consumed_at": _utc_now(),
    })
    write_state(state, state_path)
    return state


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init")
    p.add_argument("--manifest", required=True)
    p.add_argument("--operator")

    p = sub.add_parser("check")
    p.add_argument("--manifest")

    p = sub.add_parser("consume")
    p.add_argument("--report", required=True)
    p.add_argument("--commit")

    sub.add_parser("status")

    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            result = init(args.manifest, args.operator, args.state)
        elif args.command == "check":
            result = check(args.manifest, args.state)
        elif args.command == "consume":
            result = consume(args.report, args.commit, args.state)
        else:
            result = load_state(args.state) or {"status": "NOT_ARMED"}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"sealed-gate error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.command == "check" and not result["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
