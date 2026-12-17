"""Compare PCR02 AI_WS callbacks within an explicit common board-clock window."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from tools.codex_assets.iford_events import compare


WORDS = (("小窝小窝", "你好小窝"), ("xiao3wo1xiao3wo1", "ni2hao2xiao3wo1"))
MARKER = "[AI_WS] Wakeup detected: "


def callbacks(lines, engine, start, end):
    """Keep application callbacks only. Never count threshold prints as wakes."""
    if end <= start or engine not in ("kws", "qivw"):
        raise ValueError("invalid window or engine")
    events = []
    for line in lines:
        prefix, marker, payload = line.partition(MARKER)
        if not marker:
            continue
        timestamp = datetime.strptime(prefix.split("]", 1)[0], "[%Y-%m-%d %H:%M:%S.%f")
        if not start <= timestamp < end:
            continue
        obj = json.loads(payload)
        if engine == "kws":
            if obj.get("engine") != "kws":
                raise ValueError("expected KWS callback")
            row, = obj["rlt"]
            slot = row["slot"]
        else:
            if obj.get("sst") != "wakeup":
                raise ValueError("expected QIVW callback")
            row, slot = obj, obj["id"]
        if type(slot) is not int or slot not in (0, 1) or row["keyword"] != WORDS[engine == "qivw"][slot]:
            raise ValueError("unknown word or inconsistent slot")
        delta = timestamp - start
        events.append([(delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000, slot])
    return sorted(events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kws", "qivw"):
        p.add_argument("--" + key, type=Path, required=True, help="AI_WS callback lines")
    for key in ("start", "end"):
        p.add_argument("--" + key, type=datetime.fromisoformat, required=True,
                       help="local time YYYY-MM-DDTHH:MM:SS, start inclusive, end exclusive")
    p.add_argument("--tolerance-ms", type=int, default=1000)
    p.add_argument("--events", action="store_true", help="relative timestamps for iford_events")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    events = {}
    for key in ("kws", "qivw"):
        with getattr(args, key).open(encoding="utf-8") as lines:
            events[key] = callbacks(lines, key, args.start, args.end)
    result = compare(events, args.tolerance_ms)
    print("valid" if args.dry_run else json.dumps(events if args.events else result, ensure_ascii=False))


if __name__ == "__main__":
    main()
