"""Independent, allocation-bounded CTC score reference; no calibrated defaults.

This version leaves historical greedy decoding and bindings unchanged. The
all-blank reference and incomplete-prefix reference are not general speech
filler models. Scores only become working points after separate calibration.
"""
from __future__ import annotations

import math
import struct

DECODER = "ctc-sequence-score-v1"
POINT_SCHEMA = "english-kws-v7-frozen-working-point-v2"
FIELDS = ("decoder", "min_window_frames", "max_window_frames", "cooldown_samples",
          "score_threshold", "min_complete_margin")
MAX_WINDOW = 256
HOP = 160
UINT64_MAX = (1 << 64) - 1


def point_parameters(point):
    if not isinstance(point, dict) or set(point) != set(FIELDS) or point["decoder"] != DECODER:
        raise ValueError("invalid scored decoder fields or identity")
    low, high, cooldown = (point[k] for k in FIELDS[1:4])
    if (type(low) is not int or type(high) is not int or not 3 <= low <= high <= MAX_WINDOW
            or type(cooldown) is not int or not 0 <= cooldown <= UINT64_MAX // 2):
        raise ValueError("invalid scored decoder window or cooldown")
    for name in FIELDS[4:]:
        x = point[name]
        if type(x) not in (int, float) or not math.isfinite(x):
            raise ValueError("nonfinite scored decoder threshold")
    if point["min_complete_margin"] < 0:
        raise ValueError("completion must dominate the incomplete-prefix reference")
    return tuple(point[k] for k in FIELDS)


def parameters_from_working_point(point):
    result = {k: point[k] for k in FIELDS}
    point_parameters(result)
    return result


def log_add(left, right):
    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    return max(left, right) + math.log1p(math.exp(-abs(left - right)))


class Decoder:
    def __init__(self, point, keyword_id=1):
        point_parameters(point)
        if type(keyword_id) is not int or keyword_id not in (1, 2):
            raise ValueError("candidate keyword identity")
        self.point = dict(point)
        self.keyword_id = keyword_id
        self.event_count = 0
        self.reset()

    def reset(self):
        self.windows = []
        self.last_sample = None
        self.after_discontinuity = False
        self.next_allowed = 0

    def discontinuity(self, next_sample):
        if (type(next_sample) is not int or not 0 <= next_sample <= UINT64_MAX
                or self.last_sample is not None and next_sample <= self.last_sample):
            raise ValueError("nonmonotone discontinuity")
        self.windows = []
        self.last_sample = next_sample
        self.after_discontinuity = True
        self.next_allowed = 0

    def push(self, logits, clock):
        if (type(clock) is not int or not 0 <= clock <= UINT64_MAX
                or self.last_sample is not None and
                (clock <= self.last_sample or not self.after_discontinuity and clock - self.last_sample != HOP)):
            raise ValueError("invalid frame clock; declare discontinuities")
        if len(logits) != 4 or not all(type(x) in (int, float) and math.isfinite(x) for x in logits):
            raise ValueError("four finite frame logits required")
        # The native ABI takes float32; reject overflow before committing state.
        values = struct.unpack("<4f", struct.pack("<4f", *logits))
        if not all(math.isfinite(x) for x in values):
            raise ValueError("logits outside float32")
        relative = [x - values[0] for x in values]
        result = dict(detected=0, keyword_id=0, available_after_sample=clock, score_available=0,
                      window_frames=0, window_first_frame_sample=0, score=0.0, complete_margin=0.0)
        self.last_sample = clock
        self.after_discontinuity = False
        if clock < self.next_allowed:
            self.windows = []
            return result
        next_windows = [[0.0, relative[1], *([-math.inf] * 5)]]
        for previous in self.windows[:self.point["max_window_frames"] - 1]:
            current = []
            for j, label in enumerate((0, 1, 0, 2, 0, 3, 0)):
                total = previous[j]
                if j:
                    total = log_add(total, previous[j - 1])
                if j in (3, 5):
                    total = log_add(total, previous[j - 2])
                current.append(total + relative[label])
            next_windows.append(current)
        self.windows = next_windows
        for n, path in enumerate(self.windows, 1):
            if n < self.point["min_window_frames"]:
                continue
            full = log_add(path[5], path[6])
            partial = path[0]
            for value in path[1:5]:
                partial = log_add(partial, value)
            margin = full - partial
            if margin < self.point["min_complete_margin"]:
                continue
            score = full / n
            if not result["score_available"] or score > result["score"]:
                result.update(score_available=1, score=score, complete_margin=margin, window_frames=n,
                              window_first_frame_sample=clock - (n - 1) * HOP)
        if result["score_available"] and result["score"] >= self.point["score_threshold"]:
            result.update(detected=1, keyword_id=self.keyword_id)
            self.windows = []
            self.next_allowed = min(UINT64_MAX, clock + self.point["cooldown_samples"])
            self.event_count = min(UINT64_MAX, self.event_count + 1)
        return result
