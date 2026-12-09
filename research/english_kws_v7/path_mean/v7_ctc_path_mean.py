"""Independent CTC path-mean score; no acoustic calibration or default point.

The path-count correction removes a combinatorial baseline only. It does not
guarantee rejection of arbitrary constant nonblank bias or keyword selectivity.
Historical decoder identities, bindings, models and protocols remain separate.
"""
from __future__ import annotations

import math
import struct

DECODER = "ctc-path-mean-score-v1"
POINT_SCHEMA = "english-kws-v7-path-mean-working-point-v1"
FIELDS = ("decoder", "min_window_frames", "max_window_frames", "cooldown_samples",
          "score_threshold", "min_complete_margin")
MAX_WINDOW = 256
HOP = 160
UINT64_MAX = (1 << 64) - 1


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def point_parameters(point):
    """Validate an explicit point; old identities cannot select this score."""
    if not isinstance(point, dict) or set(point) != set(FIELDS) or point["decoder"] != DECODER:
        raise ValueError("invalid path-mean decoder fields or identity")
    low, high, cooldown = (point[k] for k in FIELDS[1:4])
    if (type(low) is not int or type(high) is not int or not 3 <= low <= high <= MAX_WINDOW
            or type(cooldown) is not int or not 0 <= cooldown <= UINT64_MAX // 2):
        raise ValueError("invalid path-mean window or cooldown")
    if not all(_finite_number(point[name]) for name in FIELDS[4:]):
        raise ValueError("finite numeric path-mean thresholds required")
    if point["score_threshold"] <= 0:
        raise ValueError("path-mean score_threshold must be explicitly positive")
    if point["min_complete_margin"] < 0:
        raise ValueError("path-mean completion margin must be nonnegative")
    return tuple(point[k] for k in FIELDS)


def parameters_from_working_point(point):
    """Extract parameters only from the new, explicitly versioned schema."""
    if not isinstance(point, dict) or point.get("schema") != POINT_SCHEMA:
        raise ValueError("path-mean working-point schema required")
    try:
        result = {k: point[k] for k in FIELDS}
    except KeyError as error:
        raise ValueError("incomplete path-mean working point") from error
    point_parameters(result)
    return result


def path_counts(n):
    """Exact counts of CTC paths for (1,2,3), and empty/1/(1,2)."""
    if type(n) is not int or not 0 <= n <= MAX_WINDOW:
        raise ValueError("path-count length must be an integer from 0 to 256")
    return math.comb(n + 3, 6), 1 + math.comb(n + 1, 2) + math.comb(n + 2, 4)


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
        """Clear clocks/paths/cooldown while preserving cumulative events."""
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
        try:
            if len(logits) != 4 or not all(_finite_number(x) for x in logits):
                raise ValueError("four finite frame logits required")
            # Match the C ABI, and reject invalid input before changing state.
            values = struct.unpack("<4f", struct.pack("<4f", *logits))
        except (OverflowError, TypeError, struct.error) as error:
            raise ValueError("four finite float32 frame logits required") from error
        if not all(math.isfinite(x) for x in values):
            raise ValueError("logits outside finite float32")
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
            full_count, partial_count = path_counts(n)
            full_mean = full - math.log(full_count)
            partial_mean = partial - math.log(partial_count)
            margin = full_mean - partial_mean
            if margin < self.point["min_complete_margin"]:
                continue
            score = full_mean / n
            # Ascending lengths and strict improvement retain the shorter tie.
            if not result["score_available"] or score > result["score"]:
                result.update(score_available=1, score=score, complete_margin=margin, window_frames=n,
                              window_first_frame_sample=clock - (n - 1) * HOP)
        if result["score_available"] and result["score"] >= self.point["score_threshold"]:
            result.update(detected=1, keyword_id=self.keyword_id)
            self.windows = []
            self.next_allowed = min(UINT64_MAX, clock + self.point["cooldown_samples"])
            self.event_count = min(UINT64_MAX, self.event_count + 1)
        return result
