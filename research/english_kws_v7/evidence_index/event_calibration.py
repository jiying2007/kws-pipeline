"""Development-only threshold selection with separately bounded challenge groups.

The input consists of frozen causal score sequences, not ground-truth labels.
This utility is intentionally independent of the V3 qualification evaluator:
intent-only development scores, synthetic exposure and clip hits cannot prove
acoustic truth, latency, or natural continuous false-alarm rate.
"""
from collections import Counter, defaultdict
import math


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _validate(scores, clocks):
    _need(len(scores) == len(clocks) and len(scores) > 0, 'empty or mismatched trace')
    _need(all(math.isfinite(v) or v == -math.inf for v in scores), 'invalid score')
    _need(all(type(t) is int and t >= 0 for t in clocks), 'invalid sample clock')
    _need(all(a < b for a, b in zip(clocks, clocks[1:])), 'nonincreasing sample clock')


def replay(scores, clocks, threshold, low_frames, cooldown_samples):
    """First rising crossing, consecutive-low rearm, including cooldown suppression."""
    _validate(scores, clocks)
    _need(math.isfinite(threshold), 'nonfinite threshold')
    _need(type(low_frames) is int and low_frames > 0 and type(cooldown_samples) is int
          and cooldown_samples >= 0, 'invalid event policy')
    armed, low, last, hits = True, 0, None, []
    for score, clock in zip(scores, clocks):
        if score >= threshold:
            low = 0
            if armed:
                armed = False
                if last is None or clock - last >= cooldown_samples:
                    hits.append(clock)
                    last = clock
        else:
            low = min(low_frames, low + 1)
            if low == low_frames:
                armed = True
    return hits


def calibrate(dev, group_budgets):
    """Maximize positive clip hits, then highest cutoff retaining those hits.

    Each item is (unique_key, group, scores, sample_clocks). The group "positive"
    contains intended positives; every other group must register a rational
    clip budget (numerator, denominator). Background may use (0, 1).
    The first crossing always emits from an armed fresh trace, so the peak
    bound exactly constrains *affected traces*, not the number of callbacks.
    Return an explicit unestimable status if there are no finite constraints.
    """
    _need('positive' not in group_budgets and bool(group_budgets), 'bad budget groups')
    _need(all(type(n) is int and type(d) is int and 0 <= n < d for n,d in group_budgets.values()), 'bad rational budget')
    grouped, keys = defaultdict(list), set()
    for key, group, scores, clocks in dev:
        _need(isinstance(key,str) and key and key not in keys, 'duplicate key')
        _need(group == 'positive' or group in group_budgets, 'unregistered group')
        keys.add(key)
        _validate(scores, clocks)
        grouped[group].append(max(scores))
    _need(set(grouped) == set(group_budgets) | {'positive'}, 'missing group')
    bounds, finite = {}, []
    for g, (n,d) in group_budgets.items():
        a = sorted(grouped[g], reverse=True)
        budget = len(a)*n//d
        critical = a[budget]
        bounds[g] = {'traces':len(a),'allowed_affected':budget,'critical_peak':critical if math.isfinite(critical) else None}
        if math.isfinite(critical):
            finite.append(critical)
    if not finite:
        positives=[v for v in grouped['positive'] if math.isfinite(v)]
        if not positives:
            return {'status':'UNESTIMABLE','threshold':None,'positive_hits':0,'bounds':bounds}
        return {'status':'FINITE','threshold':min(positives),'positive_hits':len(positives),'bounds':bounds}
    cutoff = math.nextafter(max(finite), math.inf)
    _need(math.isfinite(cutoff),'no representable finite cutoff')
    retained = [v for v in grouped['positive'] if v >= cutoff]
    if retained:
        cutoff = min(retained)
    return {'status':'FINITE','threshold':cutoff,'positive_hits':len(retained),'bounds':bounds}
