"""Frozen research greedy phone decoder, independent of legacy CTC scores.

All argmax nonblank runs enter the sequence, including low-margin intrusions.
Run peak margins gate the complete candidate sequence; they never delete phones.
"""
from __future__ import annotations

import math
from .format import CLASSES, need

IDENTITY = "weak-phone-greedy-run-peak-v1"
MARGIN = 1.0
MAX_SPAN_FRAMES = 160
COOLDOWN_SAMPLES = 16000
TARGET_PHONES = {1: ("h", "eɪ", "v", "oʊ", "s", "ə", "n"),
                 2: ("h", "eɪ", "m", "ɛ", "ɹ", "oʊ")}


class GreedyPhoneDecoder:
    def __init__(self, candidate_id, units):
        need(type(candidate_id) is int and candidate_id in (1, 2), "EXPLICIT_CANDIDATE_LISTENER")
        need(isinstance(units, list) and len(units) == len(set(units)) == CLASSES
             and units[0] == "_CTC_BLANK_", "FROZEN_FULL_PHONE_VOCABULARY")
        self.candidate_id = candidate_id
        self.target = tuple(units.index(token) for token in TARGET_PHONES[candidate_id])
        self.reset()

    def reset(self, next_sample=0):
        need(type(next_sample) is int and 0 <= next_sample < 2**64, "VALID_NEW_SEGMENT_SAMPLE_ORIGIN")
        self.segment_start = next_sample
        self.next_frame = 0
        self.previous_argmax = None
        self.runs = []
        self.last_event_sample = None
        self.last_available_sample = None
        self.events = self.suppressed = 0

    def discontinuity(self, next_sample):
        need(self.last_available_sample is not None and type(next_sample) is int
             and next_sample > self.last_available_sample, "EXPLICIT_FORWARD_DISCONTINUITY")
        self.reset(next_sample)

    def accept(self, logits, frame_index, available_after_sample):
        need(type(frame_index) is int and frame_index == self.next_frame, "STRICT_CONTIGUOUS_FRAME_CLOCK")
        expected = self.segment_start + 512 + 160 * frame_index
        need(type(available_after_sample) is int and available_after_sample == expected
             and expected < 2**64, "EXACT_PCM_AVAILABILITY_CLOCK")
        need(len(logits) == CLASSES and all(math.isfinite(float(x)) for x in logits), "FINITE_FULL_26_LOGITS")
        ordered = sorted(range(CLASSES), key=lambda index: (-float(logits[index]), index))
        token = ordered[0]
        margin = float(logits[token]) - float(logits[ordered[1]])
        self.runs = [run for run in self.runs if frame_index - run["first_frame"] + 1 <= MAX_SPAN_FRAMES]
        current = None
        if token != 0:
            if token != self.previous_argmax:
                current = {"token": token, "first_frame": frame_index, "latest_frame": frame_index,
                           "peak_margin": margin, "match_opportunity_consumed": False}
                self.runs.append(current)
                self.runs = self.runs[-7:]
            elif self.runs and self.runs[-1]["token"] == token:
                current = self.runs[-1]
                current["latest_frame"] = frame_index
                current["peak_margin"] = max(current["peak_margin"], margin)
            # If expiry removed the entire current long run, retaining the
            # previous argmax prevents inventing a second run of the same phone.
        self.previous_argmax = token
        self.next_frame += 1
        self.last_available_sample = available_after_sample
        event = None
        suppressed = False
        tail = self.runs[-len(self.target):]
        if (current is not None and len(tail) == len(self.target)
                and tuple(run["token"] for run in tail) == self.target
                and frame_index - tail[0]["first_frame"] + 1 <= MAX_SPAN_FRAMES
                and all(run["peak_margin"] >= MARGIN for run in tail)
                and not current["match_opportunity_consumed"]):
            current["match_opportunity_consumed"] = True
            if self.last_event_sample is None or available_after_sample - self.last_event_sample >= COOLDOWN_SAMPLES:
                event = {"candidate_id": self.candidate_id, "available_after_sample": available_after_sample,
                         "trigger_frame": frame_index, "first_target_phone_frame": tail[0]["first_frame"],
                         "span_frames": frame_index - tail[0]["first_frame"] + 1,
                         "run_peak_margins": [run["peak_margin"] for run in tail]}
                self.last_event_sample = available_after_sample
                self.events += 1
            else:
                suppressed = True
                self.suppressed += 1
        return {"argmax": token, "margin": margin, "event": event, "cooldown_suppressed": suppressed}
