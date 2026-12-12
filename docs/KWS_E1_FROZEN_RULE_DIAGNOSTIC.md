# E1 frozen evidence-rule diagnostic (CPU-only)

This tool decomposes the existing E1 acoustic-rule decision from an already-saved
phoneme-observer `logits.f32`. It does not execute TTS, ASR, a neural model,
training, calibration, or source qualification.

## Why it exists

The E1-A repair1 report retained 84/84 rows as `UNKNOWN`. Its post-hoc
summary found that sequence-score and competitor-margin checks often passed,
while every row failed at least one greedy phone-run posterior or run-length
check. This tool makes those existing gate outcomes inspectable per saved input
without changing the frozen classifier or its thresholds.

A greedy CTC run length is a property of the encoder's argmax path. It is not a
measurement of physical phoneme duration. In particular, a one-frame run must
not be interpreted as proof that the spoken phone was physically short.

## Run against private saved evidence

From the repository root, provide absolute paths and the exact saved-logit SHA:

```sh
python3 tools/kws_e1_frozen_rule_diagnostic.py \
  --logits /private/e1/row/logits.f32 \
  --logits-sha256 EXACT_SAVED_LOGITS_SHA256 \
  --rules-sha256 EXACT_FROZEN_RULES_SHA256 \
  --frames EXACT_FRAME_COUNT \
  --vocab /private/e1/vocab.json \
  --rules /private/e1/ACOUSTIC_RULES.json \
  --condition-id MERO \
  --output /private/e1/diagnostics/row.json
```

When analyzing a corpus row, pass its frozen `condition_id` as
`--condition-id`. This asks the offline diagnostic to compute the requested
sequence's exact CTC mass and conditional alignment occupancy even when the
greedy path is blank or decodes to another sequence. The condition is generation
metadata, not proof that the produced audio actually contains that pronunciation.
These requested-target metrics never change the original classifier decision.

This accepts all 12 registered E1 conditions, including `OPEN_HEY`, `OPEN_PLAIN`,
`HEY`, and `PARTIAL`. If a condition has multiple registered open-phone variants,
each variant is reported separately; scalar summary fields are omitted rather than
silently selecting the best variant.
A registered target that has no legal path in the observer vocabulary is retained with
`alignment_status=no_legal_ctc_alignment`; it does not abort the rest of the row.

The output is created exclusively; an existing output path is rejected. The
tool checks the raw logits hash, exact frozen-rules hash, byte geometry,
vocabulary hash, frozen rule schema, and evaluator source pins before reporting
the five original gates.
It recomputes the original classifier and fails if its decision differs.

For a registered target sequence, the diagnostic also computes forward-backward
CTC state occupancy over every legal alignment of that exact sequence. It
reports expected token-state frames and blank frames conditional on the target
sequence, and verifies that their sum equals the input frame count. This can
show whether a one-frame greedy argmax run hides probability mass in alternative
valid alignments. The result is explicitly **not physical phoneme duration**,
not a new label, and not a substitute for the frozen minimum-run gate.

## Output and limits

- `diagnostic_only=true` and `decision_preserved=true` are mandatory.
- Gate failures are explanatory diagnostics, not new labels.
- `UNKNOWN` remains `UNKNOWN`; the encoder contributes one evidence source.
- The tool never searches thresholds, changes phone mappings, or promotes a row.
- `source_qualification`, `training_authority`, and
  `promotion_allowed` remain false.

The forward-backward implementation is independently cross-checked against
brute-force enumeration of every CTC path on a small fixed vocabulary. Additional
tests verify equality with the repository's exact-sequence mass, frame-mass
conservation, and a case where expected token occupancy exceeds the greedy
argmax run width. These are mathematical/software controls, not speech-quality
evidence.

Constructed-logit CI tests verify software behavior only. They are not acoustic
evidence and cannot change the status of the 84 E1-A rows. The original
`source_evidence.py` and its frozen rules remain unmodified.
