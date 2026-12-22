# Crossed prefix/tail objective: research preflight, default not bound

A paired prefix and tail contrast should not be replaced by one averaged
target-versus-negative margin. On a *qualified* quartet [HT,ST,HN,SN],
where H=Hey, S=Say, T=target tail, N=near tail, the scorer applies separate
hinges to HT-ST, HT-HN, and HT-SN. The interaction is a diagnostic, not
a required positive term. Only the same candidate's CTC target is scored
on each row. This is a training-only candidate objective, not a runtime rule
or a calibrated event score.

The metadata preflight requires the existing independently verified
candidate-specific TRAIN/DEV snapshot, a trusted external registration
digest, separate per-row two-reviewer whole-word evidence pinned by that
registration, unique PCM, same source component and speaker within each quartet,
and no TRAIN/DEV ancestry overlap. It cannot authenticate reviewers by itself.
It does not open PCM, audio, weights, sealed evaluation or launch an optimizer.
It rejects the disabled registration before touching the snapshot metadata.
Intended TTS phone strings, synthetic labels alone, and a producer's own
self-derived registration digest do not constitute this independent review.

The existing G3 registration has no crossed Say cells and is NOT_BOUND.
Do not enable or modify it through this module. A new, prospectively reviewed
source/admission registration would have to qualify the actual entire audio
for all four cells, then bind distinct Mero and Vosen candidate snapshots.
This patch supplies **no** real reviewed registration, no data, and no training
entry point.

For a prospective paired baseline / auxiliary comparison, the metadata
schedule freezes 96 logical quartet updates and 384 row presentations per
candidate, six TRAIN groups round-robin, at least two reviewed quartets per
TRAIN and DEV group, each selected registered TRAIN quartet exposed at all three
gains (two to five quartets per TRAIN group under 16 visits), equal gain
within each quartet and identical schedule digest for both arms.
Per-quartet visit index rotates gain, avoiding a global-step/modulo alias.
Record actual optimizer steps, forward calls, row presentations and valid frames
separately in the future execution receipt. This
preserves row-presentation budget, not the historical 192 positive/negative
updates. The two new arms can only be compared with each other under the
same windows, normalization on consumed TRAIN rows, augmentation, optimizer,
and independent validation. A future trainer must validate these conditions,
including equal registered effective window lengths (no alignment trimming or
padding after inspection), and to separately report full rolling events,
prefix/tail specificity, calibration/locked test and real-device measures.
No model parameters, thresholds, or deployment gates are changed here.

- contract.py: metadata registration/correspondence/split/schedule preflight.
- objective.py: numerical objective; raw CTC NLL with zero_infinity=False,
  rejects impossible alignment including adjacent repeats, never masks an
  unqualified row into a probability by zeroing infinite loss.
- registration-disabled.json: inert default contract.
- test_contract.py: constructed metadata fixtures only.
- test_objective.py: constructed CPU tensor tests only; includes exhaustive
  CTC and gradient reference, mean-margin shortcuts, and invalid alignments.

- paired_loss.py: paired primary G3 loss and optional auxiliary objective on
  the same logits; no actual qualified speech data or export path.
- test_paired_loss.py: five independent fixture tests for value/gradient parity.
- budget_fixture.py: full matched 96-step per-arm random-feature fixture,
  using the exact existing FSMN builder; no acoustic performance claim.

The existing V7 workflow remains byte-identical to its retained source pin.
The existing source-only training test suite invokes test_contract.py with
its interpreter mode preserved. The existing CPU numerical suite runs the
two mathematical test files and the full-budget fixture in child processes.
All generated output goes into a temporary directory.
Tests are not evidence that a real qualified source was obtained, that the
objective improves speech or that a product model is ready.
