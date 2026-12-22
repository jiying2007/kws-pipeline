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

## Prospective crossed source packet / verified PCM bridge

The legacy G3 roster has no crossed Say cells and remains unchanged. The
distinct prospective packet uses an externally pinned FILES inventory,
candidate-specific PLAN and two independent open review receipts, original
WAV, generation receipt and exact reviewed 16 kHz mono PCM16 WAV for every
row. The source packet builder verifies exact file bytes, bounds, role and
speaker ancestry split, reviewer order/identity declarations and exact
full-phrase phones/stress/PCM correspondence. These checks do not authenticate
reviewers, establish consent, or certify pronunciation.

- Each candidate requires six TRAIN source groups with 2–5 complete quartets,
  exactly two DEV groups with two quartets each (16 DEV rows) and two other-wake
  controls per DEV group (4 separate cross-wake rows). No cross-wake control
  enters the optimizer. Minimum 68 distinct WAVs/candidate; matched DEV plus
  cross-wake fits the legacy 24-row evaluation cap, but the legacy evaluator
  and release are not used here. Renderer family/revision and speaker ancestry
  are distinguished; matching IDs are not independent acoustic truth.
- The deterministic new snapshot binds the existing scheduling projection and
  byte-verified source packet, qualification and disjoint immutable PCM views.
  It has explicit no optimizer/promotion authority. The existing scheduler
  runs only prospective metadata binding, never real training. Existing
  G3/CAL/LOCKED gates are neither replaced nor modified.
- Identity views are byte-recomputed. A separately registered FFmpeg profile
  may recompute an entire original WAV from sample zero with exact executable
  and version-output identity plus fixed Swr settings, no gain or dither, exact
  expected output length and trailing zero padding only. No per-chunk reset or
  trimming. Caller supplies the trusted runtime pin; packet cannot select a
  binary. Output byte agreement is mandatory. Dynamic library identity is
  represented by the version report, not an independently hashed dependency
  closure. Scope is prospective corpus normalization, not continuous ART.
- Externally reviewed final PCM without independently recomputed original-to-
  final transformation is explicitly labelled as such in the snapshot; its
  original and final bytes are pinned, but no transformation proof is claimed.
  A real release requires appropriate independent provenance and authority.
- `test_source_packet.py` exercises actual non-speech fixture WAV files and
  both candidate schedules; the box3 decimation canary is explicitly fixture-
  only and cannot be a production speech resampler. `ffmpeg_canary.py` is a
  separate reproducible local test taking exact trusted runtime hashes and
  a caller-supplied installed path; it tests real whole-file vs intentionally
  restarted/forced-length conversion but does not supply an audio release.
  No speech PCM, weights, private review results or real source registration
  are committed. Normal and optimized source-only CI invokes the fixture
  suite through the existing pinned V7 training tests.
