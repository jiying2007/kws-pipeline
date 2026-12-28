# Continuous-audio evaluation

**Current scope: technical research.** Evaluate actual WAV/PCM, independent source and label evidence, model/keyword/AFE identity and optional physical-target observations. Historical product/Release policies are not research-admission gates; preserve their original evidence separately.

KWS research effectiveness is measured on continuous recordings, not isolated clip accuracy. In `v0.3.x`, evaluation evidence is also bound to the **actual WAV bytes**, not only to a reference JSONL file.

## Reference and audio contract

Reference JSONL owns the expected events and declared duration of each recording:

```json
{"recording":"living-room-001","path":"living-room-001.wav","duration_s":3600.0,"expected":[{"keyword_id":1,"start_s":91.2,"end_s":92.1}],"speaker_id":"spk101","session_id":"sess08","source_id":"field-2026-08","domain":{"distance_band":"far"}}
```

Negative-only recordings use `"expected": []`.

Domain metadata may be sparse. Domain reports include only supplied dimensions:
for example, `{"distance_band":"far"}` contributes to `all` and `distance:far`,
not an invented 0.5 m, front, critical-SNR or dry-room bucket. Pair/triple slices
require all their constituent numeric axes; composite slices require all of their
fields. Missing playback metadata is unknown, while explicit `playback_sir_db: null`
means no playback. Explicit numeric zero remains a measurement, and invalid supplied
numeric values still fail validation. Missing slices cannot satisfy robustness
coverage. This changes newly generated reports only; retain historical reports
and their code/input versions rather than rewriting prior evidence.

Finite synthetic scene azimuths are periodic: for band classification, 360° is
front like 0°, and 270° is side like -90°. Metrics, scene sampling, development
stress and replay use the same band semantics without rewriting raw metadata.
Canonical threshold boundaries remain unchanged. Robustness gate requirements
still use the existing canonical 30° metric labels (-150 through 180, with 180
not -180); this change does not add periodic gate requirement syntax or relax
measured-RIR angle validation. Historical report values are not recomputed.

For every row, `run_corpus.py` reopens the referenced WAV and records:

- file SHA256;
- decoded mono-16-kHz PCM16 SHA256;
- frame count;
- real duration from frames/sample-rate;
- stable recording/path identity;
- speaker/session/source/room/device metadata when supplied.

PCM identity hashing reads at most 65,536 frames (128 KiB of mono PCM16) per
call instead of retaining an entire recording. The PCM/file digests, frame count
and duration are unchanged for the same bytes; empty or truncated declared PCM
still fails. This bounds identity PCM buffers, not the full evaluation process,
and does not provide a snapshot against concurrent file mutation or change the
existing RIFF/header parsing policy.

The declared `duration_s` must match the real WAV duration. This prevents FAR exposure from being inflated by declaring a short file as many hours of audio.

Keep speakers, sessions, source recordings and device sessions disjoint across train/calibration/test/qualification. Independent human-speech evaluation should require speaker/session/source metadata through `training/audit_dataset.py`.

### Development split roles

The historical split names remain stable for artifact and consumer compatibility, but their semantic roles are explicit:

- `train` = **development-training**;
- `calibration` = **development-calibration**;
- `test` = **development-feedback**.

The development `test` split is **not** an independent held-out research test: its metrics may feed curriculum, replay, candidate selection and subsequent development decisions. Once evidence from that split influences training or policy, it must continue to be treated as development feedback.

Reserved independent evidence must not feed back into training or threshold selection. Synthetic stress tests, independent natural human speech and actual SSC305 resource/acoustic measurements have separate experimental identities; historical product-qualification formats are not current research permission. The file/key name `test` is retained only for compatibility; new diagnostics should expose the canonical role `development-feedback`.

Runtime detections are JSONL:

```json
{"recording":"living-room-001","keyword_id":1,"time_s":92.25,"confidence":0.73}
```

## Run the real C runtime

```bash
python3 eval/run_corpus.py \
  --runner ./build/kws_wav \
  --model models/registry/model-749187ec1d66/xiaowo-model.kwm \
  --keywords models/registry/model-749187ec1d66/xiaowo-keywords.kwk \
  --references qualification/references.jsonl \
  --audio-root qualification/audio \
  --detections qualification/detections.jsonl \
  --provenance qualification/detections.provenance.json

python3 eval/score_events.py \
  --references qualification/references.jsonl \
  --detections qualification/detections.jsonl \
  --summary qualification/eval-summary.json \
  --false-positives qualification/false-positives.jsonl \
  --false-rejects qualification/false-rejects.jsonl
```

Evaluation provenance schema v2 binds:

- exact runner;
- model;
- keyword pack;
- references;
- detections;
- canonical evaluation-corpus identity containing every real WAV hash/PCM hash/frame count.

Each corpus invocation retains its initial keyword-pack SHA256 and checks it
immediately before and after each runner/decoder call, and before publishing
detections, corpus identity or provenance. Observed pack drift or a pack read
error aborts without creating or overwriting those outputs. Cache preparation
may already have produced reusable traces. Same-byte replacements and pack
changes between independent invocations remain allowed. This check does not
freeze other inputs or provide an atomic filesystem snapshot: transient
A-to-B-to-A replacement and changes after the final check are outside its scope.

The scorer reports FAR/hour, FRR, per-keyword counts and p50/p95 post-end latency. Matching is monotonic per keyword: maximize valid matches first, then minimize total distance to annotated keyword end. NaN/Inf and out-of-range values are rejected.

### Posterior replay cache identity

When `--posterior-dump`, `--decoder-replay` and `--posterior-cache` are supplied
together, cached traces are keyed by model SHA256, posterior-dump executable
SHA256 and original WAV SHA256. The cache sidecar uses schema v2 and
`kws-posterior-trace-cache-v2`; its producer hash must match the requested
executable. Legacy v1 entries and entries with missing or mismatched producer
identity are never reused or relabelled. Changing the generator forces a fresh
trace; decoder, keyword-pack and replay-override changes can reuse it.

Evaluation and boundary-tool provenance retain the producer SHA256 recorded for
each trace, including cache hits. The executable is checked against the run's
initial hash before cache admission and after trace generation; a change during
generation fails without publishing that trace. This binds the executable bytes,
not external shared libraries or the surrounding execution environment.

## Domain metrics

When references contain domain metadata:

```bash
python3 eval/domain_metrics.py \
  --references qualification/references.jsonl \
  --detections qualification/detections.jsonl \
  --output qualification/domain-metrics.json
```

The report includes available buckets such as distance, azimuth, RT60, noise, local playback, composite domain ids and keyword confusion/miss matrices. Aggregate FRR must not hide a weak far/side/reverb/motor/playback domain.

Synthetic calibration/test/qualification rendering rotates positive domains `far -> mid -> near` to prevent accidental absence of far positives. That is a deterministic software/data-orchestration contract only; an independent natural-speech corpus must independently contain enough genuine samples in every claimed bucket.

## Long continuous FAR

`kws_raw_stream` consumes raw PCM16 blocks through the same C engine without per-clip resets. `eval/long_far_stream.py` exercises continuous negative streams and preserves false-accept evidence.

On success the runner emits a final JSONL line `{"type":"stats","recording":...,"processed_samples":N}` reporting the engine's accepted-sample count. The harness reconciles this against the samples it wrote to stdin and rejects `supply != consumption` (a silently truncated stream — e.g. Windows text-mode `0x1A` as EOF — otherwise inflates apparent exposure). `summary.json` records `supplied_samples`, `runner_processed_samples`, `consumption_mismatch_samples` and `consumption_verified`; a stream whose consumption cannot be verified cannot be `qualified`. Legacy runners without stats require the explicit `--allow-unverified-consumption` flag and are always marked unverified.

`.github/workflows/far-nightly.yml` is a recurring hosted/synthetic regression. It may detect state accumulation regressions, but its generated exposure is **not** an independent natural-speech FAR/hour measurement. Natural-speech FAR evidence needs long real continuous background audio through the final microphone/enclosure/AFE path and those original WAV bytes must be retained/bound by evaluation provenance.

## Current diagnostic priority and admission boundary

The highest-value next validation is a matched-context, event-matched check of
continuous state and VAD behavior under one frozen source/model/pack/config/AFE
tuple. Retain frame phase, VAD decisions, acoustic/decoder/refractory state
provenance and annotated event boundaries. Positive and negative streams must
use the same declared context policy; compare per-keyword misses, false accepts
and matched-event latency, not clip-presence accuracy or surrogate scores alone.
Use the [existing context contract](../eval/README.md#match-positive-and-negative-context-declarations).
Missing historical initial state leaves the original false-accept cause unknown,
even if PCM bytes match or a cold-start/reference-only diagnostic reproduces an
error under its own conditions.

Preserve continuous state within a recording. Reset only at an intended session
boundary or an actual declared capture discontinuity; blanket per-clip resets
are not a demonstrated fix. Reference-only analysis and native C/backend
numerical admission are separate gates. D20 remains **FAIL** and D90 **NOT_RUN**;
the [current admission checklist](../research/d20-diagnostic-admission-v1/PLAN-SCHEMA.md#current-admission-checklist)
keeps exact source/build, saved-input consumption, resource scope and separately
authorized numerical execution explicit. Saved D20 CMVN is a separate call of
the same C function on the same input, not an observed internal stage-0 hook.

This is the next validation priority, not a completed experiment or permission
to execute one. It introduces no blanket reset, threshold sweep, new model,
training run or product qualification claim.

## Audio discontinuities

An actual device capture pipeline can lose timeline continuity because of XRUN, device/route changes, clock resets or suspend/resume. The runtime integration must call `kws_engine_notify_discontinuity()` at those boundaries so pre-gap frontend/RNN/decoder state cannot be joined to post-gap audio.

A qualification recording itself must represent the intended continuous timeline. If the capture system reports an XRUN, retain that event in the acquisition metadata and either reject the recording from strict qualification or replay the exact discontinuity behavior through the runtime integration path.

## Recommended research domains

At minimum include:

- normal home conversation, near-homophones and partial wake phrases;
- repeated syllables and shared-prefix phrases;
- television/phone/smart-speaker playback;
- own-device TTS/music through the measured research AEC configuration;
- AEC residual/double-talk;
- robot motor, gearbox, fan, pump and chassis vibration;
- silence/impulses/microphone handling;
- expected angles and distances, including the claimed 3–5 m far-field region;
- representative RT60/room states;
- moving/static device states;
- day/night gain and final AGC/AEC/NS modes.

Positive coverage should be bucketed by speaker, session, distance, angle, SPL/SNR, speaking rate and device state.

## Failure replay

False accepts can nominate hard-negative review candidates:

```bash
python3 eval/mine_hard_negatives.py \
  --false-positives build/false-positives.jsonl \
  --references data/calibration/references.jsonl \
  --audio-root data/calibration \
  --output-dir build/hard-negatives \
  --manifest build/hard-negatives.tsv
```

The original complete event references are required; predictions are not label
truth. Crops overlapping any annotated keyword are skipped using actual exported
sample bounds. Missing/invalid annotations or mismatched source identities are
rejected; `expected: []` explicitly labels a negative source. Source WAVs and
reference intervals must use the same time coordinates. The TSV is only a review
candidate list: normal training still requires reviewed label/source/lineage
admission. See [the miner contract](../eval/README.md#mine-hard-negatives).

False rejects may be replayed with `eval/mine_false_rejects.py`. Retraining must use the exact token vocabulary and a compatible warm start when `--head-only` is selected.

Never mine from the final qualification-heldout corpus and then report those same source recordings as unbiased final evidence. A held-out corpus stops being held-out once its failures influence model, threshold or keyword-policy tuning.

## Reproducible research evidence

For each evaluated model, keyword pack and AFE tuple retain:

- KWSP v2 + model provenance schema v3;
- KWKP v3;
- exact checkpoint/training tokens/training manifests and real training-corpus identity;
- clean dataset audit;
- token/config and frontend identity;
- exact evaluation runner/references/**original evaluation WAVs**/detections/provenance/summary;
- domain metrics and failure-replay outputs;
- corpus identity/version;
- target-board benchmark and machine/raw target evidence;
- declared research resource/acoustic measurement policy, if applicable;
- exact evaluation manifest, observed outcomes and protocol version; historical qualification schemas remain separate archived evidence.

Hosted CI and cross compilation are software correctness signals, not actual-target acoustic measurements.
