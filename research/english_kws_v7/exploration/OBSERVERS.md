# E1 native observer collection

`observe.py` consumes the immutable `observed.wav` returns of an E1 generation
plan. It does not infer labels from text, correct recognizer spelling, select
seeds, regenerate audio, or grant source qualification. `source_evidence.py`
consumes the resulting receipts and native phoneme logits under the separately
frozen acoustic rule.

## Preparation and execution boundary

`prepare`, `preflight`, and `index` use the Python standard library. They do not
construct observer models or invoke any inference backend. `prepare` rereads the
actual E1 source receipts through `e1_experiment.verify_receipt`; the full 84 or
288 row denominator remains in the observation plan. Rows without a valid
generation return are retained as unavailable. They do not become negative
acoustic evidence.

For the December 9 execution, wait for the entire fixed E1 generation run to
finish before preparing the observation plan. Freeze that one resulting plan
before starting any observer. The CLI can represent an incomplete generation
run for diagnostic readback, but it does not make that prefix a complete study.

Example commands, with paths supplied by the study controller:

```bash
python research/english_kws_v7/exploration/observe.py prepare \
  --root /absolute/study-root \
  --generation-plan /absolute/study-root/E1-PLAN.json \
  --generation-dir /absolute/study-root/generated \
  --asset-lock /absolute/observer-assets/ASSET_LOCK.json \
  --rules /absolute/study-root/RULES.json \
  --output /absolute/study-root/OBSERVATION-PLAN.json \
  --per-call-seconds 180 --initialization-seconds 300 --total-seconds 14400

python research/english_kws_v7/exploration/observe.py preflight \
  --root /absolute/study-root \
  --plan /absolute/study-root/OBSERVATION-PLAN.json

python research/english_kws_v7/exploration/observe.py run \
  --root /absolute/study-root \
  --plan /absolute/study-root/OBSERVATION-PLAN.json \
  --expected-plan-sha256 ACTUAL_FILE_SHA256 \
  --output /absolute/study-root/observations
```

Only `run` starts models. Its SHA argument is the hash of the exact observation
plan file, including its final newline. The plan also binds the collector,
common helper, evidence consumer, asset lock, source generation plan, evidence
rule, four model identities, input WAV/PCM hashes, and explicit call/time budgets.

The supervisor starts Qwen, Whisper, Parakeet, and phoneme workers sequentially.
The Python observers load once per provider. Parakeet loads within each one-shot
native process. There is no warmup, language detection probe, target prompt,
automatic retry, or failure-driven replay. One invocation means one complete
audio ASR call; ordinary autoregressive decoder steps are internal to that
invocation and are not misreported as separate acoustic examples.

## Actual provider implementations

| Provider | Fixed model identity | Actual backend |
|---|---|---|
| Qwen | `Qwen/Qwen3-ASR-0.6B` at `5eb144179a02acc5e5ba31e748d22b0cf3e303b0` | `qwen-asr` 0.0.6, CPU F32, English, empty context, SDPA, one short audio chunk, 128 maximum output tokens |
| Whisper | `openai/whisper-small` with code revision `31243bad24cc746f07d4c8bfdd2d974872cb1803` | Official `openai-whisper` 20250625 and `small.pt`, one greedy decode window with right waveform padding, no prompt/prefix or fallback loop |
| Parakeet | `nvidia/parakeet-tdt-0.6b-v3` at `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` | Official Q8 GGUF with `NVIDIA/NeMo-Speech.cpp` v0.3.0 CPU release, `--no-warmup` |
| Phoneme | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` at `2c733782da5604684829819a5eb744c193fe9398` | Transformers Wav2Vec2 CTC, CPU F32, strict tensor-only state dict, original complete-PCM feature extractor and int32 attention mask |

The canonical model identity is SHA256 of the compact, sorted-key JSON object
`{"model_id": ..., "revision": ...}`. This is separate from all weight,
tokenizer, binary, library, interpreter, source-file, and package-version pins.
The Whisper revision above is a **Python source revision**, not a Hugging Face
checkpoint revision. Its checkpoint identity is independently fixed by SHA256
`9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794`.

The local runtime is a new E1 identity. The asset lock records actual dependency
versions and files; it does not claim to recreate the historical private worker
archive. The Qwen and Whisper environments are isolated and read-only reuse the
existing CPU Torch installation. They must not upgrade or mutate the E1 source
generation environment after its plan has been frozen.

## Evidence and failure records

Each generation-plan/provider/row tuple has an exclusive claim under
`observer-claims/`. A second output directory or a newly assembled observation
plan cannot invoke an already claimed source row again. The claim is created
before input preprocessing. Source WAV bytes are copied exactly into a
read-only input file; PCM and WAV hashes are checked before the call, and the
native input is checked again after the return.

The row records are:

- `request.json`: provider, PCM identity, unprompted fixed decode settings,
  actual preprocessing facts, model identity, asset-lock identity, and plan hash.
- `NATIVE_STARTED.json`: written and synced immediately before the single native
  invocation. A process loss afterwards remains an unknown/failed attempt.
- `NATIVE_RETURNED.json`: written immediately after the call returns, before
  capture or JSON materialization. Capture failures preserve the true return
  count.
- `native_return.json`: uncorrected native Qwen dataclass fields, Whisper decode
  fields, exact base64 stdout/stderr and exit code for Parakeet, or native
  phoneme frame IDs and logit identity. The large internal Whisper acoustic
  feature tensor is not included; its omission is explicit in the collector.
- `returned.json`: `kws-e1-observer-return-v1`, with request/native-return paths
  and SHA256 values required by `source_evidence.py`.
- Phoneme additionally retains `normalized-input.f32`, `attention-mask.i32`,
  raw little-endian `logits.f32`, its exact shape, and the original `vocab.json`.
- `failed.json`: the terminal error and separate native attempt/return counts.

The supervisor imposes initialization, per-invocation, and total wall-clock
limits. It terminates the whole provider process group on a timeout, retains
logs and existing markers, and does not restart that provider. `INDEX.json`
contains every eligible row's available observer references plus actual started,
returned, and successfully captured counts. It separately records provider
process starts, Python model initialization attempts and completed loads, and
Parakeet native-process model-load attempts. A failed initialization therefore
does not disappear into a zero-forward count. Missing providers remain absent;
the consumer treats the missing evidence as unknown.

The three text recognizers provide diagnostics and capture completeness. They
are not independent pronunciation votes. Free CTC decoding and exact-string
mass from the phoneme observer remain correlated views of one encoder.

## Verification without inference

The tests exercise mutation rejection, unchanged PCM, target-prompt exclusion,
the full fixed denominator, cross-output replay prevention, distinct invocation
and capture failures, and real process-group termination. The timeout regression
includes a child which ignores SIGTERM after its parent exits. Model
initialization failure accounting is independent of native forward counts.
Test backends are explicitly model-free and cannot be selected by the public CLI.

```bash
python -I -S -B -m unittest discover -s tests \
  -p test_english_kws_v7_exploration_observe.py -v
```

No numerical or ML dependency is required for this test command. Actual model
loading, acoustic compatibility, CPU peak memory, speed, and pronunciation
results are established only by the later authorized, frozen observation run.
