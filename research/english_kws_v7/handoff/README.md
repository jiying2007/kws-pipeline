# Final-plan G3 admission and G4 execution handoff

This implementation keeps both execution plans disabled. It contains no real
G1/G2 pass, source-run identity, artifact tuple, model call or trained result.
The `kws-data/` directory is a complete disabled deployment overlay for a
separate protected PR after this implementation reaches pipeline main. Merely
installing that overlay does not deliver a local archive to Actions.

The user's continuing execution constraint prohibits training jobs that consume
shared quota. Do not start the existing training overlay because its code is
present. Future training requires an independently authorized execution
environment. The current trainer guard is bound to the original first public
main GitHub Actions job; an alternative environment needs a prospective,
separate identity and budget contract preserving all input, artifact and
single-attempt checks. Fabricating GitHub environment variables to pass that
guard is not an implementation of the independent environment.

The user's final plan calls data admission **G3** and independent model training
**G4**. Existing schema and status strings containing `G3` are retained for
consumer compatibility; they do not redefine the user's stages.

## Existing contracts preserved

- Comparison 8/22 uses Bella TRAIN and Aoede DEVELOPMENT. Confirmation 32 uses
  Sarah TRAIN and Echo DEVELOPMENT, two different synthetic reference speakers.
  Speaker IDs and reference PCM are both checked before the first confirmation
  forward and again when the later phase consumes the preceding gates.
- Formal data retains the declared TRAIN6/DEV2 source roles, 80 native mother
  utterances and 96 rows. A reference may participate in the earlier TTS study
  and formal data while preserving its declared role; generated mothers remain
  fresh across phases.
- Each candidate qualifies independently. A nonempty qualified subset can be
  released. Two training jobs require two qualified snapshots. Static candidate
  IDs and independent seeds remain defined for both candidates.
- Every selected model retains 43,876 parameters, 192 optimizer updates,
  384 TRAIN forwards and at most 24 DEV forwards after weights freeze. TRAIN
  normalization, optimizer, random seed and weights are independent. Frozen
  reload and ONNX tracing calls are recorded separately, including entered and
  completed calls on the failure path. No tuning or extra model forward is
  introduced by accounting.

## G3 receiver

`automation/english_kws_v7_custody.py` accepts a frozen ZIP and a separately
hash-pinned member inventory **already delivered to the runner**. Its enabled
plan requires the exact source registration, archive SHA/size, inventory SHA,
published pipeline commit/code bytes and first data-main predecessor.

Before reading the archive, it validates the actual GitHub environment and
event, then reads the official run, numeric job and commit-parent metadata.
The job must be the first attempt of the declared `push` to public data `main`.
The five-field source-run object is created from that execution. A local caller
cannot substitute a schema-shaped future run ID.

The input inventory lists every regular member with path, size and SHA256.
There are no directory entries, aliases, links, traversal components, duplicate
names, undeclared files or source-run JSON supplied in the archive. Only these
trees are accepted:

| Input path | Preserved content |
|---|---|
| `SOURCE_REGISTRATION.json` | Actual protected-main source registration |
| `entry/` | Real intake ENTRY and its generation-specific original G1 files (R35: ten) |
| `evaluations/` | Original 8/22/32 gates and formal96 evidence/design/native bindings |
| `native/formal96/` | Native PLAN/SEALED, all first returns, references, input IDs and tokenizer |
| `stage/` | Original four observation sets and formal96 anonymous WAV bytes |
| `kit/` | Exact original token/journal verification source and tokenizer assets; no model generation |

The packet builder runs inside the authenticated custody job. It retains the
private complete packet and recomputes the existing admission. It then stages
each eligible candidate separately as `snapshot/`, `CUSTODY.json` and the common
`TRAINING_CONFIRMATION.json`. Only those candidate-specific staging directories
are listed in `upload-artifact` steps. The full packet, raw observations and
unopened CAL/LOCKED material are not training job inputs or public upload paths.

The native journal still obtains ffmpeg from the independently prepared replay
environment and verifies its original SHA. It does not execute a postprocessor
from the evidence archive. A different runner ffmpeg is a real readback failure,
not a reason to change the registered binary pin.

## Actual artifact binding

After the custody job completes successfully, use
`automation/english_kws_v7_training_handoff.py --bind`. It reads actual artifact,
run, job, parent and current-main metadata and verifies the exact downloaded ZIP.
It creates reviewable `TRAINING_PLAN.json` and `TRAINING_ARTIFACTS.json` copies.
It never publishes those files or triggers training itself.

For a connected-GitHub session without shell credentials, the binder accepts
`--api-metadata` and repeated `--artifact-zip CANDIDATE:/absolute/path` arguments.
The API file has schema `kws-v7-github-api-readback-v1`, repository
`jiying2007/kws-data` and a `responses` map keyed by the actual REST paths. These
must be saved responses from the connector, accompanied by its exact downloaded
artifact ZIPs. The future training job independently obtains fresh official API
metadata before reading candidate PCM; saved JSON is not runtime authority.

The artifact ID/digest is outside the artifact. No archive includes its own
future artifact ID or self-hash. Both candidate snapshots retain the original
source-run and full packet FILES digest, but neither contains the full packet.

## G4 job boundary

The training overlay runs a separate matrix job for each released candidate.
It repeats the original first-main/attempt-one guard before installing the
runtime or downloading an artifact. Its fixed pipeline checkout must be on
pipeline main and match the byte pins. It uses the existing core runtime setup
and a fixed ONNX export dependency.

Each job downloads exactly its registered candidate artifact, checks official
run/job/artifact metadata and ZIP bytes, rejects extra/full-packet/reserved-role
members, then invokes the original snapshot consumer and trainer. It does not
download the source packet or rerun full admission. Candidate-qualified release
checks occur before confirmation, PCM or Torch access.

The public output list contains the four model formats, aggregate training
ledger, model manifest and start/stop receipts. `RESULT.json` contains individual
DEV observations and is not in that list. Stop receipts preserve actual
completed/attempted counters and do not authorize a retry.

## Frozen model parity input contract

`training/verify_v7_pytorch_c11_parity.py` requires the same external `--plan`
and `--binding` files passed to the training handoff. It does not fall back to
the disabled plan in the pipeline checkout. Before reading a snapshot or
importing NumPy/Torch, it checks the released candidate, the existing artifact
binding, and the model manifest's training identity.

The two plan digests have different meanings and are checked separately:

| Identity | Original producer | Parity report field |
| --- | --- | --- |
| SHA-256 of the original plan file bytes | `training_artifacts.json` | `training_plan_file_sha256` |
| SHA-256 of canonical plan JSON | `MODEL_MANIFEST.json` | `training_plan_sha256` |

Reformatting the plan without its original binding fails the first check.
Changing the plan and its file binding while retaining a model trained under
another plan fails the second. The report also retains the exact input binding
and model manifest digests. The checked plan object is passed to the existing
snapshot verifier; no additional snapshot or PCM read is added.

This interface change adds no parity step to the training workflow. The parity
command itself performs an additional PyTorch and native pass over each
TRAIN/DEV row, beyond the trainer's fixed forward ledger. An approved execution
plan for those additional passes is not present in this overlay. Actual parity
execution still needs that plan, the frozen native runner and private retention
for per-row results. The input checks alone are not execution authority or a
claim of trained-model parity.

## Remaining execution bindings

Three concrete transport/runtime facts remain unresolved; both plans stay
disabled until the relevant exact inputs exist:

1. A reviewed local-to-runner route for the frozen private source ZIP/inventory.
   The template explicitly checks for files under `RUNNER_TEMP/v7-ingress` and
   contains no uploader, public chunk writer, credential extraction or guessed
   source run.
2. The independently provisioned original ffmpeg and token readback environment.
   The original verifier remains the final byte check.
3. Durable private retention for the complete custody output and individual DEV
   result bytes. Public artifact paths cannot be used to silently expose those
   records. Input/output private transport can be resolved together.

These are implementation bindings, not new pronunciation thresholds, candidate
selection rules or additional scientific qualification gates. G5/G6 remain
disabled until their original actual data and training prerequisites are met.
