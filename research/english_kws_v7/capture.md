# Portable V7 AFE and callback acquisition

`v7_capture.h` supplies an acquisition boundary for the existing V7 C11
runtime. The BSP application supplies actual post-AFE PCM, its recording
intervals, one synchronized monotonic clock and append-only byte sinks. The
library calls the original `en_v7_device_start` and `en_v7_kws_feed`; it does
not implement a model, change a working point or repair a discontinuity.

The repository does not supply an actual SSC305 SDK, MI_AI headers, compiler,
sysroot or board audio route. This interface and the POSIX wiring example are
portable software; their presence establishes no SSC305 compatibility or
physical measurement. The [device readback contract](device_callbacks.md)
continues to define the 192-acquisition design, complete denominators and
unchanged numerical gates. G5 qualification and independent physical-origin
custody remain required outside this producer.

## Build and link

```sh
cmake -S research/english_kws_v7 -B build/v7-capture \
  -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/v7-capture-install"
cmake --build build/v7-capture --target EnglishKwsV7Capture v7_capture_posix_example --parallel 2
cmake --install build/v7-capture
```

These commands compile libraries and the example object. They do not load a
model or execute a capture. On a real target, use the actual reviewed BSP
compiler/sysroot rather than assuming a generic ARM ABI.

```cmake
find_package(EnglishKwsV7 CONFIG REQUIRED)
target_link_libraries(your_application PRIVATE EnglishKwsV7::capture)
```

The installed capture target links `EnglishKwsV7::runtime` transitively.
The POSIX example is a build-tree source example, not an installed driver or
an executable that guesses a microphone device.

## Ownership and state

Allocate one zero-initialized `en_v7_capture` per original acquisition and
serialize all calls. The caller owns model, stream, capture and sink memory.
Identifiers are 1–96 characters from letters, digits, `_`, `-`, `.`, `:`.
The capture copies their values. The BSP must keep its clock/sink contexts
alive for the full acquisition.

| Call | Required input | Result |
|---|---|---|
| `en_v7_capture_start` | Mode, case ID for a trial, session/clock IDs, sinks, actual pack, frozen binding, independently provisioned device identity | Calls the original startup once and records its actual return. Success binds the observed pack, binding, frontend, firmware and keyword identity |
| `en_v7_capture_feed` | Actual PCM16 mono 16k block, contiguous absolute sample index, actual first/after recording timestamps, observed loss/reset counts | Saves the exact little-endian PCM bytes, feeds the same copied samples to the runtime, records real callback times and one original block record |
| `en_v7_capture_source_end` | Actual GPIO/loopback edge timestamp on the same clock | Saves the external source-word-end observation; no PCM/frame-derived timing fallback exists |
| `en_v7_capture_finish` | Previously continuous input and complete trial window | Saves final original counts and the actual recorded interval; adds no padding or reset |
| `en_v7_capture_abort` | Explicit owner cancellation | Retains a terminal failure |

`EN_V7_CAPTURE_TRIAL` requires a case ID and an external source edge.
`EN_V7_CAPTURE_RESOURCE` has no case ID or word edge and keeps the stream
continuous for the original soak input. A successful resource capture by
itself is not a CPU, RSS or soak qualification result.

After failure, the first error and original runtime return remain in the
capture. Later feed calls return that error without calling the runtime.
After completion, the object cannot restart. A fresh directory or object is
not permission to retry a failed formal acquisition: the external study and
device-custody procedure must retain its original outcome.

## Actual recording time, callback time and processing time

These are three distinct observations:

1. **Recording interval.** Every feed supplies `capture_first_ns` and
   `capture_after_ns` from the BSP's real continuous capture timebase, on
   `io.clock_id`. The interval cannot be in the future of processing, must
   continue the preceding interval exactly, and its duration cannot exceed
   the supplied samples at 16 kHz. The BSP owns the actual sample-clock to
   monotonic-clock mapping and must retain its device/clock provenance.
2. **Callback observation.** On an actual detected event, the wrapper reads
   that same clock inside the runtime callback and records `callback_ns`,
   native keyword/frame/sample identity and sequence. The native sample
   index is retained as diagnostics; it is not physical word-end latency.
3. **Instrumented feed processing.** `processing_ns` measures from before the
   PCM sink through runtime computation and callback/journal writes to the
   clock read after the last runtime return. It includes PCM retention and
   callback retention. The final block-summary journal write occurs after
   that read and is **excluded**, as are upstream capture/AFE work and other
   processes.

The block measurement scope is
`v7-pcm-runtime-callback-v1`. The host assembler requires the BSP's frozen G0
budget to carry that exact `block_measurement_scope` before attaching these
blocks as resource evidence. It does not reinterpret a whole-product block
deadline as this narrower measurement. If the required deadline includes
upstream AFE, queueing or the final journal write, the BSP needs its separately
defined complete processing trace and corresponding acceptance evidence.

CPU/RSS remain measured by the original independent
`collect_runtime_soak.py` process sampler. Its measured process should be the
actual application, not a shell that launches it and waits. Single-process
CPU/RSS do not automatically include a separate AFE process, kernel drivers,
power, stack or the complete product workload.

Trial start/stop use the first and last **recorded PCM intervals**, not device
initialization or `finish` wall time. The actual samples must cover at least
100 ms before and 750 ms after the external source edge. Waiting after a
short feed cannot extend that coverage. Every retained callback must lie
within the actual recording interval. The assembler repeats these checks
and verifies the original dual-mic and AFE WAVs cover the declared interval.

A BSP must not invent capture intervals to match a desired result, derive
`source_end_ns` from sample indices, or label a simulated clock as physical.
Hash-consistent metadata cannot independently establish a physical origin.

## First returns and explicit failures

The journal is JSONL, schema `ssc305-v7-portable-capture-v1` at startup. Each
record has a contiguous `record_index`. Original records include:

- `startup`: actual runtime startup status and, on success, loaded identities;
- `callback`: actual monotonic time, clock ID, sequence, keyword, frame and
  `available_after_sample`;
- `block`: contiguous sample range, actual recording interval, processing
  interval, session ID, sequence, observed drops and resets;
- `source_end`: the original GPIO/loopback edge and its clock;
- `complete`: actual total samples, blocks, callbacks and recorded interval;
- `failure` and diagnostic rejected-return rows when input, clock, runtime
  identity or I/O fails.

Sinks must append the exact bytes supplied and report the accepted count.
Short writes are not retried and partial original files are not truncated.
For PCM, the collector copies at most 160 samples to owned scratch, retains
their exact little-endian bytes, then feeds that same copy. Each such runtime
call can produce at most one frame. A callback failure therefore prevents
the next frame from starting without modifying the frozen runtime math.

Any sample-index gap, recording-time gap, nonzero dropped-sample report or
reset report terminates acquisition. This collector does not call the
runtime's discontinuity recovery to turn a failed continuity gate into a
successful run. Clock regression, unreadable clock, wrong runtime callback
identity, failed startup/feed, missing source edge and truncated observation
windows are terminal as well.

If the journal itself cannot accept its failure row, the original partial
journal plus the in-memory first status, original runtime return and short
write counts remain available to the owner. The owner must retain a separate
outcome and an independently observed process termination. The host assembler
requires both a successful, hash-bound outcome and the original final API
return. A readable outcome can precede a failing final flush, fsync or close;
its `COMPLETE` field alone cannot certify that the API returned successfully.

## POSIX wiring example

`examples/v7_capture_posix.{h,c}` demonstrates file retention and the public
calls. It uses `CLOCK_MONOTONIC`, creates a new private directory with
exclusive files, flushes original writes, and fsyncs/closes originals before
writing the outcome. It never opens an audio device or supplies a source
edge itself.

The BSP application should:

1. Zero-initialize `en_v7_posix_capture` and call `en_v7_posix_open` with its
   actual pack/binding/device identity and new acquisition directory.
2. Deliver real post-AFE buffers through `en_v7_posix_afe_block`, including
   actual recording intervals and loss/reset observations. Keep all raw
   dual-mic recordings and the final mono AFE WAV independently.
3. Call `en_v7_posix_source_end` with the GPIO/loopback timestamp. A delayed
   queue delivery is allowed; the original edge must still use the same
   monotonic timebase and not be in the future.
4. Finish only after actual PCM covers the required window, or abort on a
   device/capture error. Preserve the complete directory in either case.
5. After the final API has actually returned, call
   `en_v7_posix_report_final_return` once with that unchanged return value and
   the dedicated stdout channel. Exit nonzero if the acquisition or terminal
   report returned an error. Do not call `finish` again to replace a failure.

The example produces `journal.jsonl`, `input.s16le`, and `outcome.json`.
The outcome uses `ssc305-v7-capture-outcome-v1` and binds the original journal
and PCM SHA-256, counts, actual runtime return and first capture status.
An interrupted process may leave an empty outcome and partial originals;
these are a failed first return, not inputs to be silently resumed.

For example, after `status` receives the actual final API return:

```c
int report = en_v7_posix_report_final_return(&capture, status, stdout);
return status == EN_V7_CAPTURE_OK && report == EN_V7_CAPTURE_OK ? 0 : 1;
```

The reporting function runs after the outcome's final I/O has returned. Its
single `ssc305-v7-capture-terminal-return-v1` JSON record contains the actual
API status, original runtime status, session, case, mode, keyword, loaded
pack/binding identities and final journal/PCM/outcome hashes. Stdout is reserved
for this one record; other diagnostics go to stderr. Reporting cannot rewrite
the original outcome or emit a replacement terminal record.

`capture_process_owner.py` launches one explicitly supplied BSP acquisition
command from a dedicated Linux owner. It retains the original stdout/stderr
bytes, observes the actual process exit or signal, and only then seals an owner
receipt binding those raw streams and acquisition files. It does not infer an
exit code or API return from the outcome. The owner requires a single thread,
default child-exit handling, no pre-existing children, Linux procfs, child
subreaping and pidfd support. It reads only process ancestry/start-time metadata,
never process command lines or environments. Parent identity remains live while
new descendants are registered; orphaned descendants are adopted by this isolated
subreaper, including descendants that start a different session. Signals use
the recorded pidfds, not reusable process-group IDs or broad process matching.

A primary exit of zero with surviving owned descendants is a failure. Normal
exit, exceptions, cancellation and timeout all check and close the complete
owned process set before original output files are synchronized and hashed.
Cancellation uses one second of TERM grace and up to two seconds for KILL
cleanup. The receipt retains PID/start-time ancestry, signals and any remaining
live processes; incomplete metadata or cleanup cannot qualify. No second
attempt is launched. The independently registered acquisition/soak budget must determine
the supplied timeout; this wrapper grants no execution authority.

```sh
python3 -I -S -B research/english_kws_v7/capture_process_owner.py \
  --capture-directory NEW_CAPTURE_DIRECTORY --output NEW_OWNER_DIRECTORY \
  --timeout-seconds REGISTERED_TIMEOUT_SECONDS -- BSP_ACQUISITION_APPLICATION
```

The owner directory contains `STARTED.json`, `stdout.bin`, `stderr.bin` and
`owner.json`. Any nonzero child return, signal, timeout, surviving descendant, owner I/O error,
missing/duplicate terminal record or nonzero final API status is rejected by
the assembler. If the outcome's final fsync/close fails after a complete JSON
was written, that original JSON is preserved unchanged; the later API return
and actual process exit make the complete acquisition fail. Owner and original
files still need independent durable custody. The actual SSC305 kernel/BSP has
not been checked for these owner capabilities; they must be verified before a
device run, with no silent weaker ownership fallback. The owner closes the software
first-return chain and does not authenticate a physical device or clock.

The application is responsible for final microphone/AFE configuration,
physical clock alignment, original dual-mic WAVs, room/motion metadata,
source playback identity, resource soak and private durable custody. The
example's existence does not supply any of those inputs.

## Host assembly into the existing reader

`assemble_device_capture.py` consumes a separately pinned index, the original
room plan and a private directory of originals. It executes no model or
hardware call. All references use bundle-relative `path` plus raw-file
`sha256`; symlinks/traversal and changed copies are rejected. A fresh output
directory retains source originals, STARTED and success/failure receipts.

The index schema is `ssc305-v7-portable-capture-index-v2`:

| Field | Contract |
|---|---|
| `plan_sha256` | Original room-plan file SHA, independently supplied to the CLI |
| `origin` | Explicit `physical-device` or `synthetic-test-fixture`; preserved as a declaration, not authenticated by the assembler |
| `runs` | Exactly `MERO` and `VOSEN`; each has its original `binding`, all 192 `trials`, and optional `resources` |
| Each trial | Actual `case_id`, `observed` conditions and `mother_sha256`; references to `journal`, `pcm`, `outcome`, external `owner`, original `stdout`/`stderr`, `dual_mic`, `afe_output` |
| `resources` | Original resource-mode `journal`, `pcm`, `outcome`, external `owner`, original `stdout`/`stderr`, unique candidate `session_id`, and original `runtime_soak` reference |
| `resource_budget` | Optional G0 reference; required when these portable resource blocks are attached, with explicit `block_measurement_scope` |
| `origin_custody` | Optional externally retained provenance reference; copied without claiming independent authentication |

The assembler checks original startup/loaded identities against both frozen
bindings, all original log sequences, actual continuous recording intervals,
external source-edge windows, outcome hashes and the independently observed
final return. The owner receipt must bind the exact published owner code and
all five original file hashes; the child terminal record independently binds
the case, session, candidate and acquisition hashes. Completed process ownership
is mandatory, including zero remaining live descendants. Legacy indexes without
these owner originals are refused. The recorded runtime-input
PCM must equal the decoded AFE WAV bytes and sample count. Both candidates
must replay the same original raw/AFE pair for every case; different cases
require distinct raw acquisitions. It preserves the entire 192×2 denominator.

For resources, it transforms the original block rows into the existing raw
block schema, retains the original journal and PCM, and joins the original
schema-3 soak by the actual session ID. The two models require distinct
resource sessions. It does not synthesize CPU/RSS or borrow duration from a
different WAV. The actual continuous recording interval itself must reach
G0's minimum soak duration; processing samples quickly and then waiting does
not satisfy this check. Missing resources can be assembled for inspection but cannot
pass the original resource gate.

```sh
python3 -I -S -B research/english_kws_v7/assemble_device_capture.py \
  --plan FROZEN_ROOM_PLAN --plan-sha256 ROOM_PLAN_SHA256 \
  --index CAPTURE_INDEX --index-sha256 CAPTURE_INDEX_SHA256 \
  --root ORIGINAL_CAPTURE_DIRECTORY --output NEW_PRIVATE_BUNDLE
```

The output contains `evidence.json`, candidate trial/block JSONL, original
files and `COMPLETED.json`. Use the returned exact `evidence_sha256` with the
existing `score_device_callbacks.py`; its numerical thresholds are unchanged.
Any error retains `FAILED.json` and already copied originals. Reusing an
output directory is refused. Reassembly of saved originals is not new
model execution or permission for an acquisition retry.

Assembly reports `physical_origin_verified:false`,
`g5_qualification_verified:false` and `shipping_approved:false`. The existing
device reader also never grants shipping approval. Physical collector
provenance and the G5-qualified model/working-point chain need independent
review before interpreting a numerical pass as actual device evidence.

## Verification boundary

`tests/test_english_kws_v7_capture.py` links `tests/capture_stub.c` only into
its fixture executable. That fixture has no model runtime, FFT or FSMN.
Its clock and PCM are invented. Production libraries have no stub fallback.
The POSIX example is tested with a compile-time test clock override in that
separate executable; its normal build calls the actual POSIX clock.

Tests cover actual C producer→host assembler→existing reader on all synthetic
192/384 cells, wrong candidate/PCM joins, missing/partial/failed originals,
short writes, clock regression, explicit gaps/drops/resets, actual runtime
error preservation and terminal state. A 10 ms input followed by a long idle
wait fails the actual-coverage check. Package verification compiles/installs
the real libraries and example object; its consumer only takes a function
address and performs no model call.

The POSIX fixture also injects final outcome fsync and fclose errors after a
complete outcome JSON is readable. Both actual API returns are I/O failures;
the independent owner observes nonzero process exits, and assembly rejects the
unchanged `COMPLETE` outcomes. Separate process fixtures cover a nonzero exit
or signal after a successful terminal record, missing/duplicate/mismatched
terminal records, and owner timeout without retry. These wrappers and clocks
are used only with the link-time stub in tests.

Pure process tests additionally leave an output-writing background descendant
after exit zero, with that descendant in a separate session and ignoring TERM.
The owner rejects that exit and reaps its process tree; an unrelated sibling
remains alive. Cancellation and timeout exercise the same identity-bound cleanup.

These are software contract results. They are not trained-model parity, G5
qualification, real audio experiments, SSC305 performance or device acceptance.
