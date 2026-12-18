# V7 SSC305 room callback readback

Run the reader on the acquisition bundle retained by the BSP and QA teams. Each run covers one hardware stratum, declared product load, frontend and firmware build. Freeze the design, both G5 binding digests, and the G0 budget before testing. Obtain the sealed `evidence.json` SHA-256 separately from the collector. Verify the physical collector and the capture origin through the project’s device custody process. The reader validates the supplied files and numeric gates. Its output includes the declared origin and always sets `shipping_approved` to `false`.

```sh
python3 -I -S -B research/english_kws_v7/score_device_callbacks.py \
  --plan frozen-room-plan.json --plan-sha256 "$PLAN_SHA256" \
  --bundle recorded-device-bundle --evidence-sha256 "$CAPTURE_SHA256" \
  --output new-room-readback.json
```

The command writes a new report and returns 0 if at least one candidate meets its numeric gates. Consult `candidates_meeting_numeric_gates` to identify eligible candidates. Exit 1 retains the per-candidate report when neither candidate meets its numeric gates or both lack G0 evidence. Exit 2 identifies invalid or incomplete evidence. `tests/test_english_kws_v7_device_callbacks.py` contains a complete executable example using synthetic clock values and PCM.

## Artifacts and clocks

| File | Required content |
| --- | --- |
| Frozen plan | `ssc305-v7-room-plan-v1`, hardware setup with `soc=SSC305`, candidate binding digests, G0 budget digest when available, four bearings, 192 planned case IDs. Each case fixes its word, 1/3/5 m distance, bearing, stationary/walking/turning/docking state, repeat 1/2, room, mother SHA-256, background dB and device-playback state. |
| Bundle index | `ssc305-v7-callback-evidence-v1`, frozen plan digest, actual setup, `origin` (`physical-device` or `synthetic-test-fixture`), runs keyed by `MERO` and `VOSEN`. Each run carries its `startup_status` return from `en_v7_device_start` (0 required), the loaded pack and binding hashes plus references to the binary G5 binding, trial journal and available resources. File references contain a bundle-relative `path` and lowercase `sha256`. |
| Trial journal | One JSON line per acquisition and candidate, including `case_id`, observed conditions, `mother_sha256`, `loaded_binding_sha256`, dual-microphone and AFE WAV references, alignment method (`gpio` or `loopback`), `clock_id`, `start_ns`, `source_end_ns`, `stop_ns`, and `callbacks`. Each callback records the real monotonic `callback_ns`, clock ID, keyword ID and zero-based ordered `sequence`. Retain empty lists for no callback. |
| G0 resource budget | `ssc305-v7-g0-budget-v1`, `bsp_owner`, exact setup, `measurement_contract_id=process-cpu-one-core-v1`, `max_cpu_percent`, `max_peak_rss_kib`, `max_block_ns`, and `min_soak_hours` in `limits`. |
| Resource session | Interlinked original runtime-soak and realtime block journals. The soak uses the repository’s schema-3 one-core process CPU and sampled peak RSS. The raw soak and blocks record the same `session_id`. Each JSONL block has its zero-based `sequence`, actual `samples`, `processing_ns`, `dropped_samples` and `resets`. The period is computed from the actual frame count and registered product sample rate. |

Keep one target utterance per captured trial and include every callback from the full acquisition. Preserve at least 100 ms before and 750 ms after the measured source word end. Collect playback boundaries, source word-end edge and actual callback on the same synchronized monotonic clock. Firmware feature-frame times and decoder trigger sample indices cannot supply this timestamp. Both candidate runs replay the identical recorded dual-mic PCM and identical 16 kHz mono AFE PCM for each case. Distance or room changes require distinct dual-mic captures.

Allocate a distinct resource session ID for each loaded candidate. Supply it to `tools/collect_runtime_soak.py --session-id "$SESSION_ID"` before the existing `--command` arguments. The collector writes the ID into its original soak JSON and passes it to the child in `KWS_SOAK_SESSION_ID`. The child records that value in each realtime block row. Use the same ID in the bundle references for that candidate.

The reader applies the existing one-to-one matcher to the word-end window from −100 through +750 ms, including both boundaries. Multiple eligible callbacks yield one match, with minimum absolute distance to word end. Signed latency is measured on matched target trials. P50/P95/P99 use the repository’s linear rank `(n−1)p`. If all targets miss, the percentiles are `null`.

`early` counts callbacks before the end, including those inside the tolerance. `too_early` and `late` count calls outside the window. `duplicates` counts additional callbacks within the window. `wrong_word_callbacks` counts all activations during the other phrase, with a separate `wrong_word_in_window` count. Error counts may overlap. Each candidate needs at least 29 of 32 valid targets and P95 at most 500 ms at **both 3 m and 5 m**. The 1 m cells stay visible. Resource gates verify the budget, minimum wall and audio-soak durations, and zero drops, resets and block-deadline violations.

## Scored decoder (v2)

Use `ssc305-v7-room-plan-v2` with `ssc305-v7-callback-evidence-v2` only for the scored runtime. Freeze the SHA-256 of each **original 236-byte `KWV7S001` record**. Store those exact bytes and the actual startup return from `en_v7_scored_capture_device_start`; do not regenerate a legacy binding for reporting. The reader verifies both candidate identities, the loaded model/front-end/firmware tuple, and the scored window, cooldown, threshold and completion margin using the decoder's valid parameter domain. The v2 report retains the binding digest and parsed working point per candidate. V1 remains legacy-only and its output schema and numerical gates are unchanged.

For a v2 resource session put the `clock_id` in its blocks reference and on every block. On that one clock record `ready_ns` when the producer makes the actual input block available, `processing_start_ns` just before consumption, and `processing_complete_ns` after consumption. Preserve `processing_ns` equal to the difference of the last two timestamps. Journal actual ordered blocks from a single consumer; probe helpers must not substitute a planned schedule for measured timestamps. The v2 reader checks ordering and reports maximum queue wait and maximum ready-to-complete time. It also requires zero ready-to-complete deadline violations (the same per-block frame period; equality is allowed). This captures queue delay that a processing-only timer misses. The separate G0 longest-block limit and original deadline check still apply. No simulated or synthetic trace qualifies as physical board evidence.

### V2 resource custody and continuous pacing

Pass `--clock-id "$CLOCK_ID"` with `--session-id` into the soak collector. This writes the actual CLOCK_MONOTONIC `monotonic_window` to the CPU JSON and exports `KWS_SOAK_CLOCK_ID` to the runner. Use the same system monotonic clock and identifier for the block events, and log the currently loaded startup binding SHA-256 on every row (`loaded_binding_sha256`), not merely a copy of the plan. Retain only whole, ordered measurement blocks inside the CPU sampling window; capture the actual first/last block margins. Do not splice windows between boots, time namespaces or candidates.

Freeze three nonnegative integer G0 limits before capturing: `max_capture_cadence_error_ns` (absolute scheduling allowance), `max_capture_clock_drift_ppm` (sample-clock error, less than 1,000,000 ppm), and `max_soak_edge_ns` (maximum unmeasured-audio margin on either side of the block journal). The production owner must define these tolerances; v2 has no fallback defaults. Successive producer-ready events represent completion of capture of the current block, so their difference is compared to the current block's frames and the registered rate. Check both adjacent and first-to-last spans (same absolute allowance plus rate drift), so many small timing offsets cannot accumulate unnoticed. Sample-count duration alone cannot certify realtime coverage. Besides the existing deadlines, the scorer fails accelerated replay, stalling, and CPU windows padded beyond the frozen edge limit. It rejects wrong clock IDs, intervals inconsistent with CPU elapsed duration, blocks outside the CPU window and changes to the loaded binding. These structural checks do not replace trusted on-board collection.

### Linux BSP hookup

The optional Linux SDK header `v7_scored_resource_capture.h` provides a
single-owner, continuous-capture adapter for scored resource measurements.
Zero-initialize the context once. Start with the exact provisioned startup
record and the independently verified running identities. At the producer's
actual AFE block handoff (before queueing), call `en_v7_scored_resource_now`.
On the consumer, pass that timestamp and the actual epoch/sample index to
`en_v7_scored_resource_feed`. It timestamps the real feed and returns a
fixed-size row with the loaded record digest, without doing journal I/O in its
measured path. Send complete rows to `en_v7_scored_resource_write` outside
the measured feed, using the collector's session/clock IDs (ASCII letters,
digits and `_.:-`). The producer and sampler must share the Linux
CLOCK_MONOTONIC time namespace.

Treat XRUN, unknown loss, queue/journal overflow, incomplete row writes and
failed feeds as a failed measurement; don't fill gaps or resume the same
journal. A failed feed can already have delivered callbacks for completed
frames, but never returns a new resource row; retire explicitly for a normal
stop and verify the final write/flush. Event callbacks should be bounded and
nonblocking; room callback timestamp/alignment and raw dual-mic custody still
belong to the product integration. Use retained time bounds and screen for
edge buffers outside the CPU interval, not synthetic timestamps. The Linux
adapter does not replace the actual AFE producer, product-load setup, or
trusted hardware evidence.

For a C++ owner, use the installed headers and `EnglishKwsV7::runtime`
directly. The SDK exports the same C ABI; an external `extern "C"` wrapper
is not required. Build from source with the product BSP toolchain. The SDK
verifies that the BSP's actual headers and linker resolve CLOCK_MONOTONIC,
using `librt` only when required. A precompiled ARM archive made against a
different libc can reference a different time ABI (for example
`__clock_gettime64`); a successful emulator run does not make that archive
suitable for firmware linking. A static diagnostic is separate from the
product-linked owner executable.

### Producer loss before publication and stream close

A v2 evidence bundle requires a separately captured `resources.producer_seal`
file reference (relative path and SHA-256). Create it once, in the AFE producer,
after capture has stopped and every publish attempt has a terminal outcome.
The Linux producer helper stamps the actual CLOCK_MONOTONIC handoff, increments
the producer frame index and counts the block **before** requesting a FramePool
slot. Carry the ticket's epoch, first-sample index, count and ready time unchanged
to the consumer. Record sticky loss on XRUN, failed allocation/commit or upstream
loss, even when the last attempted block is the one that was lost. Do not
substitute publication sequence, receiver arrival time, truncated driver PTS
or totals reconstructed from the consumer. The seal helper detects delayed
stdio write errors at flush. Publish the seal hash only after a successful
seal and close; discard the session on either error. This does not provide
power-loss durability.

The consumer's rows now record `capture_epoch` and `first_sample`. The reader
rejects a gap or mixed epoch, and requires a zero producer loss flag and exact
agreement of produced blocks/frames with consumed blocks/frames to pass. This
guards the terminal drop for which no subsequent gap can be observed. A short
capture with normal stop and an explicit pre-publication rejection drill must
both behave as expected before a long soak. Never regenerate a missing seal or
relax the edge margin to account for a gap. Legacy v1 is unchanged; older
synthetic v2 experiments without producer receipts are not admissible evidence
for the revised reader.


### Orderly end of a timed board capture

Select a fresh CPU receipt path and use `collect_runtime_soak.py` with
`--session-id`, `--clock-id` and `--drain-timeout-seconds` when the measured
owner supports the Linux socket handshake. The tool passes the open descriptor
number as `KWS_SOAK_DRAIN_FD`. The Linux kernel must identify the ACK sender
as the exact measured PID. Launch the owner directly or use an `exec` launcher,
not a wrapper that waits on a separate worker. All measured owner work must
still run within the declared process scope. Keep the descriptor out of other
processes. Control I/O runs off the capture and inference paths:

1. At the scheduled stop request, the sampler sends one byte `D`. The owner
   stops accepting new capture, resolves every in-flight publish outcome,
   drains the consumer, checks the producer seal and closes both journals.
2. Only after successful I/O does the still-live owner send one byte `A`. It
   waits on the same socket; neither successful exit nor a signal is an ACK.
3. The sampler takes the final CPU/RSS/thread sample, then sends one byte `R`.
   The owner closes the socket and exits zero. Missing or invalid
   acknowledgement, timeout, and unsuccessful exit do not produce a CPU
   receipt. Sampling continues during drain; release and exit are excluded.

Plan `--hours` so that the observed clock period, capture startup and shutdown
phase can fit enough whole blocks for the frozen G0 sample minimum. Wall time
at the minimum is not enough when the sample clock is slightly slow. Verify
both existing CPU/audio edge margins from the short run, plus actual writer
queue high-water, bytes per second and spool headroom. Do not pad samples,
trim completed rows, extend frozen margins or switch on this protocol in a
wrapper that does not own capture shutdown. This handshake does not change
the room reader's raw count, loss, cadence or threshold checks.
