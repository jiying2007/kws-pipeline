# Weak phone C11 contract

This independent research library implements `KWSPH001`, version 1, the frozen
25 segmental request units plus CTC blank, and `weak-phone-greedy-run-peak-v1`.
It does not accept legacy `KWSV7C01`, imply acoustic source qualification, or
supply calibrated FAR/FRR or SSC305 resource measurements.

## Pack and ownership

The 160-byte header is `<8s15I32s32s28x`: magic `KWSPH001`, version 1,
header bytes 160, candidate ID (1 VOSEN, 2 MERO), classes 26, blank 0,
parameter floats 46010, payload floats 56370, sample rate 16000, FFT 512,
window 400, hop 160, Mel bands 40, hidden 96, blocks 4, left context 4;
then exact vocabulary-file SHA-256, training-protocol-file SHA-256 and
28 zero bytes. The loader checks every value, both externally supplied hashes,
and the candidate ID. The vocabulary digest also equals the compiled constant
because the candidate sequences contain fixed IDs.

Payload is little-endian float32 in Python `format.STATE_LAYOUT` order:
input weight/bias; four linear weight/bias and depthwise memory weight/bias
blocks; 26-class output weight/bias; Mel257x40; mean40; scale40. Total is
225640 bytes. All values must be finite; Mel values are in [0,1] with a positive
entry in every column, and normalization scales are strictly positive.
A failed loader leaves the model magic invalid.

The library has no allocation, file I/O or dynamic-size model. Callers own model
and stream storage. The separately compiled CLI owns file I/O and heap buffers.
It requires new output paths, preserves failure artifacts and performs no retry.

## Acoustic stream

The numerical formula preserves the existing frontend and FSMN backbone:
PCM16 divided by 32768, periodic Hann400 centered inside FFT512 (56 zeros on
each side), center=false, hop160, original packed triangular 40-band Mel,
log1p, TRAIN-only mean/scale; input Linear40x96; four causal residual blocks
with depthwise kernel5 and left4; Linear96x26. Dropout is absent at inference.
Whole-clip processing does not pad the tail. No DC removal or preemphasis is
introduced. Internal nonfinite activations are rejected.

Contiguous chunks contain 1..16000 samples. The first frame becomes available
at segment origin+512, then every 160 samples. This is an information clock,
not an acoustic word-end label. Explicit discontinuity requires a forward
sample gap and resets pending PCM, FSMN memory and the complete decoder.

## Event semantics

All 26 float32 logits participate in argmax; ties choose the smallest ID.
Every nonblank argmax run is retained, including low-margin phones. Blank emits
nothing but resets the CTC repeat cache. A repeated nonblank run updates its
peak margin; margin is double(top1)-double(top2), including blank among classes.
No confidence filter deletes an inserted phone.

The exact suffix is VOSEN `[5,3,16,11,13,21,10]` or MERO `[5,3,9,22,23,11]`.
Every run in the suffix must have peak margin >=1.0. Span is inclusive,
`current_trigger_frame - first_target_phone_frame + 1 <= 160`. A final run may
cross the margin threshold on a later frame. Once eligible, that final run
consumes its one match opportunity even if cooldown suppresses the event;
it cannot trigger later merely because cooldown ended. Cooldown is 16000
samples from the last emitted event. Expired runs are removed while the last
argmax cache is retained, so a long constant run cannot invent a new token.
Reset/discontinuity clears sequence, repeat cache, cooldown and diagnostic
counters; callers can aggregate separate-segment reports externally.

Invalid decoder inputs leave both state and result unchanged. Pure raw CTC
argmax reconstruction is reported separately from confidence-gated KWS events.

## Build and CLI

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -ffp-contract=off \
  research/english_kws_v7/weak_phone/v7_weak_phone.c \
  research/english_kws_v7/weak_phone/v7_weak_phone_replay.c -lm -o weak_phone_replay
```

Invocation is:

```text
weak_phone_replay PACK PCM16 CANDIDATE_ID VOCAB_SHA PROTOCOL_SHA LOGITS_F32 REPORT_JSON
```

Only a separately registered real replay may invoke this on real weights/PCM.
The CLI accepts a complete 832..256000-sample clip, writes row-major 26-class
little-endian float32 logits and a JSON report with `frames`, `pcm_samples`,
`event_count`, `cooldown_suppressed_count`, `argmax_sequence`, and `events`.
Each event has candidate, trigger frame, first target-phone frame, inclusive
span, information sample clock and per-run peak margins. No threshold sweep
or waveform normalization occurs in this runner.

## Validation scope

`tests/test_english_kws_v7_weak_phone_native.py` compiles the library and uses
only a handwritten synthetic pack for parser checks and hand-constructed logits
for C/Python decoder parity. It covers identity/candidate/hash/geometry/zero
padding, malformed finite values, blank and repeats, low-margin insertions,
float32/double boundary behavior, inclusive span, expiry, cooldown consumption,
strict clocks, reset/discontinuity and rejection atomicity. It does not call the
acoustic stream, open audio, load real weights, initialize a neural model or
run real acoustic forwards. Actual trained-weight C/Python acoustic parity is a
separate, budgeted post-fit gate.
