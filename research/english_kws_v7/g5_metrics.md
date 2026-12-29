# V7 synthetic G5 statistical readback

> **2026-12-29 prospective successor:** [Acoustic/operational acceptance V3](../../docs/KWS_ACOUSTIC_ACCEPTANCE_V3.zh-CN.md) and `industry_metrics.py` introduce reviewed acoustic equivalence and separate operational FA/h. This page and historical G5 implementation remain unchanged in interpretation.

The versioned `ctc-sequence-score-v1` path is documented in
[scored_decoder.md](scored_decoder.md). It uses a distinct v2 working-point,
native-request and binding path; historical greedy requests and records keep
their original interpretation. `g5_metrics.py` dispatches by the registered
point identity and refuses mixed-protocol calibration grids.

Run `g5_metrics.py calibration` on the preregistered 192 short phrases and 20 hours of continuous negative replay. The output's two working points use the same schema as `v7_device_binding.encode`. Run `g5_metrics.py locked` on an independently registered 1,152 phrases and 40 negative mother-hours, supplying the original calibration plan and replay file as well. Use `--help` for the file arguments. All SHA-256 arguments on the command line refer to the original file bytes. Bindings inside JSON use sorted keys, compact separators, UTF-8 and SHA-256.

The input is an aggregate interface downstream of authenticated acoustic and model replay. Its caller is responsible for validating the fixed weights, PCM, independent held-out engine, synthesizer ancestry, raw phoneme records, native event files and source of each negative track. Board evidence has a separate entry point. The statistical program reads sample clocks and registered outcomes. Its report is scoped to the referenced replay inputs.

## Registered design and replay

| Document | Required contents |
|---|---|
| Design | `stage`, SHA-256 of each candidate pack in `packs`, and arrays of `phrases` and `sessions`. Each phrase has a unique `id`, `voice_family`, zero-based `round`, `condition`, `engine` and `scene`. Both target recordings of a pair share voice, round and scene. Each negative session has a distinct `id`, original `mother_sha256` and 16 kHz sample count. |
| Calibration design | An ordered `grid` of distinct `{max_gap_samples, cooldown_samples}` settings. Four voices each supply four rounds of twelve conditions. |
| Locked design | Twelve voices from one held-out engine each supply eight rounds. Supply the canonical `calibration_lock_sha256`. To use an externally computed session-adjusted interval, bind its estimator as `rate_method_sha256` before opening the locked evidence. |
| Replay | `stage`, canonical `design_sha256`, actual `packs`, `audio` by phrase ID and `replays` by candidate. Each returned utterance binds `pcm_sha256`, sample count, `word_end_sample`, `acoustic_id` and `phoneme_receipt_sha256`. Set `generation` to `returned` or `failed`. Every planned ID has a recorded outcome. |
| Decoder output | Each candidate has one record per registered calibration setting, in grid order, or one record for its frozen locked setting. Each record contains `parameters`, `phrases` and `sessions`. Phrase values are monotone integer event-sample lists, an empty list for no events, or JSON null after a failed synthesis. Session values are event counts from continuous replay of the same negative tracks by both models. |
| Rate review | Locked `rate_assessment` gives each candidate a `review_sha256` and a `model` of `independent_constant_rate`, `session_adjusted` or `undetermined`. For session adjustment also provide an interval object with `model_pack_sha256`, `lower_tail_alpha` 0.025, `hours`, `model_method_sha256`, canonical `session_counts_sha256` and `upper_rate_per_hour`. Supply its canonical `interval_receipt_sha256`. The reviewing statistician owns that estimator and the independence decision. |

Calibration minimizes misses on supported targets among settings with at most 0.10 negative events/hour. Ties use cross-keyword triggers, median first-event latency on successfully triggered supported targets, then registered grid order. Generation failures and unsupported targets stay in the locked planned denominator. Locked triggers on the other target and each of the six named near misses use all 96 planned cases of that condition.

The independent constant-rate upper bound uses each model's one-sided 97.5% Poisson interval. Family resampling for pairwise misses draws twelve complete voice families with replacement. Integer convolution yields the exact empirical bootstrap percentiles. The reported difference is Mero's planned-target failure rate minus Vosen's. Each failed or unsupported target contributes one failure. The 3-percentage-point comparison applies once both models qualify. Counts, estimates and intervals apply to these synthetic conditions.

## Native replay of an individual planned input

Use `g5_native_replay.py` to obtain the actual native emissions and decoder events for one candidate and one planned phrase or continuous session. Supply the original design, pinned request, frozen C11 executable, candidate pack, original model manifest, PCM and a fresh output directory. The request schema is `english-kws-v7-native-g5-input-v1`. It binds the design's canonical digest, stage, trial ID, sample count, raw PCM digest, source candidate manifest, pack, model manifest, executable, frontend, firmware and ordered decoder parameters. The command accepts a mono 16 kHz PCM16 WAV or its `s16le-16k-mono` payload. For a locked replay, include the original calibration lock and its canonical digest. The design and request command-line digests refer to the exact document bytes.

The program invokes `v7_c11_dump_logits --frozen` once, retaining native logits and callback records. A separate Python decoder applies every registered grid point to those same logits. Its first-point event sequence must match every actual C11 callback's keyword ID, frame and sample. The sole locked point always receives this comparison. A failed replay retains its directory and any start evidence. Use points' sample lists for short phrases and their lengths for continuous sessions in the statistical readback. Long sessions preserve decoder state across the entire input. The command measures software replay only.

Use the same executable with the `assemble` subcommand to produce the statistical program’s replay JSON. Pass the original design, generation/acoustic outcomes, and an index of the native evidence directories, each pinned by SHA-256. The index contains `stage`, canonical `design_sha256`, `packs`, `runner_sha256`, and `trials[candidate][trial_id]`. Each available row gives its directory relative to the evidence root, `request_sha256`, and `returned_sha256`. Failed phrase rows use JSON null. A locked index also provides `calibration_lock` and requires the separate reviewed rate-assumption file. Assembly rereads each original logit stream and callback file, verifies its candidate and source, and recomputes every event sample before emitting the dual-candidate replay.
