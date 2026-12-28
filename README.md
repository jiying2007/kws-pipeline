# kws-pipeline

> **2026-12-29 prospective acceptance:** [Acoustic and operational KWS acceptance V3](docs/KWS_ACOUSTIC_ACCEPTANCE_V3.zh-CN.md) separates acoustic-equivalent pronunciations from distinguishable confusables and counts actual unintended continuous wake events. Historical results and research-only boundaries remain unchanged.

> **2026-12-09 current English V7 research:** independent **Hey Mero** /heɪ ˈmɛroʊ/ and **Hey Vosen** /heɪ ˈvoʊsən/ retain separate model identities. R17 and R40 did not establish source admission; the exposed R41/ordered-posterior work remains development evidence. The [bounded synthetic exploration implementation](research/english_kws_v7/exploration/README.zh-CN.md) connects new E1 source experiments, four native observers, ancestry-isolated snapshots and independent FSMN training. The [scored C11 path](research/english_kws_v7/scored_decoder.md) adds acoustic working points. New source qualification, trained V7 candidate weights, independent CAL/LOCKED evidence and physical SSC305 acceptance remain uncompleted. Historical failed studies and the old disabled training plan retain their original status. Historical entry points remain available: [disabled dual-candidate training plan](configs/research/english-kws-dual-track-v7-training-plan.json), [G3/G4 handoff](research/english_kws_v7/handoff/README.md), and [R35 entry](research/english_kws_v7/R35_ENTRY.md). Completed [E1-A repair1 screening](research/english_kws_v7/exploration/results/e1-a-repair1-20261209-summary.json): 84 generations and 336 observer calls; the frozen rules support 0/84 and retain 84/84 as UNKNOWN. This does not establish 84 incorrect pronunciations. E1-B and actual research training have not started; no new training authority is granted.

> **2026-12-04 historical English V7 snapshot:** independent **Hey Mero** /heɪ ˈmɛroʊ/ and **Hey Vosen** /heɪ ˈvoʊsən/ candidates follow the [dual-candidate training plan](configs/research/english-kws-dual-track-v7-training-plan.json) and [final-plan G3/G4 handoff](research/english_kws_v7/handoff/README.md). The [R35 G1/G2 entry](research/english_kws_v7/R35_ENTRY.md) preserves the fixed scoring gates and native returns. R37 stopped before formal G1 admission; genuine G2 evidence, trained V7 models and physical-device acceptance remain uncompleted. The V5 Mero-only statement and earlier results below are historical records.


> **Current work: KWS technical research only.** Use
> [Research execution boundary](docs/RESEARCH_ONLY_EXECUTION.md) and
> [independent dataset iteration](.github/workflows/dataset-driven-iteration.yml).
> Baseline identity comes from
> [the research model manifest](configs/research-baseline.xiaowo.json),
> not an approval or publication path. Historical release terminology below
> describes preserved prior experiments and must not gate research.


[English](README.md) | [简体中文](README.zh-CN.md)

Research: [reusable modules, retained results and independent evidence boundaries](research/README.md)

2026-11-14 bilingual execution: [approved V4 baseline and next actual experiment](docs/KWS_V4_EXECUTION_BASELINE_20261114.md). Mandarin retains the strong FSMN mainline; English Hey Mero / Hey Vosen receive a bounded online student experiment using the original 63 WAVs and existing ASR evidence. Independent acoustic and physical SSC305 confirmation remain separate completion levels.

2026-11-11 strong FSMN deployment: [R1 initialization confirmation](docs/KWS_V3_CONFIRMATION_20261110.md) and [immutable borrowed-weight SDK and resource results](docs/KWS_V3_RESOURCE_20261111.md). The new explicit constructor removes the second initialization model allocation while preserving the existing INT8 payload, arithmetic and copied API. Acoustic calibration and physical SSC305 measurements retain their separate evidence requirements.

2026-11-07 natural coverage: [64 new windows and complete 73-window replay](docs/KWS_NATURAL_COVERAGE_20261107.md) and [execution summary](research/natural-coverage-20261107/execution-summary.json). All 192 new native observations are preserved; the 73-window parent-PCM union is 2,022.897 seconds. Frozen full-text quorum yields zero weak-label candidates, so both keywords retain 73 masked unknowns and accepted natural negative time remains zero.

Saved-output follow-up: [264-condition CTC results](docs/KWS_SAVED_CTC264_20261106.md) and [aggregate execution index](research/saved-ctc264-20261106/execution-index.json). The completed calculation and audit add no model forward or optimizer update; posthoc conditional alignment is not acoustic or decoder correctness evidence.

2026-11-06 continuation: [current integration state](docs/KWS_CONTINUATION_ACCEPTANCE_20261106.md), [completed context52/tail7 results](docs/KWS_CONTEXT52_TAIL7_20261106.md) and [execution index](research/context52-tail7-20261106/execution-index.json). The fixed training and development observations retain their weak-label and exposed-development scope.

Dataset implementation: [32 reference identities, append-only D2 execution, native ASR weak views and actual training consumption](docs/KWS_D2_IMPLEMENTATION_20261105.md). The first 24 new native returns, 55 recognition calls and fixed 25-step consumer probe are reported separately from the uncompleted 2,048-candidate target.

Latest D1 checkpoint: [256 accounted cells, fixed-initialization comparison and native keyword observations](docs/KWS_D1_ACCOUNTED256_20261105.md). The 255 returned audio cells and one consumed unknown are reported separately.

Current status: [model and engineering summary](docs/KWS_LANDING_STATUS.md#current-model-and-engineering-status), checked 2026-10-29. The [historical engineering audit and earlier closure record](docs/KWS_PRODUCTION_CLOSURE_2026-10-29.md) binds merged repairs, new regressions, pending local acceptance and the remaining data, candidate, final-AFE and physical-board gates. Historical SKU, retained FSMN B/OR and posterior-only C keep their separate evidence scopes; no current model has independently measured real-human and physical SSC305 performance.

Current archive delivery: [complete public archive, index and verified restoration](research/consolidation/ARCHIVE_DELIVERY_2026-10-09.md). The old expanded-copy target is cancelled; its historical status remains NOT_PUSHED. D20 numerical failure and D90 not yet tested, fixed50 inconclusive support and the old-model nightly failure remain separate; human/device qualification is deferred.

> **Evidence boundary — read this before quoting any number below.**
> The qualification recorded in this repository was produced on a **synthetic
> corpus**. It is historical synthetic engineering evidence, not independent
> real-speech or device evidence. Two scientific measurements remain **NOT_RUN**:
> real human speech through the final microphone/enclosure/AFE, and physical
> target-board performance/soak. They need hardware and human subjects. The
> former manual GitHub Release publishers (`real-human-qualification.yml`
> and `target-dut-qualification.yml`) are **retired from active Actions**.
> Standalone source/consent/AFE/acoustic and physical-resource evidence scorers
> remain for independently authorized research experiments. No real-human
> or SSC305 experiment is claimed by their presence. Historical
> `configs/shipping.xiaowo.json` is not research approval. See
> [Validation boundary](#validation-boundary).

`kws-pipeline` studies low-compute, streaming keyword spotting for embedded Linux/RTOS-class systems. The **frozen historical synthetic model comparator** recognizes precisely two four-character Mandarin wake phrases:

- **你好小窝** — `ni3 hao3 xiao3 wo1`
- **小窝小窝** — `xiao3 wo1 xiao3 wo1`

The standalone two-character phrase **小窝 is a partial/negative phrase**, not an accepted full-wake positive. The frozen comparator uses a dedicated five-token vocabulary (`<blk>`, `ni3`, `hao3`, `xiao3`, `wo1`). The framework supports larger vocabularies and configurable keyword packs, but arbitrary-Mandarin L0 phrase replacement has **not** been independently evaluated for this frozen comparator.

The engine consumes mono PCM16 16-kHz audio after a lightweight BF/AEC/RES/NS/AGC chain such as [`jiying2007/audio-pipeline`](https://github.com/jiying2007/audio-pipeline):

```text
PCM16 16 kHz
 -> 25 ms / 20 ms-hop log-mel or PCEN-lite
 -> tiny int8-weight streaming RNN
 -> pinyin-token logits
 -> shared-prefix keyword Trie
 -> CTC repetition + prefix arbitration
 -> speech / threshold / refractory gates
 -> wake event
```

<a id="current-engineering-qualified-model"></a>

## Historical engineering-qualified model

The **historical GitHub Release archive** [`model-749187ec1d66`](https://github.com/jiying2007/kws-pipeline/releases/tag/model-749187ec1d66) records the following old provenance (the active scientific comparator uses the Git model registry, not Release download):

- model-training run `34134789576`;
- exact trained HEAD `749187ec1d6662658f06aa9c76d47fde835968db`;
- `model.kwm` SHA256 `ece44b47bd378c20dd254220b368e41143ec678cbab9dc56901513026ed8d402`;
- exact two-phrase historical keyword pack above;
- untouched synthetic qualification seed `271838`, now **consumed and permanently frozen**;
- qualification `256/256`, `0 FR`, `0 FA`;
- strict robustness pass;
- continuous synthetic hard-negative FAR evidence with `0 FA` and full manifest coverage.

These are **historical release qualification results**. The later frozen-model
[nightly run 37860130019](https://github.com/jiying2007/kws-pipeline/actions/runs/37860130019)
failed: **2 false accepts / 8 hours**, upper95 **0.786974 FA/h** (gate: 0 false
accepts and upper95 ≤ 0.40). It tested this same old model, not D20/D90. This
negative result is retained as historical research evidence, not a release decision. See the [current audit](research/consolidation/CI_AUDIT_2026-10-09.md). The separate [2026-10-14 entry](docs/KWS_LANDING_STATUS.md#2026-10-14-current-source-entry) links later nightly failure `38482297930` on its exact historical source; it is not a new acoustic evaluation of current main.


The Git storage allowlist keeps `models/registry/**` tracked even when generated `.kwm` and `.pt` intermediates are ignored; archived bytes remain independently hash-verified.
The frozen synthetic comparison now uses [`configs/research/two-keyword-synthetic-comparator.json`](configs/research/two-keyword-synthetic-comparator.json). It fixes the historical thresholds, model/keyword hashes and original stale-calibration status, **without** granting training, release, real-human acoustic or physical-board qualification. The retired commercial configuration remains available only through Git history.

The current source contract separately records `recalibration_required=true`;
historical qualification does not qualify changed runtime source.
See [research and historical evidence status](docs/KWS_LANDING_STATUS.md) for the exact evidence scopes.

### Reproducible model and keyword asset verification

The source-controlled [frozen Git registry](models/registry/model-749187ec1d66/)
contains the exact model, checkpoint, keyword pack, TSV, provenance and checksum
manifest. The historical model is a **synthetic comparator**, not an accepted
new KWS model. Verify its bytes without downloading or publishing any Release:

```bash
python3 tools/verify_model_registry.py \
  --registry-dir models/registry/model-749187ec1d66
python3 tools/verify_research_model_assets.py \
  --assets-dir models/registry/model-749187ec1d66 \
  --registry-tag model-749187ec1d66
```

The verifier requires both the repository's four SHA-256 pins
(`configs/research/two-keyword-synthetic-comparator.json`) and the archived
`MODEL_SHA256SUMS` manifest. Replacing an asset and regenerating its checksums
cannot evade the independently pinned source hash. Existing
`tests/test_model_release_pin.py` is a historical filename; its offline
negative tests still cover modified assets, missing assets and forged manifests.

## Runtime and technical research properties

- C11 + libm only in the real-time library; PyTorch and `pypinyin` remain offline.
- No heap, hidden thread, lock, filesystem or text/pinyin conversion in the real-time path. This is enforced rather than assumed: `tools/check_runtime_purity.py` checks the undefined symbols of `libkws_pipeline.a` against an explicit allowlist (internal `kws_*` calls, `mem*`, ISO C math, the stack protector and the ARMv7 EABI divide helpers), so a new external dependency fails CI instead of passing review unnoticed.
- Caller-owned aligned engine arena; model tensors are zero-copy views into a read-only `.kwm` blob.
- **KWSP ABI v2**: fixed 16-kHz / 400-sample / 320-sample geometry, vocabulary fingerprint and frontend identity.
- **KWKP ABI v3**: per-keyword threshold, trailing-blank requirement, priority and `immediate` / `longest` / `grace` prefix policy.
- Adjacent repeated acoustic tokens obey structural CTC blank-separation semantics.
- Shared-prefix phrases are resolved independently of TSV order: `immediate` ranks priority, depth, confidence; `longest`/`grace` rank depth, priority, confidence. Exact ties select the smaller unsigned keyword ID. Per-frame pending arbitration preserves the held winner's grace age when only its confidence improves.
- `kws_engine_notify_discontinuity()` clears partial acoustic state on XRUN, route, clock or suspend/resume discontinuities.
- Runtime accepts versioned external-AFE metadata and exposes bounded telemetry for reproducible acoustic and embedded diagnostics.

The larger ~420-token / ~26-KB model described in design notes is a **framework sizing option**, not the identity of the currently qualified five-token model.

## Build and install

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKWS_STRICT=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix /your/prefix
```

Installed consumers can use either CMake package metadata or `pkg-config`:

```cmake
find_package(KwsPipeline CONFIG REQUIRED)
target_link_libraries(app PRIVATE KwsPipeline::core)
```

## Frozen research keyword pack and customization boundary

The frozen historical two-phrase research TSV is exactly:

```text
id  text      threshold  explicit-pinyin
1   你好小窝  0.55       ni3 hao3 xiao3 wo1
2   小窝小窝  0.55       xiao3 wo1 xiao3 wo1
```

Compile it with:

```bash
python3 tools/compile_keywords.py \
  --tokens keywords/tokens.example.txt \
  --keywords keywords/zh_cn_example.tsv \
  --out-pack build/xiaowo.kwk \
  --out-header build/keywords.generated.h \
  --out-json build/keywords.json
```

L0 keyword-pack experiments are meaningful only when every requested acoustic token exists in the loaded vocabulary; the changed pair must be independently evaluated. This historical five-token comparator covers only the two full phrases above. A different Mandarin phrase needing other tokens requires a broader/retrained model and fresh acoustic measurements, never an unmeasured zero-training capability claim.

See `docs/CUSTOMIZATION.md` for L0/L1/L2 rules.

## Domain-aware self-training and self-validation

The repository provides a deterministic offline loop:

```bash
python3 training/iterate_domain.py \
  --config configs/training/xiaowo.torch-domain.json \
  --runner build/kws_wav \
  --work-dir build/domain-loop
```

The formal loop uses real C-runtime evaluation, four fixed training rounds, calibration/test gates, hard-negative replay, adaptive domain curriculum, untouched qualification, robustness slices and continuous-FAR evidence. Its synthetic matrix spans nominal 0.3–5.0 m distance, azimuth, RT60, SNR, white/fan/motor/media noise and playback/AEC-residual proxies.

The accepted release's formal qualification seed `271838` is exposed and must never be retried. The active seed and retired-seed list for a future model candidate are governed by `configs/training/xiaowo.torch-domain.json`; do not reuse any retired seed for maintenance or requalification.

### Nightly regression is intentionally separate

`.github/workflows/far-nightly.yml` does not retrain or publish a model. It loads the immutable historical comparator from `models/registry/model-749187ec1d66/`, checks SHA-256 against `configs/research-baseline.xiaowo.json` and the Git registry manifest, then evaluates four bounded independent synthetic-negative shards. It does **not** download or consult a GitHub Release, nor turn a failed long-FAR result into an accepted model.

`configs/nightly.xiaowo-frozen-model.json` contains **no formal qualification seed or FAR-holdout namespace**. Nightly evidence is regression evidence only; it can never become fresh qualification evidence.

## Final AFE integration contract

Synthetic formal training currently uses the built-in proxy AFE, but the renderer already provides a fail-closed `command` AFE backend for the final product pipeline. The backend binds:

- exact invoked executable SHA256;
- command-template SHA256;
- exact ordered AFE config-file bundle SHA256;
- left/right input hashes and output hash;
- result-sidecar hash;
- reported latency in samples;
- optional final pipeline SHA/source SHA/toolchain identity.

Future independently authorized experiments may bind a measured `audio-pipeline` executable/config and actual microphone/board identity; until then real-human FAR/FRR and SSC305 figures remain NOT_RUN, not approved.

## Immutable training environment

For reproducible research training, use an immutable OCI image referenced as `name@sha256:<digest>`. `training/Dockerfile` performs no network dependency installation. `training/build_container.py` validates the immutable base and records a build receipt. The real `torch_ctc` integration workflow uses repository variable **`KWS_TRAINING_IMAGE`** (or the manual `training_image` input) and accepts only a digest-pinned image reference.

## Continuous evaluation and statistical boundary

```bash
python3 eval/run_corpus.py \
  --runner build/kws_wav \
  --model build/base.kwm \
  --keywords build/xiaowo.kwk \
  --references qualification/references.jsonl \
  --audio-root qualification/audio \
  --detections qualification/detections.jsonl \
  --provenance qualification/detections.provenance.json
```

Evaluation provenance binds every actual WAV and validates duration from decoded frames. Synthetic/nightly long-FAR is a strict regression signal, not a commercial real-world FAR claim. A zero observed count is interpreted with statistical confidence bounds rather than as proof that the true rate is zero.

## Real-human corpus contract — deferred next phase

When real data is introduced, the exact final references manifest must be audited for speaker/session/source isolation:

```bash
python3 training/audit_dataset.py \
  --split train=data/train.jsonl \
  --split calibration=data/calibration.jsonl \
  --split qualification=qualification/references.jsonl \
  --audio-root qualification=qualification/audio \
  --require-metadata speaker_id \
  --require-metadata session_id \
  --require-metadata source_id \
  --report qualification/dataset-audit.json \
  --fail-within-split
```

Recordings used for tuning, hard-negative mining or false-reject replay may not later be reused as unbiased final qualification evidence.

## Independent physical-device research measurements

Current KWS training, data provenance and paired acoustic experiments do **not**
require product certification, a shipping tuple or a GitHub Release. Physical
measurement is a separate, source-pinned research track. When the actual target
and authorized recordings are available, collect final microphone/AFE speech,
continuous negatives, real SSC305 CPU/RSS/stack/temperature/power, audio
continuity and measured latency; missing observations remain **NOT_RUN**.

The existing `tools/collect_runtime_soak.py` and
`tools/collect_target_evidence.py` can retain original device traces and exact
model/firmware/source/toolchain/measurement identities. Do not substitute host
QEMU, synthetic WAVs or manufactured receipts for real device execution.
A collector schema and a successful code test are not acoustic qualification.

The old product/Shipping how-to, Release-named example artifact paths and
`tools/qualification_manifest.py` / `tools/qualification_gate.py` invocation
are **not current research instructions**. Those historical CLI formats are
default-deny and may be replayed only with explicit
`--historical-replay-only`; their archived explanations remain in
[historical release qualification](docs/RELEASE_QUALIFICATION.md) and
[device evidence](docs/TARGET_EVIDENCE.md). No shipping/release publisher is
active and no product approval is implied by a research measurement.

## Validation boundary

CI proves software contracts and deterministic/synthetic regressions: GCC/Clang, CTest, static analysis, coverage, ASan/UBSan, libFuzzer, a Cortex-A32 cross-build **whose CTest suite is actually executed under `qemu-arm-static`** alongside a hosted-vs-Cortex-A32 numerical parity gate on the int8 kernel, frontend/decoder contracts, corpus identity, self-training, robustness/FAR regression, runtime-soak/target-evidence schema validation, SDK reproducibility, model supply-chain integrity and frozen research model asset SHA-256 pins.

It does **not** claim independent real-human acoustic performance or physical SSC305 results. Future physical research measurements require separately authorized human audio, actual final microphones/enclosure/AFE and measured target-board performance/soak. Missing external evidence remains NOT_RUN or BLOCKED and does not block current data preparation, training or paired research evaluation. The former GitHub Release and product/shipping approval publishers are retired; no current experiment produces their approval authority.

See `docs/README.md`, `docs/CUSTOMIZATION.md`, `docs/RELEASE_QUALIFICATION.md`, `docs/TARGET_EVIDENCE.md`, `docs/CORPUS_IDENTITY.md`, `docs/AUDIO_DISCONTINUITY.md` and Issue #2.

## License

Apache-2.0. See `LICENSE`.
