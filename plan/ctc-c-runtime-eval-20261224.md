# 产品运行时评测链：C runtime (KWSP) → sealed FAR（2026-12-24）

## 1. 产品部署链确认

`train_ctc.py`（TinyStreamingRNN 5-token CTC）→ `training/export_model.py`
→ **KWSP `.kwm`** → `src/model.c` + `src/decoder.c` + `src/kws.c`（C 运行时）。

`plan/export_ctc_negative_events.py`（上一轮）是 Python TinyStreamingRNN 模拟；
本轮打通**与部署实现一致的 C 运行时评测入口**。

## 2. host 构建（41 实测）

```
cmake -S <worktree> -B <scratch>/kws-cmake-build \
  -DKWS_BUILD_TESTS=OFF -DKWS_BUILD_BENCH=OFF -DKWS_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build <build> --target kws_wav kws_raw_stream kws_posterior_dump kws_decoder_replay
```
- 2s 构建成功；`kws_wav` / `kws_raw_stream` / `kws_posterior_dump` / `kws_decoder_replay` 可用。
- `kws_raw_stream model.kwm keywords.kwk rec-id < pcm16le.raw` 从 stdin 读连续 PCM，
  输出 `{"keyword_id","time_s","confidence"}` 与 `{"type":"stats",...}`。

## 3. 导出与实测

- `export_model.py --checkpoint model-diag --tokens keywords/tokens.example.txt` →
  `model.kwm`（6812 B）+ provenance（1.1 MB）；`compile_keywords.py` → `keywords.kwk`（120 B，2 keywords）。
- 合成正例 `clips/train/train-positive-1-0-v0.wav`：

| 实现 | 事件 | 帧 | 置信度 |
|---|---|---|---|
| Python 桥 (`export_ctc_negative_events.py`) | kw1 | 51 | 0.550548（min token prob） |
| C 运行时 (`kws_raw_stream`) | kw1 | 51（1.045s） | 0.768031（CTC trie 路径分数） |

**帧一致，置信度定义不同**：C decoder 是 CTC 前缀 trie + 路径分数，并带
`refractory_ms=1200`（60 帧）抑制；Python 桥是 min-token-prob、无内建冷却。

## 4. 新工具：`plan/export_ctc_c_events.py`

- 把 keywords TSV 的 threshold 列改写为 `--threshold`（默认 0.001，近无阈值）→ 编译临时 `.kwk`；
- 每个 speaker 的 WAV 按序拼接为连续 PCM16LE（cold state，无 per-clip reset）喂 `kws_raw_stream`；
- `{"keyword_id","time_s","confidence"}` → `[frame, keyword_id, confidence]`
  （`frame = (time_s*16000-400)/320`，20 ms hop，与 `FRAME_SECONDS=0.02` 一致）；
- 输出 `kws-negative57-events-v1`（`models: {"ctc_c_runtime": sha256(model.kwm)}`），
  可被 `negative57_far_curve.py` / `run_sealed_far_chain.py` 原样消费。

## 5. 41 实测（诊断 checkpoint）

- 合成正例：1 事件 `[[51, 1, 0.768031]]`。
- AISHELL smoke 2.440626h / 4 spk / 1439 clips：C 运行时 ~13s 跑完，0 事件；
  `negative57_far_curve.py --checkpoints-only` → `ctc_c_runtime: INSUFFICIENT_EXPOSURE`
  （曝光 2.44h < 29.96h 门，诚实 FAIL）。
- 吞吐 ~680× 实时（0.6h 音频 3.2s），全量 179.38h 约 16 分钟。

## 6. 边界与建议

- 产品一致评测（promote 证据）应使用 **C 运行时**（`export_ctc_c_events.py`）；
  Python 桥保留为快速诊断（数值更快，但置信度语义不同）。
- 诊断模型仅 4 epoch 合成训练，0 事件属预期；真实重训后同一命令产出 sealed FAR 曲线。
- 测试：+4（`CtecRuntimeEventsTests`）→ **117 OK**。
