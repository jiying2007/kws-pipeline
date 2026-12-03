# 英文近音开发评测器

该离线研究工具读取一条 16 kHz 单声道 PCM16 WAV，输出八种注册发音之一或 `OTHER`。两组候选分别以 /m/、/v/ 家族为中心。英语音素 CTC 编码器在词内定位音素窗口，读出层用三个隐藏层的特征比较同组发音，并检查开放语音。输出适合用于合成发音开发实验。正式 G1 需要独立登记的协议、音源、校准锁和独立盲测。SSC305 运行时接口见上一级目录。

## 运行

在已安装 NumPy、CPU 版 PyTorch 和支持 Wav2Vec2ForCTC 的 Transformers 的 Python 环境执行。调用方提供已训练的读出层和本地编码器目录。运行期间编码器从本地加载。

```bash
python -B research/english_kws_v7/pronunciation_observer/score_wav.py \
  "$ENCODER_DIR" "$READOUT_NPZ" "$WAV_PATH"
```

* 编码器采用 `MultiBridge/wav2vec-LnNor-IPA-ft`，固定提交 `29e0d39eb0d5b672c2e8d46cc78a95501946bf7c`。源码核验 `model.safetensors` 和 `config.json` 的 SHA-256。该编码器的登记许可证为 CC BY 4.0。
* 复现 R25 已冻结候选时，先核验读出层 NPZ 的 SHA-256 为 `8f4d0e8f5567f1931e6491c1a009f0f605208ace1d163a15158a279f3eafe000`。它包含权重、偏置、全词与成对比较的混合系数，以及八项拒绝阈值。
* 每个 `OTHER` 都保留为未接纳结果。开放词、截断词和低置信度输入都可能产生这个输出。训练使用的显式负例需要其独立来源与准入回执，开发评测的 `OTHER` 无此权限。
* 标准输出为一条 JSON。`prediction` 是最终判定。`reason` 给出接纳、竞争余量不足、开放词/截断或输入帧数不足。适用时 `raw` 和 `margin` 给出拒绝判断前的候选及其最小比较余量。

[编码器来源和作者署名](https://huggingface.co/MultiBridge/wav2vec-LnNor-IPA-ft/tree/29e0d39eb0d5b672c2e8d46cc78a95501946bf7c)

## 自检

下列命令仅需要 NumPy。它用小型穷举格核对音素占据率，对接纳、拒绝及边界阈值分别计数，并通过外部工作目录实际调用短 WAV 的命令行入口。

```bash
python -B research/english_kws_v7/pronunciation_observer/smoke.py
```
