# V1319：Piper 输入契约与整词身份 2×2 对照

Base `b60d7324bc4ff71d86ae28a646ee8abd478cb9e0`。纯合成、普通词，不训练目标词、不做产品验收。独立审查完成。

# Piper 输入契约的版本分歧
- [原 rhasspy/piper Python voice.py](https://github.com/rhasspy/piper/blob/master/src/python_run/piper/voice.py) 的旧 Python 实现从 BOS 开始直接接第一音素，再插入 PAD；与历史直接注入相同。
- [原 rhasspy/piper-phonemize C++](https://github.com/rhasspy/piper-phonemize/blob/master/src/phoneme_ids.cpp) 在 interspersePad 时 BOS 后插入 PAD；[训练文档](https://github.com/rhasspy/piper/blob/master/TRAINING.md) 使用该 phonemizer。
- [当前 OHF-Voice Piper](https://github.com/OHF-Voice/piper1-gpl/blob/main/src/piper/phoneme_ids.py) 和实际安装 piper-tts 1.9.3 的 API 对 48 个基础输入确认 BOS/PAD。模型配置 piper_version=1.0.0，故必须区分原 Python 推理入口、训练/C++契约和当前 Python API；不能把历史路线简单定性为全部错误或声学失败唯一原因。
- 新研究采用显式双入口（有/无 BOS PAD）与 G2P 分离实验，保留历史结果不改标签；未来合成数据登记 tokenizer contract 唯一 ID，默认对齐训练/C++和当前 API，但须以实际声学观察器和独立验证决定数据采用。
- [Sherpa-ONNX 的相关缺 PAD 报告](https://github.com/k2-fsa/sherpa-onnx/issues/3721) 只是线索，不替代本模型实验。


## 实验与结果
48 基础样本（六词族×两角色×两中性载句×两新近期声线），4个入口×2条件=384条实际PCM，192个clean render（144 unique），96个同ID对照PCM逐位一致。文本G2P与显式phone在第一载句完全相同；第二载句仅carrier元音处理不同，body声学符号不变。固定 noise_scales=0/1/0、同图、同音量处理。不是默认随机合成或整个SDK。288条历史 Piper 输入ID审计全部缺BOS后PAD，旧Python路径本身如此，历史标签不重写。
补齐PAD使48/48原始音频发生变化，192次标记图对原图实测最大PCM误差0 LSB。标记跨度中心位移中位743 samples（46.4ms），表明时标偏移具有真实输入契约来源之一，非独立声学真值。

| 模型/入口 | clean 严格整句/唯一体词 | 5dB 严格整句/唯一体词 | clean / noisy 体词完整配对 |
|---|---:|---:|---:|
| w2v/legacy | 14/24 of 48 | 1/4 of 48 | 5/24 ; 2/24 |
| w2v/legacy_pad | 26/27 of 48 | 5/6 of 48 | 9/24 ; 2/24 |
| w2v/text_nopad | 16/25 of 48 | 1/5 of 48 | 5/24 ; 1/24 |
| w2v/text | 24/25 of 48 | 4/8 of 48 | 7/24 ; 3/24 |
| whisper/legacy | 14/30 of 48 | 6/13 of 48 | 9/24 ; 2/24 |
| whisper/legacy_pad | 22/26 of 48 | 6/12 of 48 | 8/24 ; 3/24 |
| whisper/text_nopad | 13/29 of 48 | 5/14 of 48 | 9/24 ; 1/24 |
| whisper/text | 19/23 of 48 | 6/11 of 48 | 7/24 ; 1/24 |
| phone/legacy | 0/12 of 24 | 0/7 of 24 | 5/12 ; 2/12 |
| phone/text | 1/11 of 24 | 0/6 of 24 | 4/12 ; 1/12 |

整个载句严格匹配与唯一body词出现诊断分开；后者不是严格位置识别。W2V 无词LM自由贪婪，以及同长度整句CTC已知正确/foil相对路径，均独立报告。Whisper tiny.en 英文自由解码，不给目标文本。独立 TIMIT full sequence 及 body phone unique 在一声线两个主入口限定子集上执行，无法独立拆BOS和G2P；双ASR同意不是人工声学真值。

两路词ASR + TIMIT 实际前向 864 条，192 次标记推理；另独立CTC 96 路径，最大概率log误差 6.38861e-05。重复同ID对照不是独立样本。9项自动测试三模式通过。源、模型、配置、代码、后验和失败记录均登记，无新训练模型/产品晋升。

## 双词ASR联合诊断
- legacy|clean|all: 16/48，完整配对 2/24
- legacy|5dB|all: 2/48，完整配对 1/24
- legacy_pad|clean|all: 16/48，完整配对 4/24
- legacy_pad|5dB|all: 3/48，完整配对 0/24
- text_nopad|clean|all: 19/48，完整配对 2/24
- text_nopad|5dB|all: 1/48，完整配对 0/24
- text|clean|all: 12/48，完整配对 2/24
- text|5dB|all: 3/48，完整配对 0/24

## 复现
使用归档的 `design.json`、`board.json`、`audio.npz` 与 model receipt/post，按 SHA 核验。复用 V1317 固定 Piper ONNX 和配置/marked graph、V1317 TIMIT-large 官方固定资产；下载脚本将两套外部 ASR 模型锁定到官方 revision/哈希。环境 piper-tts 1.9.3，完整环境清单附聚合。执行 design.py → render.py → marks.py → w2v.py/whisper.py/phone.py → verify_ctc.py → summarize.py → unittest。保留历史源的 ARPAbet/IPA 映射。默认合成入口应显式核对训练/C++及当前API BOS+PAD，但采用哪套语料仍需逐角色独立资格，不从本已曝光板拟合阈值。

## 淘汰及下阶段决策

当前API文本/PAD组合在干净/5dB两词ASR联合唯一body为12/48、3/48，相比legacy16/48、2/48，V/B 5dB完整配对仍0/16；W2V严格整句改善，但Whisper唯一body与独立TIMIT body均下降。单独PAD的W2V clean严格整句14→26/48，Whisper14→22/48，而唯一body分别24→27及30→26；说明部分收益来自载句识别/序列完整性，不能误报目标词声学增加。六词族配对bootstrap仅探索性，不能当独立大样本置信。继续将两种入口当可复现候选，优先当前API/训练C++契约的新语料，但不因补PAD自行晋升。暂停基于该Piper板盲目训练，先构建多个独立声音源、固定文本/G2P/音素接口对照，并以独立自由整词、完整角色配对和连续负例作为上游准入。特别要分离合成语料质量和观察器词汇先验，不能再以相对CTC路径代替真实身份。无正式KWS训练/产品验收。
