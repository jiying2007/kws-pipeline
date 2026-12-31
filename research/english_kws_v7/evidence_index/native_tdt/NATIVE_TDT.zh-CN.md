# V1329：Parakeet/TDT原生声学表示 vs W2V对照

基线 staging 55dddfdbd8182210131959bd55491feebecf5bd4。V1328 频带控制发现目标单音素正确不代表完整新词，现有W2V 40类融合头并不够强。本阶段直接验证原生TDT Encoder，而非沿用旧帧级教师蒸馏。参考 [官方Parakeet V2 ONNX导出](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/parakeet-tdt-0.6b-v2/export_onnx.py)、[Sherpa v1.13.8 NeMo识别器](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/offline-recognizer-transducer-nemo-impl.h)、[v1.13.8特征配置](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/features.h)、[归一化](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/math.cc)和[原生TDT greedy](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/offline-transducer-greedy-search-nemo-decoder.cc)。这些来源用于确认实际模型输入及解码接口，不声称复现论文性能。

## 原生前置合同

已验证现有Sherpa INT8 Parakeet v2 encoder SHA 928beda4b0aeebed5f577a60d7047a798228073fc3d32782ed3e7526f5760353，decoder/joiner/tokens按原固定HF revision及asset SHA核验。原生ONNX输入 B×128×T logmel及真实length，输出B×1024×T'、encoded_lengths；80ms名义步进(8×10ms)，全句双向、无物理release保证。根据Sherpa1.13.8默认配置，Kaldi-native-fbank 1.22.3 Apache-2.0 (官方锁版本，本地已安装322kB wheel，二进制SHA 5285a70bf2b6965a106ea13adbcb0a21fbc16931ac3f50f30ea2280b6e141b34)，16k PCM、128 Slaney/librosa mel、0–7600 Hz、25ms窗/10ms步、Povey、无抖动/无DC、snip_edges=false和结束flush、per-feature population std+1e-5。不是官方Python示例的额外2秒tail padding。原生TDT greedy按真实valid length、1025 token含blank最后一位、5个skip duration、零skip保护与最多5 token/frame。12条已曝光V1328固定音频直接ONNX encoder+decoder+joiner，与既有Sherpa同音频自由输出规范化token/文本12/12一致、时间戳和duration11/12；一条头部时标差异保留，**未声称原生输入或时标bitwise等价**。同一次原生encoder结果给后续直接自由解码，不是独立的第二观察器。

## 固定同预算板

- 旧合成普通TRAIN按source/family/carrier确定性选配：base96、broad144、other80、HH/TH120=440条件、全39音素覆盖；同样两根以及原先名义变体。所有新读出使用同一采样序列、每步20句（配对clean及一个noise）、384步AdamW，不使用held。40类全新线性读出统一零权重和blank+2.5初始化，TRAIN-only逐特征均值方差；原V1327/V1328已训练头仅冻结历史参考，不能当作等训练。
- 新48普通原音6个陌生词族、两根两载句，144条件 clean/white5/protected0；原始前端Piper24/24名义一致，Kitten12对单音素差异。独立seed、高频保护与宽带5dB同条件，配对共享gain和噪声；原始held完整词路径未出现于检查的V1320–1328 TRAIN或其他已曝光句序列。当前任务TRAIN声线分离，TTS根和部分以往声线仍复用。旧transfer96回归只评估；本轮不是未知TTS根或人工数据验证。
- 五个新训练头：W2V H6/H12原生20ms；W2V按4帧固定平均再4相位独立输出，尾部mask回原始有效帧数；TDT原生80ms、2或4个学习型虚拟slot。TDT反射边界fbank和有效encoded_lengths保留；virtual slots并不是新物理帧、不是20ms/40ms真实回调。所有训练行必须满足CTC最短路径（标签数+相邻重复），若有不满足则该整个臂不训、不滤掉评价行。参数差异如实报告；W2V pooling control补充容量/slot对照而非严格相同的物理网格。
- 全词完整路径、双角色对、foil、名义缺席查询、对齐目标音素正确与缺席误发；原生TDT free decode严格拼写位置/标准同音别名单列。完整整句CTC概率按臂诊断，slot维度不同时分母不同，不能跨网格直接校准或套用旧阈值。新板不拟合阈值，无真实连续FAR和SSC305。

复现：在授权环境恢复原V1320/1322/1324/1326/1327/1328模型、音频、设计与缓存，v1325_vocab_migration、v1324_sequence_bins、v1328_band_snr/band_control.py及v1326_broad_phone/alignment_detail。将本目录源码放同级v1329_native_tdt；按原环境安装固定knf 1.22.3，自行核验版本和hash；design/render/prepare/manifest，parity，extract_tdt（32条分片、manifest+SHA重启校验，最终合并）和extract_w2v，tdt_eval/train/summarize/mass_audit。test_slots.py普通/-O/-OO。任务特定训练纯合成；公开预训练本身并非纯合成，不是实际轻量模型或部署性能。

## 实际结果与淘汰

680条真实原生encoder前向（另12条实际原生parity），144条新增W2V编码+1校验，144条同encoder自由解码。5个实际训练头各384步，共1920步、每臂7680句实例；7头各680读出=4760；1008个精确整句三分布。全部680条原生CTC路径长度可行，历史两个冻结头96条迁移各自posterior hash与原记录完全一致。专项4测试普通、-O、-OO通过。

|头|参数|新clean/48|新white5/48|新protected0/48|protected完整对/24|旧噪声迁移/48|
|---|---:|---:|---:|---:|---:|---:|
|W2V原生20ms|61480|23|0|2|0|9|
|W2V均值池80ms×4|245920|12|0|1|0|12|
|TDT原生80ms|41000|10|0|7|1|30|
|TDT×2虚拟slot|82000|9|0|10|2|34|
|TDT×4虚拟slot|164000|3|0|3|0|27|
|V1327冻结|61480|15|0|0|0|13|
|V1328冻结|61480|12|0|0|0|20|

分数为唯一完整目标音素序列出现且无配对foil，非真实唤醒。原生TDT自由文本严格定位39/5/29、标准同音别名等价42/6/31，各48；双角色完整19/1/9，各24。TDT head白噪全部0/48，不能用旧迁移增益代替独立词汇性能。宽带5dB相同但白噪高带体窗中位HH -21.36、TH -22.46dB，protected均约0dB。新鲜白噪的难度高于表面宽带5dB。精确整句支持（唯一整词且ref≥.1、ref/对内≥.9）最佳clean仅历史冻结6/48，protected原生与×2各2/48，white全部0。所有头的原生输出均非实时声学release。

**决策：仅保留TDT原生和×2作噪声条件研究候选，不晋升；拒绝×4和简单W2V池化。** 原生80ms绝非因CTC路径长度不够而整体失败，扩充到4虚拟slot反而退化。TDT独立噪声迁移显著领先但clean完整词劣于细帧W2V；自由TDT解码比线性头强得多，下一轮应直接考查预测网络/词符上下文和整段开放集竞争对独立普通词的贡献，比较可校验的固定前缀/词符路径与空历史，不把文字先验当作发音真值；保留独立声学拒绝与共同噪声条件。仍仅科研、非商业，V3与真实产品验收不变。
