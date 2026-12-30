# V1303 冻结真实后缀干预（非晋升）
基线研究提交 `bfd6d881886500b0f3784d72096d14016573316b `，原生 TIMIT 权重 SHA 见聚合 JSON。沿用 V1301 旧 TRAIN 36 对原生物理窗口，仅选择单一替代音素、唯一锚点且有同长邻控制、基线直接 CTC 支持的 18 对。无目标录音、无真人训练、无新阈值选择，不做实际产品验收。

复现：固定相同原生 PCM、窗起止、归一化及选定三条 native CTC 变体。读取 Wav2Vec2 隐层 6/12/18/23（零基后续块输入），保留实际所有剩余 Transformer 块与末端归一化。用相同时间帧的 clean 状态替换 noisy 状态：以锚点为中心的 7 帧（词跨度边缘夹取）、同长最近非重叠词内控制、全词跨度。反向交换另测；clean/noise 原样通过后缀应与原始输出一致。按固定物理全词跨度计算真、近音、无关选定变体的 CTC log 路径质量除以各规范音素数。报告每源风险，而非仅均值；公开仅聚合，私有留实际执行代码、冻结源和逐源证据。 `python -m unittest discover -s joint_capture/native_suffix -p test_analyze.py` 验证汇总逻辑。

18 对、90 次实际图/后缀调用、1836 CTC 路径。原始与 suffix no-op 数值一致。层18/23关键修复选择性弱于真实产品需要：真词≥0.5且两个固定负路径不升仅1/18；near/unrelated仍有个体明显上升。全词oracle也同时抬高近音，不能据此把局部干预规模化。关键与相邻控制不是独立声源，双向注意力意味着局部状态蕴含上下文；不能推断纯音素因果或实际事件收益。无模型晋升。后续优先广覆盖层级辨别诊断、声源和词族持出，不重跑末端头网格。

参考原始研究：[Pasad et al., Layer-wise Analysis of a Self-supervised Speech Representation Model](https://arxiv.org/abs/2107.04734)；[Gubian et al., phonetic, tonal, and speaker information](https://arxiv.org/abs/2506.10855)。这些研究支持层级诊断动机，不证明此 oracle 可部署。
