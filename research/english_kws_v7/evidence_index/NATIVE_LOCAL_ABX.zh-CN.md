# V1304 局部音素跨噪声 ABX（诊断）
基线研究提交 `4aa3b2c938f9fd3d3d0e7755c7652522ee086f33 `。现有 V89 全句均值跨引擎扫描已淘汰；本次采用新精确单音素差异字典词对、固定物理可见窗、独立 ZIPA free-greedy 词内锚、局部 angular-DTW。参考 [Schatz et al.](https://www.isca-archive.org/interspeech_2014/schatz14_interspeech.pdf)、[ZeroSpeech ABX](https://zerospeech.com/tasks/task_1/metrics/)、[Pasad et al.](https://arxiv.org/abs/2107.04734)。

复现流程（实际源清单、PCM、原生后验、隐藏特征与脚本保留在所有者私有证据中）：
1. 固定非目标字典词对，R/M、V/B、S/Z各2，dev/confirm各1；每组每词2个不同 Piper speaker ID与1 Little ID。语料字典路径排除已扫描历史设计；不是完整历史隔离，V/B两组词仅一元音差异，上下文仍接近。未使用真人或两个目标词。每条独立着色噪声，渲染段5dB。先填充 200ms 前静音，再接收至少160ms尾音/静音，使末端落在320ms release clock。无未来后缀。
2. ZIPA实际 clean 可见输入自由贪心路径严格精确全词锚14/36；额外局部敏感性：所有最小编辑路径关键符号唯一匹配且局部两侧有独立匹配，28/36。后者在看到 TIMIT ABX 结果前执行，但非原始预注册严格条件，不代替严格结果。两者都不能保证声学真值。
3. 同一实际 PCM release 的 TIMIT clean/noise，取零基后续块输入6/12/18/23和最终24，原始 Mel按相同frame centers，关键固定7帧、最近词内同长非重叠相邻窗、整词均值；长度和近静音比例标量。每个A/B同源，X不同speaker ID，同引擎与跨引擎分别；四种ref/probe噪声方向，双角色，轮换声源。同一WAV噪声复制不作为自己的ABX参照。无独立同声源重复，因此不报同ID基线。
4. angular-DTW 累积最小角距离路径，再除路径长；平分真实距离tie，缺锚另标且0.5中性记入请求总分母。没有阈值、训练或模型晋升。公开代码 `joint_capture/native_local_abx/` 有5个单元测试；结果按词族宏平均、保留独立分组支持数。样本很少且重复三元组非独立，不报虚假的统计显著性。
5. 36 ZIPA +72 TIMIT 实际前向样本，严格和局部各 5760 ABX记录；confirm跨引擎局部同噪声6层13/24，Mel12/24，只有12个三元组有锚。dev 6层关键14/24与相邻控制完全相同。无稳定跨噪声收益，不扩大该指标上的适配训练。

附V1303的保守margin下界与真实相对最强负例margin复算，见聚合。真实事件FAR/FRR、SSC305均未通过；用户要求继续纯合成科研。
