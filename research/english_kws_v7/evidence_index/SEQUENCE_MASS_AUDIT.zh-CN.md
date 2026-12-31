# V1324 补充：三分布整句 CTC 质量审查

基线：V1324 `0441af4b0084504dd9ee797cb3f34199c0b3afc2`；无新增训练、权重晋升或真实目标语音。
已曝光的普通词 base/onset/full/control (不含 held) 共384条件，三个固定 hidden12 头，共1152个缓存读取、2304次整句CTC动态规划。逐条核对模型、后验 SHA 和既有相对胜负。整句参考、单音素 foil、其余所有折叠路径互斥；其余质量通过稳定 expm1 计算。这里不是词级检测事件或校准后的置信度。

|固定头 / 切片|条件|参考胜 foil|条件占比≥0.9|参考绝对质量≥0.1且条件占比≥0.9|参考胜其余|参考质量中位|
|---|---:|---:|---:|---:|---:|---:|
|full / clean full-tail|32|32|32|13|0|0.0608|
|full / 5dB full-tail|32|28|25|0|0|0.0000131|
|full_kd / clean full-tail|32|32|31|6|0|0.0135|
|full_kd / 5dB full-tail|32|27|22|0|0|0.00000171|
|full / clean onset|32|32|32|28|9|0.328|
|frozen / clean base|96|94|94|91|40|0.443|
|frozen / 5dB base|96|84|60|19|5|0.00130|

决定：不要直接把全量 clean full-tail 头作为整句软标签教师。其整句相对区分很强，但参考路径远非多数质量；在噪声中质量塌陷。采用 TRAIN 内强支持子集（阈值为诊断口径，不是V3门禁），弱支持样本保留标注 CTC；优先测试同条件等预算标签/质量/身份因子对照。只有在独立冻结训练设计证明教师绝对信号有价值时才引入序列 KD 比较，不按已曝光 held 选择。准确整句质量也不能说明物理回调位置，整句必须与事件指标分开；冻结教师是离线双向模型。

复现：在已有授权研究目录恢复 V1324 原始模型、后验、receipt、board 与 V1320 design/board；将 sequence_mass_bins.py、sequence_mass_audit.py、test_sequence_mass_bins.py 放在同级 v1324_sequence_bins 目录，以既有 numpy/scipy/torch 环境执行 `python -B v1324_sequence_bins/test_sequence_mass_bins.py`（普通/-O/-OO）、`python -B v1324_sequence_bins/sequence_mass_audit.py`。测试包含穷举路径、重复音素、100倍绝对质量差但相同条件比、非法输入；逐条私有回执可由已归档输入重建。公共聚合 sequence-mass-aggregate.json。非训练准入、非产品验收，未测实时性、FAR、SSC305。
