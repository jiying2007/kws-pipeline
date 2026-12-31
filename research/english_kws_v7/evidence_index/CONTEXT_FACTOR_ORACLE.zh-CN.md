# V1324 补充：同物理采样网格的 CTC 双因子交换

基准 0441af4b0084504dd9ee797cb3f34199c0b3afc2。固定 V1324 128 同角色 clean/noisy 合成原音，三个 hidden12 已冻结头（frozen/full/full_kd），四种后验组合（no-swap、clean非blank质量、clean条件音素身份、两个clean因子），共 1536 次实际缓存后验重评分，无新前向、训练、阈值改变。逐项核对模型、PCM、特征收据、原始后验 SHA 和同物理采样网格。双因子严格重构 clean 后验，clean/noisy 原结果的自由路径及相对竞争验证通过。5dB 为共同未填充 utterance RMS，不是每音素的固定SNR。

| full | held unique/32 | 名义词首/32 | 名义完整尾/32 | forced correct/32 | 完整角色对/16 |
|---|---:|---:|---:|---:|---:|
| no swap | 1 | 14 | 1 | 26 | 0 |
| mass | 2 | 18 | 2 | 26 | 0 |
| identity | 3 | 25 | 3 | 32 | 1 |
| both | 14 | 32 | 16 | 32 | 2 |

clean 可正确的14条中，no-swap恢复0，mass恢复0，identity恢复3，both恢复14；另有1或2条原噪声或mass结果不在clean成功集合。full_kd 对应1/2/3/13；同一clean成功13条中的恢复0/0/3/13。frozen四臂整词均0。全分母不按教师成功过滤。

vendor/bender no-swap→identity 1→3/16，词首3→13、尾1→3；rental/mental 0→0/16，词首11→12、尾0→0；该族 mass恢复1/16。完整 clean 两因子在两族分别9和5。identity 使相对正确竞争32/32，却仍只有3个完整词，不能将相对竞争做成绝对准入。full与full_kd在双clean控制各出现1个非持出查询路径，其他单因子为0；已曝光非持出普通句，不是持续流FAR。

名义±80ms crop 中 full clean nonblank≥0.5连续段峰98，noise134，任意最近峰中位20ms；只有51/98有相同argmax音素身份的噪声峰，最近中位20ms。匹配不一对一，不代表实际音素时间真值；同网格并不自动证明 CTC 时间对齐。

旧TRAIN 21,816帧，frozen→full 精确 KL .082182337 = Bernoulli非blank质量 .037447579 + teacher非blank质量加权身份 .044734758；KD .028556743 = .011176479 + .017380264。冻结自对照0，重构误差通过1e-10绝对容差，与已登记old TRAIN KL一致。active teacher mass≥.5的9,021帧，full两因子.05453/.10129，KD .01459/.03758。两者都下降却不足以恢复旧迁移。

**裁决：** 优先进行保持物理同网格的 clean→noise 双因子监督，但必须区分非blank质量和条件身份损失，不能只优化一个因子或在held上挑权重。低质量clean教师保留标签监督；单独保留旧TRAIN、独立新词族及连续非目标事件。当前只是离线 oracle，没有SSC305、实时延迟和V3验收证据。下一阶段需用 fresh CHECK 验证，严禁训练本次 held。

复现：恢复 V1324 Private 权重/后验/原始音频及原有 student.py，运行 audit.py、test_audit.py（普通/-O/-OO）。公开仅聚合、代码和说明，逐项收据存私有归档。参考并行 clean/noisy teacher-student：[Mosner et al.](https://arxiv.org/abs/1901.02348)，[Meng et al.](https://arxiv.org/abs/1904.12399)。
