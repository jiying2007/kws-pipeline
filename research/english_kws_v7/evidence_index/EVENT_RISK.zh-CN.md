# V1276 — 完整对立组的真实噪声训练和事件拒绝

参考 [Re-weighted interval loss](https://www.isca-archive.org/interspeech_2020/zhang20u_interspeech.html)、[MACR](https://www.isca-archive.org/interspeech_2026/zhang26ha_interspeech.html)。本实验独立使用实际原生CTC路径事件门，不是论文复现。

V1272–V1275真实声学定位指出最后直通512主要敏感。此次不是重复末端参数网格：24组96条先前合成TRAIN普通样本，9 body family、两根；完整4角色各自准确0/+160ms，两独立人工10/15dB噪声与同增益clean，每条真实编码器前向576次、head no-op最大0。96×两噪声每种实测SNR {'noise1': {'n': 96, 'min': 9.99984841030314, 'max': 10.00012382951593, 'mean': 9.99998443469721}, 'noise2': {'n': 96, 'min': 14.999738819207636, 'max': 15.00041618804924, 'mean': 15.000000205910416}}，288精确2560样本prefix。旧V1271暴露普通词族额外冻结独立10dB非平稳噪声，144裁切×2原生前向288，实测SNR {'hold': {'n': 72, 'min': 9.999461321149376, 'max': 10.000152261972563, 'mean': 9.999984887248765}}；非新词族。

两122880参数真末栈FF LoRA匹配预算，每臂192更新×5呈现；24种lane/root/cut/noise组合每种8步的完全平衡完整组 + unrelated wide；匹配同lane不同body family cross-query且所有exact role path不交集；控制保留latent reconstruction/完整CTC/foil，risk加绝对及竞争两门交集的显式group风险、正负权重以及cross-query。固定旧base CAL数字不改。候选SHA [('control', '9f7513c36ec13a1aa7dcff102735c7dab2a1e06c3235ffea88372a3032ecb81b'), ('risk', 'ba3b89e852aa0f5f6839e84cf9106067a1ac0fa478dcd2bd2de20caf3abf15f3')]。真原生stack无适配复现774次；384次实际优化更新、1920呈现。

两旧暴露board复用先前已核验完整编码器输入672次（非本次新增），新hold原生288；当前两候选真实stack/head前向各1920次；实际CTC路径合计277440。所有现有角色/查询及physical slot统计，无目标。

| Board | Condition | Arm | A | B | False queries |
|---|---|---|---:|---:|---:|
|prior1271|noise|base|1/2|0/10|1|
|prior1271|noise|control|1/2|2/10|1|
|prior1271|noise|risk|1/2|2/10|1|
|prior1269B|noise|base|n/a|2/14|1|
|prior1269B|noise|control|n/a|1/14|3|
|prior1269B|noise|risk|n/a|3/14|2|
|novel_noise|hold|base|1/2|1/10|0|
|novel_noise|hold|control|1/2|2/10|0|
|novel_noise|hold|risk|1/2|1/10|1|
|prior1271|clean|base|2/2|7/10|1|
|prior1271|clean|control|2/2|8/10|1|
|prior1271|clean|risk|2/2|8/10|1|
|prior1269B|clean|base|n/a|8/14|1|
|prior1269B|clean|control|n/a|11/14|1|
|prior1269B|clean|risk|n/a|9/14|2|
|novel_noise|clean|base|2/2|7/10|1|
|novel_noise|clean|control|2/2|8/10|1|
|novel_noise|clean|risk|2/2|8/10|1|

新增风险臂相对原基线三个噪声板B合计3→6（控制5），但总distinct负例any-hit 5→8、无关query事件0→1、false-query计数5→8，历史主板共同删除负例仍变为双切持续误触；新独立噪声B没有提升（1/10 vs1/10，控制2/10）。训练只有9个body family，不能把训练集优化当作跨词族泛化。停止在同一狭小组上的风险权重搜索，优先扩展独立普通多根词族与冻结教师上界比较。

预冻结判别与负例结果 {'base': {'noisy_B_sum': 3, 'positive_sum_improved': False, 'no_per_board_positive_degrade': True, 'distinct_events': {'sub': 4, 'del': 1, 'body': 0}, 'distinct_nonincrease': True, 'unrelated_events': 0, 'unrelated_nonincrease': True, 'false_queries': 5, 'false_query_nonincrease': True, 'no_new_persistent_deletion': True}, 'control': {'noisy_B_sum': 5, 'positive_sum_improved': True, 'no_per_board_positive_degrade': False, 'distinct_events': {'sub': 6, 'del': 1, 'body': 0}, 'distinct_nonincrease': False, 'unrelated_events': 3, 'unrelated_nonincrease': False, 'false_queries': 7, 'false_query_nonincrease': False, 'no_new_persistent_deletion': False, 'historical_signal': False}, 'risk': {'noisy_B_sum': 6, 'positive_sum_improved': True, 'no_per_board_positive_degrade': True, 'distinct_events': {'sub': 6, 'del': 2, 'body': 0}, 'distinct_nonincrease': False, 'unrelated_events': 1, 'unrelated_nonincrease': False, 'false_queries': 8, 'false_query_nonincrease': False, 'no_new_persistent_deletion': False, 'historical_signal': False}}；risk相对control联合优势 False；REJECTED: no joint predeclared positive+negative gain; no promotion.。聚合SHA 344afd02d4459af60b7341117bc79eaf8a5b2554e63de3dd67b7923d7a503b17

非正式目标声学准入，未进行SSC305或自然FAR。

[复现](EVENT_RISK_REPRODUCE.md) · [聚合](event-risk-aggregate.json)。
