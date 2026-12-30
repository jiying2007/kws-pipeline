# V1297：因果事件重臂与有界 CTC 声学证据消费
复用 V1295 已暴露 12 个配对连续流、V1296 160/320ms 真实所有权分数；无新教师推理，无训练。原 V1295 CAL 阈值固定。两种声学拓扑（原不限间隔、G24 发射间隔）与六策略（1s 全局冷却、无冷却、独立 lane N1/N2、所有 lane union N1/N2），G24 另比全局/单查询证据消费。全部实际回调一对一评估，不事后合并。
- Episode：首次真实越阈产生候选，同 tick 胜者按 margin，其余仲裁失败；所有高 lane 均解除武装。独立 lane 允许错位异词再次回调；union 必须所有 lane 连续 N 个实际低分 release 重臂。相同 N 在 160/320ms 不同物理持续长，不能混淆。
- Consume：当前回调固定切到其最后实际 owned center。下一次从该物理中心之后重算，保留前一 raw 类别概率分布（来自当前可见后验，不强置 blank），清除已消费 lexical prefix。全局切断所有查询或只切胜者。无阈值调整，无额外等待。对照全部重算分数不超过原同窗值（最大数值误差 8.9e-16）。全局可能切除下一真实词开头，单查询会泄漏错位竞争词。
- 320ms G24 CHECK 每条件 12: 固定1s ZIPA clean/noise 9/4，错误1/0；TIMIT8/2，错误0/0。Union1、union2、全局 consume 均 ZIPA10/4、误1/0；TIMIT10/2、误0/0。无冷却 ZIPA10/4但错7/4，TIMIT10/2错2/0，不能靠删冷却制造优异召回。160ms ZIPA 全局消费8/4无改善；TIMIT5/2→7/2，clean错误仍3。单查询消费 ZIPA320ms 近音4/3，淘汰。两教师噪声未获得回调支持增益。
- 26,244 独立穷举 episode 轨迹（104,976 release 转移），72 prior-raw 小路径穷举，四测试在 O0/O2 与 Python normal/-O/-OO。独立审查核心无缺陷。C11 episode 状态固定、无动态分配，单次 O(query count)，consume 与原 gap DP 同阶。实际缓存 11,668 次额外原生路径计算。无真实 SSC305 性能指标。
- 保留 320ms union1 低成本首选研究臂，union2 和物理时间证据消费对照。下一新独立板验证慢速真词、连续切换、跨根分裂、噪声。研究中不把合成短流误触外推为自然 FAR，不降低 V3。
- 参考 [Accurate Detection of Wake Word Start and End Using a CNN](https://www.isca-archive.org/interspeech_2020/jose20_interspeech.pdf), [HEiMDaL](https://arxiv.org/abs/2210.15425), [Successive Refinement](https://arxiv.org/abs/2304.03416)。本轮具体消费数学和状态机是独立实现。
