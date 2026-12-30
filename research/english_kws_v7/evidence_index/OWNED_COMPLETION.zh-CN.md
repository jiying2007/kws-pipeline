# V1294：物理所有权的新完成事件
参考 [Streaming CTC Word Spotting](https://arxiv.org/abs/2605.18222)，保留已有 exact recent CTC 核，并实际实现任意 native blank / token 0、一次物理提交的持久状态以及有限已提交窗对照。完整查询的新 collapsed token transition 才能完成；重复 raw token 和 trailing blank 并不形成新的完成。时间所有权按绝对采样，不按任意 lagged window 的末 N 个帧。无真边界复位或尾部冲刷。
 
V1293 既有 702 时刻每教师重新真实前向，全部缓存可复核。零 inset 失去 ZIPA 1340、TIMIT 670 个内部物理帧，固定 80/160/320ms inset 全流无内部缺口。旧完整窗基线 64 个实际复核，持久与全提交 prefix 核 512 条实际 parity。5 个测试 normal/-O/-OO。旧同物理中心后验存在大量修订，不能喂两遍给持久状态。
 
历史暴露 CHECK 每条件16，160ms inset 重算使 ZIPA 3/1→10/1，TIMIT 2/0→8/6（clean/noise），均无实际误事件；四个先前最大陈旧峰和全部60个同查询旧渲染峰均低于各自新 CAL 门限。持续状态和有限已提交状态的 ZIPA clean 6/16、噪声1/16，TIMIT 8/4 与9/5；不能机械认为持久状态改善质量。320ms inset ZIPA clean12/16但有1近例误触且释放延迟可能超预算。融合80ms未同时支配两教师。
 
保留物理所有权与重算近期完成作为新研究基线，不晋升模型。真实噪声拒绝仍需解决，真实词尾、自然 FAR、双目标、SSC305均未验收。下一轮应新词族与噪声/重复事件、缩短释放时钟的全新独立板，固定共同水位，避免被旧渲染峰抬高门限。不是放宽V3。
