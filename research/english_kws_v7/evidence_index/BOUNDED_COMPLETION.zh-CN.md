# V1296：有界 CTC 内部间隔完成概率
- 固定 V1295/V1294 两套已暴露合成流和原生后验，零教师重推理，零训练。
- 普通 CTC exact recent completion 为基线。超限前缀退至空前缀，保留上一 raw label，质量不丢失。每个状态仅保存 blank 与前缀末 token 两种 previous raw；OTHER 只进入空前缀，可精确聚合。仅所有权窗口内的完成吸收。
- G 为相邻新 collapsed label 间允许的**中间帧数**，不是相邻帧中心差；20ms 步幅 G10/16/24 对应 200/320/480ms 中间帧、最大 220/340/500ms 发射中心差。mode 0 仅连续 blank，mode 1 blank 或重复 raw 均计时。旧 TRAIN 17 个完整对齐普通片段、104 相邻锚点，P95 219.25ms、P99 308.05ms；只是代理，不是真实音素间隔真值。
- 无界与基线实际概率一致；紧界概率不超过宽界；emit 不超过 blank。Caller-owned scratch（不分配堆内存）：M12/G24=9344 B，M32/G128=128512 B，不含小型 KMP 表。固定全 scratch 参考和紧凑实现输出完全相同。x86 调用时间只是 host 研究数据，不是 SSC305。
- 旧锁阈下全部五个已知原误触坐标都降至阈下（同一个 800ms split 跨臂/教师，不是五个独立问题）。全流 V1295 CHECK 320ms 释放 ZIPA 9/12 clean、4/12 noise 不变，clean 错误 2→1；160ms ZIPA 8/4 不变、错误3→2；TIMIT160ms 5/2 不变、clean 错误4→3、noise near 1→0；TIMIT320ms 8/2 不变、noise near 1→0。G24 两类拓扑同事件结果。紧界 G10/16 会明显损伤噪声召回。V1294 历史 CHECK G24 固定旧阈保持 ZIPA10/1、TIMIT8/6 与零误触。每条件分母16。
- 对新 topology 重新在已暴露 CAL 调阈，ZIPA 原 split 回归；不能只报旧阈改善。保留 G24 emit 作为有界研究候选，不晋升、不重新拟合 CHECK。未来新板应覆盖慢速完整词、800/1120ms 和中短停顿、不同声线拼接和重复意图。未解决噪声、重复管理和端侧目标验收。
- 研究依据：[CTC-aligned Audio-Text Embedding](https://www.isca-archive.org/interspeech_2024/jin24d_interspeech.html)、[TDT-KWS](https://arxiv.org/abs/2403.13332)、[Streaming CTC word spotting](https://arxiv.org/abs/2605.18222)。具体有界概率拓扑为本轮实现，不声称来源论文已验证同一机制。
