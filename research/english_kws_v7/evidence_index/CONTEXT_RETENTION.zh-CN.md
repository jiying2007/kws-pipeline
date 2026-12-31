# 完整内部路径及旧词保留对照（V1324）

Baseline public staging da9067843dd165741798a02b48b0c53fd0e5c4ff，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。以 V1322 两层冻结 W2V 读出为固定初始化，纯合成普通词，无目标词、真人录音或 CHECK 拟合。首次比较完整名义三元组与等词首剂量控制、旧训练行前向 KL 约束，以及预登记的固定 0.5 权重平均。

* 128 新原音，256 clean/5dB 物理条件，64 配对共享噪声随机种子，455.2775 秒 PCM，零削波。Piper、Kitten；两根共同出现于 train/check，held 声线与本轮和原 TRAIN 不交叉，既往可能曝光，不能称未知根。Piper 56/64 严格归一化符号匹配，8 条 ER 跨载句出现 /ɚ/ 与 /ɚɹ/ 的前端变体，完整留在分母；Kitten 32/32 对仅一个 ID 差异。符号、时标和声学真实性并非等价。
* held 的 vendor/bender、rental/mental 完整名义路径不出现在任何本轮训练句（含跨词），也与 V1320–1323 已查普通词路径不重合。vend/bend、rent/meant 固定共同 onset；tender/sender、dental/lentil 与控制 tended/mended、dented/scented 同配对数/根/声线/载句/条件。完整组内部三元组28/28、左/右边界各8/8，控制20/28、左8/8、右0/8。VB 尾部对照多1音素，且词族选择不同，不能只归因于覆盖本身。
* 257 W2V 实际前向（256+一次训练专用掩蔽参数不变性核验），64 离线 TDT。TDT 干净29/32、噪声14/32，完整配对13/16、5/16；vendor 的 Vender 等可能拼写同音，不是直接的音素真值；不删失败样本。
* 10 个 19,994 参数实际训练头，各256步，2,560更新。2个冻结和4个固定平均头无需训练；16×752=12,032 完整读出，另有旧 TRAIN KL 重算。共同 2 base+1 onset+1 tail 对，与 base-only 4 base 对比较，KD 权重2，旧 TRAIN 真帧-only；旧 TRANSFER、旧 CHECK 和新 held 仅用于读出。候选与初始 SHA 在聚合记录。

| hidden12 | held clean/32 | held 5dB/32 | clean完整对/16 | 旧transfer 5dB/48 | 旧TRAIN forward KL |
|---|---:|---:|---:|---:|---:|
| frozen | 0 | 0 | 0 | 12 | 0 |
| base | 0 | 0 | 0 | 14 | .00865 |
| control | 2 | 0 | 0 | 6 | .08233 |
| full | 14 | 1 | 2 | 7 | .08218 |
| control_kd | 0 | 0 | 0 | 9 | .02474 |
| full_kd | 13 | 1 | 1 | 8 | .02856 |
| full_mid | 3 | 0 | 0 | 11 | .01729 |
| full_kd_mid | 3 | 0 | 0 | 12 | .00608 |

hidden6 full/control clean1/0，5dB均0，旧迁移 noisy 28/25 vs frozen32；KD full 28/48 不变但 KL .14244→.03360；固定平均恢复部分旧词但不能保留新词收益。hidden12 完整组 clean 14/32，分别两族9/16、5/16；噪声仅1/32，无完整角色对。名义局部词首存在 clean 32/32、5dB14/32；尾完整16/32、1/32（控制2/32、0/32）。这些是局部后验路径发生率而不是实际音素边界。跨词对照中 full、full_kd 各有一个同一Kitten clean非目标词序列误出现（训练支持板，不推 FAR）；故无晋升。保留 KL 确实减少旧 TRAIN 分布漂移，但旧词迁移只小幅恢复；旧 TRAIN 并不能替代旧 TRANSFER，固定平均新词效果大幅衰减。

下一步：停止重复做词尾或同批增量，完整名义覆盖不是噪声鲁棒性的充分条件。以多源、同物理时间 clean/noisy 对作为开发数据，采用帧对齐的条件非 blank 身份蒸馏和旧词保留的分离约束；与无蒸馏对照同预算，再冻结未参与拟合的新的多词族噪声验证，检验绝对整词与非目标拒绝。先验证教师自身在噪声下可用，不能直接把新词 clean 信号复制到噪声而宣称声学真值。V3、双目标、真实产品/SSC305 暂缓验收均不变。

参考：[ASR 权重平均](https://arxiv.org/abs/2210.15282)、[保留梯度及熵蒸馏](https://www.isca-archive.org/interspeech_2026/ma26d_interspeech.html)、[PhonMatchNet](https://www.isca-archive.org/interspeech_2023/lee23d_interspeech.html)。本文仅验证固定 KL/平均，并非这些论文的复现；[CTC 任意词](https://www.isca-archive.org/interspeech_2016/zhuang16_interspeech.html)提示整路径与训练覆盖的区别。

复现：还原历史冻结 assets、V1322 两缓存、V1320/V1321 普通词板，按同级目录恢复本阶段脚本。design.py → render.py piper/kitten → frontend_audit.py → prepare.py → extract.py/tdt.py → train.py → summarize.py → test_context.py（普通/-O/-OO）。训练配置在 protocol.json；代码、模型 SHA、聚合和复现说明公开，实际音频、单条收据、权重与特征仅私有归档。无实时事件、设备 CPU/延迟或产品结论。
