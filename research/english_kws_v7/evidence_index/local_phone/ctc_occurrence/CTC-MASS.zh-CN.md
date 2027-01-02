# V1374：精确 CTC 路径质量与开放词证据审计

研究范围：复用已经曝光的 V1373 CAL/LOCKED 波形和四个同参数候选，不新增训练、不调整阈值。主线不晋升。CTC 独立逐帧概率模型下，精确折叠序列等于 q 与完整折叠序列包含 q 是不同事件。后者允许载句，不能直接视为真实唤醒意图或 FA/h。

- 2,304 次实际因果模型 forward，229,680 个固定释放窗×查询的计算；每查询同时输出 exact、contains、all-blank。每窗三个查询：期望、同长近音、预固定一个词典中不存在于载句的同长词。没有穷尽全部开放词汇。
- 原词标注窗口是特权诊断；固定释放窗完全复现 V1373 的 5-frame cadence、轮换 4/6/8/10×词长，近邻按 IoU≥0.5/end±8 frames。跨语音对比使用同源同载句另一角色所有释放窗口最大值。不能以曝光板择阈值。
- 原有序列训练降低整句编辑率，但精确路径也不能解决开放拒绝。AX 候选 LOCKED 合格近窗 Piper/Kitten/Flite 的噪声 exact joint = 3/39、6/46、3/42；contains joint = 1/39、0/46、5/42。跨角色真实其他语音 exact = 8/37、7/46、4/40；contains = 8/37、13/46、15/40。联合指标要求近窗真词超过远窗自身、全窗 sibling 和预选 absent。
- 重新核算 AX CTC 权重：Piper/Kitten draw 各1536 不变，归一化样本系数总和各 38.4→27.7667，Flite 增1230项/21.2667；归因非纯标签变换，不能把增益全归于 AX 标签。
- 5 focused tests，包括穷举随机 CTC 折叠、重复符号与 blank、PyTorch exact parity、释放窗 parity、192 C/Python 双精度 parity。C 仅主机审计加速，未做 ARM 或产品集成。
- 更大 beam 并非优先方向。下一阶段需新的、未曝光三根/声线/词族全序列训练板，固定每根监督预算，直接学习开放背景与时间定位；不再反复拟合此板阈值。

复现（已有历史 V1373 私有 PCM/模型及依赖的工作区）：`gcc -std=c11 -O3 -Wall -Wextra -Werror -shared -fPIC ctc_mass.c -lm -o libctc_mass.so`；`PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 python test_ctc_mass.py`；同环境执行 `python audit.py`、`python attribution.py`。源代码和汇总公开，逐条实验与原始输入留在授权私有研究档案。无自然人声训练、真实产品/SSC305 验收。
