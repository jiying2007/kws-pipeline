# V1361：全交叉合成声线与载句
冻结 V1356 声学模型；仅实际新合成诊断，未训练或晋升模型。V1360 声线和载句索引完全耦合，需要在下一代声学预算前去除该混淆。
 
- 预先选择 6 个新普通最小词对（12 个词、12 条新音素路径），2 根×2 声线×2 载句×6 词对×2 角色=96 原始音频，192 clean/white5 条件。三意图词对、三非意图词对。相同 family 噪声种子，保留每实际长度和归一化幅度差异；声线嵌套在引擎内，不是同一个真实人。
- 观察器 TDT 实推 192；学生 192 body+16 连续流；实际 388.36325 秒、96 名义意图。四个未合格 Piper 样本每条件保留，不假定标记即真值。
- 在白噪声下，声线0到1，TDT 34→14/48，配对完整双方13→4（同根固定载句9 lost、0 gained）；换载句22→26/48，配对8→9。学生完整词相对开放竞争44→33/48，换载句40→37/48。此板提示声线覆盖优先，但仅两线每根与六词族，不能推成总体效应。
- **更重要的瓶颈**：白噪声局部标记相对对比 Piper37/44、Kitten42/48；完整词相对竞争37/48、40/48；固定 .2 raw绝对8/48、6/48，条件绝对两根均0。仅增加声线无法解释全部问题。需要研发完整序列的绝对支持和开放背景拒绝，并保持声线与载句独立覆盖。
- 连续流固定 .2 raw 13正确/85误触，条件0/7；.1 条件2/9；.4 1/0，阈值改变事件起点，不能把它当单调ROC。仅短合成诊断，不是自然 FAR。无任何模型晋升。
- 复现：固定 V1360 已登记合成资产和 V1356 checkpoint；select_check.py、render_check.py piper/kitten、prepare_check.py、observer.py、evaluate.py、verify.py、aggregate.py、score_diagnostic.py；完整结果 public-aggregate.json、score-aggregate.json。公有仓库不存 PCM 或权重。
- 参考：[Synth4Kws](https://www.isca-archive.org/syndata4genai_2024/zhu24_syndata4genai.html)，[LLM-Synth4KWS](https://www.isca-archive.org/interspeech_2025/zhu25b_interspeech.html)，[Evaluating and reducing the distance between synthetic and real speech distributions](https://www.isca-archive.org/interspeech_2023/minixhofer23_interspeech.html)。其研究方向支持多样性探索，但本实验的声线效应及门限失败来自独立实际输出。
