# V1302：全秩身份头的显式约束与求解器修正
- V1301同36对旧TRAIN真实原生隐藏层/原logits（35有direct CTC，70对clean/noisy选定near及unrelated分别聚合），不重复teacher、不用新CHECK训练。全秩55非blank residual 56320参数、精确保base blank。冻结真词CTC+identity/clean KL目标、近音与无关词各自logmeanexp风险约束不升（2e-5数值容差）、clean KL cap0.005。初始zero residual，full batch，48尝试预算，同radius0.20。
- 正目标优化仅加clean保留的unconstrained对照，实际6更新后42次确定性拒绝重复；目标4.432→3.642，但near/unrelated aggregate风险+0.634/+0.628，clean KL .004993。齐次切向双约束投影第一步接受，第二步虽方向非零却7次回溯拒绝；不能据此宣称问题不可行。
- 一次明确求解器修正，带真实slack与10% inward reserve的最多三约束仿射active-set投影（near/unrelated/clean），仍逐步全选定TRAIN真实非线性验证同门限。成功48/48接受，目标4.432→3.651，真词全span均值−2.556→−2.239、条件KL1.479→1.048，最终near/unrelated aggregate −.02391/−.07594、clean KL .004569。最大样本级风险仍可增加（最终+.480/+.746）；聚合不代表每负例安全。没有调整验收门限。7个自动测试 normal/-O/-OO，独立原生审查确认实际可行性和局限。
- 同V1301原生隐藏缓存，base与三候选4×296=1184实际投影，18752 lexical/6488 any-M计算，零新教师前向；base score parity 1.96e-7，固定blank log差1.91e-6。V1298已暴露CHECK每条件8，原旧阈 base5/2干净/噪声误4/1；unconstrained4/2误6/1；tangent受限5/2误4/1；slack可行训练4/2误5/2。独立CAL敏感性base6/3误2/1，slack6/2误2/1。训练求解真实成功但声学泛化失败，三全秩候选淘汰；不继续扫描输出头容量或放宽约束。
- 下一代：用更宽的合成TRAIN词族和跨噪声强教师中间层实际可分性研究，严格区分训练聚合、尾部风险、独立声学完整序列以及跨来源泛化。当前真实双词、自然FAR与SSC305尚未验收，V3不降低。
