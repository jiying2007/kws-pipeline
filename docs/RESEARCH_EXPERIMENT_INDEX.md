# KWS 实验索引

每项条目链接到源代码、自动测试和可核对的实验记录。记录基线与候选的完整 Git SHA、模型或运行制品的 SHA-256、输入和数据分组、工作点及复现命令。第三方对照的 Git SHA 不适用时，记录已核对的版本、配置和允许保留的制品指纹。指标带分子、分母或暴露时长，并说明宿主回放、目标板回放和真人评测的区别。记录保留、淘汰和待验证的决定及依据。受限输入通过授权制品位置和校验值定位。

## F20 中文双唤醒阶段候选

- 主仓代码基线 `6b4759d25822af7cd09224b3e86c465b71a3a178`，候选快照 `dd8d98e13c00eca9fcf696b2b3f42ecc40146ce6`。该快照的保留 ref 为 `research/f20-r1-stage-v479`，清理前须确认原始 SHA 有持久引用。
- 对照为锁定工作点 QIVW 1600 和板端 V477。V477、V479 的可执行文件、ADLA 和 1212 CTC 模型 SHA-256 见 [制品清单](../research/f20-stage-v479/manifest.json)。板端配对来源、指标和回调见 [实验记录](../research/f20-stage-v479/evidence.json)。
- F20 同 PCM 零间隔回放中，V477 双路确认的正确单次召回为「你好小窝」6/9、「小窝小窝」11/16，QIVW 1600 为 5/9、7/16。300 ms 组 V477 为 9/9、14/16，QIVW 为 9/9、16/16。V479 的真人业务链路与独立自然 FAR 仍待验证。
- V480 局部末音加强在开发迁移组损失 2 条「你好小窝」，淘汰该规则。V481 整词对齐仍待验证。其他反例、数据限制和阶段决定见 [交付说明](../research/f20-stage-v479/README.md)。
- 算法和自动测试见 [F20 集成](../integration/amlogic/)及 [V479 门禁测试](../integration/amlogic/stage_r1/v479/gate-contract.c)。在仓库根目录运行 `python3 -B -m tools.codex_assets.f20_stage_delivery --verify` 校验留存内容。隔离运行包校验、SDK 构建和目标架构测试步骤见 [交付说明](../research/f20-stage-v479/README.md)。
- [V474–V476 前序诊断](../research/f20-r1-development-history/f20-causal-ablation.md)补齐截尾、编码器时钟和短帧 CTC 的实测结果、淘汰原因和复跑条件。

## 中文 R1 V218–V220 历史开发诊断

[历史诊断索引](../research/f20-r1-development-history/README.md)保留混音下的漏检反例、复核和重置归因、V220 四种工作点的回放结果，以及已核到的对照和执行程序指纹。历史候选源码快照和目标分母仍有缺口。开发诊断用于后续复测选题。

## 冻结模型夜间硬负例回归

- [归因报告](../plan/nightly-far-regression-20261226.md)记录 2 次误唤醒、8 小时暴露、FAR 0.25/h 和 95% 上界 0.786974/h。两个反例对应种子 1103、3301。按 [.github 工作流](../.github/workflows/far-nightly.yml)中的冻结模型校验和聚合步骤复现。
- [#429](https://github.com/jiying2007/kws-pipeline/issues/429)跟踪修复。现有归因保留了可复用反例和门禁数据。重训候选入选后，在后续记录绑定其源码和模型 SHA。

## Qwen 预设语音与原生观察器历史实验

[离线留存](../research/qwen_nonclone_history/README.md)记录四条语音的三路观察、64 条预设语音生成、输出扫描失败和后续三模型零前向准备。条目保留原始提交、运行号、制品校验值和试验分母，并提供固定抽样顺序、输出扫描代码及本地复测命令。
