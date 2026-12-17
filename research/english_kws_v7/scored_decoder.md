# V7 流式置信解码研究路径

此路径实现2026-12-09方案中的可校准工作点。历史 `v7_ctc.h/c`、
`v7_kws_stream` ABI、`KWV7BND1` 和原 v1 回放收据不变。新增路径不能
使旧 G1/G2 或正式训练 `enabled` 获得资格，也不代表已取得声学 FAR/FRR。

## 分数的含义

对每个以当前帧结束、长度在登记区间内的窗口，前向动态规划累加完整
CTC 标签 `1,2,3` 的全部合法对齐。分数为

`(log P_CTC(1,2,3 | window) - log P_CTC(empty | window)) / window_frames`。

另要求 `log P_CTC(1,2,3) - log P_CTC(empty OR 1 OR 1,2)` 不小于
`min_complete_margin`。它防止仅有强前缀的片段依靠前两音的累计优势
掩盖缺失末音。两个参考都不是通用语音 filler，分数也不是已校准概率。
四输出没有其他音素信息；近音能否拒绝仍须真实负流检验。

以自然对数计算，直接维护相对于同窗口 blank 的路径权重，避免两个很大
负 log-softmax 和的相减。内存固定，最多256帧，帧移160 samples。
相同最高分时优先较短窗口。新版本用总窗口范围约束覆盖，不声称实现
旧版的逐 token gap 约束。

事件要求完整性 margin 和 score 两者通过；触发后清除所有部分路径，
冷却期间的帧不能成为下一事件的起点。每个阈值必须独立重放整个状态机。
提高阈值可能避开早期低分触发，从而保留后面的事件，不能从旧事件表过滤。

## 版本化工作点

G5参数必须恰好包含以下字段，没有默认校准点：

| 字段 | 约束 |
| --- | --- |
| `decoder` | `ctc-sequence-score-v1` |
| `min_window_frames` | 整数，至少3 |
| `max_window_frames` | 不小于最短窗口，最多256 |
| `cooldown_samples` | 16k时钟下的非负整数，不超过2^63−1 |
| `score_threshold` | 有限数值，自然对数/帧 |
| `min_complete_margin` | 有限非负数，自然对数 |

CAL工作点锁采用 `english-kws-v7-frozen-working-point-v2`，仍绑定实际
candidate ID和pack hash。同一CAL grid不得混合历史greedy与新协议。
历史v1输出保持原样；新版本目标事件匹配词尾前100ms至后750ms，并
报告匹配事件P50/P95/P99、未匹配计划数；新CAL只从存在匹配且nearest-rank
P95≤500ms的候选中选点，新LOCKED资格也检查P95≤500ms。
40h、每词单侧97.5% Poisson界及家族bootstrap规则不改变。

### 数值通过与来源资格

当前v2数值scorer尚未实现独立CAL/LOCKED来源release、整母轨确定非目标
准入及预先登记场景暴露的证据重算。因此CAL的`ready`仅表示可冻结数值
工作点；LOCKED保留`numeric_verdict`和`numeric_comparison`，但即使全部数值
门通过，资格`verdict`仍为`insufficient`，并输出
`qualification_reason=source_qualification_missing`、
`synthetic_research_qualified=false`、`promotion_allowed=false`。数值不合格仍
明确报告`failed`。随手附加`passed=true`或形似hash的字段不能改变这条边界；
没有假设或伪造当前不存在的CAL/LOCKED release。历史v1结果不受此分发影响。

## 完整PCM路径与证据

新增组件：

- `v7_ctc_scored.h/c` 和独立 `v7_ctc_scored.py`。
- `v7_kws_scored.h/c`：复用旧PCM/frontend/FSMN，实现独立的score状态，
  无需改变旧结构体；任意合法PCM分块得到相同帧与事件。
- `v7_device_binding_scored.h/c/py`：236-byte小端 `KWV7S001`，绑定两个
  窗口界、cooldown、binary64阈值/margin、candidate、pack/frontend/firmware。
- `v7_c11_dump_scored_logits`：只接受新绑定，按块读PCM，不把长流全部
  载入内存；输出真实logits及包含score/window/clock的callback TSV。
- `g5_scored_native_replay.py`：校验原始PCM与模型，执行一次native forward，
  独立Python实现完整重放所有工作点；首点必须与每条C callback一致。

新回放输入及证据索引使用 `english-kws-v7-native-g5-input-v2`。
参数沿用旧回放的source/model/design/runner/frontend/firmware hashes，另要求
1–86400秒之间的明确 `timeout_seconds`。开始后失败或超时保留started证据，
不自动重试；已存在输出目录拒绝复用。

仅接受 `kws-exploration-trained-model-v1` 模型manifest，要求非零
training protocol、来源资格、独立training release、snapshot、checkpoint和candidate manifest身份；
`promotion_allowed=false`、`synthetic_research_only=true`；须有实际数值导出
一致性记录及其runner/源文件身份、实际比较帧数与原始报告hash，不能只有
`export_parity_passed=true`。
回放保存原始 `model-manifest.json`，组装时再次回读原始hash并核对来源身份。
源资格validator与训练器仍负责签发这些证据，本模块不能代替源数据审查。

执行入口均已实现，可先查看参数：

```sh
python3 research/english_kws_v7/g5_scored_native_replay.py --help
python3 research/english_kws_v7/g5_scored_native_replay.py assemble --help
python3 research/english_kws_v7/v7_device_binding_scored.py --help
```

### 后续实验的运行环境绑定

新实验可在单独封存的 CAL 和 LOCKED 设计中冻结完全相同的
`runtime_scope` 对象。其 `schema` 为
`english-kws-v7-g5-runtime-scope-v1`，字段为 `runner_sha256`、
`frontend_sha256`、`firmware_sha256` 和以 `MERO`、`VOSEN` 为键的
`model_manifest_sha256`。原始请求及归档索引使用
`english-kws-v7-native-g5-input-v3`。执行时校验 runner 与模型清单的原始
文件。v3 在私有临时目录中复制并校验原生可执行文件，再运行该副本，避免
在校验后从原路径加载其他内容。它不固定系统动态库，也不支持依赖
`$ORIGIN` 相对位置的外部运行组件。回读时要求每个请求、归档和 CAL 锁与
设计同一元组。已有 v2 归档仍可
按原范围回读，不追溯变更旧结果。前端、固件值是冻结声明，不是对实际烧录
状态的认证；源数据资格、晋升与 SSC305 实机验收条件不变。

v3 的 C11 进程正常退出且两个原始输出都能同步、哈希后，POSIX 文件系统上
会原子写入 `native-completed.json`，状态为 `pending_validation`。它记录原始
启动收据和 logits/回调文件的字节数与 SHA-256，表示 C11 已返回，不表示后续
独立评分已完成。如果随后验证失败或中断，保留该文件和原始输出，不覆盖、
自动重跑或拼接残缺结果。不从此文件生成成绩：`returned.json` 仍须等独立
解码、原生回调一致性和原始哈希复核通过后才原子发布；发布被中断时不会
露出半写入的最终收据。归档读取仍要求完整的 `returned.json`，未提供自动
恢复。v2 归档不增加文件。

只有当三份文件 SHA-256 已由外部可信来源另行固定，才可用只读诊断核对待
验证的 v3 证据目录：

```sh
python3 -I -S -B research/english_kws_v7/g5_scored_native_replay.py verify-pending \
  --bundle PENDING_TRIAL --design ORIGINAL_DESIGN.json \
  --design-sha256 DESIGN_FILE_SHA --request-sha256 ORIGINAL_REQUEST_FILE_SHA \
  --checkpoint-sha256 NATIVE_COMPLETED_FILE_SHA
```

该命令在私有临时目录核验副本，复算 Python 解码和首个点的 C 回调一致性；
不会改动证据目录、启动 C 或生成最终收据。它不能重新证明原始 PCM、执行器
或板端身份，也不能用于归档通过、准入或晋升。诊断中的
`design_file_sha256` 是原始设计文件字节的外部固定哈希，
`design_sha256` 是回放中使用的规范化 JSON 哈希。计算耗时仍取决于
原始帧数及已注册点数。

CMake增加新的dump目标，并把新API安装到同一SDK。无CMake环境可用已有
GCC工具链编译；测试通过标准库unittest自动构建C11共享库和runner：

```sh
python3 -m unittest discover -s tests -p 'test_english_kws_v7_scored.py' -v
python3 -m unittest discover -s tests -p 'test_english_kws_v7_g5*.py' -v
```

测试使用解析权重和程序PCM，验证数学、分块、时钟、绑定与回读风险。
它们不是训练成果、封存音频推理、SSC305测量或误唤率实验。相同音频的
score多点解码计为一次声学forward及多次状态机回放，不伪造新的独立暴露。
