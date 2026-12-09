# 合成来源的单音素干预控制

`paired_source.py` 是纯数据实现，不改写 R35/R40 协议，也不调用合成器或观察器。
它把“同声源、同 seed、只改一个原生 token”的研究要求变成执行前、执行后的输入检查。
输入控制通过不能证明音频发音正确，不能证明观察器独立，也不能授予训练或晋级资格。

## 接口

`EnginePolicy` 固定引擎、checkpoint（或完整 checkpoint 清单）的 SHA-256、原生词表及一个统一 suffix。
词表采用规范 JSON 的 SHA-256；它不等同于上游词表文件的字节哈希。
`build_block` 对每个传入原生程序追加同一个 suffix；它不接收类别或目标词字段，因此名称、近音、
部分词和普通控制都必须使用同一策略。空 suffix 是合法的统一策略。已带相同 suffix 的程序会被拒绝，
不会自动删除标点或重复追加；原始程序与策略都应在新研究首次调用前冻结。

每条记录将 `row_id`、`role`、`parent_id`、`intervention_block` 与 `actual_native_request` 分开：

- `row_id` 对每条语句独立；一个干预块内的 native seed 相同。
- actual request 绑定 engine/checkpoint/vocabulary/SID/seed/suffix 策略及全部其他实际模型参数。
- 类别、生成意图与公开/私有分区描述不属于原生参数；另存设计表，不能通过静默忽略字段来清除差异。
- `tokens`、`explicit_ipa` 仅在和词表及 `input_ids` 严格 round-trip 一致后，才作为音素的派生表达。

`verify_minimal_pair` 检查两个真实请求只有指定位置的指定 token 替换；等长、插入、删除、
多处变化、seed/SID/checkpoint 不同、结尾策略不同或任何未知非音素参数不同都不能通过。
函数只接受已编译的实际请求，不根据设计意图自行构造一个“应该相同”的请求来覆盖真实返回。

`verify_design` 检查完整队列：同块共享 native seed，块间 seed 不重复；同一物理声源只能处于一个
role，外部保留声源与 seed 不得复用。同一声源可在同一 role 的多个引擎/多个块中使用，但每块使用新 seed。
同一 engine/SID 必须始终对应同一 canonical parent，同一 parent 在同一 engine 中也必须保持 SID；
不能通过换一个 parent 字符串让相同原生声源跨 role。跨引擎、跨语料的物理 donor 对应仍需要外部
来源证据，模块不能从两种 SID 或两个 parent 名字推断物理身份独立。
它不保证块内任意两行都是最小对；每条声明的最小对仍需单独调用 `verify_minimal_pair`。

## 实际来源接入

新实验 controller 在首次模型调用前保存 `build_block` 的完整设计和哈希，并运行队列与最小对检查。
adapter 应将真正送入 native forward 的 token IDs、SID、seed 与采样参数重新记录为 actual request；
执行后再次校验该请求，并用调用收据绑定请求字节、checkpoint、原始 PCM 及首次 native 返回。
这些调用边界绑定由 controller/adapter 负责，本模块不会声称自己观察到了实际函数参数或波形。

相同 seed 只是输入控制要求：确定性推理可能完全不受 seed 影响，而依赖输入的随机数消耗顺序
又可能使相同 seed 产生不同实际 latent。模块既不能把 seed 不同解释成声学误差成因，也不能把
seed 相同解释成随机张量相同；需要这些因果结论时应另行记录原生随机实现并执行受控声学比较。

R40 每条语句 seed 唯一的历史规则与共享 seed 最小对不同，不能直接把此设计传给 R40 的校验器；
必须注册新的研究协议。R40 已失败的校准状态保持不变。新的配对输入还需实际声学和跨声源评测。

测试仅用构造请求，覆盖单替换、seed 混杂、非音素参数变化、类别专属 suffix、词表 round-trip
和跨分区声源泄漏，不进行音频生成、神经网络推理或拟合。

## 2026-12-09 E1 真实生成入口

`e1_experiment.py` 与 `e1_voxcpm.py` 接入真实离线生成，是独立于旧 G1/G2 的前瞻研究。
旧 `english_kws_v7_voxcpm_prepare.py`、R13 bridge、失败门禁和训练开关保持原身份。
`e1_source_protocol.json` 固定 E1-A 的 84 条/336 次观察预算、E1-B 的 288 条/1,152 次观察预算；
本控制器只消费生成预算，四观察器必须由现有真实观察链另行执行，不能以回执计数冒充调用。

从已有 runner 的实际文件形成 config，所有路径须绝对路径、每项资产须真实 SHA-256：

```sh
python3 research/english_kws_v7/paired_source/e1_experiment.py prepare \
  --config /private/E1_CONFIG.json --output /private/E1_PLAN.json
python3 research/english_kws_v7/paired_source/e1_experiment.py preflight \
  --plan /private/E1_PLAN.json
python3 research/english_kws_v7/paired_source/e1_experiment.py run \
  --plan /private/E1_PLAN.json --plan-sha256 EXACT_PREPARED_SHA256 \
  --output /private/E1_RETURN --execute
```

`prepare` 只冻结队列，`preflight` 只重验文件和合成参考 PCM；都不初始化模型、不下载模型。
缺少资产会具体报出路径，不能换成模拟后端或空 WAV。`run` 锁住目录、对每条先写 started 再执行。
超时会终止整个 worker 进程组；失败和 started 未返回都消耗额度。再次调用同一冻结计划只继续
从未开始的行，不重放失败/未知行；不能更改计划、代码、cap、声源或阈值后复用旧目录。
可用 `--max-new-attempts N` 限制本次执行为固定队列的下一个 N 条；它不能选择任意行，也不缩小
84/288 的完整计划分母。E1-A 预先交错三个实现，因此前三条即可覆盖三个后端的同一条件。

### 配置字段

- 顶层：`schema=kws-e1-source-config-v1`、唯一 `study_id`、`stage=E1-A/E1-B`、
  `strict_synthetic_only=true`、`automatic_retries=0`、非零 `evidence_rule_sha256`、
  `reserved_ancestors`、`cap_ms`、`ffmpeg={path,sha256}`、`runtimes`、`sources`、`budget`。
- `budget`：`waveforms/observer_calls` 必须等于阶段完整矩阵；`per_call_seconds/total_seconds`
  显式给出墙钟限制，初始化和失败都计在调用时间内。控制器不承诺未知主机耗时。
- runtime：`runtime_id`、`adapter`、`engine_family`、`precision`、`model_lineage_sha256`、
  `source_ids`、`sample_rate/frame_samples`、`threads/cfg_value/inference_timesteps`、
  `python`、完整 `{path,sha256}` `assets`。Python 加 `model_dir/code_root/packages`；
  C++ 加 `binary/model/library_paths`。解释器本体和实际 Python 包源码也须在资产清单中。
  venv 解释器可保留符号链接调用路径；校验器对该路径实际读取的文件内容重验 SHA，而不把调用路径
  改成丢失虚拟环境语义的系统解释器。所有动态依赖的真实身份应列入固定资产清单。
- source：`source_id/origin=synthetic/neutral=true/original_role/prompt_text/rights_ref/`
  `provenance_sha256/ancestor_ids/wav={path,sha256}/pcm_sha256`。原角色为 CAL/LOCKED 的参考被拒绝。
  多个 source ID 不得共享任何祖先或参考 PCM。E1-A 的三后端使用相同两份参考；E1-B 为不同家族
  各六个新祖先且增加 `e1_a_summary_sha256`，观察规则在首条生成前固定。

所有 12 条件都交叉覆盖每个声型。E1-A 的两个目标额外生成正字文本对照；E1-B 的两重复中
PARTIAL 条件平衡 Mero/Vosen 残词。seed 在每个声型/重复内共享，E1-A 还跨实现共享；相同 seed
不证明相同随机张量。引擎、声型祖先和未知结果都不能靠重新命名制造独立性。

### 统一物理 cap 和实际 native 捕获

cap 由 `cap_ms * sample_rate / (1000 * frame_samples)` 得到，要求在每个后端可精确表示，
不能向下取整后仍声称时长相同。VoxCPM1.5 的已核验几何为 44,100 Hz、每帧 7,056 个样点：
例如 8,000 ms 对应 50 帧。返回原 PCM 样点数必须等于实际生成帧数乘实际每帧样点数。

- 官方 Python 的 wrapper 内部仍有 `min(text_tokens*6+10,max_len)`。新适配器在真正 `_inference`
  边界仅覆盖 `max_len`，捕获实际条件 tensor IDs、原始文本 cap 和 stop_head 输出；关闭重试、
  denoise、normalize、compile warmup，使用实际 CPU F32。它是新的运行身份。
- C++ 使用保留自然 stop 的 `VOXCPM_BENCHMARK_DECODE_STEPS` 常量 cap；
  `VOXCPM_BENCHMARK_IGNORE_STOP=0`。需 E1 checked-token-plan 补丁：在 native prefill 前
  比对真正 token IDs 并输出 `V7_TOKEN_INPUT`、`V7_DECODE`、`V7_NATIVE`。
  旧 journal 模式拒绝 benchmark 变量，故不能直接拿旧二进制声称兼容；新补丁/二进制登记新哈希。
- 异构引擎复用 `native-command`：固定已有真实 adapter 的 executable/脚本/模型哈希，
  接受 `--request JSON --output DIR`，产出真实 `mother.wav` 和同 schema 的 native 捕获。
  `native_programs` 明确给出 12 条件及 `PARTIAL_VOSEN` 的引擎原生音素编码。当前不会自动
  构造或猜测一个异构模型接口；未绑定真实 adapter 时 E1-B 不能执行。

达到 cap、静音、异常终止或几何不符均保存失败，不裁剪成成功、不补样。原生浮点输出保留为
float32 WAV，C++ PCM16 保留原字节；再由固定 ffmpeg 真正重采样至 16k PCM16，禁止只改 WAV 头。

### 证据接口

计划是 `kws-e1-source-plan-v1`。每行目录保存 `request.json/started.json/returned.json/`
`actual_request.json/mother.wav/observed.wav/resample.json/receipt.json` 及原 native 日志。
成功 receipt 为 `kws-e1-source-receipt-v1`，绑定计划、行、实际请求、原始/观察 WAV 与 PCM、
原始声型谱系和冻结观察规则。`verify_receipt(plan, plan_sha, output, row_id)` 从原文件重算，
不只相信 receipt 的 `verified=true`；C++ 分支重新解析三份 native 日志记录，验证实际二进制、
GGUF、token、seed、cap、参考 PCM 和母 WAV。下游必须在同一 observed PCM 上接入真实四观察器。
`verify_reference_request_pair` 比较同声型同重复内两个真实边界请求的共同参数；参考克隆没有
native SID，不会伪造 SID 来复用旧接口，也不会把多个 BPE token 的差异声称为单 token 干预。

每次执行保存不可变 `SUMMARY-时间戳.json`。生成完整性不等于发音正确；本目录不签发训练、
旧 G1、正式验收或真人产品资格。新代码的单元测试使用明确的构造字节/进程夹具，只验证控制、
超时与证据反篡改；不作为真实 TTS/ASR 结果。
