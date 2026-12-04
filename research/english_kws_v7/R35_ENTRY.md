# R35 正式 G1 入口与独立 G2 执行

`r35_entry.py` 按精确登记的研究协议读取 R35 十文件 ENTRY，并由现有
`english_kws_v7_r13_bridge.py` 的 `entry` / `admit-g1` 入口分流调用。
入口处理新旧 intake 格式不一致，以及外层 verifier 错用 phoneme
解释器导致缺少 SciPy 的问题。`r35_g2.py` 接入后续 G2 和 formal96，使用
独立命名的 observer launcher 与 encoder/readout runner；原 R37 四个冻结
执行文件逐字节保留。

当前 R37 已停止，校准诊断未通过，不能用这些接口恢复原实验或取得准入。
协议哈希在代码中的登记仅用于识别已审查格式。没有真实通过的原始 G1、
三个有序主线承诺和原始 cold intake，就没有合格 ENTRY。

## R40 的独立前瞻研究

`r40_formal/` 使用新研究身份
`r40-g1-fixed-r35-phoneme-terminator-20261204`，保留 R35 模型、固定 cuts、
72 行 CAL 与 144 行 BLIND 的原始全部门槛。R36/R37 的失败继续保持终止。
R40 的登记与构造测试均不代表正式 G1 通过，也不授予训练或产品发布权限。
本次实际准备的 protocol SHA 为
`a1de1bd8bf6625074caf767518e6c8c49cdd920ce0c227746c21568de8b1fcd9`；
candidate MODEL 仍为原
`99dc95eb05a36dcfabbaa005e33a6d5180cb391a38699ee724f5fe9c6e6d7c39`。

本轮唯一源政策是 FastPitch 原生输入的精确末尾 ID `(27,48,15)`
追加 `(129,125)`；策略不读 condition、speaker、seed、分数或输出波形。
原始 frontend request 与政策派生后的 actual request 都必须保存，模型调用前
重新编译并逐字段验证，保持其余参数不变。Paddle 与保留 BLIND 路由的原生
输入保持原样。新 CAL72、新 BLIND envelope/opaque ID/seed、完整后续历史
14299 个源哈希、政策实现及 source plan 分别绑定；旧 R37 文件不作改写。

准备时只哈希受保护 BLIND 设计，并验证 custodian 的完整 144 行、12 人、
每人 12 条件、原生程序等价和 ID/seed 排除承诺。CAL 入口不解析 BLIND rows。
只有验证主线上独立、已通过的 CAL 承诺后，BLIND 源与结果核验器才读取完整
设计并执行原结构规则；observer 与 encoder 始终只读取匿名音频及 manifest。

正式 source/observer/encoder 调用之前，先用
`r40_formal/preflight.py` 在实际 verifier 与 encoder 解释器中完成 import-only
检查。`prepare.py --runtime-preflight` 绑定原始 receipt 的 SHA、解释器路径、
二进制 SHA 及包版本；后续源码、初始评分和 cold intake 检查同一承诺。

完整成功路径的预算如下。首个不合格结果即停止，后续预算不自动消耗。

| 组件 | 已登记数量 |
|---|---:|
| 新源 utterance | CAL72 + BLIND144 = 216 |
| 源实际 forward | FastPitch acoustic/vocoder 各36；Paddle 各108；Piper ONNX72；合计360 |
| 四个原观察器 | 每个216，合计864 |
| 初始 English / native / readout | 每组件216 |
| CAL cold | 每组件72 |
| BLIND evaluation cold（含再次复验 CAL） | 每组件216 |
| 最终 intake cold（含 CAL 与 BLIND） | 每组件216 |
| R35 完整合计 | 每组件720，三组件共2160 |

三次 cold 验证是前瞻预算的一部分，不是失败重试。源初始化／单行／全 role
限时分别为 600／180／1800 秒。原 observer 分阶段限时不变。
R40 官方 `run_stage.py` 入口必经不载模型的父进程；单一 child 的进程组限时
1800 秒，父 started、child exit、原 registration/completion、日志和原始首返
哈希相互绑定。cold 原有外层 1800 秒限制继续保留；两层限制不增加模型调用。
最终 intake 保持 10800 秒限时。
内层 child、cold 父进程、intake verifier、ENTRY intake 的取消清理宽限依次为
1／5／9／13 秒，外层有界等待内层完成整组清理。构造进程测试复现了原来
两层均为 1 秒时可留下忽略 SIGTERM 的 child，修后检查该 child 已退出；
此检查没有模型调用，也未改变正式执行预算。

`r35_entry.ROUNDS` 仅登记实际准备完成、审查过的 protocol SHA 及四个执行
文件 SHA。G2 通过静态映射选择对应研究的 validator，载入前校验其 SHA；
R40 不进入旧 R37 validator。G2 复用的旧数值／观察器 helper 另按原 SHA 固定，
新 G2 source 登记必须重新绑定当前 code pins。后续 8／22／32／96 门槛、
`OTHER → UNKNOWN` 及 silver 逐行准入语义保持原样。

## 各接口证明的内容

| 接口 | 实际检查 | 不产生的结果 |
|---|---|---|
| `entry` | 十个文件原始字节、固定协议与 candidate/intake 身份、固定阈值、完整 144 行逐条复算和 72 行校准计数 | 不证明公开承诺或新模型推理 |
| `verify` | `entry` 全部检查，以及数据仓库 `origin/main` 上三个不同、有序、逐项相同的注册／校准／盲测承诺 | 不调用冷复验或训练 |
| `preflight` | 在各自实际解释器中导入所属依赖并记录版本 | 不载入模型或权重 |
| `admit` | 预检后调用固定 intake 一次，再检查其原始 completion、ENTRY 和公开承诺 | 不重试失败调用、不打开 G2 评分、不训练 |
| `r35_g2_observe.py` | 真正 G1、主线 source 登记、此前 G2、匿名原始 PCM、四观察器各自的首返与固定运行时 | 不输出声学标签或 G1 准入 |
| `r35_g2.py` | 原观察器全部返回、双 encoder 原始 NPY/NPZ 与运行时、固定 readout、8/22/32 原门槛、96 行逐条候选准入 | 不授权训练、不补开放句身份 |

`entry` 的返回值只提供后续输入的身份信息，不包含未来 G2 gate 或 formal96
证据。R13/R16/R17 的评分路径和协议登记保持原有行为。R35 采用双编码器
与 `raw/margin` 读出，由专用 G2 路径执行。`OTHER` 不携带开放短语身份，
投影为 `UNKNOWN`，`open_condition_id` 保持空值；生成目标文本不回填为观察
标签或训练负例。原 silver 准入逐行计算：构造测试中的 hello/morning 16 行
保持零权，96 行分母保留，两候选可用 snapshot 各为实际合格的 80 行。
这只证明代码闭环，不是新的声学结果。

## 两个解释器必须显式指定

外层 `intake_g1.py` 会用自己的 `sys.executable` 启动 `verify_g1.py`。
后者复核源音频的重采样时需要 `numpy` 与 `scipy.signal`。编码器子进程则使用
独立冻结的 phoneme 环境，需要 `numpy`、`torch` 和 `transformers`。它不需要
为此安装 SciPy。

先运行只读预检：

```sh
python3 -I -S -B research/english_kws_v7/r35_entry.py preflight \
  --verifier-python /absolute/source-runtime/bin/python \
  --encoder-python /absolute/phoneme-runtime/bin/python
```

预检在每个所属进程执行 import。外层依赖缺失会返回
`R35_VERIFIER_RUNTIME_PREFLIGHT_FAILED`，同时指出实际解释器、需要的模块和
尚未启动 cold intake。预检失败不会消费单次冷复验尝试。

`admit` 配置必须包含 `schema: kws-r35-intake-config-v1` 和下列字段：

| 字段 | 内容 |
|---|---|
| `verifier_python`、`encoder_python` | 两个实际解释器的绝对路径 |
| `study`、`protocol`、`candidate`、`repo` | 原研究、协议文件、冻结候选和实际数据仓库 |
| `intake` | 已登记原始 `intake_g1.py`，同目录四个正式执行文件逐字节核对 |
| `weights`、`english_weights` | 原始 encoder 资产目录 |
| `protocol_sha256` | 已登记协议的原始文件 SHA256 |
| `registration_ref`、`calibration_ref`、`blind_result_ref` | 三个实际 `commit:path` 承诺 |

实际准入命令保持现有桥接入口：

```sh
python3 -I -B research/english_kws_v7/english_kws_v7_r13_bridge.py admit-g1 \
  --config /absolute/intake-config.json --output /absolute/new-entry
```

`new-entry.consumer-started/` 保存外层开始、两个运行时预检、私有进程日志以及
原始 intake 的 `entry.started/` 全部内容。研究父目录另有固定的
`r35-cold-intake-attempts/` 私有目录，以 `study_id`、协议 SHA 和原始
`registration.json` SHA 为键，预检通过后用原子目录创建消费单次尝试。
输出路径、公开 ref 和 gate SHA 只记录在回执，不参与键计算；换输出目录或
重新发布同一结果均不能重试。预检失败不会消费该研究尝试。
失败或中断目录禁止再次使用，原研究的 `EXECUTION_STOP.json` / `STOP.json`
也会在新调用前阻断执行。两个 ledger 都保留，原研究和科学输出文件不改动。

从已有合格 ENTRY 读取公开承诺的命令是：

```sh
python3 -I -S -B research/english_kws_v7/r35_entry.py verify \
  --entry /absolute/entry --entry-sha256 EXACT_RAW_ENTRY_SHA256 \
  --repo /absolute/kws-data
```

这里只接受精确文件名单、普通文件与确定的协议。重复 JSON key、非有限数值、
布尔型计数、缺行、重复 PCM、改阈值、伪造 `passed` 或聚合数、未发布承诺、
错误仓库和逆序提交均失败。原始 ASR 空字符串计入完整分母；缺少原始返回则
拒绝整个批次。消费格式检查不能替代真实声学推理和原始冷复验。

## G2 执行顺序与可核对字节

`english_kws_v7_voxcpm_prepare.py prepare --scorer-sha256` 接受精确 R35 MODEL
哈希 `99dc95eb05a36dcfabbaa005e33a6d5180cb391a38699ee724f5fe9c6e6d7c39`。
草案记录当前 G2 执行器、消费者、原 source contract、native plan 与 design 的
字节身份。`bind-entry` 只绑定真正通过的十文件 G1 ENTRY。随后按既有
`generate` / `bind-return` 流程保留原生母音、首返、匿名 PCM 和主线承诺。
targets8、nears22、confirmation32、formal96 顺序不变，每阶段消费以前实际
通过的 gate；confirmation 保留完整 32 行，而不是旧的 12 行。

每个 observer 使用 `r35_g2_observe.py`，显式给出 `--role`、`--provider`、
`--entry`、`--source-registration` 及其 SHA/ref、`--repo`、`--stage`、
`--native-journal`、`--manifest` 及其 SHA、`--weights`、`--worker-archive`、
`--output` 和所需 `--prior-gate`。原始 VoxCPM manifest 只有 `rows`，
G2 按该原格式逐项检查匿名 ID、WAV/PCM 哈希与 PCM16 mono 16 kHz；
不覆写为 R37 的不同 envelope。编码器只读取匿名 manifest/WAV 和已封存
的匿名 SEALED，不打开当前 native PLAN 或 intended-label design。

四个 observer 完整结束后，专用评分入口如下；后续角色重复提供每个先前
gate 的 `--prior-gate`。所有路径和 pin 均须来自同一真实阶段：

```sh
python3 -I -S -B research/english_kws_v7/r35_g2.py \
  --entry /absolute/entry --repo /absolute/kws-data \
  --source-registration /absolute/source-registration.json \
  --source-registration-sha256 EXACT_SOURCE_REGISTRATION_SHA256 \
  --source-registration-ref ACTUAL_COMMIT:research/source-registration.json \
  --stage /absolute/study/voxcpm_targets \
  --design /absolute/study/voxcpm_targets/DESIGN.json \
  --native-journal /absolute/study/voxcpm_targets/native \
  --candidate /absolute/frozen-r35-candidate \
  --probe /absolute/kit/source/input-probe \
  --weights /absolute/native-encoder-weights \
  --english-weights /absolute/english-encoder-weights \
  --encoder-python /absolute/phoneme-runtime/bin/python \
  --output /absolute/evaluations/voxcpm_targets
```

评分器每阶段只执行一次 English、native、固定 readout；运行时线程值在
模型加载后与每次 forward 前后复核。每行原 NPY、native logits 与
forward-returned 在质量判定前保存，合格行再组成 NPZ 并逐字节对照首返。
started/returned 记录完整尝试和完成情况。原 native replay
误差限值与严格 `margin > cut` 不变。缺任一观察器、编码器、返回、行或
不一致的模型/阈值/设计/原始字节均拒绝。共同 ledger 以 G1、role、design、
native plan 和组件为键；换输出目录或后续 registration 不能重试同一阶段。

`ANONYMOUS.json`、原 `MANIFEST.json` 与 `SCORING_COMPLETED.json` 随
`r35_binding` 进入 G2 证据。原 packet builder 保留十个 G1 文件和这三个
评分文件，原 admission 再复核 source registration、四份观察器首返及
候选相对标签，生成独立 snapshot。生产训练计划继续关闭，真实 G1 未通过
时新入口在任何模型调用前拒绝。
