# R35 正式 G1 入口的读取与运行时预检

`r35_entry.py` 读取 R37 协议所定义的 R35 十文件 ENTRY，并由现有
`english_kws_v7_r13_bridge.py` 的 `entry` / `admit-g1` 入口分流调用。
这项修复处理新旧 intake 格式不一致，以及外层 verifier 错用 phoneme
解释器导致缺少 SciPy 的问题。

当前 R37 已停止，校准诊断未通过，不能用这些接口恢复原实验或取得准入。
协议哈希在代码中的登记仅用于识别已审查格式。没有真实通过的原始 G1、
三个有序主线承诺和原始 cold intake，就没有合格 ENTRY。

## 各接口证明的内容

| 接口 | 实际检查 | 不产生的结果 |
|---|---|---|
| `entry` | 十个文件原始字节、固定协议与 candidate/intake 身份、固定阈值、完整 144 行逐条复算和 72 行校准计数 | 不证明公开承诺或新模型推理 |
| `verify` | `entry` 全部检查，以及数据仓库 `origin/main` 上三个不同、有序、逐项相同的注册／校准／盲测承诺 | 不调用冷复验或训练 |
| `preflight` | 在各自实际解释器中导入所属依赖并记录版本 | 不载入模型或权重 |
| `admit` | 预检后调用固定 intake 一次，再检查其原始 completion、ENTRY 和公开承诺 | 不重试失败调用、不打开 G2 评分、不训练 |

`entry` 的返回值只提供后续输入的身份信息，不包含未来 G2 gate 或 formal96
证据。R13/R16/R17 的评分路径和协议登记保持原有行为。R35 采用双编码器
与 `raw/margin` 读出，不能直接交给旧 R13/R17 评分器；其 G2 专用评分执行器
仍需独立接入和实际评测。`OTHER` 不携带开放短语身份，不能把生成目标文本
回填成它的观察标签或训练负例。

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
