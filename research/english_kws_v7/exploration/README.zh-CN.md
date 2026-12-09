# 新的纯合成探索训练路径

本目录落实2026-12-09方案中的来源证据、候选快照、有限学习曲线和真实导出。它不改变历史R17/R40失败，不打开旧V7训练配置，也不签发旧G1 ENTRY。`promotion_allowed=false` 始终保留。

## 2026-12-09 E1-A repair1 终态

[公开全局聚合](results/e1-a-repair1-20261209-summary.json)按原始字节保留，SHA256：
`785f86b2a50bc7558049e30316db3f52a4c056feaa1849ee7a3920c40ad9aa02`。

本轮84次生成均完成并通过生成回执复核，四观察器共336次原生观察完成。冻结规则支持0/84条，84/84条保留UNKNOWN；UNKNOWN表示固定证据规则未提供充分支持，不能等同于84条发音错误。分析新增模型调用为0，没有拟合阈值，也没有人工真值。

唯一的配置修复研究预算已耗用，不自动补样。E1-B及两候选真实研究训练尚未启动，本轮不建立新来源资格或训练权限。公开聚合继续保持 `screening_only=true`、`source_qualification=false`、`training_authority=false`、`old_g1_modified=false` 和 `promotion_allowed=false`；旧G1及历史失败状态不变。

## 可执行入口

所有命令从仓库根目录运行；输入须为真实生成和原生观察产物。未满足依赖时命令失败，不能用测试夹具替代科研样本。

```bash
python3 research/english_kws_v7/paired_source/e1_experiment.py --help
python3 research/english_kws_v7/exploration/source_evidence.py --help
python3 research/english_kws_v7/exploration/snapshot.py --help
python3 research/english_kws_v7/exploration/train.py --protocol
python3 research/english_kws_v7/exploration/train.py --help
python3 research/english_kws_v7/g5_scored_native_replay.py --help
```

### 1. 来源确认

`source_evidence.py` 消费 `kws-exploration-corpus-v1`、冻结的 `kws-exploration-acoustic-rule-v1` 和原始文件。corpus的 `generation_plans` 以PLAN原始字节SHA为键，每项给出相对 `path` 与 `output_dir`；rows保留原E1 row_id、generation_plan_sha256、source_id、ancestor_ids、engine_family、condition_id、role，以及WAV/实际请求/生成回执/四观察器回执的路径与SHA。

入口重建完整E1计划并调用 `e1_experiment.verify_receipt`，复核首次开始/返回、native token、实际时长帽、原WAV及真实16k重采样。调用者填写的 `verified=true` 不能独自通过。四观察器须绑定相同PCM和冻结模型身份，不能向观察器提供目标文本。

机器标签从独立phoneme observer原始F32 logits和固定vocab回算。无目标提示的自由CTC串必须与冻结音型相符，同时检查所有合法CTC路径的质量和近音竞争margin。三ASR仅提供完整原生诊断，拼写一致不是真值。自由解码与CTC质量是同一个编码器的相关视图，`encoder_evidence_count=1`，不得宣称两个独立观察器。

E1-B严格保留288个计划分母、两引擎各6声型、每声型12条件×2次。目标每词至少22/24、每引擎11/12；11类非目标每类至少20/24、每引擎10/12。近音/开放类计覆盖时还要求观察到的 `decision` 等于登记条件，防止所有困难负例实际塌缩成同一个容易拒绝的词。任何非目标被稳定支持为目标均不放行。缺失、冲突和失败保留UNKNOWN，不能挑掉后重新计算。

### 2. 来源谱系与学习曲线

音频祖先、声型根、母本PCM和派生构成传递闭包；共用引擎checkpoint不自动连边。跨role的同一谱系拒绝。8/16声型按独立谱系连通分量计数，改名不会增加样本多样性。

完整corpus应给出 `arms`：L1=8×12×1=96 TRAIN、L2=384、L3=1536；三者嵌套且声型根不变。L4=16×12×2=384。所有arm共用4个未见DEV声型×12×4=192，来源引擎均经过确认且数量平衡。CAL/LOCKED只允许谱系元数据检查，快照不复制其音频。

### 3. 快照与外部release信任边界

`snapshot.py` 在确认原始E1-B证据通过后，重算TRAIN/DEV逐条证据，只导出有支持且条件相符的PCM；每个声型必须有目标及11类负例。输出快照与目录外独立 `kws-exploration-training-release-v1`，后者绑定完整计划设计、每行机器证据、来源资格和快照SHA。

训练必须显式提供 `--release` 和从已审查study admission记录取得的 `--release-sha256`。不能让train从同目录自动计算一个pin来认可自身。`verify_snapshot` 会以外部pin重验全部角色、设计、实际文件、标签与UNKNOWN排除；重新封装并修改snapshot自身的hash不能绕过外部pin。

SHA保护完整性，不是第三方真实性签名。实验操作者负责从真实首次返回链冻结release；本系统不把任意上传的、由调用者自己编造的release当成独立声学事实。

### 4. 真实训练及有限预算

`train.py` 复用现有43,876参数FSMN、40维Mel和C11 pack数学；权重与AdamW对象按候选分别创建。每次最多2,048更新，在192/512/1024/2048检查点用DEV最差来源的平衡loss选择权重，CAL不选择权重。训练增强限程序噪声、合成RIR与增益；派生不增加母本数。

先两词各跑L1/L2/L3/L4的seed0，共8次。四个初始RETURNED齐全后，`--select-reports` 产生确定性recipe选择；仅基线与选中配方各补seed1/2，合计最多16拟合、32,768更新。共享ledger原子领取预算，失败消耗，已开始的candidate/arm/seed不重试。相同arm的后续seed必须使用同一release和snapshot，所有重复seed也必须使用同一recipe选择pin。

每个实际forward的开始/完成与优化更新分开计数；报告中区分训练、DEV、导出PyTorch和native调用。超时或异常留下FAILED和已消费预算。

导出前重新载入真实checkpoint，生成216,960字节pack，在所有已准入TRAIN/DEV上实际比较PyTorch与C11 logits（atol/rtol=0.0002）。只有实际通过才写 `kws-exploration-trained-model-v1`，并绑定源资格、外部release、snapshot、训练协议及代码、checkpoint和parity报告。新版score binding/G5继续验证这些字段。

## 验证与完成边界

```bash
python3 -B tests/test_english_kws_v7_exploration.py -v
python3 -I -S -B tests/test_english_kws_v7_e1_source.py -v
python3 -I -S -B tests/test_english_kws_v7_scored.py -v
```

探索测试包含一次真正梯度更新和C11导出数学对齐，但输入是程序正弦夹具；它只证明实现数学，不能报告为唤醒模型训练或真实发音实验。实际模型必须由真实E1-B与新来源快照取得。

G5新路径完成的是带置信工作点的真实PCM回放和统计。CAL/LOCKED数据资格、整母轨非目标证据及预先冻结的场景时数仍需实际准备并独立绑定；尚无这些产物时，不得宣称已取得合成资格。SSC305板端资源、无人房间回放和真人使用性能也有各自的实际证据要求。
