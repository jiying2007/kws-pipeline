# 路径 B sealed 数据源选型 — 2026-12-22

## 背景
重训路径 B（`plan/retrain-plan-20261221.md`）：THCHS 全量进训练作自然普通话
负例；sealed FAR 评测需另采**独立 ≥30h 普通话朗读负例**。本轮把数据源从
"另采"变成明确选型 + 可执行门禁。

## 训练环境确认（41）
- GPU：NVIDIA GT 710，979 MiB — 无法训练。
- torch：未安装。
- 磁盘：/vsdata 3.6T，已用 95%，仅剩 188G。
- 结论：**41 不能本地重训，也不能无脑下载 15G 语料**。训练须在有 GPU 的环境
  执行；数据准备与门禁可在本机/41 完成。

## 候选数据源准入（工具侧门禁）
`plan/sealed_source_admission.py`：按许可证、时长、speaker 数、采样率、
独立性判定。阈值全部读 `plan/gates.json`，不硬编码。

真实候选实测（`plan/sealed-source-admission-20261222.json`）：

| 数据源 | 许可证 | 时长 | speaker | 判定 |
|---|---|---|---|---|
| AISHELL-1 (SLR33) | Apache-2.0 | 178h | 400 | **PASS** |
| ST-CMDS (SLR38) | CC BY-NC-ND 4.0 | 102h | 855 | REJECT（NC 禁商用 + ND 禁衍生） |
| THCHS-30 (SLR18) | Apache-2.0 | 34.16h | 60 | REJECT（训练源不能自证 sealed） |

来源：
- AISHELL-1：https://www.openslr.org/33/ — Apache-2.0，178h，400 speaker，
  16kHz，安静室内高保真麦克风，15G，学术免费（Apache-2.0 允许商用）。
- ST-CMDS：https://www.openslr.org/38/ — CC BY-NC-ND 4.0，855 speaker，
  8.2G，手机安静室内录制。**NC/ND 使 KWS 产品不可用**。

## 推荐：AISHELL-1 作 sealed 独立负例
- Apache-2.0 无商用限制，产品化 KWS 可用。
- 178h ≫ 30h 曝光门槛，400 speaker ≫ 40 门槛。
- 16kHz 与 AFE 一致。
- 与 THCHS（训练源）不同来源、无 speaker 重叠 → 满足独立性。

## 采集与接入 runbook（在有算力/磁盘的环境执行）
1. 下载：`data_aishell.tgz`（15G，CN 镜像 `https://openslr.magicdatatech.com/resources/33/data_aishell.tgz`）。
   注意 41 仅剩 188G，下载后须清理临时包。
2. 解包，用 `plan/build_negative_manifest.py`（或 `plan/build_manifest.py`）
   生成 AISHELL manifest，字段含 `speaker_id`/`path`/`expected=[]`。
3. speaker 隔离核验：
   `plan/retrain_isolation_gate.py --train <thchs-manifest> --sealed <aishell-manifest>`
   —— 必须 valid=true（跨源 speaker 零重叠）。
4. 逐事件导出：`plan/export_negative_events.py`（复用 5 模型 gate57 checkpoint）。
5. FAR 曲线：`plan/negative57_far_curve.py --checkpoints-only`，确认 ≥30h 曝光。
6. 联合可行点：`plan/joint_operating_point.py`（重训后正例 + AISHELL 负例）。
7. 统一验收：`plan/retrain_acceptance.py`（joint + isolation + split 三门禁全过）。

## 交付物
- `plan/sealed_source_admission.py` + 4 测试（70 OK）。
- `plan/sealed-source-admission-20261222.json`（真实候选实测）。
- 本决策文档。

## 待执行
实际训练仍受限于算力（41 无 GPU/torch）。本轮完成数据源选型与门禁，
训练可在具备 GPU 的环境按上述 runbook 执行。
