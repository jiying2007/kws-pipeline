# 中英文唤醒模型：科研资产目录（2026-12-12）

[机器可读目录](research-catalog-20261212.json)登记并镜像中文 R1 FSMN、两个独立英文 W11 模型及后续双词开发对照。历史 `model-749187ec1d66` 与原有 5 MB 约束不变。新科研身份采用独立 16 MB 逻辑资产上限，不使用 LFS、过期 Artifact 或付费存储。

本次 Git 镜像含 20 个逻辑资产、14,490,052 字节：19 个完整文件及中文训练 checkpoint 的三个无损二进制分段。每个 Git blob 与原始本地字节身份逐一匹配；分段的大小及 SHA256 和恢复后的原始 checkpoint SHA256 均固定在清单中。传输任务 KWS-REGISTRY-20261212-BINARY-MIRROR-01 不运行训练或模型推理。

- [中文 R1](zh-cn/xiaowo-fsmn-r1-20261107/)：真实 checkpoint、C FP32、INT8 混合量化、前端及词表。
- [Hey Mero](en/hey-mero/w11-seed76001-final6144/) 与 [Hey Vosen](en/hey-vosen/w11-seed76002-final6144/)：保持独立候选身份，真实 checkpoint、C pack、NPZ、归一化、词表。
- [双词开发对照](en/paired/)：CG/DG/EG、J15r1、L34 的 C 权重；不声称包含全部训练产物。

## 完整性校验及中文 checkpoint 恢复

在仓库根目录运行：

    python3 -B tools/verify_research_asset_catalog.py --require-mirror

将中文原始 checkpoint 恢复到仓库外的独立路径：

    d=models/registry/zh-cn/xiaowo-fsmn-r1-20261107
    cat "$d/model.pt.part-000" "$d/model.pt.part-001" "$d/model.pt.part-002" > /tmp/xiaowo-r1-model.pt
    printf '%s  %s\n' 99ac2239807ce5a93c8723a01df2e53c446f868245caccb2e7809deb6e943571 /tmp/xiaowo-r1-model.pt | sha256sum -c -

中文 C 权重和全部英文权重无需拼接。无需联网下载其他模型、重新训练或反序列化 checkpoint 即可核验字节。

## 研究公开与证据边界

所有者明确授权科研公开；中文模型保留[原始来源、上游许可和 NOTICE](zh-cn/xiaowo-fsmn-r1-20261107/rights/)。不扩大训练数据、语音或其他第三方权利，不公开原始音频、原始转写、逐条诊断或运行日志。原 FP32/Torch 数值门保持 FAIL，独立 CAL/LOCKED、连续负流、最终 AFE 和 SSC305 实物验收均未因此通过。公开权重不等于量产发布；旧 registry 与历史失败结果保留。
