# PCR02 双词离线对照

[片尾上下文对照](QIVW-CONTEXT.md)保留原始 64 条协议，另提供 1818 条完整输入清单及逐源稳定性检查。

工具只消费独立测试得到的脱敏 QIVW SDK 候选，不加载厂商库、不登录、不连接设备、不访问在用业务。没有真实参考数据时只可报告自研侧结果。协议测试使用虚构的索引和结果，不作为识别证据。

## 输入条件

推理报告保留总计，另按真实标签输出 by_label。0 为干扰，1 为你好小窝，2 为小窝小窝。各组独立统计 clips、r1 和 pairs。仅运行自研侧时所有 pairs 为空。回放前后核对程序摘要，发现变化即拒绝生成报告。--plan 仍不输出标签。

开发集为 Qwen20、另一组 Qwen8、Spark 留出 18 条和早期 Spark18，共 64 条。每条独立重置，不补静音，单声道 16 kHz PCM16LE，640 采样点一块，末块按真实长度。哈希仅计算不含 WAV 头的有序 PCM。两个词各 19 条、干扰 26 条。不要把独立片段的结果与连续流或补静音后的结果合并。

在用 QIVW 资源与本地开发资源摘要一致，本地库经匹配工具链 strip 后与板上文件摘要一致。工具的 LIBRARY 和 RESOURCE 固定为这一组 SHA256。参考结果必须来自同一版本和独立测试，SDK 阈值为槽 0 的 850 和槽 1 的 650。不包含业务二次阈值、场景、VAD 门控。槽 0 为小窝小窝，槽 1 为你好小窝。记录原始候选的顺序，不写原始厂商响应、会话、登录参数、音频或个人信息。

## 操作

在仓库根目录运行，使用本地 build 目录中的既有样本。REPLAY 指向主机版 R1 回放程序。REFERENCE 指向另行提供的同条件 JSONL 文件。

```sh
python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --dry-run
python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --plan
python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --candidate-only --replay "$REPLAY"
python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --reference "$REFERENCE" --dry-run
python3 -B tools/codex_assets/pcr02_qivw_pair.py --root build --reference "$REFERENCE" --replay "$REPLAY"
python3 -B -m unittest discover -s tests -p test_pcr02_qivw_pair.py
```

--plan 只输出未附标签的样本标识，每条包含 protocol、library_sha256、resource_sha256、pcm_sha256 和 samples。参考文件须在每个标识上追加 completed 布尔值和 slots 数组。只有成功处理全部输入且结束回调确认完成后才能填写 true，无事件也须显式写入空数组。缺失、重复、未知、附加字段或版本不符均拒绝比较。标识匹配只能验证输入声明的一致性，不能证明结果来源。

输出按命中、漏检、错词或重复、干扰触发、干扰未触发配对计数。仅单次正确词算命中；无参考时 vendor_comparison 为 false，pairs 为空。该工具不计算声学词尾延迟、每小时误唤醒或整机效果。
