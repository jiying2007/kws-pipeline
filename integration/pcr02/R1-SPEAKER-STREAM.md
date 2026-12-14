# PCR02 交付版双词长流复测

2026-12-14，仅限非商业研究。先前交付见 [R1-DELIVERY.md](R1-DELIVERY.md)。用户后续自行测试真人唤醒和独立厂商效果，本轮仅做离线补充。未操作设备。

## 输入和判定

使用 HI-MIA-CW 既有开发语料。核对数据、转写和分组文件摘要，按源分组保留 20 人与 15 人，两组已用于研发。16343 条真人近音录音按 PCM 摘要查重，未发现重复。组内按 SHA256(b"pcr02-r1-221" + PCM) 排序，每组等分插入同一批 70 条合成目标，各词 35 条。每组保持一个会话，640 采样点一块，末尾不刷新。首次正确词在片段起点之后至片尾加 300 ms 计作命中，其他事件单列。落在窗口内的同词事件无法单凭时间确定声学来源。

| 开发分组 | 近音录音 | 负例音频时长 | 你好小窝 | 小窝小窝 | 额外事件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 人 | 9337 | 3.838 h | 32/35 | 33/35 | 0 |
| 15 人 | 7006 | 2.807 h | 32/35 | 32/35 | 0 |

两次运行逐项核对 PCM、目标位置、事件摘要及交付块，全部一致。独立 CLI 运行的两个主机进程 RSS 采样均为 3564 KiB。上述 6.645 小时由真人短句拼接，不能估算自然环境下每小时误唤醒，也不能推断真人口音召回。

按正例从 0 计，20 人组漏检 12、25、36、43、68，15 人组漏检 12、25、28、43、63、68。两组共同漏检的 43 为 4.64 秒慢速“小窝小窝”。用已有 r1_slow_retry --balanced --warm 逐组送入相同 PCM，校验全部主回调与 SDK 一致。每组各产生一次补判提议，分别位于 137838080 和 101532160 个采样点。合并模拟后为 66/70 和 65/70，未增加额外事件。只是同一条合成样本的两次恢复，未启用业务补判。补判程序 SHA-256 为 c3e866c8f8d602307d52ef1266112e88ba40ad9ac7559e744c8b6ab73b883710。

## 复核

REPLAY 为原交付包 Linux 主机 pcr02_replay。计划文件按 20 人组、15 人组排列。完整输入由工具的 streams 函数确定，参考数据须由独立测试实例按相同输入产生。没有独立厂商数据时 vendor_comparison 为 false。已使用独立目录预检和真实回放。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_speaker_stream.py --root build --plan
rtk proxy python3 -B tools/codex_assets/pcr02_r1_speaker_stream.py --root build --replay "$REPLAY"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_speaker_stream.py --root build --replay "$REPLAY" --reference "$REFERENCE"
```

后续本机自测可使用 PCR02-selftest.tar.gz 内的 SELFTEST.zh-CN.md。新增 --folders 模式按 k1、k2、negative、ambient 分类。已重新解包验证内部 13 项摘要和四类测试 WAV 的预检、计划、回放。PCR02 专项 539 项全部通过，保留原有全仓未通过结论。
