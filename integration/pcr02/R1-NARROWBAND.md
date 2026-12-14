# PCR02 窄带传输压力对照

2026-12-14。独立非商业研究，主机加速回放。没有对在用设备通话或采集路径作编解码假设。另见[独立实板回调分解](R1-PACED-RECOVERY.md)。

## 同源比较

复用[连续近音流](R1-LIVE-SOAK.md)的 HI-MIA-CW 开发集，15 位说话人共 7006 段真人近音。纯负例 161688053 点（2.807 小时），混合流 163547898 点（2.839 小时），复用负例并插入合成目标各 35 个。整流转换后再送入引擎，16 kHz 单声道 PCM16LE，每块 640 点，末块按实长，各流独立开始、流内不复位，结束不补零。8 kHz 组分别经线性 PCM16 或 A-law 再转回 16 kHz。奇数点原音下采样向上取整，回转后仅裁去多出的一点。

| 处理 | 纯负触发 | 混合 K1 | 混合 K2 | 混合额外事件 | 原音机器复核接受子集 K1 / K2 |
|---|---:|---:|---:|---:|---:|
| 原始 | 0 | 33/35 | 33/35 | 0 | 13/13、26/27 |
| 8 kHz 线性 | 0 | 27/35 | 26/35 | 0 | 12/13、20/27 |
| 8 kHz A-law | 0 | 24/35 | 28/35 | 0 | 10/13、22/27 |

正例按原始标签全部保留，机器转写仅对原音分组。三组按首末峰和回调窗口所得漏检编号一致。原始漏检 12、25、43、68 均未恢复。两种窄带共同新增 6、8、32、33、47、49、54、55、58。线性另漏 11、27、37、67，A-law 另漏 26、28、31、48、63。编号从零开始。相对原始流，共同命中的回调位置在线性组改变 21 次，A-law 改变 23 次。

仅做采样率转换已有明显损失。两窄带组总命中差 1，另有 9 条在两组间结果不同。应分开复核重采样和量化敏感样本。多次运行中，相同输入的事件与峰边界摘要和回调位置一致。重复及变换不增加独立语料，不能合并时长或据此估计真实环境每小时误唤醒。缺少独立真人双词及 QIVW 结果。

## 复现

FFmpeg 4.2.7，使用本地原始开发集，未持久化音频。下列示例以仓库根目录为起点，REPLAY 指向支持 --live-timing 的主机研究候选。默认跑原始与 A-law 对照。加 --linear 切换为原始与线性对照。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_narrowband.py --root build --ffmpeg /usr/bin/ffmpeg --replay "$REPLAY" --reviews
rtk proxy python3 -B tools/codex_assets/pcr02_r1_narrowband.py --root build --ffmpeg /usr/bin/ffmpeg --replay "$REPLAY" --linear --reviews
```

--plan 只打印对应四条输入的 QIVW v3 身份，无标签。--reference 只接受同协议全部四条独立完成记录。--dry-run 可核输入和参考覆盖，不执行识别。计划或模拟记录均不能替代厂商结果。参考侧须匹配实际 PCM 摘要，FFmpeg 动态库差异可能改变输出。

## SHA256

- ffmpeg `eedcb5eb3f8eb8486ba2d1e6d2796e0037f6002414ba5ffddf36a5228d52ca3d`
- replay `ca60c80bf4dc60fc17dce96ad931838df33096757f93d074d8ece908ebf8d153`
- mixed `177fac6bc26168010b77680bd7dcf5e021fffeba9599a9cbd43d4e20dd87279f`
- mixed_alaw `3679f50efd19372b80c5d815337c305d7e8844a6bdb84e063aae4162b26d1049`
- negative `02bbc0d1fd70aaf52cb6752a866b97a329b684ee6ca2a0392711fd4414cf5717`
- negative_alaw `3744262935a964765fb694bb0c61be0eb7bb9e343b39d176e6fe9d5201a01116`
- mixed_linear `47ba9eca6da6dd54d3946548e59d10b5bb45fde9edcba7f0b0f0c5dd3c87237d`
- negative_linear `cb4e5a98d75cfd3dfba89bb0c362000d85a3c28f7cf2e4f5abb0c7477583ec76`
