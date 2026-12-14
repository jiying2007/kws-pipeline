# “你好”前缀选择原始分类行

非商业独立研究。原始模型仍为默认值。候选在 [BLANK](R1-BLANK.md) 上启用 PCR02_R1_K1_ORIGINAL，消除已复现的两次“你好小吴”误触发，恢复连续流插入序号 128 的“你好小窝”。开发素材有使用重叠，不作为独立产品验收。

## 选择时机

仅处理压缩事件通路。上一帧处理完后，检查本流的峰历史是否以“你、好”或“你、好、小”的精确首选序列结束。“好”到“小”不超过配置上限 16 帧，下一帧离“你”不超过 40 帧。符合时，下一帧使用原包“小、窝”两个 FP32 行和偏置。其他情况使用派生包。命中、前缀失配、超时和流复位会退出该选择。不增加网络推理或分类行数，不保留第二套解码器。两行共 1128 字节，只进入私有构建目录。

选择在最大类别和近音竞争分差计算之前生效。完整分数观察接口及单独特征调用仍遵循输入模型，不能用开启观察回调的结果替代事件通路。安装时保留上游 MODEL_CARD.json，额外的 share/r1/research-model.json 给出嵌入包和选择策略。仅用嵌入包摘要无法区分两版程序。

## 主机配对

| 用例 | BLANK | 原行选择 |
| --- | ---: | ---: |
| ASR 接受的负例触发 /1140 | 2 | 0 |
| ASR 接受的 K1 /390 | 386 | 386 |
| ASR 接受的 K2 /810 | 764 | 764 |
| ASR 拒绝的 K1 /660 | 537 | 512 |
| ASR 拒绝的 K2 /240 | 190 | 190 |
| 分片远场 K1 /150 | 118 | 118 |
| 分片远场 K2 /150 | 72 | 72 |
| 交叉房间 K2 /600 | 368 | 368 |
| 干净连续 K1、K2 各 /75 | 75、72 | 75、72 |
| 远场连续 K1、K2 各 /75 | 59、38 | 60、38 |

负例减少的是 near-words 5 的 9、27 ms 两次 K1。接受组 K1 的 23 次事件边界发生变化。拒绝组 development64 的 43、49、61 号分别少命中 5、4、16 次。远场源 9 的单独分片恢复 5 ms，丢失 29 ms。连续流比对三条 PCM 摘要相同，无额外事件，只有远场序号 128 从漏检变为命中。两组 9337 和 7006 条近音连续流均无事件。拼接和裁剪共 1200 次无触发，部分尾音重复的 231/900 次触发仍在，不能推算真实误唤醒率。

主机按旧、新、新、旧顺序重复两轮，连续输入 6825384 字节，每版四次进程 CPU 中位数 1.880 秒和 1.899 秒。无固定负载控制。ARM 回放 text 增加 1564 字节，data 和 bss 不变。CPU 与峰值内存仍需在目标板验证。

## 业务副本与模拟

沿用 [source70](R1-NOON-BUILD.md) 编译对象及 stage-r1-clean 的应用库，公共 pcr02_wake.h 与旧版相同。仅在本仓私有构建区重链，未操作原业务仓。副本无 Git 元数据，版本查询提示非 Git 仓库。跨仓来源沿用 NEEDS_REVIEW，未证明当前生产工作区的干净构建。

| 程序 | Build ID | 依赖库 | 强引用符号 |
| --- | --- | ---: | ---: |
| prog_pcr02 | f3c24ccc8b8914a97920c58af80b8f4eca86d893 | 135 | 2591 |
| prog_product_test | c5f40b03e269f05d3dc64a7b37e0f3bc0c042f8e | 37 | 1761 |
| prog_tool | e3ae4d2866ebbf6104f707cc77ab9c7a1aa73fb3 | 37 | 1654 |

新增 --suffix-model 检查派生包、前端和原始两行含偏置的唯一只读副本，并在未剥离程序核对选择函数。两行摘要 f1be4df335a6a8c39f0da0362523c1f6bd9d41783b523d15a36006966e51b2fb。以旧整包审计候选程序按预期失败。三份剥离程序与重新 strip 结果相同，128 个应用库和 8 个系统库，外部搜索路径为空，未发现工具所查厂商标记。两次安装的归档文件摘要不同，逐一提取的 9+1 个对象字节相同。用第二份 SDK 重新链接的三个程序与首轮逐字节相同。

主机回放 SHA256 为 6de59a31dcc380d3c8022ffbc32fb246ebcf251200a8e27cbd16a1350abd362c，ARM 回放为 28546f15e1817b2dfc9a07df8c0b243a58deaf5702bb528744c8dfd45d0bb6f4，业务测试驱动为 1ceafb6b3cea098d5734781a4c1ce0ff3aa22c3afa0c27283766cba435c590d8。

QEMU max 下 repair、policy 和驱动自检通过。130 条连续 PCM 在主机、ARM 回放和模拟业务驱动的事件及回调块一致，K1 有 31 次、K2 有 32 次。逐条不补尾时命中 46/70，负例 60/60 无事件，禁用和暂停各验证 10 次。120 个定向窗口中两条“你好小吴”各 30 个偏移均无事件，远场 9 命中 29/30，远场 6 命中 2/30。未启动三个完整程序，未连接设备、运行 QIVW 或发布。

## 复现

沿用 BLANK 的主机及 ARM 构建，仅追加 `-DPCR02_R1_K1_ORIGINAL=ON`。原包从 BLOCK4/weights 读取，VARIED 指向 [派生包](R1-FOLD.md)。对照 B 为 BLANK，候选 H 为新主机回放。复用 BLANK 的开发、交叉、拼接、重复和长流命令。主机普通及 ASan/UBSan CTest 各 11 项通过，PCR02 Python 回归 172 项通过。

按 [独立重链](R1-NATIVE-LINK.md) 对三模块执行 gen_exe，去掉 map 覆盖，指定 APP_OUT 为新的 BIN。STAGE 是另一个独立目录，仅放副本的 lib 和对三个新程序执行 strip -s 得到的 bin。按 [ARM 模拟](R1-ARM-EMU.md) 构建 ADAPTER 并用 max 回放。所有路径使用绝对值。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_inner.py --root build --baseline "$B" --candidate "$H" --folded --near
rtk proxy python3 -B tools/codex_assets/pcr02_link_audit.py --weights "$BLOCK4/weights" --suffix-model "$VARIED" --bin "$BIN" --prefix "$CROSS"
rtk proxy python3 -B tools/codex_assets/pcr02_stage_audit.py --weights "$BLOCK4/weights" --suffix-model "$VARIED" --bin "$BIN" --prefix "$CROSS" --stage "$STAGE" --system-lib "$ROOTFS/lib"
rtk proxy python3 -B tools/codex_assets/pcr02_native_host.py --root build --replay "$H" --native "$ADAPTER" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" --suffix
```
