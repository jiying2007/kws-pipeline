# 正例保护候选 C 的主机与 ARM 验证

仅限非商业独立研究。沿用[候选 C](R1-PROTECT.md)，不切换业务。默认不嵌入新行。上轮设备业务 PID 不稳定且存在大量僵尸进程。本轮仅检查 ADB 列表，未新开设备 shell 或上板。

## 身份和复现

用 R 配置的未覆盖主机程序和开启 PCR02_R1_SECONDARY_STUDY 的研究程序。使用 [anchor](R1-MATCHED-ROOMS.md) 的 168 条开发录音，ROW 指向本机私有目录下不存在的文件。以下操作需要 CPU PyTorch。研究程序摘要、训练输入和输出行有固定校验。禁止把权重提交到仓库或知识归档。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_protected_row.py --root build --study "$STUDY" --anchor "$ANCHOR" --output "$ROW"
```

在[原 R](R1-K2-RECOVERY.md) 主机和 ARM 选项上保留 K1_LIMIT=16、TEMPO_FIT、TRACE、K1_ORIGINAL，关闭 SECONDARY_STUDY，加入 `-DPCR02_R1_PROTECTED_WO="$ROW"`。主机程序记作 C。用下列命令重新在内存中拟合并核对编译后的程序。两种模式均支持 --dry-run。R 和 C 长流比较预期返回非零，逐项检查差异。

```sh
rtk proxy python3 -B tools/codex_assets/pcr02_r1_protected_row.py --root build --study "$STUDY" --anchor "$ANCHOR" --verify-replay "$C"
rtk proxy python3 -B tools/codex_assets/pcr02_r1_soak.py --root build --baseline "$R" --candidate "$C" --feed-only --reviews
```

仅替换命中“你好”后的“窝”分类行和偏置，沿用原始“小”行、偏置和现有选择逻辑。完整分数观察路径不应用该行。模型包摘要仍为 a2fc9e28…，C 的 pcr02_model_sha256 返回新事件模型标识。将 pcr02-protected-v1、内嵌包摘要、原始包摘要、保护行摘要按顺序用英文冒号连接，不带换行取 SHA256。前端摘要单独校验。主机、ARM 和独立 SDK 安装目录的 research-model.json 逐字节一致。

| 对象 | SHA256 |
|---|---|
| 保护行，564 字节，模式 0600 | `4e143291e0b407372011ea398f90bf8dca8ca1d1f67f7c2d1c3dc747ec01c198` |
| C 事件模型 | `382798f2d98710e3b9eefbd05708540282bd65fd437524f4f897a541cd29dd99` |
| C 主机 | `7aca7da273c4316da964a1f469353aa9eae96ad160c491ef553836caa3746633` |
| C ARM | `23cfeeb3a68e14be2029219793f5c688918d181d6ec313f18a9a8db0a468533a` |
| C ARM 隔离业务测试驱动 | `45eb7c880aa71f4b9a6cb385ae2102c3b606c07b5662850555168197c6deb57b` |

## 验证

- 130 条开发片段各三种偏移、七个待定窗口、两条连续流共 399 组。主机 C 与运行时覆盖行的研究程序对照，事件正文、回调采样点和首末峰均相同。未启用保护行时主机文件与原基准 step153 一致。错误行摘要、缺 SDK 和重复写入均被拒绝。主机两种配置 CTest 各 13/13，PCR02 Python 回归 390 项，386 通过、4 跳过。
- ARM QEMU max 与主机对比 depth 组全部 29 条变化输入、43/72/61 分别前补 20/10/0 ms 且尾补 500 ms、115/231/889 待定对照。35 条在 40 ms 和 5 ms 时钟下分别核对事件正文、首末峰、回调位置。将独立安装的 ARM SDK 与 source129 的业务静态库、stage-r1-clean 用 r1_arm_adapter.mk 重链，链接图确认两个 SDK 库的路径。测试驱动截到完整 640 点块，35 条共 20 个业务回调，核对送入字节、槽位、词号、消息数和块号。未重建整机业务。
- 15 名说话人 7006 条 HI-MIA-CW 真人近音负例拼接 161688053 点，约 2.807 小时，两版零事件。混合流插入 70 个开发正例，两版各词均为 33/35，无额外事件，漏检索引 12、25、43、68。严格比较返回 1。负例身份不同且事件相同，混合流还存在时序差异。按起点向下对齐 1920 点，保留前 96000 点和结束后 16000 点，分别复现整流 66 个事件的首末峰摘要。6、10、14、16、28、30、38、40、46、62 共十个 K1 的末峰提前 30 ms，首峰不变。除 62 以外的九次回调提前 40 ms。十个局部窗口另用 ARM 隔离业务驱动逐条复核，完整块输入下各有一个 K1 回调，均与主机 C 所在块一致。
- C 主机负例和混合流分别消耗 89.58 和 90.52 CPU 秒，89 和 90 个采样点的 RSS 分别稳定在 3556 和 3532 KiB。两条流均无完整块超过 40 ms。主机加速回放不能证明实板负载、自然误唤醒率或独立 QIVW 对照结果。
