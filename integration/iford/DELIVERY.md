# PCR02 IFORD 1212 旁路接入包

限内部研发。保留 R1 的唯一业务决策权。合成样本仅用于回归，参阅 RIGHTS.md、LICENSE 和 THIRD_PARTY.md。包内没有厂商库。只使用经核对的 SDK 和目标机既有运行库。

## 接入

在独立进程链接 lib/libiford_kws.a，公开头为 include/iford_kws.h，完整例子见 integration/iford/sdk_replay.c。链接顺序见 tools/codex_assets/npu_delivery.py。库独占本进程的 MI_SYS 和 IPU 生命周期，不得注入业务。功能开关默认关闭时不启动进程。open 会创建通道并校验张量，传入当前 prog_pcr02 的 PID，打开失败返回 NULL。成功后仍禁用 PCM，必须显式 enable。trace 通常传 NULL。

单生产者串行调用 enable、push、reset、close。传 16 kHz 单声道 S16LE，每包 1 至 1536 点，建议 320 点，序号逐包加一，capture_ms 为首点单调毫秒时间，due_ns 为包就绪的单调纳秒时间，填零则用提交时刻。stream 标识流，end_sample 为本段累计样点。末包 eof=1 刷新单帧，下一段自动清空历史。非正常断流、切源或丢帧主动 reset。队满或长度异常返回 -1 并作废旧代，序号或时戳不连续也会自动换代。队列仅四包，push 拷贝后即可释放原帧。超过 160 ms 或业务进程失效时消费者退出，push 返回 -2 后关闭旁路。

回调运行在推理线程，词号 1/2 分别对应 CTC 1234/3434，end_sample 相对最近一次复位。回调只投递观测结果，延后使用须在句柄有效期内用 current 复核 generation。reset 不等待已进入的回调。close(s,0) 作废待处理包，close(s,1) 排空队列，均等待线程结束，之后不得访问句柄。禁止在回调中关闭。阻塞推理的超时需由独立进程外监控。

## 校验与重建

先对照独立交付记录核对压缩包 SHA-256，解压至空目录。在 iford-1212 内运行下列命令。Python 3.10+ 标准库即可。重建需要 SigmaStar GCC 11.1.0 hard-float 和 IFORD project 目录，输出目录必须不存在。重建范围为已冻结模型和样本的 ARM 包，不包含重新训练或厂商模型转换。

```sh
rtk python3 -B tools/codex_assets/npu_delivery.py verify
rtk python3 -B tools/codex_assets/npu_delivery.py build --project "$PROJECT" --cross "$CROSS_COMPILE" --output ../rebuilt
rtk sha256sum ../rebuilt/iford-1212.tar.gz
```

## 隔离验收

仅对获授权的单台 IFORD 操作，ADB 固定 -s 指定目标。先记录业务 PID、/proc/PID/stat 启动时间、程序及五个运行库哈希、/proc/mi_modules/mi_ipu/mi_ipu0 的通道和复位计数。创建独占 /tmp 临时目录，只推送 bin/iford-replay、compact.img、smoke.pcm5 和 pair.pcm5，逐项与 SHA256SUMS 核对。以下为设备端在该目录的命令，PID 为已确认的业务进程号。两次分开执行，首轮返回 0、拉回且离线通过、业务与通道复核正常后才运行第二轮。

```sh
LD_LIBRARY_PATH=/config/lib nice -n 10 ./iford-replay compact.img smoke.pcm5 smoke.trace "$PID"
LD_LIBRARY_PATH=/config/lib nice -n 10 ./iford-replay compact.img pair.pcm5 pair.trace "$PID"
```

可选的双帧回放模式在上面两条命令的 PID 后追加 `--paired`。每段从 720 点开始，后续每包 640 点，末包保留余数。第一帧特征需要 400 点，后续步长为 320 点，模型每两帧推理一次。合包后每次完整推理需要的最后一个采样点与原方案相同。生产者仍按实际采样点数定时。四包上限与 160 ms 过期保护不变。推送失败日志中 -1 表示队满或非法输入，-2 表示消费者失败，-3 表示生产者时钟或调度超限。

拉回 trace 并对照两端哈希。在主机包根目录运行以下命令。双帧模式也要在两条校验命令的末尾追加 `--paired`，校验器会逐包核对段号、结束点、解码帧数和回调位置。

```sh
rtk python3 -B tools/codex_assets/npu_delivery.py trace smoke ../smoke.trace
rtk python3 -B tools/codex_assets/npu_delivery.py trace pair ../pair.trace
```

预期短测无事件，完整 26 段与 R9 逐事件一致。时延从包应到时刻到消费完成，统计触发推理的包。超过 40 ms 单列，CPU 为进程 CPU 时间相对 PCM 时长的单核百分比，包含关闭开销。检查退出码、PID 和启动时间、通道回收、复位计数。失败也要核对回放已退出，逐文件清理本次目录并用 rmdir 确认空目录删除。禁止重启业务、替换库或连接麦克风。

PCR02 双核均在线时将 cpu_pct 除以二得到整机口径。双帧模式的 pair 输入预期 1426 包、1426 次推理及 12 次回调。独立进程数据不包含实际业务转发和跨进程通信，也不能用于推算真人唤醒率。

### 固定 40 ms 分包与调度对照

在独立测试机上对照调度时，仅修改回放命令的 nice 值。保留业务调度及队列和过期保护。以下命令逐条运行，按上文先校验短测并复核业务，再运行完整输入。

```sh
LD_LIBRARY_PATH=/config/lib nice -n 3 ./iford-replay compact.img smoke.pcm5 fixed-smoke.trace "$PID" --business40
LD_LIBRARY_PATH=/config/lib nice -n 3 ./iford-replay compact.img pair.pcm5 fixed-pair.trace "$PID" --business40
```

主机 trace 命令末尾也传入 `--business40`，与 `--paired` 互斥。每段从首包起均取 640 点，末包保留余数。首包只产生一帧特征，末包可能同时执行双帧推理和单帧补齐。pair 的 1426 包中有 1400 包触发推理，按解码帧数推算 1426 次推理。P99 和 over_40ms 只统计触发推理的包。从包应到时刻计时，不能覆盖分包前的采集等待。固定分包下完整双帧相对 720 点首包模式通常要再等 35 ms 才收到数据。

启用 trace 时，SDK 工作线程结束后向 stderr 输出一行 profile_ns。n 为完成计时的包数，cpu 和 work 分别累计处理期间的线程 CPU 时间和墙钟时间。其余字段均来自应到至完成时间最长的同一个包。worst 包含应到至开始的 wait，busy 是处理期间线程 CPU 时间，invoke 和 invoke_cpu 分别为含张量读写的调用墙钟和 CPU 时间，driver 为其内部 MI_IPU_Invoke 的墙钟时间。字段单位均为纳秒。等待时间包含调度与排队，无法仅凭上述差值区分抢占和阻塞。
