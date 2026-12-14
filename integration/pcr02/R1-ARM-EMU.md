# R1 ARM 用户态模拟验证

限非商业研究。沿用[独立业务构建](R1-NATIVE-LINK.md)的临时副本、ARM SDK 和隔离安装目录。跨仓路由 WORKSPACE_UNBOUND，结果 NEEDS_REVIEW。仅运行测试入口，无业务进程启动、板端操作或 QIVW 调用。模拟器耗时与内存不能用于板端预算。

## 复现

Q 为 Ubuntu qemu-user-static 1:4.2-3ubuntu6.30 中的 qemu-arm-static，SHA-256 为 c1abf0483df2df2f2110d725fc305c7a6478604c5df77b482f602ba97565cc27。ROOTFS 使用 PCR02 的 project/image/output/rootfs。SOURCE 在下列命令中特指业务源码副本 source35，STAGE 为其 stage-r1-clean。HOST 为同参数主机回放程序，KWS 为本仓，CROSS 为 ARM 工具链绝对前缀。使用绝对路径和空工作目录。

```sh
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_arm_replay.py" --root "$KWS/build" --host "$HOST" --arm "$SDK/bin/pcr02_replay" --qemu-arm "$Q" --rootfs "$ROOTFS" --cpu cortex-a15
rtk proxy make -f "$KWS/integration/pcr02/r1_arm_adapter.mk" SOURCE="$SOURCE" SDK="$SDK" STAGE="$STAGE" CROSS="$CROSS" adapter
rtk proxy "$Q" -cpu max -L "$ROOTFS" -E LD_LIBRARY_PATH="$STAGE/lib" "$PWD/adapter" --self-test
for mode in '' --paced --capture --boundary --timed
do
  rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_native_host.py" --root "$KWS/build" --replay "$HOST" --native "$PWD/adapter" --qemu-arm "$Q" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib" $mode
done
```

ARM 回放程序 SHA-256 为 6d951983c4cf60bc181e9fe36c313d8f34a1fd80e10eaf041dc624d01d3851f8。cortex-a15 下 f32、repair、bound、online、policy、stream 以及 replay 自检均返回 0。业务测试驱动链接 ARM libai、libcommon、libproto 和两个 SDK 静态库，使用真实 AudioFrameMeta 与 protobuf-lite。两次链接的 adapter SHA-256 均为 f0a5cbf21bd01b256cace442c8dca589d8b9ec942a715d788a4321e3368e641f。其 ELF 标记 v8，在 cortex-a15 自检时遇到 SIGILL，具体指令未定位。该模拟器没有 Cortex-A32 选项，业务测试使用 max，仅证明此模式下的功能。

## 观测

- 连续拼接 130 段开发音频，无补零，6825384 字节，5332 整块加 212 个采样。PCM SHA-256 为 e239817c18d0b217974bce70bbf5d3357698b91257e26cf8545bf4746604b842。主机与 ARM 回放的事件输出逐字节一致，SHA-256 为 8f9eee364d571d71b3dbf3334658938d48fcdc074c55cb31525cf333fd3c8174，回调输入位置一致。
- 业务驱动逐段重置后命中 46/70，漏检 24，负例 60/60 无触发。禁用与暂停各检查 10 次。连续流与主机参考的事件顺序及回调块一致，两个词各 31 次。跨段状态不同，不能把 62 次触发直接算作 62 次正确命中。前 20 段按 40 ms 节拍发布，各词 5 次。
- [双订阅实验](R1-CAPTURE.md)输入依次为 K2 小窝小窝、K1 你好小窝。正常两路均收到 202240 字节。同步阻塞组帧池回收 25 帧，两路均收到 170240 字节，仅 K1 命中。异步组峰值 28 帧，无回收或拒收，两词命中。溢出组队列达到 32 帧，采集侧拒收 4 帧，KWS 仍收到全部输入。会话切换组清空 32 帧，识别到 1 帧过期，拒收 31 帧，KWS 仍完整。数值受调度影响。
- 两次模拟切换时，普通边界允许 2 个延迟帧通过，加入采集时间过滤后为 0。两组唤醒位置均为块 40、134。队列与过滤只在实验驱动中验证，未接入实际上传业务。

仍需目标板资源实测、真人双词和自然长时负例、独立 QIVW 同源对照及产品验收。
