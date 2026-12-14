# ARM 业务适配器的慢速补判回调

下文记录单实例原型。当前隔离驱动增加了第五个包装入口 pcr02_set_floors，支持分别打开多个实例。制品摘要和回归见[会话隔离](R1-SLOW-SESSIONS.md)。

2026-12-14，非商业独立验证。复用[增强 SDK](R1-XIAO-SDK.md)的隔离业务快照、ARM 业务归档和离线安装目录。没有修改业务源码、安装 SDK、运行完整应用或访问设备。业务仓现状及其知识归属仍待复核。

## 接入边界

独立测试程序通过 GNU ld --wrap 拦截 pcr02_open、pcr02_reset、pcr02_feed 和 pcr02_close。启动时创建主识别和预热补判实例，原始模型使用带三峰观察的网络对象。主回调保留原事件，补判只在满足[按需规则](R1-SLOW-RETRY.md)时合成 K2、slot 0、置信度 −1、段内原始采样依赖终点。两路均交给业务 native_wakeup.inc 的 hit 检查使能、暂停、运行状态和当前音频代次。JSON 回调和提示音回调由原业务代码执行。测试只检查提示音回调，不验证扬声器实际播放。

业务 worker 的序号或代次不连续时会调用 pcr02_reset。拦截层同步清空主识别、补判、环形历史和待定状态。启停时先结束工作线程再释放实例。单所有者约束，拒绝第二次并行打开。静态状态不能直接作为并发 SDK。未做真实时钟并发切换和业务运行中队列超载验收。驱动以逐块等待完成为主，不能据此判断实板延迟。

## ARM QEMU max 对照

输入为[相邻四段](R1-SLOW-PACED.md)共 422400 字节。每段传入结束后等待 PCM 转发，逐字节检查。对照使用主机安装版原速回放与独立补判程序分段运行。切换发生在表列块送入前，块号从零计。每次回调匹配词名、slot、置信度、转发位置及后提示次数。

| 操作 | 交付块号 | 解释 |
|---|---|---|
| 连续输入 | 100、155、204、314 | 两次补判、两次主回调，顺序 K2、K2、K1、K2 |
| 全程禁用 | 无 | 仍完整转发 |
| 第 100 块前暂停恢复、禁用再启用、停止重启 | 155、203、314 | 未交付旧补判 |
| 第 101 块前三种操作 | 100、155、204、315 | 已交付的补判不重复 |
| 第 314 块前三种操作 | 100、155、204 | 取消第二个待定补判 |
| 上述三个位置分别切换播放场景 | 100、155、204、314 | 业务保留上下文 |
| 尾部截到 64559、64560 点 | 无、100 | 短帧在依赖终点才可交付 |

合计 16 组，不把不同中断位置计为独立声学样本。重置后的一块偏移与分段独立参考一致。另测[真人近音拼接反例](R1-HALF-RATE.md)在 0、5、55 ms 前补的三个窗口。主机参考与 ARM 适配器均无事件，三者复用了同一录音。未估计自然误唤醒率。

## 制品与复现

按原增强配置另启用 PCR02_R1_REPEAT_STUDY 和 PCR02_PACED_REPLAY，A 和 H 分别为 ARM 和主机构建目录。SOURCE 是历史隔离副本，SDK 是 ARM 安装前缀，STAGE 为已审计的离线目录。使用新的独立驱动目录和绝对路径。SLOW_RETRY_BUILD 留空时仍链接普通适配器。

```sh
rtk proxy cmake --build "$A" --target r1_slow_adapter
rtk proxy cmake --build "$H" --target r1_slow_retry pcr02_replay
rtk proxy make -f "$KWS/integration/pcr02/r1_arm_adapter.mk" SOURCE="$SOURCE" SDK="$SDK" STAGE="$STAGE" CROSS="$CROSS" SLOW_RETRY_BUILD="$A" adapter
rtk proxy python3 -B "$KWS/tools/codex_assets/pcr02_r1_slow_adapter.py" --pcm "$D/adjacent.pcm" --sdk "$H/pcr02_replay" --study "$H/r1_slow_retry" --adapter "$PWD/adapter" --qemu "$QEMU" --rootfs "$ROOTFS" --arm-lib "$STAGE/lib"
```

末条追加 --negative-root "$KWS/build" 单独运行三个反例窗口。--dry-run 仅核输入和制品。adapter.map 核对实际链接的 libai.a(wakeup_test.user.arm.o)、两个研究对象及安装库，符号表含四个包装入口。构建和安装的两份 SDK 归档共 10 个成员逐字节相同，归档本身仅成员头时间字段不同。研究网络对象为单独编译，不能用基础模型摘要代替驱动身份。

- ARM 驱动 SHA256 为 6dfb03e6955d27a24887fab1191e756b28df38bf4bdd1105b9ee1143552af604。
- ARM 观察网络对象 SHA256 为 c1b5ad581d43aad5316b169a71e86462b8a97ac17b2d451507bf1439228064b9。
- ARM 补判对象 SHA256 为 e5f90112db6a88594ad1ac429b1bb615849c01699863bf522d561653c67446a0。

驱动 --self-test、主机 CTest 17 项和 16 槽第 100 块积压 18 块的旧候选拦截回归通过。Python 共 502 项，跳过 4 项，其他通过。
