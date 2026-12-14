# 慢速补判会话隔离

2026-12-14，仅限非商业独立研究。沿用[近音分级](R1-XIAO-SDK.md)，未增加近音拒绝规则。真实口音正例需按说话人留出，常用称呼与电视对话需按自然时长验证。

## 作用范围

仅在 [ARM 隔离适配器](R1-SLOW-ADAPTER.md) 的慢速实验中使用。每个句柄分配主识别、补判、回调上下文和历史，单路 PCM 环形区 108800 字节，另有两套引擎和状态。分类器同步观察接口没有上下文参数，在线程局部指针中只保留当前 feed 的状态地址，退出时恢复。每个句柄仍由单一所有者顺序操作，禁止回调重入。未改变安装库、业务源码或独立队列的单工作线程约定。

包装句柄必须经 GNU ld 的 open、feed、reset、close、set_floors 五个 pcr02 包装入口使用。新增句柄 API 也必须适配后才能调用。非零门限按 R1 合约使主路停用，同时清空补判状态。设置零门限后恢复。未测板端多路资源余量。

## 复现与结果

沿用上文链接中的 H、A 构建配置和相邻四段 PCM，输入 SHA256 为 ab53dd2723548c7f592e085eb7e713e56cc8c54def8e33b5001ef088845f8d0e。SYSROOT 指交叉工具链的 libc 目录。

```sh
rtk proxy cmake --build "$H" --target r1_slow_sessions
rtk proxy cmake --build "$A" --target r1_slow_sessions
rtk proxy "$H/r1_slow_sessions" "$D/adjacent.pcm"
rtk proxy "$QEMU" -cpu max -L "$SYSROOT" "$A/r1_slow_sessions" "$D/adjacent.pcm"
```

前 64000 点双路逐块交错。第二路分别重置、输入奇数字节、拒绝非零门限再恢复，得到 K2、K1、K2，段内依赖终点 35760、66480、137520。全静音对照无事件。重置组先关第二路再完成第一路，其余三组将第一路移交工作线程并行送入余段。第一路均得到 K2、K2、K1、K2，依赖终点 64560、99600、130800、201360。主机和 ARM QEMU max 均通过。主机另对测试与包装层启用 ASan 和 UBSan 通过，底层库与网络对象未插桩。

按上文链接重新链接隔离驱动，adapter.map 包含五个包装入口。16 组业务回调与独立参考相符，另测 0、5、55 ms 三个同源近音窗口均无回调。不能折算自然每小时误唤醒次数。主机 CTest 17 项通过，Python 502 项中跳过 4 项，其余通过。未连接设备、复用 QIVW 或切换业务。

- ARM 驱动 SHA256 为 0852cd9ee956476d343b3826c703b502f4557d63091bb192f2a270b9c8bfd57e。
- ARM 补判对象 SHA256 为 96e8a2be9e4b8688e8b0d2abc9e6cd8fbe164e8e9195a38ea6f0dfb444b83237。
- ARM 观察网络对象 SHA256 为 c1b5ad581d43aad5316b169a71e86462b8a97ac17b2d451507bf1439228064b9。
