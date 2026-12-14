# 严格前缀版的业务源码构建与中断验证

仅限非商业研究。使用[严格前缀版](R1-PENDING-STRICT.md)的 ARM SDK，关闭 TRACE。独立回放 SHA256 为 `a9efa1d655a107e839ba18b992cab9ee8049717c3deba8c230fb2ca164570d75`，主机 TRACE 回放为 `e5c82dd43bc3c81430748ba681dde2e7ff1636db1e7dfab04521e865caa84ccb`。未访问设备，未启动业务程序或调用 QIVW。跨仓结果需复核。

## 输入与复现

沿用 [source88 构建方法](R1-ZERO4-BUILD.md)。从 source88 重新按白名单复制到同级空目录 source108，排除压缩依赖与对象。复制前的源快照保留公共头同步结果与资源夹具，未使用原产品完整配置。source108 构建前未检出 .o、.d、jet、qivw.h 或 libmsc。四组头检查通过。task、iot、bridge、navigation 四个预编译库与 [R1 源码构建](R1-SOURCE-BUILD.md)的摘要一致。SDK include 与 sdk88 逐文件一致。

在 source108 运行原有 make all、pcr02_check_wakeup_link 和三个模块的独立链接。原有四个库及第三方依赖未从源码重建。无 Git 元数据，版本查询可能失败。把安装和独立重链结果放在隔离目录中。按[离线安装](R1-STAGE.md)准备 stage-r1-clean，用 [ARM 驱动](R1-ARM-EMU.md) 的 adapter 目标链接本次业务对象。map 校验在 source88 的命令参数上增加 `--pending-sdk --adapter "$DRIVER/adapter"`，source、sdk、回放路径及摘要均改用本次输入。检查重定位之外的代码，未验证运行时 GOT 目标。

## 构建核验

- 顶层 Makefile 没有 pcr02_check_wakeup_link 目标。使用 [离线安装](R1-STAGE.md) 的 pcr02 模块参数将末尾 module_install 换成该目标后通过。再执行三个模块各自的安装，不执行顶层安装。
- 首次独立重链使用通用工具链目录，三个文件各多 28 字节，map 审核拒绝。三份 .strtab 的字符串集合各有两个差异，分别为 crti.o 和 crtn.o 的路径。项目自带目录与通用目录的 gcc 和 g++ 各自 SHA256 相同。将第一次结果另存，改用项目 .toolchains/ssc305/bin 下的工具链执行相同链接，三个程序与 make all 结果分别逐字节相同。没有放宽校验。
- 核对 499 个依赖文件。主程序由 libai.a 的 wakeup_test 引用 SDK，另两个程序由 libapp.a 的 app_diag_ai_provider 引用。三程序、独立回放、业务驱动每个核对 9 个 SDK 成员，直接比较 24468 字节，排除 828 个重定位字节。驱动 SHA256 为 `376a486124b8876bcb5d02ed6765485739af5037a6f987fea1c9f2d0d8935790`。
- 业务程序通过模型、前端、K1 行及指定唤醒标记检查。在第二份安装副本清除 libnl-genl 和 libsqlite3 的旧搜索路径。三个程序的 strip 结果与安装文件一致，离线解析 128 个应用库及 8 个系统库，未检出外部搜索路径。库集合 SHA256 为 `0dd753f638b91717b2d8364116158317aa9aef5d651e7b0927386645d126fbea`。没有运行动态加载器或验证完整资源。

|程序|Build ID|安装文件 SHA256|
|---|---|---|
|prog_pcr02|b783b596fead601ba99521984c0cdaf0095c0ea9|c6ec95133cdb1ea8c09e062acafbffa01099d3cb272c96932b1fe3cdd0be02d2|
|prog_product_test|39669253bb0e139afdfef9de2680f2e1df73cf6b|78aa871535b1f86356219fc9178b026f0fe40097cb05fee0c29d29405033d4b7|
|prog_tool|89e4fb7b2eea0656312ffa9af231f67870531823|7c158c3b0a268d44311f60f1bdca4f9f14e3305c72de6602e0d426264cebbf4e|

## 模拟中断与恢复

在[业务回调验证](R1-PENDING-NATIVE.md)的 pending_native 命令末尾加入 `--strict`。保留即时基线 tail100 和相应旧驱动，候选使用 strict107、新业务驱动及 source108/stage-r1-clean/lib。所有块号从 0 起算。7 个原窗口与一个前补 10 ms 的 115 窗口都核对两版回调。下列四个位置分别验证关闭、场景变化、暂停恢复、开关、重启，检查回调块和词号、槽位、提示音计数及转发长度。

|窗口|切分字节|候选整段最后事件|关闭时的当前词|
|---|---:|---|---|
|115|128000|K2 / 109|丢弃待定 K1|
|115 前补 10 ms|140800|K2 / 110|丢弃待定 K1|
|231|113920|K1 / 95|丢弃待定 K1|
|602|138240|K1 / 107|保留已经交付的 K1|

平移后的 115 在第 131 和 146 帧出现两个“窝”。切分处 70400 点已覆盖帧 145 的依赖终点 70320，尚未到帧 146 的 70800。有限输入调用 finish 在块 109 释放 K1。模拟业务关闭未触发该 K1，场景变化后继续输入在块 110 正确交付 K2。暂停、开关或重启后没有复活旧事件。602 的即时事件在三种恢复序列中都只交付一次，再次输入新语音才再次触发。231 的整段错词依然存在。恢复用重放仍按 1920 点对齐，未覆盖所有相位或现场并发。

这些结果不证明目标设备性能、独立 QIVW 同源对照或产品资格。
