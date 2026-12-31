# V3 评分器前置合同（程序 fixture，不是候选验收）

V3 #981 已合并；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6，merge a2e12f2020c00c6679020b11d2b817bf9130169e。研究阶段独立 pin f944f2b44b3043c4ad1b20dac6101536cb0ce47b。后续不要从 staging 的旧说明推断当前验收口径，不合并或 rebase 两条分支。pins.json 固定 main 40 个实际读出的文件（Git blob SHA-1+本地SHA-256）；这是独立文件投影，不是完整 checkout。V3 industry_metrics.py blob 3ff786fb1de1b1be643066fe80ff51a76735ecac；device measure_trial 所在 score_device_callbacks.py blob c9384b3acfa50cd904e685bd728a763575d4dbe3。

实际本地测试：
- 固定 main V3 原 fixture 16/16 通过。
- 固定 main device callbacks 原 fixture 10/11通过（含实际本机C编译和原协议绑定验证），1项 CMake/C++ SDK relocation因缺工具跳过；不表示实机测量。
- 新 4 fixture 普通/-O/-OO 全通过：两个lane各回调1、实际系统只回调1；不将lane相加作为系统。两个真实不同ID同样本坐标时，当前 sample schema严格拒绝，不能折叠；两次同一纳秒但序列不同的device fixture 保留2次、重复记1次。
- -90/+10ms 两次有效回调例，V3 sample reader匹配最早 −90ms，额外事件1；device reader最近+10ms，重复1。20个延迟的分位 helper 例（19个490ms/1个700ms），V3 nearest rank=490ms、room 部分采用的 linear rank=500.5ms。20个例不是room全32 trial的验收。
- 真正的输出必须绑定独立候选pack、working point、校准锁定、评审/corpus/实际arbitration日志；此次全部人工程序fixture，不存在实际候选或产品验收。

复现：从 pins.json 中 main SHA 精确取得各文件放到本脚本的 pinned_main/ 下对应路径；不使用 staging 代码替代。运行 python pinned_main/tests/test_english_kws_v7_industry_metrics.py、python pinned_main/tests/test_english_kws_v7_device_callbacks.py（需 C compiler，若要完整 relocation 需完整 main 源码/CMake/C++），再 python preflight.py、python -O preflight.py、python -OO preflight.py。本脚本读文件前验证每个 blob 与 SHA-256，不下载或修改主线。下次真实 CAL/LOCKED replay 先保存两 SHA 和明确区分采样坐标、单调时钟纳秒、实际 callback sequence/ID；无有效 raw identity 不能补造。V3门槛、合成范围、产品延期和两个唤醒词保持不变。
