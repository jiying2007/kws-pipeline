# V1313：双麦冻结 ANC 与高频保护
KWS 基线 eba7b328d0fe0576e9913f0e9a6bb72f8dd44272，Audio Pipeline main 4ca33ee5f1b688b0567f3141c398945aea106df7。真实现有 BF-isolated C CLI，两个阶段共512调用，与精确平均最大1 LSB。新 C11 9tap差分ANC是 [Google Hotword Cleaner](https://storage.googleapis.com/gweb-research2023-media/pubtools/4873.pdf) 的有界启发，并非原STFT/FIFO算法复现。固定先验无目标语音前缀拟合，冻结后才应用；0.2s保护间隔、4采样共延迟，没有自动onset/VAD准入，因此不构成真实连续唤醒实现。同角理想传递函数不可辨识；方向、SIR和根关系完整正交。
 
16个普通合成clip、8对、256场景，固定本体、干扰前缀/正文同一声线和方向但不同话语段，配对同序列，按每条目标RMS精确标定SIR。中心化49tap仅用于离线声场构造（不是在线处理）；自由场、不含混响、硬件偏差或自然音源。主观察器8条普通 lexical clip、4对，所有16因素格128场景；其余只做信号物理分析。目标/干扰stem独立同系数应用，误差以原麦0同量化目标stem为参考，非SI-SDR。实际C fit相对NumPy最大 1.08e-15；同输入与共同延迟，5项focused tests普通/-O/-OO执行。Host C ABI apply 0.442 ms/s，fit 1.648ms，核心权重72B/normal equations720B（不是完整峰值内存/ARM测量）。
 
同角与反向的body改善相近，异角输出SIR可小幅提升但不能分离同角。解析目标4/6k约−7/−20dB；固定17tap 3.2k低通修正高频保护的延迟8采样，总12。高频保护降低整体目标误差，但关键slot SDR下降。属于事后有界灵敏度验证，未用观察数据选择系数，不能称独立确认或正式优化。
 
确认组等条件64/臂：raw/avg/half ANC 双观察器资格 8/15/16，完整对 4/7/6/32，固定三根学生 40/48/42/64。后置高频保护（事后诊断）同组 raw8/avg8/half8/highband 三根学生 40/48/42/40/64；384配对延迟控制评分误差≤0；未对高频分支执行教师推理，无事件结论。全128噪声视图 raw/avg/half ANC 三根学生96/99/91、完整对32/35/30；平均虽在确认40→48，但DEV56→51且旧均衡学生确认36→32，不证明稳定改进。保留作为低成本对照，不晋升。确认组双麦原音logit均值在三根学生仍40/64，另384次真实第二麦评分；不做阈值调整。
 
复现：编译 `cc -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC deferred.c -lm -o libdeferred.so` 及 highband.c 同方式；运行 `python -m unittest test_core test_highband`。C输出缓冲不能与输入指针别名。私有科研归档包含实际board、渲染/观察/固定学生脚本、后验、逐格metrics、候选源/编译SHA和实际日志。公开保留可复用C/Python代码与统一聚合，未更改生产仓库，未取得双唤醒词连续真实验收。
