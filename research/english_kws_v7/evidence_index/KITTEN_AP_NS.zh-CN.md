# V1312：实际 Audio Pipeline 前处理固定时钟对照
基线 KWS adafb00840f32fd40fcb29b83f0399a827bf7914。Audio Pipeline main 4ca33ee5f1b688b0567f3141c398945aea106df7，原有 ASSISTANT 16k 单麦 `ns-isolated`（NS+VAD，无 BF/AEC/RES/AGC）；真实C CLI，不改DSP源码。128次实际回放255.36秒；每条64干净、64标称5dB固定既有rep0，原音因果延迟160采样、NS、等权PCM混合均固定接收时钟，不添加未来音频。8个带后缀扰动的真实CLI前缀（24回放）逐位相同。10ms为逐帧接口声明+WOLA源实现，独立unity-floor双冲激时移160 sampling、最大0 LSB；不是测得SSC305硬件延迟。观察器锚减160采样，原音对照重新推理，不能复用未延迟后验。固定学生128原音特征同V1310逐位一致，1152评分。音频增益与原噪声SHA重新核验，噪声SDR以原始清洁stem的同量化增益为参照，该SDR为固定参考能量/平方误差比而非SI-SDR，干净延迟raw零误差时高dB由数值floor形成，不能解释为实测指标；不能等同独立语音真值。绝不调阈值。
 
全64同一原始物理时钟延迟raw/NS/50% blend，干净双观察器资格 46/44/46/64，噪声 5/9/9/64；完整角色对干净 19/17/19/32、噪声 1/1/1/32；确认组双观察器干净 23/22/24/32、噪声 1/2/2/32；固定三根学生确认干净 24/23/25/32，噪声 15/15/15/32。原V1311未延迟资格42/7，此次重推迟raw46/5，意味着教师帧定位敏感；只比较同延迟三臂。噪声body固定参考SDR中位5.00/7.35/6.33dB，slot 10.02/11.16/10.67dB；确认噪声完整对三路0/16，固定学生不改善。无目标词事件或端侧真机验收。

资源冒烟：x86 host 127.68s连续拼接，wall 0.4369s，child CPU 0.4363s，RSS 34112KiB（含可能fork继承页，不是DSP独占RAM）；与实际质量试验独立，不能推断ARM性能。现有56 profile验证通过，新增3测试三模式，独立原生子智能体代码审查。完整PCM、后验、固定评分、实际脚本和日志保存于私有科研存档；公开保留复用函数、自动测试、聚合指标和不可变基线。
 
研究参考：[Does Single-channel Speech Enhancement Improve Keyword Spotting Accuracy?](https://arxiv.org/abs/2309.16060)（原音注入）、[How Bad Are Artifacts?](https://arxiv.org/abs/2201.06685)（处理伪影）、[Hotword Cleaner](https://research.google/pubs/hotword-cleaner-dual-microphone-adaptive-noise-cancellation-with-deferred-filter-coefficients-for-robust-keyword-spotting/)（双麦动态滤波）。本实验不证明任何双麦空间增益，未满足事件或真实产品门槛，保留研究证据，不晋升。
