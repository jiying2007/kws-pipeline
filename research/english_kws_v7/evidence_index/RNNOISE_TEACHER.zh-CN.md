# V1267：官方 RNNoise 0.2 真神经增强与 C11 时钟

研究-only，纯合成普通词族。官方 [RNNoise v0.2](https://github.com/xiph/rnnoise/releases/tag/v0.2) 2,294,308 bytes；[Buildroot SHA](https://lists.buildroot.org/pipermail/buildroot/2025-February/773340.html) 匹配。模型内置发布包，不推断额外商业授权。实际 C 编译、15 Python测试、C11 -O0/-O2 guard。

24条真实普通信号验证对齐lag0，因果16/48 FIR+RN物理最小340样本（21.25ms），可用340–499样本。24真实噪声clip的 C11 比较6610帧，最大1.819e-11，int16 0 LSB；state33376 B、主机22.58 ms/audio-s，非ARM或SSC305。

## 双板10dB 原冻结阈值结果
Qualified分母 exposed A12/B8、fresh A10/B8；0/160两采样点非连续自然FAR。原音、仅因果转换、RN全量及50%注入、WOLA上一轮、干净oracle均同物理可用时间。

|Board|Arm|Lane|qualified 0/160|two-open|dual observer|false 0/160|median SNR dB|
|---|---|---|---|---|---|---|---|
|exposed|raw|A|9/8|8|3|0/0|10.00|
|exposed|raw|B|3/3|1|0|1/0|10.00|
|exposed|fir|A|9/8|8|NA|0/0|10.05|
|exposed|fir|B|3/3|1|NA|1/0|10.05|
|exposed|rn_full|A|8/9|5|6|2/0|12.46|
|exposed|rn_full|B|2/2|2|1|0/0|12.76|
|exposed|rn_inject|A|9/9|8|5|0/0|12.63|
|exposed|rn_inject|B|3/3|3|1|0/0|12.58|
|exposed|wola_inject|A|9/8|8|5|0/0|11.25|
|exposed|wola_inject|B|4/4|2|1|1/0|11.16|
|exposed|clean_oracle|A|12/12|12|10|0/0|truth reference|
|exposed|clean_oracle|B|7/8|7|7|0/0|truth reference|
|fresh|raw|A|8/8|8|5|0/0|10.00|
|fresh|raw|B|1/1|1|0|1/1|10.00|
|fresh|fir|A|8/8|8|NA|0/0|10.01|
|fresh|fir|B|1/1|1|NA|1/1|10.04|
|fresh|rn_full|A|9/8|8|7|0/0|14.12|
|fresh|rn_full|B|2/2|2|0|0/0|14.09|
|fresh|rn_inject|A|8/8|8|5|0/0|13.55|
|fresh|rn_inject|B|2/1|1|2|0/1|13.51|
|fresh|wola_inject|A|8/8|8|5|0/0|11.45|
|fresh|wola_inject|B|1/1|1|0|1/1|11.44|
|fresh|clean_oracle|A|10/10|10|10|0/0|truth reference|
|fresh|clean_oracle|B|7/7|7|7|0/0|truth reference|

3456老师/观察器前向，174492RN帧（另有probe/parity），205056精确路径，0训练。详见[聚合](rnnoise-teacher-aggregate.json)、[Python](rnnoise_causal.py)、[C11](rnnoise_stream.c)、[系数](fir_coefficients.h)、[Python测试](test_rnnoise_causal.py)、[C11 guard](test_rnnoise_stream.c)。不以SNR作为晋升门槛。

## 决策
旧板RN全增强损害A（two-open 8→5/12，误触0→2）；RN注入B 3/8优于WOLA2/8且错误下降，但新板B RN注入1/8与WOLA相同，只有全增强2/8；新板SNR +4.1dB仍远低于干净oracle B7/8。全增强不作为通用替换，保留RN注入互补控制。停止通用SE参数网格，下一代直接针对噪声完整词身份训练/资格化老师，而非SNR优化或反复扩大轻量学生。
