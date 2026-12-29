# V1259 跨仓 NS 波形干预与冻结 KWS

使用 [Audio Pipeline pinned NS API](https://github.com/jiying2007/audio-pipeline/blob/2d93c9ddf74355c7e5ac0bc18c9a6fe3ae53cbd3/include/audio_pipeline/audio_modules.h#L190-L214) 和[同一源码](https://github.com/jiying2007/audio-pipeline/blob/2d93c9ddf74355c7e5ac0bc18c9a6fe3ae53cbd3/src/enhance/ap_ns.c#L32-L51)。云电脑缺 CMake，手工以同源算法编译 NS-only 共享库，原 ASSISTANT floor 0.18、EMA、FULL；关闭频域RES、预测回声、远端与双讲。无 Audio Pipeline 修改或主线合并。

真实unity marker测得 160 样本延迟、宽带unity最大误差2.98e-8，分块和未来suffix改动的输出前缀最大差0；状态6428B。物理cut与延迟旁路严格匹配，每次实际可用时钟为 ceil((cut+160)/160)*160，附加160–319 samples（10–19.94ms，不含模型及I/O）。原 V1258 旁路所有分数完全复现。12 聚焦测试通过。64条noisy按已固定种子精确重构且逐条SHA匹配；删除已知注入噪声取得同增益/反射/间隔的clean twin；另保留64条原quiet。三板192物理流，非新独立语料。固定独立V1244 C96、原Log-Mel、普通词查询和原已冻结V1258 CAL门槛，无候选校准，无训练。

| CHECK 每路16意图 | 噪声 A/B 命中 | 噪声 A/B 误触 | 原静音 A/B 命中 | 原静音 A/B 误触 | 同源干净 A/B 命中 | 同源干净 A/B 误触 |
|---|---:|---:|---:|---:|---:|---:|
| 延迟旁路 | 0/1 | 0/6 | 13/13 | 5/3 | 11/9 | 4/6 |
| NS-only | 4/1 | 0/10 | 11/8 | 4/2 | 9/4 | 9/1 |
| 固定50/50 | 3/1 | 0/4 | 12/13 | 5/2 | 11/8 | 2/4 |
| 固定CAL RMS增益 | 0/1 | 0/6 | 13/13 | 5/3 | 11/9 | 4/6 |

混合在噪声A救3不丢，B命中无改善但误触6→4；静音A丢1，同源干净B救1丢2，因而不能作为双路干净保留的联合改善。音频信号级（不是MOS）匹配echo-clean SDR中位数12.302dB→13.923dB(NS)/13.584dB(mix)，预热噪声-2.915/-1.421dB，干净语音RMS变化-0.367/-0.192dB。没有音素时间标注，不把尾部RMS代理当弱音素真值。实际6144次模型前向、172032精确CTC路径。

结论：波形降噪可部分改善A声学，但B仍失败，且存在干净代价。保存NS-only延迟/分块契约与结果，不晋升任何方案，不继续针对已暴露板穷举混合比例或floor；下一代重点噪声鲁棒预训练声学表示/蒸馏，先独立声学cut验证。无真实产品、自然FAR及SSC305实测。
