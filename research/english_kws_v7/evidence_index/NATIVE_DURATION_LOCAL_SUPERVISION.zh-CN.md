# V1305–V1306 生成器原生时标与轻量监督研究
基线研究提交 `a7eb5280bb188fcdfc5ebbdfe0a29153938acde0 `。真实改进是 Piper ONNX 原图不改变计算、导出已验证内部时长和统一坐标。参考 [Piper 原生 alignment 文档](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/ALIGNMENTS.md)、[LLM-Synth4KWS](https://arxiv.org/abs/2505.22995)、[TTS synthesized KWS](https://arxiv.org/abs/2407.18879)。不将论文结果直接当本项目验收。

## V1305 复现
原始固定权重SHA见聚合。使用 onnx 1.24.0、protobuf 7.37.1、ml_dtypes 0.7.0；Piper现有图中的唯一 Ceil 产出由 CumSum 与 ReduceSum 消费，添加为显式 float 输出，不修改计算节点、原模型文件不变。无随机尺度基线/导出六个实际合成 waveform parity 0；不能推断随机合成逐样本相等。Little原生 audio/durations；严格验证id数量、时长总和乘hop等于原始音频样本，按重采样比映射最近样本边界（末尾ceil/round或差≤1）。Piper代号区间含字符后的pad，不含之前stress，可能有过渡与非因果vocoder/resampler扩散，所以是生成器支撑区间而非真实声学边界。

12常用最小词对分为dev/confirm各6，R/M、V/B、S/Z各2；每词两Piper ID与一Little ID各正常/慢速，144条共156.77秒，全部唯一。声源split在此试验内独立，历史语料没有全量排除；R/M与V/B只词首，S/Z词首/尾，carrier随family固定。对同一实际PCM短句接收完毕后加至少160ms并按320ms release对齐，ZIPA与TIMIT各144真实自由贪心路径。关键音素在所有最小编辑路径唯一同向匹配且有局部两侧支持，距离原生区间及另一观察器≤60ms。缺失单列，不用forced path。资格121/144，双声源角色完整family/rate 13/24。不是实时音素定位，更不是人类真值。5个单元测试通过，独立代码审查完成。

## V1306 复现
对144源PCM渲染窗分别生成5/10/20/0dB各3独立着色噪声（合计1728）；生成器mark中心7帧与最近非重叠同长词内控制（在整个render内，允许落到carrier）。40维对数Mel减去单帧频带均值，来自DEV全体两窗口的统一固定mean/std。3个7075参数同初始化局部CNN；真标签6类分成3 contrast二元输出，DEV全部标记、DEV资格标记、同资格相邻窗，256步各24样本独立按6类平衡，完整confirm72未参与训练。阈值零固定；同一模型同时用真mark和邻窗重放，记录全confirm和资格子集、每声源、每family和每SNR。三候选模型及配套权重SHA留在私有证据，代码单元测试2个。

5dB全部confirm mark-all、mark-qualified、neighbor-qualified自窗 63.4%、63.4%、52.3%；qualified 10dB 67.1% vs neighbor 49.5%。V/B 5dB约48.6%未突破，S/Z 75%，R/M 66.7%。同源速度和噪声重复不是独立样本，6个确认词族极小，不报统计显著性。原生+独立局部时标显著提升语料诊断可用率；局部监督有部分收益，但oracle时标不等于运行时能力，各词/背景连续FAR、FRR、双词系统和SSC305均未验收，不晋升。

公开复用模块和测试分开在 `joint_capture/native_duration/` 及 `joint_capture/local_supervision/`。原始PCM、路径、时标、训练特征、权重及可执行脚本仅在所有者私有归档，不发布原始语料。
