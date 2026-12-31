# V1320：跨引擎整体声学证据及遮蔽对照

Base `9ff5e6c9a38d71053ff02f797531ec79bcccdeaf`，纯合成普通词诊断，不训练实际唤醒词，不进行产品验收。本轮原生独立代码审查完成。

参照 [Whisper 原论文](https://proceedings.mlr.press/v202/radford23a.html) 的转录条件解码机制和 [NVIDIA Parakeet TDT v2 model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) 的词汇先验/时标说明，不能将两个ASR同意文本视为人工声学真值。TDT 使用 [Sherpa-ONNX INT8 导出](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8)，只用于研究观察，不用于嵌入式推理。

新六普通词族相对最近三板新，两根Piper现行文本API与Kitten native phoneme（入口也有差异），各两声线、两角色、两载句，共96 unique原始PCM、192原始条件、88遮蔽条件（280实际PCM）。48配对中预选12，11满足等长sham，Piper rash/mash一对几何不足保留全部原始条件，不按观察器筛除。相同pair时钟、共同噪声和gain，无未来PCM引入；名义body实际被置零，共同noise残差最大1 LSB，联合原始5dB参考（角色个体SNR变化）。40ms guard、10ms渐变、同长度此前carrier sham，遮蔽后词出现是残余association而不是命中；sham可破坏严格载句，主对比使用自由词和近似定位。等时长不等能量，侧翼和协同发音可能泄漏，结果仅机制性。

## 未过滤原始音频
|根/条件|W2V唯一body|Whisper唯一body|双ASR唯一body|双ASR+W2V近似定位|完整定位pair|
|---|---:|---:|---:|---:|---:|
|all/clean|58/96|66/96|53/96|53/96|21/48|
|all/5dB|14/96|45/96|13/96|13/96|1/48|
|kitten/clean|29/48|34/48|26/48|26/48|11/24|
|kitten/5dB|10/48|29/48|10/48|10/48|1/24|
|piper/clean|29/48|32/48|27/48|27/48|10/24|
|piper/5dB|4/48|16/48|3/48|3/48|0/24|

## 同几何遮蔽子集
|根/条件|原始双ASR定位|sham双ASR定位|body absent任一词/foil输出|遮蔽特异proxy|
|---|---:|---:|---:|---:|
|all/clean|11/22|8/22|0/22|7/22|
|all/5dB|2/22|1/22|0/22|0/22|
|kitten/clean|5/12|4/12|0/12|3/12|
|kitten/5dB|1/12|0/12|0/12|0/12|
|piper/clean|6/10|4/10|0/10|4/10|
|piper/5dB|1/10|1/10|0/10|0/10|

遮蔽特异proxy要求原始/sham两个ASR唯一body且W2V自由近似定位，body去除后两个ASR均不输出预期或foil；仍非人工发音真值。TIMIT在预选24原始两条件及22×2清洁被遮蔽条件上观察；弱/不支持项留在分母。

## 更强词级观察器
- all|clean|original: 自由唯一body 20/24，严格body 20/24，完整pair 8/12；被遮蔽组为残余association。
- all|clean|body_absent: 自由唯一body 0/22，严格body 0/22，完整pair 0/11；被遮蔽组为残余association。
- all|clean|carrier_sham: 自由唯一body 16/22，严格body 0/22，完整pair 5/11；被遮蔽组为残余association。
- all|5dB|original: 自由唯一body 16/24，严格body 16/24，完整pair 6/12；被遮蔽组为残余association。
- all|5dB|body_absent: 自由唯一body 0/22，严格body 0/22，完整pair 0/11；被遮蔽组为残余association。
- all|5dB|carrier_sham: 自由唯一body 9/22，严格body 0/22，完整pair 1/11；被遮蔽组为残余association。

合计 788 实际观察器推理；九项自动测试三模式。原始合成、条件PCM、posterior/自由token及完整验证结果保存。无训练、无硬件/实时性能声明、无模型晋升。

## 复现及下一步
恢复 V1317 Piper/Kitten 固定原始权重与标记图、V1319 两 ASR 官方权重、V1317 TIMIT官方权重，根据本阶段归档的模型meta、revision、SHA核验；Parakeet按 tdt_download.py 的固定 revision及三个ONNX SHA恢复，sherpa-onnx及core 1.13.8。运行 design.py；render.py piper / kitten；prepare.py；w2v.py、whisper.py、phone.py、tdt.py、tdt_noise.py；summarize.py，tdt_aggregate.py、tdt_grounding.py；测试 test_grounded.py。可直接使用已校验原始/条件PCM避免重新生成。仍维持V3门禁；原始和遮蔽分母严格区分。

## 强教师定位及下一代决策

Parakeet TDT 真实执行136条固定输入（92条原预选子集 + 44条预登记噪声遮蔽输入的暴露后补充，非按识别结果选择），保留原始自由tokens、timestamps、durations及可用log-prob。其强教师噪声识别显著高于本板旧观察器；在同24原始子集上，5dB自由正确词16/24，完整6/12对；不能将24样本与96全集直接比较。通过固定字词拼接与标记粗定位的token支持核验，详细按条件的强教师定位及遮蔽特异proxy见聚合。遮蔽特异proxy非因果声学真值，尤其需警惕大模型先验和长上下文。保留TDT为下一代上游教师候选，不部署其0.6B模型；使用新独立词族和连续噪声强化准入及独立定位，按两个角色平衡构建训练集合，不将未通过的CHECK项剔除。合成研究尚未完成，无模型晋升。
