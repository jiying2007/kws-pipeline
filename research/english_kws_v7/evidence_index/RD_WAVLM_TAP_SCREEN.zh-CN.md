# V1263 RD WavLM 新底座筛查

实际下载 [RobustDistiller RD WavLM](https://huggingface.co/Hguimaraes/rd_wavlm/tree/360b70d642b39632a7d31da1593a8bead06605e5)（CC BY-SA 4.0），108,144,824字节权重，SHA256 05a1158813651ad8205e8411358e6c9380b8ff004e2784185808d59d9f7dde65。作者代码及配置逐Git blob校验、本地严格safetensors state加载、无远程自动执行，兼容环境仅为Config大小写别名。27,034,752参数、2学生层，明确raw student2和预测teacher12投影，不混淆最后返回值。

实际独立一条PCM前缀49行：重复推理完全一致；加零pad并传有效长度 raw2最大差0.3549、teacher12 0.2069，混长batch同量级；同PCM延续真实suffix raw2 1.0457、teacher12 1.0843，conv特征本身也受长前缀变化影响。400样本名义卷积支持/320步长不代表时域全局支持。禁止以padding或未来输出替代物理可见prefix。15项几何与缓存测试通过。

## 匹配容量筛查

同一288普通TRAIN PCM clean/noisy、576 actual RD单样本前向获取双tap。RD各自TRAIN-only PCA压到256、stage1原256维；相同GRU容量、A/B独立初始、同日程、qualified CTC与whole-path margin。六路初步各256更新，TRAIN损失仍高，未看hold即统一重启AdamW续256步；总3072更新73728 presentations、初始及续训12个权重保留。训练尾部CTC stage1 A/B .587/.602, raw2 1.430/1.525, teacher12 1.198/1.401。固定有限训练预算/PCA可能限制RD，并非全维或充分拟合的底座上限。

416 matched-crop各2编码器前向，V1260原noisy CAL所有负例拟合门槛并取stage/原stage保守上界；V1262已暴露96普通crop，10/20dB 192输入与原实验逐SHA一致。新模型的B条件支持9个，先看正胜foil有限对比，后看绝对门槛。

| 表示 | clean A/B命中 | 10dB A/B命中 | 20dB A/B命中 | 20dB A/B误触 | 20dB B有限条件对比 |
|---|---:|---:|---:|---:|---:|
| stage1 | 8/9 | 6/4 | 8/8 | 0/1 | 7/9 |
| RD raw2 | 0/2 | 0/1 | 0/2 | 0/0 | 4/9 |
| RD proj teacher12 | 1/3 | 1/2 | 1/3 | 0/0 | 4/9 |

每路12意图。teacher12在10dB B成对特征cosine中位0.790高于stage1 0.628，但正确路径对比更差，不能拿不变量代理证明KWS。新RD两个tap没有声学准入：即使不降门槛，其低召回的零误触无实际价值。评估单例RD平均76.38ms、stage图19.04ms（host并行环境，不是SSC305）。总3909模型前向（含5个前缀诊断、576 TRAIN、832 eval编码及2496读出），115584精确CTC路径。暂不下载更大Base+或做边缘压缩；如重试RD需独立全维低秩可学习投影与对齐后充分训练，先通过新独立声源同cue范围的完整B路径与开放拒绝。当前没有目标语音训练、真实验收、自然FA/h，模型未晋升。
