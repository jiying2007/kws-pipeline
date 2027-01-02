# V1366 归一化证据与声学门控

**三臂已完成真实训练及独立流验证；均不晋升。**

冻结 V1365 dense/margin_event 在全部 2292 TRAIN views 同一 PCM、同 sibling 与每 role 最多8 固定名义词路径缺席项，每 checkpoint 四种 shadows 合计 16982880 cells，本次 v2 总 33965760 个端点分数；第一次数值极端差 .001520，v2 相对 logsumexp correction 后实际 zero residual max=0，factor blank max=0、+1 common shift 最大浮点差 0.000228405、概率和最大误差 7.7486e-07。margin_event white5 1146 views at 0，trunk 8/0/0、raw 505/103/40、joint 8/0/0、factor 8/0/0 (正/sibling/absent clip hits)。已知外部 padding 标注的 blank 概率 trunk/factor .96034，joint .84124；raw 不具归一概率。clean 正命中 raw795/1146 vs joint/factor72，显示共模不是身份。不是独立语料或自然FAR。

固定V1362 dense192 8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b，V1364同schedule 09894cfb710f4f194872a3f8df0162a7563389807b7762cb5cd9838b5bcca916、同初始SHA 7b9de477ad2305b9f9ab1c7dd308a96fc1e3860dde1a3fa40cfefa2eaf8a1f3e 零残差，三臂同25935参数、192updates/2304实例/243760有效帧、10072 supported segments/2304 critical each；总576updates/6912实例，95610822 exact hard screen cells，13824 hard absent positive 6912/negative30486 episodes。实际权重 raw fb70ae6b441d04b093343845e613e6c0ce62062913f0051a05ff158554139c3b, joint 3bfeef0b65656fa9968d2db0edb8e1123e967cac82a9b3bd0527c36870e6abcb, factor 8dd313727576ba4cef1821a67bd01ed1c50c84e0829bb41a1ace53e84f3fe25d。目标函数同 CE+BCE+local+actual hard2 event；动态选负不同。脚本证实初始控制逐位等价；原冻结基线非零残差，仅外部参照。

|固定logit|冻结基线|raw|joint|factor|
|---|---:|---:|---:|---:|
|-1.0|56/152|94/426|6/2|4/3|
|0.0|20/29|38/47|0/0|0/0|
|0.5|8/12|20/12|0/0|0/0|
|1.0|3/4|6/7|0/0|0/0|
|1.5|1/2|0/1|0/0|0/0|
|2.0|0/0|0/0|0/0|0/0|

全新12 families/24 words/path/192orig/384views，Piper669/670, KittenOtis/Eleanor，name/again + spell/plainly。Piper 每条件4未配准保留；完整词路径/PCM/训练声线隔离。TDT实际384次，Piper59→24/96 Kitten77→32/96，非真值。四臂1536 body+64连续流/每臂733.499s 192 intents。固定门结果（各门正/误）： -1.0 baseline 56/152,raw 94/426,joint 6/2,factor 4/3；0.0 baseline 20/29,raw 38/47,joint 0/0,factor 0/0；0.5 baseline 8/12,raw 20/12,joint 0/0,factor 0/0；1.0 baseline 3/4,raw 6/7,joint 0/0,factor 0/0；1.5 baseline 1/2,raw 0/1,joint 0/0,factor 0/0；2.0 baseline 0/0,raw 0/0,joint 0/0,factor 0/0。joint/factor 0门0/0，-1门6/2与4/3，raw -1门94/426、0门38/47。无可晋升模型。

阈值无关 nominal-end expected versus max same-board competitor AUC：噪Piper baseline/raw/joint/factor .343/.438/.382/.432；Kitten .300/.449/.407/.429，均<.5。配对正确Piper31/39/34/37 of96，Kitten28/38/39/37 of96。归一化结果不只是固定门数值差异，开放身份分数仍不分离；严格局部证据Piper白噪13/19/0/0 of92，Kitten19/23/1/2 of96。gate漂移仍由训练 trunk 发生：Kitten噪外padding原trunk .97216→factor .91062，Piper .99061→.96396；factor自身不动其 trunk blank。joint 新训练输出Kitten .93820, Piper .97965。外padding proxy不等于自然speech calibration。

6 focused tests，64实际流、384门回调、3520704 frame×query 分数 Python/C零误、64 prefix零误；C state25,976bytes，x86 O2 native 20s 12-query decoder ms/s {'baseline': 0.2864, 'raw': 0.2147, 'joint': 0.2035, 'factor': 0.1977}，不同主机负载不可当速率晋升；没有全C encoder/ARM/SSC305。保留原V3与纯合成隔离。

下一步：拒绝把归一化本身作为模型升级；不继续重复调固定 logit 门或相同 frame margin。下一代优先从帧最大置信度转向完整物理 segment/词身份：在相同可行边界和时长内训练显式 phonetic filler/absent 假设竞争、最小对完整序列对比，检验严格配对和阈值无关排名；负例由完整音素路径与同波形介入支持，而不把未完成自身当负。先核对历史 V1338–V1357 同窗竞争失败，避免重复，必要时换 segment encoder 而不是另一个同型 DP。冻结新独立合成板，产品/真机验收暂缓。

复现见 PROTOCOL.zh-CN.md；rank_audit.py 排名诊断与 gate_drift.py 门控审计也已实际运行。
