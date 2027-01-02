# V1364 TRAIN 语料准入与采样均衡
**已完成真实渲染、独立观察器推理和新固定训练调度；尚未训练新模型。** 权重训练预算不等于独立覆盖。V1362 新交叉语料虽只占全部独立pair的6.56%，却占抽样33.33%；半数Piper未合格使剩余样本每对被抽64次，而Kitten每对32次。此为可验证偏置，不是失败的因果解释。

|历史TRAIN|渲染对|native准入|事后native+clean|原抽样|
|---|---:|---:|---:|---:|
|Piper|24|12|4|768|
|Kitten|24|24|15|768|

历史原准入未用TDT；回读192实际识别仅事后诊断，不撤销或重写标签。

## 新语料
两批18个新普通词对，完全交叉声线、载句和引擎，共288实际原始音频、576个clean/5dB条件、144对。事前Piper严格G2P字典对齐，事后实际native全部通过，非音频标记伪造；两批合计41次词预检。独立TDT768次实际推理(历史192+新576)。

|新TRAIN|对数|native|native+clean双方|同clean/噪双方|
|---|---:|---:|---:|---:|
|Piper|72|72|35|5|
|Kitten|72|72|53|21|

18个完整native块中3个完整clean观察器支持块（24对）；0个完整clean+5dB块。首次12词对仅1块，补充6较常用词对增加2块。严格块仍未覆盖全部位置/长度层，不放宽门，不把ASR当发音真值，失败语料保留但不进入严格新池。

## 新固定调度
573不同pair(513旧普通、36历史native、24新整块)，每根每步3对。192步1152对抽样，根内先完整打乱无重复一轮再继续，Piper 249 unique 每对2–3次，Kitten324每对1–2次。严格新48/1152≈4.17%，不是过去的固定1/3 quota。已跑PCM/噪声hash、词路径隔离、严格准入、调度契约。未来dense与margin共用该池和调度；当前未训练，性能变化未知。

复现：PROTOCOL.zh-CN.md，select_check.py、select_replenish.py，render_check.py piper/kitten train/train2，prepare_check.py train/train2，observer.py old/new/replenish，audit.py、verify.py。聚合指标含根、声线、载句、对比及完整块。私有PCM、逐行观察器、调度与失败样本不公开。
