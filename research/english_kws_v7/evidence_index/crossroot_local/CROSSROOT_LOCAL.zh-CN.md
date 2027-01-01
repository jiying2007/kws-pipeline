# V1340 跨生成根因果音素监督及开放扫测
Base staging `4f328364e55345326504444593c5147c334e8819`；main `6d61f15b1b9898f27c29a2e86303d8f8624db8a6`。不训练目标词或人声，非商业纯合成研究；产品/SSC305验收暂缓。参考 [合成语音音素时长差异研究](https://arxiv.org/abs/2310.08132) 与 [Discriminative Keyword Spotting](https://research.google/pubs/discriminative-keyword-spotting/)；不将合成对齐视为独立真值，不复刻论文训练。

## 数据和监督合同
- 复用四个历史普通词板，296 matched 文本/词族/角色/载句/后词配置，每配置有一 Kitten 与一 Piper 源。训练两根共592原始渲染、1776 clean/white5/white10视图，Piper129597、Kitten193878帧。原始缓存SHA与PCM验明。
- Piper 对实际 native 符号、BOS/PAD、每符号 token ID 和时长校验，不以请求拼写直接当音素。显式IPA别名只接受唯一整词完全消耗，无编辑；不匹配整词全部遮罩，不用作背景负例。训练1186/1208词、3910/4012音素映射，282/296词体；测试236/240词、800/816音素、48/48词体映射；Kitten全部 native groups。映射仅名义合同，非声学标准答案。
- CHECK新96原始渲染（6普通扩展词族×2角色×2后词onset×2载句×2根）、192 clean/white5条件，独立于本实验训练body名、PCM和声线（Piper623、Kitten Eleanor；历史用过根及声线，不声称新独立TTS根）。Piper标记/原图48/48 max float error=0。噪声同pair seed、各波形重新按RMS定标，根间波形长度不同，不宣称逐点等效干扰。
- 未分配 native 标记（含 stress、PAD、空格等）为 OTHER，而非严格声学静音。名义词体 clean 中 Piper 165/848、Kitten218/1049帧标为OTHER；训练Piper1075/5309 OTHER并280掩码，Kitten1540/6149 OTHER，说明剩余标签偏差不可忽略。

## 四臂实训与V1339对照
同14,488参数、40维因果fbank、40ms标签延迟、同384步和每步12条的 matched pair/condition schedule。Kitten-only、Piper-only、mixed各交叉熵40ms软标签；mixed_cross额外0.15×两根每类归一化embedding中心对称交叉熵，仅两根至少4帧当量的phone参与，OTHER排除；模型推理结构相同。每臂4608实例，mixed两根各2304；总1536 updates、18432实例。每臂独立训练集归一化；源长度/映射质量不同，单根与混根信息量不完全等价，无因果过度外推。对比V1339冻结soft模型（训练预算不同，非公平臂）。

|模型|Piper clean / white5 标记正确率|Kitten clean / white5 标记正确率|绝对完整门正确事件（192行）|
|---|---:|---:|---:|
|V1339 soft|10.1% / 6.4%|27.7% / 18.3%|0|
|Kitten-only|13.8% / 9.3%|31.1% / 20.6%|0|
|Piper-only|33.8% / 22.9%|12.6% / 9.4%|0|
|mixed|33.0% / 22.3%|26.7% / 20.1%|0|
|mixed_cross|31.6% / 21.6%|27.8% / 21.0%|0|

每根每条件48行；Piper3590、Kitten3789名义phone帧。混根显著缩小源迁移损失，却没有达到整词绝对事件能力；对比mixed，跨根中心正则仅小幅改善Kitten且损害Piper。所有五臂真实16前缀各误差0。全12查询、固定480ms因果尾窗、40ms步，无nomination、门阈值0不按CHECK拟合。仅平均绝对门Kitten-only出现3个严格end→end+500ms命中、伴4个其它错误；其余臂0。严格最弱绝对完整门所有候选0。相对最强其他类别门是仅诊断（不是open posterior）：mixed 7/192严格召回、27错误；mixed_cross 4/192、23错误。零召回和低错误不能宣称晋升。

## 复现
恢复历史普通语音缓存、V1310 Kitten pinned assets、V1317 Piper graph/config及native mark graph、V1339 baseline、V1338 ordered算法和V1337因果features。以原档案目录 `v1340_crossroot_local` 运行 `PYTHONPATH=deps python v1340_crossroot_local/data.py`，随后train.py、eval.py、coverage.py、stream.py、resource.py；test_marks.py、test_model.py、test_stream.py普通/-O/-OO。公开聚合/源码/哈希，不公开逐条素材、权重和后验。未晋升，完整词边界仍未解决。

## 连续回放与资源
两混根模型各实际连续拼接4条48意图流（每根每条件一条），独立流长合计389.662秒，2模型共779.324秒、384意图。固定顺序seed，多句之间100ms零间隔（另有原clip padding），无模型复位，逐回调记录匹配且一对一，严格窗口不得重叠。最弱绝对门两臂0/192；相对门 mixed 8/192正确、27错误（8 sibling、19 other），mixed_cross 5/192正确、23错误（8 sibling、15 other）。人工合成拼接不是真实连续非意图FAR，也未做阈值校准。x86单线程Torch网络100帧80次中位0.839/0.853/0.770/0.894ms每音频秒；四模型均57,952B FP32参数，不含运行库/特征/解码、非C11或A32。7项测试普通/-O/-OO通过；连续测试首轮因同名eval模块导入错误修正后通过，未重跑训练。所有候选拒绝晋升。下一步不再追加同种帧分类训练，优先消除native对齐OTHER污染、使用独立声学teacher对齐支持和可辨别的多音素序列训练目标与明示词界，对新独立词板开放验证。
