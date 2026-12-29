# V1269：强教师输入端因果特征增强

参考 [SE 与 ASR 知识蒸馏](https://ieeexplore.ieee.org/abstract/document/10535505)、[ASR 对增强伪影的影响](https://ieeexplore.ieee.org/abstract/document/10447750)、[观测融合](https://ieeexplore.ieee.org/abstract/document/11667797)。研究目标不是提高代理识别数字，而是实际原始 ZIPA 的完整词身份与开放否定。

固定原始ZIPA、重构与代理CTC双学习因果前端，真实384代理+512前端更新，14336呈现。126512参数每前端；TRAIN内声明组hold122 paired inputs。clean/noisy raw fbank物理对应；代理非空白639/1603 vs blank7154/7289（直接梯度并非原模型）且代理CTC质量不能替代真实路径。12 focused tests，122 real prefix per arm保留反射安全帧，最大差4.76837158203125e-06。

两批独立新增普通音素干净观察器192条384前向，首批B资格2/12，补充B组14/24；不是产品验收。Piper317、Little6097，后者历史已用。冻结老CAL与候选更严格，真实完整教师5280前向/441984精确路径；exposed原始PCM与scores逐值0。exposed10 base A 7/12 false0 / B 0/6 false0 @0ms；exposed10 base A 8/12 false0 / B 0/6 false0 @160ms；exposed10 reconstruction A 5/12 false0 / B 0/6 false1 @0ms；exposed10 reconstruction A 5/12 false1 / B 0/6 false1 @160ms；exposed10 task A 4/12 false0 / B 0/6 false0 @0ms；exposed10 task A 5/12 false0 / B 0/6 false0 @160ms；exposed10 taskmix A 5/12 false0 / B 0/6 false1 @0ms；exposed10 taskmix A 6/12 false0 / B 0/6 false0 @160ms；fresh10 base A 4/10 false0 / B 0/2 false0 @0ms；fresh10 base A 4/10 false0 / B 0/2 false0 @160ms；fresh10 reconstruction A 3/10 false0 / B 0/2 false0 @0ms；fresh10 reconstruction A 3/10 false0 / B 0/2 false0 @160ms；fresh10 task A 3/10 false0 / B 0/2 false0 @0ms；fresh10 task A 3/10 false1 / B 0/2 false0 @160ms；fresh10 taskmix A 4/10 false0 / B 0/2 false0 @0ms；fresh10 taskmix A 3/10 false0 / B 0/2 false0 @160ms；B10 base B 2/14 false1 @0ms；B10 base B 2/14 false1 @160ms；B10 reconstruction B 0/14 false0 @0ms；B10 reconstruction B 0/14 false0 @160ms；B10 task B 0/14 false0 @0ms；B10 task B 0/14 false0 @160ms；B10 taskmix B 2/14 false0 @0ms；B10 taskmix B 2/14 false0 @160ms；fresh20 base A 9/10 false0 / B 0/2 false0 @0ms；fresh20 reconstruction A 6/10 false0 / B 0/2 false0 @0ms；fresh20 task A 7/10 false0 / B 0/2 false0 @0ms；fresh20 taskmix A 8/10 false0 / B 0/2 false0 @0ms；B20 base B 6/14 false4 @0ms；B20 reconstruction B 4/14 false2 @0ms；B20 task B 1/14 false1 @0ms；B20 taskmix B 7/14 false3 @0ms；freshclean base A 10/10 false0 / B 2/2 false0 @0ms；freshclean reconstruction A 10/10 false0 / B 1/2 false0 @0ms；freshclean task A 10/10 false0 / B 1/2 false0 @0ms；freshclean taskmix A 10/10 false0 / B 2/2 false0 @0ms；Bclean base B 11/14 false1 @0ms；Bclean reconstruction B 9/14 false2 @0ms；Bclean task B 8/14 false1 @0ms；Bclean taskmix B 11/14 false2 @0ms

## 双时点同查询开放拒绝

|Board|Arm|qualified stable+open|
|---|---|---|
|exposed10|base|A 7/12 / B 0/6|
|exposed10|reconstruction|A 3/12 / B 0/6|
|exposed10|task|A 4/12 / B 0/6|
|exposed10|taskmix|A 5/12 / B 0/6|
|fresh10|base|A 3/10 / B 0/2|
|fresh10|reconstruction|A 3/10 / B 0/2|
|fresh10|task|A 2/10 / B 0/2|
|fresh10|taskmix|A 3/10 / B 0/2|
|B10|base|B 2/14|
|B10|reconstruction|B 0/14|
|B10|task|B 0/14|
|B10|taskmix|B 2/14|
|B10_warm|reconstruction|B 0/14|
|B10_warm|task|B 0/14|

Warm真实320ms历史分帧拼接，current PCM/fbank逐值相同320；B warm reconstruction 0=0/14, false 1 160=0/14, false 0; task 0=0/14, false 0 160=0/14, false 0；诊断非真正流式API。TRAIN内独立组的代理与真图方向导数 {'all': {'count': 144, 'sign_agreement': 92, 'pearson': 0.1541187118097323, 'teacher_positive': 95, 'surrogate_positive': 109}, 'reconstruction': {'count': 36, 'sign_agreement': 20, 'pearson': -0.0482134042540116, 'teacher_positive': 20, 'surrogate_positive': 28}, 'task': {'count': 36, 'sign_agreement': 25, 'pearson': -0.014240655085609615, 'teacher_positive': 26, 'surrogate_positive': 33}, 'clean_oracle': {'count': 36, 'sign_agreement': 24, 'pearson': 0.4027091753253273, 'teacher_positive': 28, 'surrogate_positive': 30}, 'random_band': {'count': 36, 'sign_agreement': 23, 'pearson': 0.18110736458017793, 'teacher_positive': 21, 'surrogate_positive': 18}}；官方ZIPA PTH元数据与原图同revision，1.20GB，尚未下载/加载；下一步先验证PyTorch与ONNX输出约定及直接完整CTC梯度。聚合SHA 9b72facad75d74461d3649dfce83fc1da4185e73e6677da6b0100c94db3a83b5

没有真实唤醒词或SSC305验收；代理非空白能力需特别审计。

[聚合](teacher-input-aggregate.json)，[算法](input_adapter.py)，[测试](test_input_adapter.py)；完整冻结与权重见私有证据包。
