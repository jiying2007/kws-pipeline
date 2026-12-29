# V1268：强 ZIPA 教师末层适配与互补噪声定位

参考 [ZIPA ACL2025](https://aclanthology.org/2025.acl-long.961/) 与 [CTC 序列级 distillation](https://www.isca-archive.org/interspeech_2018/huang18d_interspeech.html)。纯合成非商业，不训练目标，未达到产品门禁。

4次原始图/只读追加1024D末层输出实际逐值相同。288个普通TRAIN对，真实图前向，独立A/B、三种同日程36,832参数零初始残差，共6头1152更新、27648呈现。CTC正确完整路径与真实foil margin，clean同输入锚KL，seq变体只蒸馏clean teacher排名正确的类别内路径，不做跨噪声帧对齐。

## 新词族固定绝对门槛
A合格12，B合格6。old CAL和新候选CAL更严取最大。
|Arm|10dB qualified A/B 0ms|10dB false A/B|10dB B 160ms|20dB B|Clean B|
|---|---|---|---|---|---|
|base|7/0|0/0|0|0|3|
|logit hard|7/0|0/1|0|3|5|
|hidden hard|7/0|0/1|0|3|4|
|hidden seq|7/0|0/2|0|3|4|

20dB B 0→3/6、clean3→5/6是实际部分改进，但10dB所有候选0/6且产生误触，A两时点稳定7/12不改善。不晋升。

## 噪声位置互补诊断
48条新真实Little合成，原生duration与波形同一次生成；边界是生成器名义时长而非物理音素真值。按第一body phone±10ms预登记，等宽能量相近sham、真干净/全噪/只在对比区有噪/只在对比区外有噪，互补误差1.819e-12，保留47个sham。B的6个clean hit noisy miss，名义对比区去噪只恢复1、去区外恢复2、两者均未恢复3，160ms分别1、1、4。能量匹配sham未恢复且严格局部证据仅1/6；双clean观察器3个中各类1。A名义3个漏检全部清除区外噪声才恢复。局部不是通用解决方案，需同时保护前缀/词身/对比音素。

5558次模型/图前向和259352精确CTC查询（另144 TTS），9 focused测试。见[聚合](teacher-adaptation-aggregate.json)、[残差](teacher_residual.py)、[训练](teacher_adaptation_train.py)、[噪声互补](noise_location.py)。所有候选SHAs、公私归档完整。
