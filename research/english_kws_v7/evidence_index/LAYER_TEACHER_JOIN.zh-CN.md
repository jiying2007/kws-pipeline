# V1324 补充：冻结层教师同源支持度

基线 V1324 0441af4b0084504dd9ee797cb3f34199c0b3afc2；同一物理行的旧 TRAIN/base、旧词迁移 transfer、control dev 共352条件，三个固定头1056次后验读取、2112次完整整句 CTC 递推。逐条模型与后验 SHA、行元数据、帧数、词表和既有相对胜负一致。未读取 held 做选择、未新增训练或合成。严格支持为唯一完整词、无 foil、参考整句概率≥0.1且条件概率≥0.9（诊断阈值，不是 V3 验收）。

|条件|层6 frozen 完整词/严格支持/完整对|层12 frozen 同指标|层12 full 同指标|
|---|---:|---:|---:|
|base clean (96)|96/94/48|92/90/44|85/72/38|
|base 5dB (96)|96/75/48|61/19/22|42/14/7|
|transfer clean (48)|48/21/24|44/41/20|45/35/21|
|transfer 5dB (48)|32/1/13|12/1/4|7/1/1|
|control clean/5dB (各32)|0/0/0、0/0/0|0/0/0、0/0/0|2/0/0、1/0/0|

base 5dB：层6新增35个唯一词和57个严格支持（相对冻结层12；反向0/1），无新增 foil；层12有6个新增 foil。层6参考整句质量中位0.2399，层12 0.00130。base 是已训练词/输入，不能推断独立泛化。
transfer 5dB：层6新增22个唯一词、层12反向2个；层6新增4个 foil，层12新增3个。两者严格支持各1/48且是同一行；整句质量中位层6 9.66e-9、层12 3.07e-8。层6只在训练内表现为更强的旧词教师，独立迁移的绝对质量仍崩溃；control 无严格支持。foreign 仅为历史名义缺席 held 查询，不是开放连续语音 FAR。

决定：对后续等预算 clean→noise 因子 KD，允许一个单独的层6旧 TRAIN 保留教师比较臂（对照固定层12原教师）；按旧 TRAIN 内部预声明支持规则，保持新上下文教师、标签、步数与采样相同；不按已曝光 transfer/held 做权重选择。拒绝把两个头作为实时投票方案，也不认为层6能补齐新词噪声失败；需新的冻结独立评价和实际回调。两个头均双向离线特征，索引相同不证明同步发射或实时性。

复现：恢复 V1324 缓存、模型、receipt，V1320/V1321 transfer/V1324 design 与 board，恢复前一补充 sequence_mass_bins.py；将 teacher_join.py、test_teacher_join.py 放 v1324_layer_teacher，按既有 numpy/scipy/torch 环境运行 `python -B v1324_layer_teacher/test_teacher_join.py`（普通/-O/-OO），`python -B v1324_layer_teacher/teacher_join.py`。私有逐条回执可从既有档案重建；公开 aggregate layer-teacher-aggregate.json。既有历史索引保持原样。无新增权重、候选晋升、产品或真机验收。
