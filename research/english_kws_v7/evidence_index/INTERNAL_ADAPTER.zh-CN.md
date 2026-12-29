# V1272 — 真教师内部编码层适配与物理配对一致性

参考：[LoRA](https://arxiv.org/abs/2106.09685)、[CR-CTC](https://arxiv.org/abs/2410.05101)、[ZIPA](https://aclanthology.org/2025.acl-long.961/)。本实验是独立受控研究，非论文效果复刻。

云电脑工作区重置后恢复10个精确历史ZIP、571140698 B；全档hash/CRC及1160既有分成员SHA验证通过，2307成员CRC；重新安装CPU Torch 2.16与kaldi-fbank 1.22.3，官方Large PTH同SHA。24对原始FP32参考最大logp差0.00012969970703125；重复第三臂的同参考准入实际执行。

3臂各64实际优化更新、各128样本呈现，rank8真实编码器stack4/5的12个Linear投影，每臂172032参数；原始299970501参数冻结，零初始化等价；物理TRAIN裁切0/+160ms（wide全段）。同一冻结seed和历史TRAIN split，第三臂匹配clean/noisy KL支持{'n': 53, 'eligible': 50}，无目标训练；候选SHA [('unanchored', '4f32a77e3fdc6f17dc00fcd2f70c5c5401ed6b5feaba021ad3c51b246dba26e8'), ('anchored', '473c98b99373fc7b511f9ed5d04f34bd6b5c04dd1c857f345f51007988dada71'), ('paired', '0081d09d81653b6dc22e3f5c6297ea2d8192fe89cc94bbfafc727e2ba5265169')]。

旧冻结普通词回放选择context0，2声源+9 family+4 role，全部18查询；固定原base CAL阈值不重校准，10dB两裁切、clean nominal。24个基线实际重播和120个历史score复用，分数最大差6.989171907889613e-08，finite mask不一致0；第三臂PCM逐条一致。

| Board | Arm | A complete+open | B complete+open | false-query count |
|---|---|---:|---:|---:|
|fresh10|base|1/2|0/10|1|
|fresh10|unanchored|1/2|0/10|1|
|fresh10|anchored|1/2|0/10|1|
|fresh10|paired|1/2|0/10|1|
|clean|base|2/2|7/10|1|
|clean|unanchored|2/2|7/10|1|
|clean|anchored|2/2|7/10|1|
|clean|paired|2/2|7/10|1|

## 失败归因

base: B qualified 10，两裁切完整路径竞争赢家 1，过固定阈值 0。

unanchored: B qualified 10，两裁切完整路径竞争赢家 1，过固定阈值 0。

anchored: B qualified 10，两裁切完整路径竞争赢家 1，过固定阈值 0。

paired: B qualified 10，两裁切完整路径竞争赢家 1，过固定阈值 0。

B clean完整路径竞争 9/10；10dB降为1/10，且过固定阈值0/10，因此9/10主要在阈值前失败。三臂并未修复竞争；B删除负例原基线两个裁切均误触0/12，三臂均1/12（同物理slot），不能晋升；这个普通词小样本不是产品近音或自然FAR验收。


实际 192 optimizer updates、1344 次原生教师前向、96580 次精确CTC路径；24项新 focused tests（5+3项，各正常/-O/-OO）；fold实际原生核验见聚合。历史实验不是新增独立验证，不使用真实目标训练，不声称自然 FAR 或 SSC305。

[复现](INTERNAL_ADAPTER_REPRODUCE.md) · [聚合](internal-adapter-aggregate.json)。
