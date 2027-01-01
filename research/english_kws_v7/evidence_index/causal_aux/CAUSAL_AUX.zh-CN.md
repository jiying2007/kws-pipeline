# V1336：实际因果尾部/归属双任务与C11读取器

Base b5bfdea1b820f1649147db5c6a9fb42e3f84b591。V1335真同辅音连续重复/tt,dd,ss,zz/与IH首重叠不能混为同难度；白噪同首TDT11/24、TIMIT5/24进一步分为相邻重复3/16及0/16、syllabic overlap 8/8及5/8，两repeat-stop族均0/8。参考[学习式音素边界](https://arxiv.org/abs/2002.04992)、[TIMIT labeling manual](https://perso.lisn.upsaclay.fr/lamel/TIMIT_NISTIR4930.pdf)及[CTC对齐边缘化](https://proceedings.mlr.press/v32/graves14.pdf)，不能以裸phone CTC重复标签需blank或生成标记为实际声学归属真值。

## 1. 真实训练与独立检查

V1335已曝光96 ordinary extension origins仅用于纯合成研究训练，实际clean/white5以及以原clean/white量化差构造white10，共288 TRAIN条件。新6词族kick/kicked, clean/cleaned, cup/cups, beam/beams, need/needed, brush/brushes，cross role/后续/两根/两载句，96新原音192 clean/white5条件、422.9975秒，Piper619与Kitten Otis两个held voice IDs、不同载句/词族，TTS根及部分历史声线仍复用。Piper名义32/48严格，rhotic表示统一后44/48，不选删行。

480条件因果40 logmel：25ms窗只读取已收到样点，每10ms释放，无全句归一化、无未来音频；共同TRAIN 62376帧均值方差。输入额外9维查询条件（新增首音及base末音大类），不给模型实际onset、role、标记。48宽度、5个显式左padding depthwise+pointwise残差块，dilation1,2,4,8,16，逐帧LayerNorm，两输出own(CODA存在标称归属)与presence(目标附加首音在前后词局部出现)。presence=extension OR same-onset；所有4状态保留（neither/coda/onset/both）。但两输出不能区分coda-only与both，应后续独立onset旗标及unresolved，标签仅生成意图proxy，不宣称真实融合归属。共同名义早/晚释放分别取四角色max体末+80/+180ms，实际每角色等待不同，只用于训练和proxy评估。dense全句输出不见nominal标记、不见真实EOS，首连续3帧own≥.5外发一次事件；base所有事件均false。候选本身是辅助模块，不是整体KWS。

四个固定拟合臂每512更新×20例，2048次实际更新/40960实例，参数均15698。own_nominal仅分类ownership；dual_nominal同时presence BCE 0.5；dual_qualified只用V1335 clean双方TDT/TIMIT full正向的29/48原对（但repeat consonant same-onset四族均不足0/16，结构性缺口，训练资格仍非真值），相同更新量但不同训练覆盖；energy_only同dual_nominal的精确schedule，输入改为逐帧mean-logmel能量包络重复40维及TRAIN标量归一化，无频谱，保留query/padding/时长信息。原两个nominal臂schedule完全相同，control亦逐条相同，冻结权重后才读CHECK。qualified存在样本选择/覆盖差异，不当等数据因果归因。

## 2. 实际独立CHECK结果（全部192，未删行）

|方案|早ownership正确/192|晚正确/192|晚完整对/96|晚presence正确/192|无标注dense正hit/96|base false/96|正wrong-time|
|---|---:|---:|---:|---:|---:|---:|---:|
|own_nominal|126|114|21|未训练|0|96|96|
|dual_nominal|111|117|23|138|0|96|96|
|dual_qualified|112|138|45|159|2|96|94|
|energy_only|109|118|31|145|28|96|68|

晚proxy时间中位208.59ms P95 305.0ms，相对于nominal体尾不是实际定位或真实回调延时。ownership-only presence未训练，不作为真实证据。dual_nominal对照own_nominal无稳健改善，能量包络late118/192并不弱于dual_nominal117/192；qualified的late138/192、45/96完整有迹象，但选择偏差，且白噪真正同辅音连续重复仅1/16完整，同首元音overlap6/8完整。所有原始模型均96/96 base false，**不晋升。**

独立新CHECK clean全96音频，两观察器真实96 TIMIT及96 TDT encoder，6016 phone/680 TDT路径，14657 Joiner。全48对名义资格32/48：元音后续24/24，同首8/24，全为两syllabic overlap族，真正相邻重复0/16。两根各16/24。仅作曝光后subset诊断，不重拟合或改分母。dual_qualified在该subset晚105/128正确、42/64完整（含两噪声条件），未资格33/64、3/32完整；白噪资格20/32 vs未资格1/16。说明现有教师强对照覆盖本身严重影响学习，不能将所有合成recipe硬标为明确边界。

## 3. 实际C11神经读取器及 causal parity

runtime.c为FP32读取模型头（归一化fbank输入，不含C前端/设备/I/O）。每模型15698参数、62792字节权重、12884字节持久环状态、14688 MAC/frame即100Hz约1.469M MAC/s，不含LayerNorm/激活。4候选768 CHECK clips、168960真实帧模型parity，最大logit误差2.81334e-5，全部符号判定一致，首8每臂拆段C bitwise一致。随机初值C/PyTorch fixture最大9.54e-7；4专项测试普通/-O/-OO，真实held PCM prefix每臂8条重提特征bitwise、模型最大1.91e-6。C host神经头实测约0.89–1.05ms/audio second，非SSC305实机，不能包含前端CPU或整体延迟。所有冻结权重及raw/posterior私有保存。

## 4. 额外真实训练修复（已经曝光后的诊断）

原512更新×4仅名义候选与1个背景位置监督，导致启动及其他载句误触发。预登记补充dense_protocol：同qualified原schedule、相同20例/步及512额外更新，实际prefix全帧所有base负，extension nominal体末至+240ms正，体起点前40ms及体末+500ms后负，其余ambiguous不加ownership loss；正负平衡，presence仍原release标签。真实99,262正帧及1,591,860负帧监督、重新拟合15,698参数。CHECK已读，不作为冻结验收，仍固定0.5连续3帧不调阈值。

|曝光dense对照|正hit/96|base false/96|正wrong-time/96|正miss/96|
|---|---:|---:|---:|---:|
|qualified原头|2|96|94|0|
|全背景修复|62|72|25|9|

新dense晚proxy122/192、32/96完整；白噪同首真实相邻重复base误触发16/16，不能晋升。C11新权重再实际42240 CHECK帧，最大2.02656e-5符号差0、拆段8/8，0.458s host C累计约1.085ms/audio s。合计5个真实权重2560更新/51200实例，2400完整条件读取、211200 CHECK C帧。虽然无标注定位显著改善，base false仍过高。

**结论：** 保留可维护C11因果读取器、能量控制与全背景监督实现，当前权重全部不晋升。下一轮不再只扩展同类nominal标签或以SNR代理当真值；独立声源与更可靠同辅音重复/融合的标签契约、明确coda/onset/both/unresolved、完整关键词候选定位和边界辅助应联动；训练新候选后必须未曝光实测。V3、真正合成研究目标及SSC305条件不改变。

复现：恢复V1335 TRAIN和本阶段CHECK合成原音；design/render/prepare/frontend_audit/dataset；test_causal；train与control→merge_fit→eval→summarize；check_timit/check_tdt→qualification_eval；cc -O2 -ffp-contract=off -fPIC -shared -std=c11 -Wall -Wextra runtime.c -o runtime.so -lm；runtime_parity/physical_parity；dense_train/dense_eval/dense_runtime另行曝光诊断。原始PCM、特征、权重、日志、逐条结果私有保留；GitHub仅代码、聚合与复现。
