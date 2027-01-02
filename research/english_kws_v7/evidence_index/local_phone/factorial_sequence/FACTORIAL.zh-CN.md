# V1373 三根完整分层合成板与整句音素 CTC

复查 V1372 的 CAL/LOCKED position×length 与 intent 交叉混淆，以及 TRAIN inherited schedule 只覆盖 386/573、2:1 root draw。修正为每 split 独立 3 position × 2 length × 2 status，TRAIN 每格2族、CAL/LOCKED 每格1族；排除1156已知词、708历史路径；合计48新词族、96唯一词/路径、38音素/38关键音素。最初 exact-3 vs longer 方案候选不足，在渲染前改为3–4 vs5–8，保留失败。每 split bank 在本 split 全载句精确位置验证，训练/校准/锁定词和声线分开。新载句 mention…once、speak…today。

三根实际合成：Piper (673/675/677，native text G2P)，Kitten (Edith/Otis/Eleanor，injected ARPAbet)，本地 [CMU Flite](https://github.com/festvox/flite) 2.2 (RMS/SLT/AWB，native text G2P + Segment/SylStructure)，此前历史研究用过 Flite，但本 V1362 trunk 未使用这批根音频。各 root 192 原声/384 视图，共576原声/1152条件，0 rail；所有实际 PCM、native 序列、原始时间、输入路径、assets hash 单独绑定。Kitten native qualify 不能代替发音观察器，声源/发音路线不因果等价。Flite 两次重复合成时长和 marks 相等，但 PCM 不同（max7108 LSB）；不向旧 PCM 移植新 marks，保留原始档。Flite 本地许可文件SHA 77d13a5e6cbe7277b4721033f9ad15707241c2832baa8c74ec823c9ee5ebf71c；仅科研。

固定独立 Parakeet TDT clean 576 次；训练准入必须原生目标音素正确 + 对应两角色 clean full body lexical expected-only。TRAIN 各48对，native pair 40/48/40，TDT reciprocal 29/34/25，联合25/34/20（Piper/Kitten/Flite）；真实 TRAIN cells 12/12/10，CAL 11/12/5，LOCKED10/12/7。不能用预登记的全格平衡冒充实际准入完整。全部失败保留；不以 TDT 作为人类发音真值。

同数据同预算 dense CE vs CE+0.2 CTC（仅新数据完整原生音素序列等于整句预期文本路径）；历史573对 + 新79对，共2608 clean/noise views，实际训练 schedule 覆盖所有历史249/324对及新25/34/20对；每组384 draws（三新根等量），每候选384 updates、7680呈现、914322有效帧。发现 Flite 两种载句含 native AX，当前39 phone 支持缺失；原始 exact CTC 只覆盖 Piper100/Kitten136个新视图，Flite0。第三臂在任何 eval 得分读取前据 TRAIN 原始回执补充前/后载句 AH0→AX 约定：仅 mention/today 的 carrier AX，完整 expected path 一致且 TDT clean 完整三词文本一致，64新增Flite视图（32orig）。实际 PCM、dense 标签、历史、CAL/LOCKED完全不变，schedule byte-identical。第三臂 CTC 4302 terms vs 原3072；无泛化 AX body 映射，无历史重标。

|LOCKED full sentence phone edit/reference（qualified，非人类PER）|Frozen|Dense|Sequence|Sequence+carrier AX|
|---|---:|---:|---:|---:|
|Piper clean|1.570|1.056|.568|.572|
|Piper white5|1.744|1.139|.828|.767|
|Kitten clean|1.488|.887|.632|.666|
|Kitten white5|2.037|2.224|1.485|1.577|
|Flite clean|2.281|1.912|1.647|1.211|
|Flite white5|2.228|1.691|1.435|1.170|

插入使 PER 可超过1；整词 greedy 命中仍0。四臂 2352真实学生forward、10,117,904评分单元，48条连续合成流（12独立 CAL/LOCKED root/condition stream/臂，共1058.84秒/臂）。每 root/cond LOCKED24 intent，总144/臂，全部 greedy 0且 CAL 固定 max negative 的 near peak 0/144；CAL dense和AX各2个覆盖，其余0。真实连续 greedy 总误触（CAL+LOCKED）4/0/1/2，不是自然连续 FAR；原始语音时钟作为代理，非真机验收。

三候选23,400参数/93,600B FP32权重，同底层结构，无新增推理参数。6 focused tests通过；初次 Flite waveform deterministic 假设被实际反证，复测只验证 marks/长度和原PCM绑定，未伪造 bit parity。ARM/SSC305/双实际唤醒词不运行，不晋升。

结论：全句序列监督及明确的载句跨 phoneset 约定实质降低音素编辑错误，尤其 Flite；但完整关键词与绝对拒绝没有改善。保留训练与完整证据，不能称模型落地。下一轮停止继续头部/阈值/噪声底优化；优先扩大高可靠完整序列训练语料（独立根、多载句、多声线），诊断 greedy 轨迹插入/删除/边界与 CTC blank、重复合并，再以新的独立全格板和固定连续拒绝验证。纯合成非商业，V3标准不变。
