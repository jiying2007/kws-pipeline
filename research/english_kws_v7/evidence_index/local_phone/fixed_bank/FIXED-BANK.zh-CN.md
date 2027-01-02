# V1377：普通固定短语直接识别 vs. 强表征

## 研究目的

V1376 同词库全局门禁唯一的 occurrence/timing 宽松匹配分别 −19.82 ms，从原代理时间轴派生严格 end-or-later 均为 0；per-query 宽松匹配2/2/3/3中 nominal end-or-later 2/1/1/1，均无 80ms 后稳健匹配。保持历史记录不变。上一代通用 query-conditioned phone 头的失败不能等同于固定类别专用头失败，本次更改问题。

两普通目标短语 green light、blue moon；近音同前缀 green night / blue noon、cross-mix green moon / blue light、易负例 red chair / black stone、载句背景 that one。两个独立输出头同时对所有窗活跃、另一目标为交叉负例。TRAIN 两声线每根×3不同完整载句、CAL/LOCKED 各1声线×3互斥模板，每模板各9类别，三根 324 实际合成、648 clean/5dB PCM 零 rail；324 clean TDT independent lexical observation。固定目标身份跨 split 是故意设计；听音/模板/噪声/生成实例隔离，非新引擎、非真实产品语音。

## 同一 PCM/同容量对照

相同 25,600 samples (1.6s) trailing crop。特权 oracle 以 native body end+80ms 为止；无完整 body 支持的正窗排除，不能标为正；少数 Piper carrier-only native span 缺失，经无提示 TDT 证实两个目标均不在整句，另以实际 raw end 取固定负窗，明确非 oracle native anchor，不转移音素标签。训练只用 TRAIN。独立释放采用每320ms固定物理 PCM prefix 最后 1.6s；左补零只在真实流开始前，绝无未来样本；强 TDT attention/normalization 仍是窗口内双向，非 SSC305 实时实现。

- 轻量 V1373 AX trunk 的 pre-softmax 64D hidden，不是 40 phone posterior。
- pinned Parakeet-TDT 0.6B int8 1024D encoder，按 [Sherpa 官方导出测试](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/parakeet-tdt-0.6b-v2/test_onnx.py) 的 128-bin Hann/Librosa mel、per-feature normalization；为保证实际 PCM availability，未添加离线例程两秒 tail padding。Kaldi-native-fbank 1.22.3。动态 INT8 batch/single 明显差异，实际所有主特征 singleton；重复同一物理 prefix parity 独立检查。
- 两种表征相同八等时 bin mean；TDT TRAIN-only 无监督 PCA 1024→64，compact 原64；同 TRAIN-only 标准化、固定相同两输出 MLP 512→64→2、同样本/256更新、相同 BCE 平衡正负。不同 head 参数拟合，只比较同容量。不可把 PCA 强参考称为理论上限。
- 校准：oracle CAL 两独立输出分别最大负分；stream CAL guarded nominal absence max，固定阈值与 rearm，LOCKED 不拟合。一个实例第一次已获得的真实 PCM prefix 才可发回调；cursor 实际 sample availability。对称邻域成绩分开，严 post-end first match、80ms不确定区、early、duplicate、wrong-query、nominal absent separately。所有只是合成 native 时间 proxy。
 
## 复现
 
合法普通语料、无实际唤醒目标音频/真人训练。依赖旧 V1373 模型及 V1353 固定 TDT assets、前序三种 TTS；`select_fixed.py` → 三根 `render_factorial.py` → `fixed_prepare.py`、`fixed_observer.py` → 单独进程 `fixed_features.py [0|1|2] 3` → `fallback_negative.py`、`merge_features.py` → `train_head.py`、`evaluate.py`、`oracle_pairs.py`、`bench_head.py`、`tests.py`、`prior_strict.py`。前三个未完成启动/导入和效率失败日志已保留；分片只为加速，不混合模型输入，逐 chunk hash receipt，保留可恢复断点。公共代码和汇总指标、私有原始波形/权重/逐条结果；不改变 V3、不晋升、无自然人声验收或 SSC305。

## 实测

- 624 个 native-anchor oracle 窗、24 个明确无目标 carrier-only negative-end 窗，746 个实际物理 release 窗；两种表征各1394个主 forward（singleton TDT），另3分片重复 prefix 与 batch/single 检验（batch diff .0495/.0671/.0704，singleton replay两表征均0）。三个分片耗时237.3/238.6/197.0s（共享资源，非部署时延）。失败未 checkpoint 初次执行到192+窗后停止，改为按每64条记录校验落盘。 
- 实际250 TRAIN crops（238 native+12 Piper lexical absence fallback）、每臂 256 updates/4608 presentations，全部250实际被抽中；33k参数头两臂完全同容量。PCA/变换只拟合TRAIN。轻量训练损失 .0889、TDT .0187。
- LOCKED oracle 每种条件18普通正窗、63负窗，独立 CAL max-negative 门禁：轻量 clean0/18、5dB1/18，错误另一目标0；TDT clean17/18、5dB7/18，错误另一目标0。TDT clean1/63、5dB2/63负窗错误，轻量clean0/63、5dB4/63。严格同源/同声线/同载句/同条件比较，same-prefix noisy 轻量9/18 vs TDT14/18；cross-mix noisy14/18 vs17/18；easy noisy18/18 vs16/18。这显示 compact 不是完全没有局部线索，而是置信度及开放拒绝不足，强参考仍有噪声困难。
- LOCKED actual stream（预固定中间载句，每根每条件9 utterances，6 intents/56.455s），同词库 CAL guarded negative 门禁。轻量 clean strict first0/6、1 early collar，noisy0/6无事件；TDT clean strict first4/6（只有2个≥80ms且native合格，1 early collar、3 nominal absent）、5dB strict first1/6（14.3ms，不确定）、2 early、6 nominal absent。宽松 collar分别1/6与5/6 clean、0/6与3/6 noisy。TDT clean strict first P95 276.6ms（仅4匹配），不是充分验收。两模型均拒绝晋升。
- C11 direct head 32962 params/131848 bytes，512 parity实际案例最大logit误差1.19e−6/1.43e−6，host p50 34.74/34.67 μs（不含特征），strict GCC 编译；三项 focused test通过。TDT encoder约652 MB，不能作为SSC305端侧方案。
- 结论：相比继续更改 generic phone decoder，固定专用分类＋强表征在 **相同 PCM、相同 downstream head 预算** 的科学对照首次给出清楚的声学优势；下一轮优先面向可部署的专用 compact head 进行 teacher-to-student 的词序列/完整词信息蒸馏，并在独立普通词、真实 prefix/流式训练窗上验证，尤其抑制 early/duplicate/absent。不是 Hey Mero 或 Hey Vosen 的性能证明，实际目标录音和真人训练仍禁止，真实验收暂缓。
