# V1318：独立词族物理释放网格、声学标记与开放竞争

Base `2cbbc09b9eddd3475a559f28a7fb5ba08ef2078f`；仍为合成研究，不是目标唤醒词或产品验收。文献依据：Abramson & Whalen (2017), [Voice Onset Time at 50](https://pmc.ncbi.nlm.nih.gov/articles/PMC5665574/) 对闭塞、有声闭塞、爆破及元音过渡的不同边界定义；[On the identification of place and voicing features in synthetic stop consonants](https://pmc.ncbi.nlm.nih.gov/articles/PMC4139934/) 强调释放与首个共振峰/发声过渡的组合线索。不据文献断言本合成器实现了正确的发音。

12 个词族 FIT4/CAL2/CHECK6，词首与非词首各半，非词首含 /v,b/ 后接 /z/ 的 coda 簇，不是纯粹位置干预；普通词及少见词采用明确 phonetic control。共享 Kitten/Piper 两根，CHECK 声线与词族独立于 FIT/CAL，不声称所有历史未曝光或跨引擎盲测。192 unique clean PCM，576 条实际条件，49,833 个完整 120ms 窗口/20ms release；实测 SNR 10/5dB 精确到约 0.0001dB，同 clip 噪声残差夹角余弦最小 0.99999984，配对 seed 相同但归一增益不同。输入无 rail clipping；噪声谱不等于 V1317。所有推理窗不看标签，prefix RMS 因果；离线 mark 仅训练和代理评估。

- 两个 1420 参数级别小MLP（实际参数详见聚合）各 384 更新，共享训练窗口/种子，固定源偏移 vs clean waveform heuristic；CAL 门禁锁定后 96 CHECK/条件：clean 50 hits/38 false vs 18/14，10dB 5/5 vs 1/1，5dB 3/0 vs 0/0。5dB 固定模型全 B 命中，V=0。72s 纯背景无 locked 事件，不是正式 FAR。
- 80ms 同网格小板（144 人工合成 condition clips，共 2487 实际冻结 MBFA 前向）；冻结、4参数 bias、20参数 affine 在 CAL 锁定后 CHECK 各条件零命中。236参数 fusion clean 3/24及 6 false, 10dB 1/24及 2 false, 5dB 0/24及 1 false；三候选各 384 更新。大 FIT 两紧凑模型同网格重放仅描述性，超参不再调。
- 强 TIMIT-large 96 个实际独立观察器推理，上述同一物理音频：全清洁 unique triplet 23/48，5dB 7/48。支持子集原始/固定时标误差中位 440→190 / 640→100 samples；启发式 cue 280/1000，V 清洁 1080、V 噪声1160（仅 10/4 条）。V 候选59/96距 mark 超60ms，B 2/90；6/96 B burst 候选缺失，不能称声学真值。位置/声源分层见聚合。
- CAL锁定条件下均失败，绝不降低门限。配对相对诊断 CHECK 5dB 仅6/12正delta，12/12双角色偏 V。对比 V1317 26/32，不可归因于单一变量，网格与词族亦不同。
- 120 次实际 40ms等长局部清洁救援：固定同噪声 prefix RMS，5dB B相对9/12（center）vs 2/12 early、0/12 late、0/12 noisy；完整相对配对4/12 vs 2/0/0，B绝对仍0/12；全文窗清洁救援 B绝对5/12。干预基于参考标记，能量未完全匹配，不是可部署算法；仅支持部分局部信息损失，不能排除其他类别竞争。

候选全部拒绝。合计五候选 1920 次优化更新，2703 次实际冻结模型推理（2487+96+120）；5项自动测试通过。参考 proxy ±100ms 的 phone event 与产品 FRR/FAR/latency 不同，负延迟只能是相对标记差；两网格暴露重放按最后物理 release 纠正。全局 episode 需100ms inactivity 重臂，不是每角色独立重臂。Host Python 54维特征提取单次1秒基准见聚合，未测 SSC305 CPU/RAM；所有权重/随机噪声、原始合成音频、冻结模型 SHA、脚本和结果有 private archive。

下一步：不再训练以同一源标记和简单四类模型为主的路线，先构造更可靠的多线索局部监督：clean/noisy 成对同残差、独立 observer 对齐支持、区分真实闭塞缺失与 V 邻近高频误选；在新 DEV/CHECK 独立词族验证，避免把局部相对改善当完整词能力。必要时改用多帧音素序列的上下文竞争，保持 V3 连续事件门禁。

## 复现

在研究工作区同名目录 `v1318_landmarks` 放置本阶段脚本，复用 V1317 的 Kitten/Piper 原始模型、V1316 的英文 MBFA、V1317 恢复的官方 TIMIT-large（revision 82740019cfe43e6f3e1103f9bf8be6ed232f05a5，SAFE weights SHA 1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8），及此前已留存生成器原生对齐代码。Python/NumPy/SciPy/PyTorch CPU/ONNX Runtime/Transformers/Safetensors，版本见私有归档环境清单。先运行设计和两个 renderer；如复验固定 PCM 使用归档 `*-renders.npz/json` 并逐条 SHA 核验，不要求随机合成重新生成完全相同波形。再运行：

```bash
python prepare.py
python train.py
python mbfa_grid.py
python strong.py
python calibrate.py
python rescue.py
python summarize.py
python -m unittest discover -s . -p 'test*.py'
```

脚本以路径所在目录为根；生成器关联路径为历史工作区名称，需从既有私有研究档案恢复相应目录。直接回放归档的 `board.json`、`features.npz`、`full.npz`、teacher receipt/post、五候选权重 and posteriors 可复核已执行结论。原始权重未公开转存；聚合 `landmark-dense-grid-aggregate.json` 含各候选 SHA、fit 样本数、门限、逐 root/position/role 指标和已纠正曝光时长。
