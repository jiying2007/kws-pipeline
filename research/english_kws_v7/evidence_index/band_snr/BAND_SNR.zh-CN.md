# V1328：频带与宽带SNR正交受控噪声诊断、等预算训练

基线 staging d0a4edfacc6b19997ec1d62d5d19584ed12daa05；V1327 diverse_fusion 为多词族清洁泛化研究基线，repeat_fusion为旧词保留对照。两个固定离线H6/H12融合头，三训练臂从diverse_fusion相同权重起步。参考 [The noise susceptibility of various speech bands](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927964/)、[Speech recognition for multiple bands](https://pmc.ncbi.nlm.nih.gov/articles/PMC6909976/)、[Spectral and temporal envelope cues for human and ASR](https://pmc.ncbi.nlm.nih.gov/articles/PMC7062952/)：频带掩蔽/交互重要，但此研究不是SII人类听力测试或产品规范。

## 固定声学对照

- TRAIN V1327已曝光HH/TH共80原音，原clean PCM全80字节相同，不改gain，重混160噪声；held新增32普通原音，4对heel/feel、hate/late、thief/leaf、teeth/tease，两根两载句，新的完整路径未出现在检查过V1320–1327句序列（含跨词边界）。未用已曝光held重训练；源声线与当前TRAIN分离，根和部分过去声线已曝光。Piper16/16名义body符合；Kitten8对单音素差异、不同native输入，非独立听辨真值。
- 训练 clean/white5/protected0 三条件；独立held clean/white5/protected_m5/protected0/white_match0 五条件，实际400 PCM、无削波。高低频分量同一个独立随机高斯向量的平滑频谱互补分解（1200–1800Hz过渡），同一双角色物理网格、共享噪声及gain。先求解活跃句段联合宽带功率5dB（含交叉项），再求两个名义body窗口Hann加权DFT中2–8k平均噪声功率比，实现高带-5/0dB，同时保持宽带5dB。white_match0仅对同源白噪声改增益，实现同样的联合body高带0dB；不是相同频谱/波形，因为低频与窗泄漏不同。合成使用正确的nominal body区间，只有离线诊断权利，不是可在线实现的前端算法。
- 实际post-PCM held HH/TH white5 body高带中位-12.306/-9.181dB；protected-5和0在同宽带5dB下实测几乎精确（误差<0.003dB）。white_match0同高带0dB但宽带中位17.306/14.181dB；每对角色高带并不相同，例如protected0 HH约[-2.60,1.57]dB、TH[-3.93,2.06]dB。窗内测到的是完整body频带，不是单个HH或TH的实际高带SNR或可听度。绝对名义高带信号仍可能与短时重叠、语言模型及低带信息相关。
- 三训练臂 white、protected、mixed。每步1旧base对、1旧broad对、1旧other对、1HH对、1TH对，共20句（clean和一个噪声）；384步同schedule，交替mixed每类噪声各192步；保持文本/音素曝光完全相同。所有臂使用相同H6/H12实际网格、标准化及初始权重。80 TRAIN clean用原缓存逐行PCM SHA验证复用；不声称重复W2V推理。
- 两个冻结基线和三训练头在所有独立held上评价完整词/角色对、foil、缺席查询、目标音素对齐正确/错误，以及同40类完整句CTC三分布。旧独立暴露transfer、V1324/V1327 held保留回归；不按新held调参、过滤、拟合阈值。独立Parakeet自由转写（同音拼写heel/heal与tease/tees/teas单列）。无需语音API、GPU或目标音频。无流式回调连续FAR、产品或SSC305验收。

复现：恢复V1320/1322/1324/1326/1327档案及模型，v1325_vocab_migration、v1324_sequence_bins、v1326_broad_phone对齐工具。将源码放同级v1328_band_snr，design.py、render.py piper/kitten、prepare.py、frontend_audit.py、extract.py、tdt.py、tdt_homophone.py、train.py、summarize.py、mass_audit.py。原始PCM/冻结特征/模型hash逐条核验，test_band.py和test_summary.py普通/-O/-OO共4项。共享全句双向W2V冻结特征，不是C11或实时ARM性能；任务特定训练纯合成；公开预训练本身并非纯合成。

独立Parakeet 160次实际推理：严格拼写定位 clean/white5/protected-5/protected0/white-match0 =24/10/14/15/20（各32），固定标准同音拼写等价诊断28/13/17/18/23，完整对12/4/5/5/8（各16）。保护高频在相同宽带5dB有部分收益，同样高频体窗噪声功率下、较少低频噪声的white-match仍更好；这是两种频带交互和整体掩蔽的证据，不是单因果证明。原始严格拼写与所有样本均保留。

## 真实模型结果与路线裁决

实际320个新特征输入+1次训练掩码反证=321 W2V前向，160 TDT；3×384=1152训练更新，2冻结+3训练共6000后验读取，800次同40类CTC三分布复算（1600条路径递推），旧回归和80 clean逐条后验SHA一致。三臂每臂HH/TH标签864/854，7680句次。4项focused tests普通/-O/-OO。

|臂|新clean/32|white5/32|protected-5/32|protected0/32|white-match0/32|旧词迁移5dB/48|
|---|---:|---:|---:|---:|---:|---:|
|prior repeat fusion|8|0|2|2|4|19|
|prior diverse fusion|11|2|2|1|10|13|
|white|8|3|2|1|9|20|
|protected|9|2|2|2|11|20|
|mixed|9|3|3|2|9|20|

- 固定diverse fusion clean时 HH/TH目标位置正确8/8、8/8，目标缺席角色误发0，但完整词HH9/16、TH2/16；干净全词问题仍存在。white5→protected0获得1、失去2（32），相同高频SNR的protected0→white-match0获得10、失去1，即大幅改善低/整体噪声后的恢复更明显。高带保护本身不是充分条件。仅诊断同40类整句 ref质量≥.1 & ratio≥.9 & unique：该冻结头clean3/32、white5 1/32、protected-5/0均0、white-match0 4/32。
- 单独训练三臂全部旧词迁移20/48（原diverse13），旧base历史着色噪声5dB 83/82/84/96（原77）；旧已曝光V1327 held clean35/36/36各48（原32）。最新鲜独立板clean8/9/9低于原11/32。white/mixed white5得到1/16完整双角色对（由0起），protected0全部0/16；protected在较易white-match0 4/16较原2/16，但不是宽带5dB达标。模型实际有旧词保留收益，不能以曝光回归替代新词/连续开放验收。
- TDT独立定位与拼写等价clean28/32、white13/32、protected0 18/32、white-match0 23/32，与冻结/训练读出仍有明显差距。不能保证物理信号不可恢复；也不能单凭TDT推断端侧可达到此水平。

裁决：V1327多词族+融合保持研究基线，三新训练头作为曝光回归/噪声课程对照存档，不正式晋升。当前关键瓶颈是完整词上下文及低/高频共同扰动，而非单个目标辅音、纯高频遮蔽或训练损失。下一代优先实际验证**更强独立序列声学编码器的原生表示**（已可运行Parakeet/TDT encoder与完整40音素输出头比较），与当前W2V融合在相同普通词训练预算及新独立全词/开放拒绝板对照；同时测同词目标辅音正确但整词错失的剩余序列。先建立强离线教师绝对全词能力，再向端侧轻量因果模型蒸馏。不直接移植大模型、不放宽V3、不将合成诊断当产品FAR。

协议 SHA 36732ab2a62a428189d63ea57398a738f48f021569ae2bfdc5ff9c16dabc2205；schedule SHA 4242603638d47b21fba20960b1e5a395714f9dc8d19e2b18fce3a8ec78ace1bd；聚合SHA b4e4977fbccb5fb79fe656543ad08682373f2f9e2d2186e6a50444d3555a4cad；三分布质量SHA 4f651b7864c6f4b03beac7a5ce719ea4307f56b8d2cd4607da24b187eba316be。保留双唤醒词，正式产品和SSC305验收仍未执行。
