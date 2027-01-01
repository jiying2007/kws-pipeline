# V1355 TRAIN-only 局部/上下文噪声及完整连续时长路径联合训练
Base staging b88aa9d83d53a9f38dcf29c7beb3cd21c7ef2537，main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。纯合成、非商业，目标/真人不入训；新普通词板不参与任何训练、阈值选择，不作产品验收。
 
## 冻结输入和算法
V1352 513训练pair/1026原始，校验所有旧PCM。从同一clean/white5 residual构建共同pair mask，预置guard0/40/80ms随机与±20ms jitter；训练四视图各1026，共4104实际特征，全部角色同mask、波形严格补集、零rail。全噪仍占主要训练样本50%。已知native body与40ms因果滞后标记仅代理；每一query由实际非空连续phone segment覆盖整段，不允许跳过背景或顺序错位。对固定T与U，所有正整数组合(C(T−1,U−1))精确边缘化路径概率，减log组合null再除T，非word后验或真正背景分布。Torch训练有限−1e4哨兵，真实logp范围下无穷尽泄露，NumPy严格−inf；4 focused tests穷举、重复phone、变长度、梯度有限、流式前缀不变通过。
 
同一个V1352 warm_dense 23,400参数初始SHA8651586e76733330b34250de4196259e17ef0155a6e2a4a84549f31d0cae8cb7。三同预算臂：dense继续CE、segment CE+0.5完整路径NLL、open再加0.5固定错误foil margin与未出现query/background绝对惩罚。非词query由same-length TRAIN字典预先确定并排除预期完整载句/词体中的phone子序列；background只取距body至少80ms、已知carrier标记占半数、无预期同query的片段（912/1026具几何，其他略过并留计数）。不是人耳真值，也非随机窗口的最难负例。固定384更新/臂、8对/步；1152实际更新、18432样本，单臂6144，其中white5 3130、clean1538、body_noise712、context_noise764；648684有效帧、6144完整/foil项、6144未出现query与5487背景项（dense和segment的非入loss项只诊断）。末32更新NLL dense1.825→segment1.628/open1.628，open损失 .0821→.0690；TRAIN收益不等于新声源。
 
## 全新CHECK实际声源
训练前冻结18普通最小对、36字词/36去重音phone path与TRAIN和历史V1352 CHECK不相交，起/中/末各6；9对为意图，9对非意图，Piper 655、Kitten Otis训练外声线（后者历史已用，非全球新根）。两个新载句pronounce...softly、read...aloud；2根×2载句×36角色=144真实原始，288 clean/white5视图。Piper每条件8个native body phone未配准但span均存在，全部保留；零rail。固定独立Parakeet TDT INT8 288实际无提示词级推理：Piper clean48/72、noise29/72，Kitten67/72、51/72，双角色17/36→5和31/36→19。此新板Kitten/Otis的5dB显著优于旧V1352 Eleanor板8/96，不可泛化根级强弱；词、声线与载句均不同，非受控声根归因。
 
四冻结权重在288 views共1152实际forward。每条件144角色，真实标记仍仅nominal代理；下表absolute要求真query优于所有同长度非目标及foil，几何mean≥.2。真实判定不能只依赖相对比较。
 
| Encoder | critical top clean/noise | singleton absolute clean/noise | contiguous absolute clean/noise |
|---|---:|---:|---:|
| warm_dense baseline | 36/33 | 6/4 | 19/6 |
| dense | 41/36 | 5/2 | 12/6 |
| segment | 35/32 | 9/4 | 14/6 |
| open | 36/32 | 10/3 | 14/6 |
 
contiguous绝对双角色clean/noise base3/0,dense0/1,segment1/0,open1/1；没有稳健绝对提升。真实强teacher clean115/144、noise80/144表明新数据有相当一部分可辨识词，但轻量模型仍存在瓶颈。
 
## 实际连续流、资源与失效定位
每臂4暖流，72原句/stream（含等量非意图）与200ms物理间隔，真实PCM及意图绑定SHA；共555.33575s/144意图，16实际全流前向、1,998,144窗口/query双模式评分。18查询（其中10个3音素、4个5音素、2个6和2个7音素）；原singleton最近4格和新contiguous固定4/6/8/10帧每音素时长，严格观测端点无未来。真实nominal帧/phone范围3~9，中位5.33，254/288介于4~10，不等于整个边界均找对。固定 .025/.05/.1/.2 仅诊断，不拟合门。 
 
| Encoder | singleton .1 正/误 | contiguous .1 正/误 | singleton .2 正/误 | contiguous .2 正/误 |
|---|---:|---:|---:|---:|
| warm_dense | 20/182 | 49/966 | 2/0 | 14/251 |
| dense | 15/157 | 38/1046 | 3/7 | 16/254 |
| segment | 18/204 | 43/1129 | 3/15 | 19/313 |
| open | 16/218 | 46/1143 | 4/15 | 17/335 |
 
新时长解码提高相对召回但绝对拒绝大幅恶化，未找到满足目标的固定门。baseline singleton 2/144零误，FRR98.6%；其他固定 .2均误触，不能将少量或555秒合成暴露称自然FAR。contiguous .2误触250/251、250/254、304/313、318/335为3音素query（10/18规模），释放点前载区102/132/190/193，非意图或意图body错query共89/75/68/74；其余大多后载或早触，非单一端点滞后。错误分布强烈偏短词且前载区；已训练名义body/等长负片段与实际max-over-duration短窗分布不匹配。下一步训练时显式挖掘全载句多时长/多结束点短词hard-negative，考虑背景序列竞争及完整词边界，不在此CHECK调阈值或扩大搜索。
 
Host同20s新板前缀、18 query，1 Torch/BLAS线程，3次中位CPU ms/音频秒encoder+contiguous score baseline1.41+12.50、dense1.27+12.69、segment1.56+12.89、open1.19+13.96；进程峰值RSS348480KiB含Python/Torch，非ARM/设备测量。4 focused tests普通/-O/-OO，以及真实schedule/权重哈希/完整新词与PCM隔离、64前缀fixtures逐模式最大logit差0通过。首次verify导入前序同名模块失败，修复路径后单独运行三模式完成，无重复训练或音频推理。 
候选SHA dense748e24cbeee0ef40932d8786822f72530250d8af3782931977d2a0c1bbf0e2c2，segment1dfbc929b3a17bd07b176fe3085a7b0e72685d717503631e234753ab29e2c74b，open2996e18a39b0782a85b7fda53ebca095d3347d51557b31ab5676b3b54fb5fa85。全部不晋升，原warm_dense仍研究表征；双唤醒词、V3及真实产品验收延后保持不变。
 
复现：恢复V1352/V1350及V1347/V1353依赖，V1354 mix用于TRAIN，Kitten新原始随机波形保留原始/marks，不要求渲染字节相等。执行select_check.py、render_check.py piper/kitten、prepare_check.py（已有归档可直接回读固定PCM），train.py、observer.py、evaluate.py、aggregate.py、false_provenance.py、bench.py、test_segment.py、verify_training.py。所有数据、fit/源码/指标保留，私有PCM和模型不放公开GitHub。
