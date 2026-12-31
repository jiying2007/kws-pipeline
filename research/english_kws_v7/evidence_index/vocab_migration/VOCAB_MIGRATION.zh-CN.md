# V1325→完整音素的迁移合同（无新增训练）

旧25音素+blank缺 AA AO AY CH F HH JH K NG OY TH UH Y ZH。按 [CMUdict 39音素](https://github.com/cmusphinx/cmudict/blob/master/cmudict.phones) 保留旧 ID 0–25，尾部加入14类；元音 stress 明确规范，未知或非法 stress 拒绝，不能映射成blank。AA/AO等方言合并另列，不能要求声学同音必拒。

实际 V1325 480个普通 TRAIN conditions，旧 head 与扩展 head 960次线性读取、1920准确CTC三分布计算。复制旧权重与偏置后，旧 logits 最大差0、缓存 logp最大差0。扩展新增行零权重/bias -8 只是诊断，不是新模型或阈值。若新类总概率固定1%/frame，完整老词路径质量乘积为0.99^T，实际精确 log误差≤5.4e-14、相对概率误差≤6.6e-15；旧词参考质量≥.1且相对≥.9（不含唯一词门）clean base 77→31/96、onset28→21/32、full13→5/32；各噪声依样本长度缩小。不能跨词表直接沿用旧质量阈值，条件归一化只能查迁移一致性，不能掩盖新音素证据。新词和实际流式事件另需冻结校准与验收。

名义覆盖：旧 TRAIN160原音、20 body paths、40句，25种总音素、20种body音素、26内部三元组；V1325 held 四词路径全未在训练整句出现，0/4内部三元组覆盖，8/24跨词边界三元组覆盖，共享2个合成根但0共享声线。新一代需要区分新词族外推与已训练词族后缀扩展，不能将完整路径重入TRAIN。新旧头比较必须使用相同样本、预算及映射；新增声源和真实回调独立。

复现：恢复 V1325 checkpoint/cache 和 V1320/V1324 design，放此源码于 v1325_vocab_migration，普通/-O/-OO执行 test_vocab_migration.py 和 test_coverage.py（共5项）；运行 audit_vocab.py、coverage_current.py。公共聚合保留，私有逐条数据可从既有档案重建。无训练/推广/产品或设备结论。
