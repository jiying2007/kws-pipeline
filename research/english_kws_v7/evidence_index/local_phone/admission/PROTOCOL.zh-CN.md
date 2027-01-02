# V1364 TRAIN 语料准入审查与补充
固定 V1362 的两次历史调度（192/576步），重新在实际 TRAIN PCM 上运行独立TDT。历史准入只有native、观察器为事后诊断，不改变历史标签。按根、声线、载句、对比位置/长度/音素与完整family块统计渲染、native、观察器、历史准入、抽样次数。

补充12个新普通词对，2根×2声线×2载句完整正交，覆盖6个位置/长度层各2词对；不是原失败字词的重新标注。预先做Piper native G2P对齐，dummy duration仅用于语符与ID映射验证，不构成真实音频或声学证据。真实渲染后仍须严格native双角色、清音TDT双方expected-only，完整family八个pair均通过才进入主要新crossed池。5dB观察器独立记录，不降低或改写任何标签，不将ASR当作发音真值；保留所有未准入记录。

候选新调度包含已有513对、历史36 native准入对、新严格完整块；每步每根3对，每根各自打乱一轮全部unique pair后才重复，不为小新池固定高采样比。生成固定192步供以后同初始化/同预算的dense与margin臂共同使用；本阶段不执行模型训练。严禁CHECK/历史目标音频/真人训练，真实产品验收仍暂缓。
参考：[Synth4Kws](https://www.isca-archive.org/syndata4genai_2024/zhu24_syndata4genai.html)，[LLM-Synth4KWS](https://www.isca-archive.org/interspeech_2025/zhu25b_interspeech.html)，[Noisy Student-Teacher](https://www.isca-archive.org/interspeech_2021/park21_interspeech.html)；本实验数字来自固定实际资产和推理，不来自论文。

第一批12完整native块仅1块通过整块clean reciprocal，故预登记一次有限补充：6新词对，每位置/长度层1对，优先常用词词频，不改变native/观察器两道门，不使用失败词或已暴露CHECK。全根声线载句同一交叉渲染，独立seed，第二批和第一批保留所有数据和结果。若仍无整块通过，不重复生成无限次。
