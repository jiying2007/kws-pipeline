# V1334：真实词尾局部噪声干预与同能量载句sham

Base 75df1e10928672d4b87ed4d75025dbda964ae74c。V1333: CHECK清洁独立音素配对rank16/16→white5 9/16、median差值9.763→0.325、中心−4.201→+1.707，base15/16保持、词尾14→4/16。七个噪声配对没有正向排序，任何共享相对分门限都无法让两角色同时正确，不是单纯阈值偏置。参考[尾辅音形态变体](https://gregoryrguy.com/wp-content/uploads/Guy-and-Boyd-1990-The-development-of-a-morphological-class.pdf)、[英语词尾stop voicing多声学线索](https://www.sciencedirect.com/science/article/pii/S0095447019311623)、[辅音听觉掩蔽研究](https://doi.org/10.1121/1.1907526)。本实验为曝光机制隔离，不等同人类发音真值。

## 生成契约错误追因

固定V1333原始结果，不修历史标签。原CHECK Piper faced前端名义/feɪsd/与原评分/feɪst/不一致。在Piper/Kitten对应base和suffix、clean/white各8条原TIMIT真实后验、原共享物理窗，重算160条精确CTC variant。Piper清洁suffix原base−/st/为−11.907（识别suffix），改成base−/sd/变+1.318（偏base）；白噪原+4.253、改+6.017，均错误。Kitten nominal与frontend两个变体也没能恢复完整对。名义前端修订不解决此批声学排序，不可将文本frontend差异当作实际/sd/真值或全部噪声失败原因。

## 配对干预及验证合同

CAL pack,pike,cane,bus；CHECK dime,town,face,phase，各两根，共16个已有base/suffix原音对。不同末辅音（/t,s,z,ɪz,d/）但家族与载句仍有混杂，仅两根共享旧板，不训练、不做全新CHECK。词尾名义duration marks从已存Piper token mapping和Kitten group IDs直接重建，suffix角色mark实际宽371–1600样点，20ms双端扩展且最低80ms，mask总宽1280–2240，使用同一物理窗对两角色；11/16 base名义结束在mask内，5对不在内，不能声称严格角色各自尾部对齐。sham相同长度，取最早body之前20ms间隔的载句区域，无重叠。两臂10ms taper，使用90%较小可移除能量，分别求衰减系数达到等噪声能量；保持原信号、原共用白噪draw、gain和物理长度。将V1333原clean及white实际重建64/64 bitwise相等、原noise SHA和gain一致。16对可匹配，零rail。4 mask专项测试普通/-O/-OO通过。

白噪全局5dB不意味着尾部清楚：suffix局部宽带中位CAL −8.743→tail−1.280dB，CHECK−3.179→+4.210dB；高带≥2kHz CAL−14.828→−5.294、CHECK−16.040→−5.635。sham在尾窗保持原SNR。两臂实测量化后移除能量最大相对误差CAL3.764e-5/CHECK5.202e-5。无后验数据拟合。两个实际TIMIT规范：各干预独立全句均值尺度或者每角色固定原white5均值尺度；原始基线缓存不重跑。窗口与V1333声学诊断一致，完整全句双向，不是因果或真实本地降噪；另真实Parakeet自由解码对照，不使用目标文字prompt。

## 实际结果
128次新TIMIT真实encoder、4032精确CTC路径（含相同基线双规范的算术），64次新TDT真实encoder、959次Joiner。原缓存16对完整有穷分数，无缺失。

固定white mean/scale的TIMIT结果，分母每集8对：

|研究板|干预|base正确|suffix正确|双角色完整|正向pair rank|
|---|---|---:|---:|---:|---:|
|CAL|white|7|2|2|4|
|CAL|tail|7|3|3|5|
|CAL|sham|7|1|1|6|
|CHECK|white|8|1|1|3|
|CHECK|tail|7|4|4|6|
|CHECK|sham|8|1|1|3|

各自标准化与固定标准化上述所有离散数完全一致。CHECK尾部干预比同能量sham有3个新增完整对；但base丢1。固定规范CAL尾部相对于sham的配对差值增加4/8，中位+0.210；CHECK 5/8，中位+0.584；各自规范CHECK6/8、中位+0.588。CAL Kitten尾部比sham的配对差值中位−1.100，Piper +4.361；CHECK Kitten +0.584、Piper +0.924。具体CHECK尾部正向pair delta6/8 vs sham3/8，中心3.4187→1.1726，声学差值和共享偏置共同改变，非仅整体归一化。并未所有根、词族都受益，不能推广为可靠降噪或训练准入。

另TDT实际完整单词定位：CAL白/尾/假base均0/8、词尾2/3/1，完整对均0；CHECK base均3/8、词尾1/2/2、完整0/1/1。TDT不存在清晰的tail-over-sham额外收益。不同观察器未共同可靠支持。

**决策：** 保留tail局部干预及同能量sham研究工具，尾部可辨识信息有恢复迹象，但没有可靠跨根、跨观察器通过。下一阶段不再加相同曝光板门禁或训练未资格尾部标签。需要真正新crossed板、/t,d,s,z,ɪd,ɪz/延伸及完整词后跟相同辅音起始词，固定语料、时间与噪声条件，独立phone/ASR联合名义尾部证据与局部因果读取。再决定训练源音素辅助而非提前扩大体窗；真正产品与SSC305不运行。 no promotion.

复现：恢复V1333原raw/board/audio/posterior和V1329固定TDT、V1277固定TIMIT、V1310 Kitten/marked Piper metadata，prepare→test_mask→observe/tdt/mismatch→summarize。全实验输入、PCM、逐条路径及原缓存指纹可重放，公共仅复用代码和聚合。
