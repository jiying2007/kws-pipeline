# V1354 同波形互补噪声、声源与频带证据
Base staging f9134ea4d125b6bf395bf3ba4cd6666b523bf478；main 6d61f15b1b9898f27c29a2e86303d8f8624db8a6。仅V1352已暴露的普通合成词CHECK非商业诊断，不入训、不删失败例、不调阈值、不做真实产品或SSC305验收。
 
## 原始同一波形的实际噪声剂量
192个原始语音与其white5同源PCM、96对。复核每条SHA，使用 int32 residual=noisy−clean。96对共享residual逐样本完全等同（最大0 LSB），两角色 pooled SNR 4.999972~5.000027dB，无rail。活动区定义为10ms帧局部RMS≥该语句峰值的1%，不是语音真值；band为同body tapered mask后的FFT能量比（边界泄漏不可消除），不是滤波器后真实产品SNR。
 
| 原始度量中位数 | Piper | Kitten |
|---|---:|---:|
| 整句宽带 SNR | 5.00 | 5.00 |
| 活动帧占比 | .669 | .431 |
| 活动帧 SNR | 6.76 | 8.63 |
| native body SNR | 8.26 | 9.28 |
| body 0–0.5kHz SNR | 18.69 | 19.47 |
| body 0.5–2kHz SNR | 7.68 | 10.17 |
| body 2–4kHz SNR | −7.42 | −15.36 |
| body 4–8kHz SNR | −14.16 | −22.44 |
 
Kitten宽带/活动区/词体SNR并不更差，反而高频body差约8dB；不能用较长静音或总体5dB解释其诊断差异。高频遮蔽机制成立的程度仍需要真实识别对照。
 
## 预先固定的同波形干预
固定even family 12词对（onset/medial/final各4）、carrier0、两根与两角色，共48原始语音、24/根；不基于观察器结果选词。词体两角色native区union，固定0或80ms guard，10ms cosine taper仅在明确区域外。对真实r，a=round(m*r)，b=r−a，x+a与x+b逐样本恰好和原x+y相等；body核心在outside不加噪，only在外部不加噪，保持原句长度/增益/上下文，不做裁片，不重新归一化。shifted sham同一mask平移到不重叠最近前载（若不够则后载）; 所有24 pair/48角色均存在严谨几何，无删除。288新互补PCM、144实际补集验证。原始残差扰动的only/outside能量之和未必1（taper交叉项）；报告各自真实剂量而不宣称正交。窄body only能量中位 Piper .1584、Kitten .1104；sham only .1593/.1164，宽guard .2672/.1955，近似等能量对照而非强制相等；剩余噪声中位窄 .8382/.8871，sham .8372/.8810，宽 .7292/.8019。
 
另外同48实际原句，r在FFT 0–2/2–8kHz严格分频，高保护或低保护固定0.4幅度（约−7.96dB），另一频段补偿到同原残差总能量，固定原clean/gain、不改变全句SNR。96个实际频带PCM，能量比0.999994~1.000006，无rail。频带保护同时会提高另一频段噪声，不能将比较解释为单独高频因素。非因果oracle已知残差，不是部署降噪。
 
## 实际模型结果
固定V1353官方Parakeet CC-BY4.0 pinned revision c71fb9dd741f3f98f5149db796c59affd29341f3、四资产hash及same decode contract。384新实际free inference（288互补+96频谱），四冻结学生1536新forward。同48原始的clean/white5 V1353实际回执96 teacher/384 student原样SHA复用，无重跑。全部相同词、声线、原句/增益、无提示；strict spelling只是独立观察器，不是发音真值。每格24角色、12 pair。
 
| 条件 | Piper expected / both pairs | Kitten expected / both pairs |
|---|---:|---:|
| Clean | 21 / 10 | 22 / 10 |
| White5 | 10 / 4 | 1 / 0 |
| 窄 body-only noise（上下文干净） | 12 / 3 | 5 / 1 |
| 窄 outside-only noise（词体干净） | 14 / 5 | 5 / 1 |
| 宽+80ms body-only | 11 / 3 | 5 / 1 |
| 宽+80ms outside-only | 19 / 8 | 16 / 6 |
| 平移同长度 sham-only | 19 / 8 | 19 / 8 |
| 平移 sham-outside | 10 / 3 | 0 / 0 |
| 同总能量高频保护 | 10 / 4 | 5 / 0 |
| 同总能量低频保护 | 14 / 4 | 4 / 0 |
 
1. 上下文清洗对 Kitten 有少量帮助（1→5），但将扰动限制到词体区，即使总体残差仅11.0%，仍远弱于近似等剂量的异位sham 19/24。相反移除body±80ms内扰动，保留约80.2%全局噪声，Kitten1→16、Piper10→19。Kitten原clean正确而white5失败21例，此宽区清洗救回14；Piper 11例救9。窄→宽outside配对净+5/+11个角色，pair正/负/平Piper4/0/8、Kitten8/0/4。窄body-only对sham-only净−7/−14，pair正/负/平0/6/6与1/8/3。12 pair内符号随机化描述性双侧 .03125/.01172及宽窄outside .125/.0078125；未多重校正、不是独立盲试因果认证。高频遮蔽/词体周边局部区域是真实重要因子；宽区会包含邻音、转移边界，不证明native精确时标。
2. 同宽带剂量高频保护在Piper不增（10→10），Kitten1→5；低频保护Piper10→14，Kitten1→4。两根均无双角色稳定噪声恢复。该频带对照通过增加另一频带噪声保持总能量，高频相对低频不是纯单因果比较；不能把高频问题简单转化为固定高频增益。
3. 小模型即使获得理想宽body保护仍显著弱于teacher。warm_dense在Piper宽outside严格critical top9/24，全部同长竞争path winner18/24、绝对open代理3/24；Kitten8/24、18/24、1/24；warm_pair 7/18/2及9/19/1。强观察器正确19/16时，warm_dense绝对open3/1、warm_pair2/1。两个同总能量频带条件均warm_dense/warm_pair absolute open0/24每根（scratch Kitten high 1/24），不晋升。并非实际全流FAR，也未重训、无产品接受声明。
 
## 自动测试与决策
5 focused tests普通/-O/-OO全部通过，归档144实际互补对和96同能量频带重读校验普通/-O/-OO通过；零rail。无新增部署参数/运行时，非因果oracle无法进行端侧资源推断。
 
建议转向显式连续时长、完整词与背景监督：在原训练分区另做成对同波形局部/上下文掩蔽、随机位置和频谱扰动，保持全真实噪声为主要训练及验证条件；对已知合成标记置信度与真实PCM边界留裕度，联合完整连续phone序列和未起效/非词体背景负例，不将已暴露CHECK或观察器错误样本删掉。高频保护及宽区恢复仅用于定位机制，非训练质量证明。不再以全局SNR或模型阈值单一调节代替解决局部声学/绝对开放证据。
 
复现：恢复V1352 PCM/marks/weights、V1353 observer与student回执/固定依赖；按照V1353资产receipt恢复固定公开观察器。执行 mix.py、bands.py、observer.py、student.py、aggregate.py；普通/-O/-OO执行 test_mix.py、verify_real.py。原始归档由用户私有留存。
