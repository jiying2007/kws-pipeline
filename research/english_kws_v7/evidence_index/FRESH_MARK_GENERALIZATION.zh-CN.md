# V1317：固定时标跨词族及噪声泛化
基线 a3e9d3840cae9957431b498ba54f47d1459cc6a5。12普通词族，VB/RM/SZ各4；两角色、两新载句、四声线交叉192实际PCM；仅相对V1308/V1310词族新，Kitten既有voice，Piper近期板新600/601原始模型SHA固定，标记patch6次原图确定性输出max0。未用用户目标词、未训练真人数据。固定上一轮Piper−412、Kitten−740采样，未在本轮重校准，同完整120ms可见release、prefix RMS，10/5dB fresh独立随机噪声，不能解释为同一噪声仅改变强度。 
   
固定校准前→后（两根合计64/contrast/cond）：英文VB clean 0→20,10dB 0→21,5dB 0→14（两root噪声正确全V，B零）；Latin VB 1→24,3→17,2→8。English RM 26→53,1→8,0→3，SZ 35→50,28→43,13→29。Latin在部分Piper SZ反而下降；root固定offset不能当通用音素标准。完整VB原生open exact English clean/noise 0/0 of64，Latin 0/0，relative English 40/32，Latin 40/36。

已恢复原固定TIMIT-large，固定family0 32 V/B实际前向；unique free triplet independent clean/noise支持 10/16、5/16；clean native/calibrated对独立anchor的中位绝对差 800.0/88.5 samples（仅unique triplet，不是真值）。 新轻量TIMIT-base模型卡PER95.35%，BOS/EOS补充词表从官方固定文件核验，160例无unique triplet的日志后取消余下，未保存逐条后验，不用于资格判断。整段MBFA使用全可见RMS，不是线上流式。实际有完整推理receipt的例数 2592，另160弱观察器已记录下界。未做模型训练/阈值变化/产品验收。
 
公开保留聚合、可复用角色配对指标、3项单测三模式及固定输入设计，私有保留生成波形/时间标记、实际代码、后验、权重SHA及失败研究。下一步不使用一个通用偏移拟合所有角色，先在独立DEVELOPMENT建立可靠的声学时序标签，再在新独立词族验证，噪声B仍是主阻塞。
