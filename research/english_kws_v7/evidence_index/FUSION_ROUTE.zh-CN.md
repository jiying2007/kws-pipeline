# V1273–V1275：真实 ZIPA 直接融合路径定位及匹配训练

参考 [Zipformer](https://arxiv.org/abs/2310.11230)、[activation patching](https://arxiv.org/abs/2404.15255)、[噪声鲁棒表征学习](https://arxiv.org/abs/2201.08930)。均为独立科研诊断，非论文复现。

真实Large六个编码宽度512/512/768/1024/768/512；原生融合通道[0:512]来自零基stack5，[512:768]来自4，[768:1024]来自3。V1272的12个linears只在stack4/5，确实未直接更改stack3切片，但声学重要性必须真实验证。三路实际source sentinel精确通过。

历史V1271 context0同物理0/+160ms、72普通物理slot，144匹配裁切，clean/noise每条自身供体，无新目标。288实际原生完整前向、1152真实head前向、145152精确路径；全clean/noisy donor parity 288次最大0，与V1272 baseline评分最大差3.1281193635379623e-07、finite masks完全一致。

8种mask B完整+开放：{'0': 0, '1': 7, '2': 0, '3': 7, '4': 0, '5': 7, '6': 0, '7': 7} /10；仅stack5清洁(1)即7/10，与all clean(7)相同；stack3清洁(4)仍0/10并使一删除负例两裁切误触；stack5清洁清除共享V1272删除回归。B签名路径margin平均效应 stack5 0.6340294245141151、stack4 0.02232809292235701、stack3 0.012295916594868474。供体是不可部署的oracle，不证明这个声学信息可从噪声输入恢复。全CTC head静态权重平方范数stack5占0.1166368050467838，不是激活重要性的代理。

聚合 SHA 3906d3ece71717b86a30cbaefc7d7c6c3cedb0f8aaeb1b943d74261bac2e911d

## 真正训练而非供体

217个已冻结合成TRAIN pair (99 wide/60 A/58 B)，434原生完整前向、434真正head no-op parity，物理同裁切0/+160；两197248参数臂，仅修改直接512，另一512逐值不变；同预算256 updates×4呈现/臂，共512更新、2048呈现。直接输入仅stack5 vs跨band输入，真实head完整路径、foil margin、同物理配对latent reconstruction。候选SHA [('direct', '70910d8ff6d22b1cfe7d18bf356f33764c4a4ca1cde9c982b73f37ac0508d8cf'), ('cross', 'ebb3014ecae2f8de3660c9a49aa3be23a4170e16b5c09bedf4866ed9c4ad543b')]；冻结原始CAL不改。

两个历史普通board真实原生前向672、候选head前向1344、路径205632，无目标；完整+open结果 [('prior1271', 'clean|base', '2/2', '7/10', 1), ('prior1271', 'clean|direct', '2/2', '8/10', 2), ('prior1271', 'clean|cross', '2/2', '8/10', 1), ('prior1271', 'noise|base', '1/2', '0/10', 1), ('prior1271', 'noise|direct', '1/2', '1/10', 0), ('prior1271', 'noise|cross', '1/2', '0/10', 0), ('prior1269B', 'clean|base', 'n/a', '8/14', 1), ('prior1269B', 'clean|direct', 'n/a', '8/14', 2), ('prior1269B', 'clean|cross', 'n/a', '9/14', 1), ('prior1269B', 'noise|base', 'n/a', '2/14', 1), ('prior1269B', 'noise|direct', 'n/a', '1/14', 1), ('prior1269B', 'noise|cross', 'n/a', '1/14', 0)]。未出现跨两个源的稳定B group；两个候选均淘汰。

聚合 SHA 3ca4a5319dba0dd4e1732b43e06b1a354992cad39498d804f7748ec19a14f0c7

缓存同217 TRAIN pair真实stack5入口及实得mask，不猜测mask。真实全原生前向434、stack无适配前向434、head无适配前向434，stack与既有融合直接band最大差0.0、head差0.0。两候选各122880参数，rank120有界入口残差与真实末栈全四block十二投影rank8 LoRA，同V1274训练计划。候选SHA [('entry', 'ad61749fe62e9e79dccca34b17121fd4cf87527fc320b255c4204ee4147d5784'), ('ff', '2f608a2b2c4211da871bbe95fc3540fc6abe6f27f76ab84db1f2ea640fbe6a5a')]。

两臂各256更新/1024呈现、真实末栈前向+反向各1024，确切head路径 13312。两历史board原生672前向（真实冻结输入缓存），原始stack no-op 672，候选stack 1344，head 1344；完整+开放结果 [('prior1271', 'clean|base', '2/2', '7/10', 1), ('prior1271', 'clean|entry', '2/2', '8/10', 1), ('prior1271', 'clean|ff', '2/2', '8/10', 1), ('prior1271', 'noise|base', '1/2', '0/10', 1), ('prior1271', 'noise|entry', '1/2', '0/10', 1), ('prior1271', 'noise|ff', '1/2', '2/10', 2), ('prior1269B', 'clean|base', 'n/a', '8/14', 1), ('prior1269B', 'clean|entry', 'n/a', '9/14', 2), ('prior1269B', 'clean|ff', 'n/a', '8/14', 2), ('prior1269B', 'noise|base', 'n/a', '2/14', 1), ('prior1269B', 'noise|entry', 'n/a', '4/14', 1), ('prior1269B', 'noise|ff', 'n/a', '3/14', 3)]。REJECTED: entry does not improve primary noisy board; FF improves B in both noisy boards but false-query counts rise 1→2 and 1→3, with shared persistent deletion regression. No joint promotion.；FF仅次板一个双根组，主板0；主板既往删除回归FF两裁切均触发；entry次板4/14但主板0/10。

聚合 SHA cf19f89754e7607753dcde7444eeed8e853662c1137c4beec5aaab9ca74e6096

| Stage | Board | Arm/condition | A complete+open | B complete+open | false query count |
|---|---|---|---:|---:|---:|
|V1274|prior1271|clean base|2/2|7/10|1|
|V1274|prior1271|clean direct|2/2|8/10|2|
|V1274|prior1271|clean cross|2/2|8/10|1|
|V1274|prior1271|noise base|1/2|0/10|1|
|V1274|prior1271|noise direct|1/2|1/10|0|
|V1274|prior1271|noise cross|1/2|0/10|0|
|V1274|prior1269B|clean base|n/a|8/14|1|
|V1274|prior1269B|clean direct|n/a|8/14|2|
|V1274|prior1269B|clean cross|n/a|9/14|1|
|V1274|prior1269B|noise base|n/a|2/14|1|
|V1274|prior1269B|noise direct|n/a|1/14|1|
|V1274|prior1269B|noise cross|n/a|1/14|0|
|V1275|prior1271|clean base|2/2|7/10|1|
|V1275|prior1271|clean entry|2/2|8/10|1|
|V1275|prior1271|clean ff|2/2|8/10|1|
|V1275|prior1271|noise base|1/2|0/10|1|
|V1275|prior1271|noise entry|1/2|0/10|1|
|V1275|prior1271|noise ff|1/2|2/10|2|
|V1275|prior1269B|clean base|n/a|8/14|1|
|V1275|prior1269B|clean entry|n/a|9/14|2|
|V1275|prior1269B|clean ff|n/a|8/14|2|
|V1275|prior1269B|noise base|n/a|2/14|1|
|V1275|prior1269B|noise entry|n/a|4/14|1|
|V1275|prior1269B|noise ff|n/a|3/14|3|

总计 2500 次真实完整原生编码器前向、1024 次优化更新、4096 次训练呈现、583040 次精确CTC路径计算，33项 focused tests。训练及host推理资源见聚合回执；非SSC305。

两历史board均暴露，不能视为正式目标独立验收，不声称真实 FAR 或 SSC305。

[复现](FUSION_ROUTE_REPRODUCE.md) · [三路诊断](fusion-route-aggregate.json) · [定向输出](route-repair-aggregate.json) · [原生末栈](stack-repair-aggregate.json)。
