# 英文 KWS 实验索引收敛

本批收录可复用的离线算法、自动测试和实验索引。根索引来源为 [#945](https://github.com/jiying2007/kws-pipeline/pull/945)，原始候选提交 `8e8d4c9e5a5628eb2f189b2afd9e31d06065044a`。后续 23 个 PR 头均为 [#970](https://github.com/jiying2007/kws-pipeline/pull/970) 原始候选 `674728406c2b5853477c08e133fb4efec4108bcd` 的祖先或该候选本身。两个原始候选分别通过 `archive/english-evidence-pr945` 和 `archive/english-evidence-pr947-970` 保留。

后续 PR 为 #947、#948、#949、#950、#951、#952、#953、#954、#955、#956、#957、#958、#959、#960、#961、#962、#963、#964、#965、#966、#968、#969、#970。版本结论、输入指纹、反例和复算步骤见 [实验说明](README.md)及 [机器索引](index.json)。历史失败和未验证项仍按原证据范围记录。

在具备锁定 NumPy 和 SciPy 的 Python 3.12 环境中，从仓库根目录运行：

```sh
python3 -B research/english_kws_v7/evidence_index/verify.py index
python3 -B research/english_kws_v7/evidence_index/test_verify.py
python3 -B research/english_kws_v7/evidence_index/test_qbye.py
python3 -B research/english_kws_v7/evidence_index/test_numpy_native_trainability.py
```

CI 也以 `-O` 和 `-OO` 运行索引和数值测试。正式训练、独立真实语音和目标板指标仍由各自验收记录承载。

本次主仓收敛同时包含 V7 数值保护（[#939](https://github.com/jiying2007/kws-pipeline/pull/939)、[#943](https://github.com/jiying2007/kws-pipeline/pull/943)）和 PCR02 紧凑 Mel 复用（[#979](https://github.com/jiying2007/kws-pipeline/pull/979)）。各 PR 保留原始候选及独立测试，集成树基线为 `fe214785113e5389c252c307892d1b4e5541b8e5`。
