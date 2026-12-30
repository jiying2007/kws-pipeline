# V1307：对数Mel能量保留消融（淘汰）
复用 V1306 固定旧PCM与noise seed，所有144原始去均值Mel特征SHA和1728噪声/量化PCM SHA完全匹配。参考 [Coleman: Acoustic structure of consonants](https://www.phon.ox.ac.uk/jcoleman/consonant_acoustics.htm)、[Jongman et al.](https://pubmed.ncbi.nlm.nih.gov/11008825/)；闭塞、瞬态和持续摩擦的能量结构可能有判别性，但不是各说话者固定规则。

固定Householder正交矩阵将40 log-Mel分成39个无均值形状坐标和最后一维sqrt(40)倍频带均值。按统一DEV标准化后保留最后一维或置零，两个40D输入同样7075参数CNN、DEV资格63条、相同初始化及固定批次抽样，另设相邻能量训练但相同mark测试控制。每臂256实际更新，3单元测试三模式。无需新语料。以完整旧CONFIRM72为分母，重复噪声视图非独立样本，绝非新确认。

5dB全体shape-zero 140/216→energy144/216，10dB150→142；V/B 5dB35/72→37/72，与近邻能量训练模型同mark测试一样；clean12/24无变化，0dB39→35。进一步按角色/源核查：clean Piper两类全部预测V，Little全预测B，完全声源混淆。5dB新增2正确都来自Piper V，Little V0/12、B12/12未变。局部实际量化SNR（残差=混合PCM−同增益量化干净PCM）在V/B 5dB标称条件的范围4.16–11.76dB、中位8.72dB。总渲染SNR不能替代真实局部SNR，且在这一批词中无“弱摩擦一定低SNR”的证据。拒绝把能量保留当改善；下一步优先同族跨carrier和词首/词中真实生成发音资格，强制按source/phone pair平衡，不以提高声源分类率代替音素辨别。原始源哈希、特征、权重及逐源证据私有保留；公开代码为可复用正交特征与SNR度量。
