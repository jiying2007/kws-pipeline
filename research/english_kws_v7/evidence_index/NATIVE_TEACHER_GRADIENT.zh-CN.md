# V1270：真实 ZIPA 教师梯度准入

固定[官方代码](https://github.com/lingjzhu/zipa/tree/21e9e8aa4cc6c130cb05d836a1979886f9245302)与[Small发布](https://huggingface.co/anyspeech/zipa-small-crctc-500k/tree/dfe87c97662606fa6db90ad06f627d4363314744)。

官方ZIPA源码21e9e8aa九文件git blob逐值验证，Small模型dfe87c9固定PTH256671859B、FP32 ONNX260267872B、token一致，CC BY4.0。冻结eval-only采用源代码trace分支的SwooshL/R和融合activation-linear，去掉k2依赖，不stub；official转换去训练专用模块，state key不变。strict64,059,253参数。12 focused tests；random smoke仅运行能力非声学验证。

实际24对PTH/FP32 ONNX同PCM同singleton fbank，有效1934行argmax全同、max logp 0.0001354217529296875，完整词/foil最大差4.76837158203125e-06，赢家差0。

真实Small CTC与C exact scorer差1.0195569162263496e-06，8 ordinary held×3方向×2步长，归一化真实路径及固定foil margin，104真实前向，416 torch paths；{'actual_path': {'n': 24, 'max_abs': 0.031056702136993408, 'median_abs': 7.353723049163818e-05, 'pearson': 0.9998923069171031, 'above_noise': 24, 'sign_agree_above_noise': 24, 'finite_difference_stability_median': 0.00019421180089312928}, 'actual_vs_fixed_alternative': {'n': 24, 'max_abs': 0.008568823337554932, 'median_abs': 5.373544991016388e-05, 'pearson': 0.999954230552888, 'above_noise': 19, 'sign_agree_above_noise': 19, 'finite_difference_stability_median': 0.00018477439880371094}}。一遍JSON序列化错误产生104次未入有效量的实际前向，已修复再跑。

既往暴露板608真实Small FP32前向，冻结旧CAL/候选不放松；Bclean Small6/14 false1 vs Large11/14 false1，B10 nominal1/14 false1、160ms0/14 false0，B20 5/14 false0。Small不足作为更强声学教师，只是可微工程夹具；不晋升、不训练目标。聚合SHA f818bd75be9893dfac2b6ac3b7d71af2ed2bd23ba404b7c16e66097f240f33dc

[复现](NATIVE_TEACHER_REPRODUCE.md)；[聚合](native-teacher-gradient-aggregate.json)。未达目标词或产品验收。
