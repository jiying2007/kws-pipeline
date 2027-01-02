# V1360 全 TRAIN 词典自适应困难负例
**结论：两候选均淘汰。** 动态筛选找到了更多高损失负例，但没有改善独立连续流的绝对召回与拒绝共同门禁。保留算法及精确加速，不晋升权重。
 
|固定分数门|V1356 基线 正/误|静态 正/误|动态 正/误|
|---|---:|---:|---:|
|0.10|12/13|9/10|9/9|
|0.125|10/9|10/5|8/5|
|0.15|9/8|8/5|7/5|
|0.20|9/3|4/5|3/5|
|0.275|6/2|3/1|2/1|
|0.40|1/0|0/0|0/0|

独立普通词合成板每臂96意图、382.427s，不能视为自然语音FAR或双唤醒产品验收。0.10动态FRR90.625%，仅比静态少1误触，且相同8个命中、丢1获1；基线12命中。0.20动态比基线少6命中、多2误触。动态损失更高不等于模型更好。

## 复现与资源
- 详见 PROTOCOL.zh-CN.md、public-aggregate.json（含训练 SHA、冻结 SHA、按组事件、配对和 CPU 结果）。
- 复用 V1356、V1357、V1358 所登记的依赖、固定模型及授权合成数据； TRAIN 与 CHECK 严格独立。先运行 select_check.py，再分别 render_check.py piper/kitten，prepare_check.py，observer.py；训练 mine_all.py static/adaptive；运行 evaluate_fresh.py、verify_fresh.py、aggregate.py、bench.py 分别传 baseline/static/adaptive；compare.py。需要已登记的私有数据资产，公共仓库不含音频或权重。
- python test_adaptive.py 与 test_partition.py 六测试通过；test_fast_real.py 实际四音频上2844格最大误差2.665e-15，原始DP 5.14x CPU加速，不是完整训练或运行时加速；末端近零分数不影响预定.06筛选。原进程在静态完整checkpoint后终止，仅使用加速DP重启动态组，feature/schedule/lexical SHA相同。
- 三组相同23400参数，无附加部署网络；host CPU encoder 1.125/1.012/1.265 ms/s，raw+routing 8.928/9.299/8.580，full partition 45.241/46.758/45.541。非ARM真机；V3产品验收暂缓。
- 失败记录：动态457/3840，条件负损失提高5.74x，仍无法弥补声学完整性。停止当前分区头同类负例/阈值循环，优先升级因果声学表示和更广泛纯合成声源；以冻结强教师可分性/绝对事件支持诊断筛选代际，不降低门禁。
