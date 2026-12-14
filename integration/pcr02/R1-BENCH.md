# PCR02 R1 免复制与 CPU 对照

**历史结果说明**　旧版 view 将声明为字节数组的模型直接传给借用接口，不符合该接口的存储约定。旧版数据仅留作排查，勿用于发布判断。当前代码通过只读映射获取模型，见 [修正后的基线与 INT16 对照](R1-I16.md)。

仅限非商业研究。固定输入、基础构建与限制见 R1.md。包内候选采用 block4 和免复制构造，未修改默认方案。不要覆盖业务程序。

## 重建

在仓库根目录按 R1.md 初始化 M 与全新 D。copy 使用原 qhead8/par4，view 使用 borrowed_weights，block2、block4 使用 cpu_opt。后三者均加 PCR02_R1_VIEW=ON。以下命令重建 block4，改用 view 时替换生成器并去掉 --kernel 参数。每个变体使用独立目录。

```sh
python3 -I -S -B research/r1_stream_c/cpu_opt/materialize.py --repo . --output "$D/block4" --kernel block4 --model "$M/model.f32le" --frontend "$M/frontend.f32le"
cmake -S integration/pcr02 -B "$D/host-block4" -DPCR02_R1_SDK="$D/block4" -DPCR02_R1_VIEW=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/host-block4" -j3
"$D/host-block4/pcr02_replay" --self-test
python3 -B tools/codex_assets/pcr02_r1_stress.py --root build/himia-hardneg-20260928 --replay "$D/host-block4/pcr02_replay"
python3 -B tools/codex_assets/pcr02_r1_compare.py --reference "$D/refbuild/r1_fsmn_pcm" --replay "$D/host-block4/pcr02_replay" --model-dir "$M" --spark --manifest build/himia-hardneg-20260928/spark18-references.jsonl --audio build/spark-tts-20260928 --tail-ms 1000
```

## 板端对照

使用同一工具链和 R1.md 中 ARM 参数。每次新进程按 Qwen20 清单顺序串接 20 条已核验 PCM，不加静音、不重置，34.96 秒。以 nice 10 独立运行，顺序 copy、view、block2、block4，再反序各运行一次。运行中的业务和频率未固定，结果仅用于筛选。各次输出均为 9 个候选，事件 JSON 行以 LF 结尾的 SHA256 为 ceeaf6f5e90e926eacd0bacb20885e6758b278e5079ee761240827973e3a7764。未验证所有浮点输出逐位一致。

| 版本 | 两次 CPU 时间合计 / 音频总时长 | 峰值 RSS KiB（前/后） | 超过 40 ms 的块 / 1748 | P99 毫秒上界（前/后） |
|---|---:|---:|---:|---:|
| copy | 30.64% | 5176 / 5184 | 22 | 31 / 51 |
| view | 30.84% | 3432 / 2908 | 29 | 31 / 50 |
| block2 | 29.08% | 2908 / 3428 | 15 | 29 / 44 |
| block4 | 27.89% | 2784 / 2832 | 4 | 26 / 36 |

回放工具只对完整的 1280 字节输入统计分位数，毫秒向上取整，1001 表示超过 1000 ms，零块时无有效分位数。超时块不等同于业务丢帧。

## 主机声学检查

Qwen20 完整词命中 8/10，补尾无变化。Spark18 在原片结束时命中 3/12，补 1000 ms 静音后 9/12。两组均有漏检，对照工具返回 1。参考与 block4 词 ID、输入依赖采样点一致。追加静音只用于诊断，不改变线上喂流或宣称词尾延迟。

HI-MIA-CW 既有清单内 15 名说话人、7006 条录音共 10105.5033125 秒。主机按说话人分组连续回放，view 和 block4 均无候选。此语料围绕其他唤醒词，不能替代真实场景长时评测。测试工具仅输出汇总，输入数据不随包分发。
