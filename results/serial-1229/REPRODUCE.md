# 怎样复查一项结果

## 在工作区查看一组

[离线表](VIEW.html) 的“按问题查看”菜单提供 17 个固定对照，可直接打开八项训练简化检查，并查看总体、小目标和逐图结果。自选下拉框只允许同一图像划分互相比。每个编号的结论在 notes 下，开展前写的方案带 `-plan` 后缀。服务器窗口时间和原始执行参数见对应 `runs/编号/` 下的 start、end、command 和 status。run.log 为本次原始日志。出现失败的运行会留下单独编号，不覆盖。

[逐项台账](LEDGER.md) 中的“明细”链接到独立核验的 JSON。每次编码所得每图记录存放在 `runs/编号/hold/rows.json` 或 `runs/编号/test/rows.json`，同级 frames 是该次实际文件。每对文件均包括真实的 L 与待测方法。每行保留解码后目标和背景误差、修改数、目标实例、SHA-256 和字节。编码耗时不含事后的独立解码和复核。真实 L 被编码器用作上限及安全回退，因选中修改不合格而交付原文件计为平局。

在仓库根目录执行单项离线核验即可。例如用 NumPy 检查无教师 U08 和 E00 的原始文件、生成同图比较。第二条可额外与某一指定条件比较。

```bash
D=results/serial-1229
python3 "$D/code/report.py" U08 E00 --split hold
python3 "$D/code/paired_cli.py" U08 T01 --split hold
```

第一条会更新该项的 verified.json 以及派生的汇总表。复原原记录时，第二个参数应为 metrics.csv 的 parent 字段，本例为 E00。对照的差值使用底层总平方误差直接相除后取对数。不能从两组各自的区间端点相减求区间。区间反映同一批图像的配对变化，不反映新的训练随机性。相同种子成对核对见 [多种子脚本](code/confirm_multi.py)。

## 两种小目标统计

[整表](metrics.csv) 中的 `instance` 和 `small` 保留原程序的实例等权定义。每个目标先除以自己的面积，累加目标的均方误差，再求 L 和当前方法的比值并换算 dB。报告中标明“合并”或“≤16 像素”的各表使用同一面积范围内的总平方误差，按像素合并。两种分母的权重不同。例如 M07 在开发集的 34 个小目标上，前者 +2.060 dB，后者 +1.967 dB。复核主指标时始终使用全部目标的合并误差。小目标的两种读数也可以并排查看[训练预算表](necessary_budget.csv)的 `small_per_instance` 和 `small`。

## 用一张 GPU 单独重做一组

训练用的原始图、FTIC-L、检测掩码和预先采集的响应库仍在原实验环境。工作区没有把全部训练集打包进来。下面的命令使用已安装原依赖的 Bitahub 环境。不要覆盖旧实验编号。`one.sh` 只接受一个任务，本地文件锁和共享盘占用目录防止两个任务同时占用 GPU，详见[恢复记录](RECOVERY.md)，实验目录必须尚不存在。要再跑一项，先核对上一项日志和文件。

```bash
cd /FLIC/distill-z1
source serial-1229/code/env.sh
bash "$N/code/one.sh" RecheckU08 bash "$N/code/train_one.sh" --objective linear --epochs 14 --start scratch --seed 1729
```

若要复现动作训练的最小实现，见 [训练说明](TRAIN_DIRECT.md)。只重新编码而不重训时，沿用 E00 的一套权重即可。

```bash
cd /FLIC/distill-z1
source serial-1229/code/env.sh
bash "$N/code/one.sh" RecheckOriginal python3 -u "$N/code/evaluate.py"
```

旧动作权重来自原机器的 dynamic-1227 等目录。每份 manifest 锁定模板、空间模型和动作权重，suite 记录观测、预测器、Delta 及相关哈希。测试入口强制检查事前锁定的两个哈希和方法编号，一处修改都会改变校验值。新增复现实验如果改变编号，应另作冻结记录。历史独立编码入口使用 external.json 记录原脚本、候选和对应的权重。

## 证据等级

* 有实际新文件时，核验 FLX1 头、大小、哈希、按图限长、解码记录、实例累加、与同图 L 的一致性。只有这种条件进入主要比较。
* 有完整训练资产时，使用历史的输入、种子、更新预算和验证逻辑重训。旧选轮、固定末轮和控制预算的新训练分别标明。只采用旧数据时明确指出。
* 只保留归档表的试验按旧逐图数据重算。其 GT 统计和文件摘要是过去的记录。它们不能替代新的端到端运行。异构主干、曾采用 1% 全图门槛的条件、使用真实观测的比较均另列。
* [推理包](encoder/README.md) 只包含复现实验需要的若干零次合成入口，训练和完整历史档案不影响独立推理。

## 只用本地文件复核整表

在完整工作区或核验压缩包解压得到的根目录中运行。以下脚本均不训练也不发起服务器任务。Python 3.11 和 NumPy 足以完成前几项，交互表的事件测试另用 Node.js。记录核验脚本会在本地重建对应 CSV 和 JSON。若要检查压缩包的初始完整性，请先在解压根目录执行 `sha256sum --check --quiet SHA256SUMS`。

```bash
D=results/serial-1229
python3 "$D/code/record_check.py"
python3 "$D/code/check_metrics.py"
python3 "$D/code/upstream_review.py"
python3 "$D/code/direct_boundary.py"
python3 "$D/code/necessity.py"
python3 "$D/code/proxy_budget.py"
python3 "$D/code/direct_interaction.py"
python3 "$D/code/packet_audit.py"
python3 "$D/code/saturday_search.py"
python3 "$D/code/older_check.py" archive
python3 "$D/code/older_pairs.py" all
python3 "$D/code/saturday_archive.py"
python3 "$D/code/a_cap_audit.py"
python3 "$D/code/a_packet_check.py"
python3 "$D/code/side_fit_check.py"
python3 "$D/code/side_check.py" SA26
node "$D/code/test_viewer.cjs"
```

* [交付与运行次序](code/record_check.py) 逐文件检查哈希、大小、头、逐图上限、解码记录、同一张原 L、时间不重叠以及先前决策是否早于下一项。主表有 82,512 个文件，含 L 和交付各 41,256 个。交互比较以实际图像划分为边界。
* [统计重算](code/check_metrics.py) 从每组交付行重新计算 279 组主指标、800 个配对对比及其区间。离线核对使用采集时的解码亮度哈希和误差统计。若需从每个文件重新生成完整像素，还需要 FTIC-L 模型及解码环境。
* 上游核验比较训练配置、历史权重、本次权重、训练记录以及推理加载清单。J06 在重新生成标签并训练后权重有差异，J07 保留原版其他文件，只重测这一处改变。
* [八项简化](NECESSITY.md)按预先登记的 8 个总体对照重新计算同时区间。另有 4 个固定动作权重的部署条件，可从[交互复算](direct_interaction.csv)核对初始误差与增量估计的配合。它是事后比较。
* 周六分支按原协议独立比较。SA01 完成搜索后导出脚本导入同名模块失败。SA01R 固定模块查找路径，从已写出的 32 个文件导出评分。其时间和轨迹来自 SA01。周六分支的 12,080 个文件以及旧记录、基准模型和合规方式见[单独记录](SATURDAY.md)。[附加码流核验](code/a_packet_check.py)读取实际文件、分离主流与附加数据并按图重新计算长度和交付。离线脚本读取此前解码所得误差，不再调用 GPU。


## 数值核对精度

打包前对原始文件逐个计算 SHA-256，解开后的文件要求完全一致。用 NumPy 1.26.4 产出的派生表在 NumPy 2.3.5 重算时，对数和分位数等小数末位可能有舍入差。核验时对每份出现舍入差的表分别打印最大绝对差。核验脚本对这些派生小数允许的绝对差为 10⁻¹²。图像名、条件名、文件、摘要、整数计数和原始模型仍按原有精度核验，不使用该容差。模型有差值时另做记录，如 J06。

