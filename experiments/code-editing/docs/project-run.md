# 项目补充实验复跑

先按 how-to.md 准备模型、公开输入、编码器和确定性 GPU 设置。下列命令以独立的实验工作目录为起点，分别使用训练切分、测试切分。每次选帧只看原始像素、预测图、估计码率、实际完整帧和解码误差。测试指标由另一个程序读取标注。这里的项目变体及筛选与 Gao、Li 两篇论文各自的设定分开。

## 训练切分的两个问题

先在固定训练切分的前 16 张图查看局部退火。换成与 Z 一致的预测权重，用相同亮度误差评价。其次试验每次同时修改主潜变量两个整数的方案。文件结构、超先验及解码器不变。任一次断点恢复都应保持输入、设备、初始化及环境完全相同。

~~~bash
python src/roi_sga.py --prefix P100 --split train --n 16 --groups Whole,Local,Switch,STE --steps 100
pilot=(P100_Whole P100_Local P100_Switch P100_STE)
python ops/screen.py pilot16 16 "${pilot[@]}"
python src/train_z.py --n 16 --tag TrainZ
python ops/screen.py train_screen 16 "${pilot[@]}" TrainZ
python src/test_joint.py
python src/joint.py --prefix Tr --n 16 --split train --methods ControlZ,Control18,Pair16,LongZ
python ops/union.py TrainZ TrPair16 TrMix --split train --n 16
joint=(TrainZ TrControlZ TrControl18 TrPair16 TrLongZ TrMix)
python ops/screen.py joint_train 16 "${joint[@]}"
python ops/joint_stats.py joint_train train 16 "${joint[@]}"
~~~

全图和局部退火在相同的原始活跃通道上比较。TrainZ 是此前项目的固定整数搜索。TrControlZ 重新实现相同策略，每张都检查是否能得到相同的原始码流和最终文件。TrControl18 去掉六个单点候选，TrPair16 用六个联合修改补足，TrLongZ 只把 Z 的轮数上限增加到 32，TrMix 需要先生成 Z 和联合搜索，再按预测加权误差二选一。搜索预算的记录包括实际评估数、试编码数及改动项。训练过程中的程序名指数据切分，全部网络权重冻结。

## 固定顺序的测试输入

在同一目录内先完成 100 步、权重消融、A 参考及整数位置记录。W100_naive 和 Zlocal 分别是同权重图退火、整数搜索的参照。已生成的参考码流要保留。

~~~bash
python src/roi_sga.py --prefix Project --split test --n 32 --groups Whole,Local,Switch,STE --steps 100
local_tags=(Project_Whole Project_Local Project_Switch Project_STE W100_naive Zlocal)
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh local32 "${local_tags[@]}"
python src/joint.py --prefix T --n 32 --split test --methods Control18,Pair16,LongZ
python ops/union.py Zlocal TPair16 TMix --split test --n 32
other=(Zlocal TControl18 TPair16 TLongZ TMix)
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh joint32 "${other[@]}"
python ops/joint_stats.py joint32 test 32 "${other[@]}"
for table in local32 joint32
do
    python ops/extra.py "$table"
    python ops/rate_gap.py "$table"
    python ops/changes.py "$table"
    python ops/vs_a.py --table "$table"
done
~~~

联合修改的中间评分采用两次单点亮度变化的叠加，实际筛选时仍运行模型。每个有双点建议的轮次都会记录近似得分误差和码长估计误差。若方法只提供最终一个可交付文件，表中 raw 和 cap 一般给出同样的结果。主要比较采用 raw。若首批有收益，再按原顺序剩余 632 张独立检查。不得将首批与已包含它的全量样本累加。

## 按原图划分弱小目标

使用输入文件的原始亮度计算每个目标及周边局部背景的均值。只导出目标属性，计算过程不向编码阶段提供数据。分组定义见 detection.md。带结果的完整资料包已经提供 object_context.csv，可以直接从逐目标表复算。

~~~bash
python ops/context_stats.py --prepare .
python ops/context_stats.py main664
~~~

## 计时与重复性

关闭其他实验计算任务，在同一 GPU 上单进程运行。第 1 张用于预热，随后每张循环轮换各方法的先后次序。默认快照前缀为 Timed。重新测试使用空目录或独立前缀，不能把读入已保存结果当作重新运行。

~~~bash
CE_GRAPH=1 python src/benchmark.py --n 8 --post TPair16 TLongZ TPair32
python ops/timing.py
~~~

计时包含逐图读入、优化、候选存盘、试编码、完整性验证和再次解码。模型与 CUDA 图预先热身，检测器输出已缓存。计时不包含重新运行 MSHNet、DISTS 和真值评测。退火的 100 步实现记录 7 次试编码。Z 的计时包括策略要求的搜索和真实写包。并发实验日志中的每图秒数仅作运行过程的记录。

## 分开验证轮数和双点候选

本小节以 joint_train、joint32 的输出为前提。切换到 32 轮不会改变前 16 轮的生成和评分。前两个命令用于训练切分的预测误差，后续按固定顺序验证首批输入。

~~~bash
python src/paired_budget.py --prefix Tr --split train --n 16
python ops/screen.py pair_train 16 TrainZ TrPair16 TrLongZ TrPair32
python ops/joint_stats.py pair_train train 16 TrainZ TrPair16 TrLongZ TrPair32
python src/paired_budget.py --prefix T --split test --n 32
cross=(Zlocal TPair16 TLongZ TPair32 TMix)
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh factor32 "${cross[@]}"
python ops/joint_stats.py factor32 test 32 "${cross[@]}"
python ops/interaction.py factor32
~~~

在完整的独立实现中，首批 32 张和每个方法单独运行。选定扩大到全测试切分后，可在余下 632 张中复用完全相同的前 16 轮计算。两条路径在试编码前分开。16 轮方案只能取前 16 轮产生的候选，32 轮方案使用前 32 轮候选，各自排序、去重、试编码和实际解码。两套方法的选择不依赖对方的结果。比较耗时用 benchmark.py 中各自独立运行的版本。为了检查复用是否正确，先比较首 6 张训练图的独立与复用版本，逐轮核对候选轨迹、完整文件和量化数组。

~~~bash
python src/shared_pair.py --split train --prefix Check --n 6 --against Tr
python src/shared_pair.py --split test --prefix T --include-long --start 32 --n 632
python ops/union.py Zlocal TPair16 TMix --split test --start 32 --n 632
TRAJECTORIES=1 LIMIT=664 bash ops/evaluate.sh joint664 "${cross[@]}"
python ops/joint_stats.py joint664 test 664 "${cross[@]}"
python ops/interaction.py joint664
for t in factor32 joint664
do
    python ops/extra.py "$t"
    python ops/rate_gap.py "$t"
    python ops/changes.py "$t"
    python ops/vs_a.py --table "$t"
    python ops/robustness.py "$t"
done
python ops/context_stats.py joint664
~~~

若希望所有输入都采用独立版本，可在新目录用 `python src/paired_budget.py --split test --prefix T --methods Pair16,LongZ,Pair32 --start 32 --n 632` 代替 shared_pair.py 的全量生成。观察结果的先后顺序不影响每个文件的独立生成。只有完整的 Z 参考均生成后，才可以批量执行 union.py。

## 整批字节的重新分配

先准备表中全部真实候选及对应参考结果。下列步骤先对合成小样例用穷举验证分组背包，再保存实际选择，随后才调用独立解码与标注评测。这里对每个备选帧核验了文件摘要与完整字节。ops/batch_stats.py 独立复算所选帧，核对原表中的逐图限长选择和每个连通域的误差总和。

~~~bash
python ops/batch_select.py
python ops/batch_select.py poolB B 32 B7 Bfull_li02
python src/score_batch.py poolB
python ops/batch_stats.py poolB balle32
python ops/batch_select.py poolL L 32 L7 Lfull_gao Lfull_li02 Zlocal
python src/score_batch.py poolL
python ops/batch_stats.py poolL grid32
python ops/batch_select.py pool664 L 664 L100_gao L100_naive L100_li02 L100_li Zlocal
python src/score_batch.py pool664
python ops/batch_stats.py pool664 main664
~~~

每个分组只能选一个文件，目标是最小化整批预测加权误差总和。对每张图先删除不可能用于最优解的候选。若某种变化只改变了字节数没有改变预测误差，保留较小文件。以每组最低字节作为起点，剩余容量可取从零到总预算减去这些最低字节之和的每个整数。动态规划遍历每张图，逐一更新不同容量的最小累计误差并记录前一步所选候选。最后反向找到完整交付文件。整批总字节不超过起点，同一批次内的候选必须使用同一组主干权重。附加的组合策略允许 L 对应的解码程序识别 FLX1 和 CEL1 两种文件头。

## 逐目标变化和单图影响

`python ops/robustness.py main664` 从主表选择快照读取连通域误差。逐目标的差值分布由每个目标各自的 PSNR 相减得到。另一个检查先汇总全部目标像素平方误差，再依次扣除每一张图的贡献，计算删一后的增益范围与单图最大影响。不会据此删除任何输入或调整算法。

## 多个已编码的候选之间选择

先准备主表和相同规模的交叉对照表。下列两段使用 32 张的 paired32、factor32 和完整的 main664、joint664。候选选择独立进行。第二步按文件 SHA256 连接相同图像的解码记录，核对已冻结的选择并用相同图像重采样。

~~~bash
python ops/combine.py 32
python ops/combine_stats.py combine32
python ops/combine.py 664
python ops/combine_stats.py combine664
~~~

该实验不再进行新的推理，每张图的最终选择都能追溯到已真实编码、解码过的文件。如果在实际编码过程中使用多路选择，须计入生成各组候选的时间开销。

局部退火项目变体的附加整批核验使用下列命令。每个候选必须已经完成真实编解码。

~~~bash
python ops/batch_select.py poolLocal L 32 Project_Whole Project_Local Project_Switch Project_STE W100_naive Zlocal
python src/score_batch.py poolLocal
python ops/batch_stats.py poolLocal local32
~~~
