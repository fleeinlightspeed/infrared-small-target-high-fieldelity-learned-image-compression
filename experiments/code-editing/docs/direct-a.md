# 以原版 A 为评价基准

2026-12-26 09:09 UTC。在已查看 L 上的首批 32 张、未运行 A 本体加论文优化以前确定以下比较。对 L 的观察激发了本次消融，该批图片仍视为探索样本。A 指项目既有第二阶段训练第 100 轮的原结构模型。权重张量指纹和原始 FLX1 文件分别独立核对。

在 NUDT-SIRST 测试列表前 32 张直接运行 Gao 优化主步长、Li 1∶0.2。都保留 100 步及第 1、5、10、25、50、75、100 步的实际文件，另列 Gao 固定主步长版本。与同一张图的 A 对比，报告原始末步、以 A 每图字节和全图 SSE 的 1.01 倍为上限的选优回退。预测掩码仅用作损失权重和编码端选优，A 的分析变换不接收掩码。与 L 的方法放在相邻行时，L 路线的选优条件仍按 L 确定。单独列出每一行超过 A 的文件个数。增益统一按方法减 A，不能把 L 相对于 A 的差异归因于论文中的优化。

方法简洁性分别报告新增的网络模块、额外检测器或特征网络、是否反传、试编码次数、量化侧信息和解码端变化。比较固定步长与可变步长，判断学习额外量化参数是否值得。单一 RD 点只说明当前运行点的结果。

~~~bash
export CE_STRICT=1 CE_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/anchor_a.py --limit 664 --tag originalA
python src/direct_a.py gao
python src/direct_a.py li02
python src/direct_a.py naive
TRAJECTORIES=32 LIMIT=32 bash ops/evaluate.sh direct32 A100_gao A100_li02 A100_naive
~~~

## 一次修正

2026-12-26 09:14 UTC，已看到 L 的首批实验，未查看以下方法的输出。原版 A 是所有方案的评价基准。新增三个不训练、不在测试时选择超参数的编码端对照。冻结 A 与 MSHNet 的参数。M 为原图上预测概率严格大于 0.5 的像素。三个方法都用原版 A 解码、原版 FLX1 语法。只发送压缩文件，解码器无须检测器。主结果采用一次生成的输出，不按目标、文件大小或真值再次选择。限长回退可单独评测，需额外编码，和单次输出分表列出。

1. 核心锐化。输入 x + 0.25 M ⊙ (x − avg₃(x))，均值池化边缘采取镜像填充。幅度固定为四分之一，使原像素仍主导滤波。只需一次 A 的分析变换。
2. 残差反馈。先用 A 分析、取整并在编码端合成初始重建 r，再对 x + M ⊙ (x − r) 做一次 A 分析。将第一次丢失的预测核心残差加回一次，不做循环。两种像素修正均限制输入到 [0,1]。
3. 单整数修正。令 g 是预测核心的亮度平方误差对量化后主整数 q 的梯度。把改动限制在已激活的主通道及整数 L1 范数不超过 1 的集合。线性目标 ⟨g,d⟩ 的极小化解只需将 |g| 最大的位置沿负梯度方向移动一个整数。超潜变量保持不变。若可行方向均为零则不改。不逐个试编，不做候选排序或多轮优化。一次线性近似可能过冲，直接汇报退化。这个方法需要一次合成和反传。

原始输入预处理、编码数值核验、初步测试和全量测试均以这三项为固定集合。先对冻结训练切分的前 4 张核验原始 A 回读、空提示恒等及位流头部。再用测试清单前 32 张和完整 664 张作对照，另列不含前 32 张的结果。逐图字节与 A 的比较是实测结果，并没有先验限长保证。比较计算量按最小实用路径统计，日志中额外进行的基线复算和逐字节核验单列。统计仍用同一组 GT 目标和按图配对重采样，不能把多项探索比较视为独立显著性检验。

~~~bash
python src/plain_edit.py --split train --n 4
python src/plain_edit.py --split test --n 32
TRAJECTORIES=32 LIMIT=32 bash ops/evaluate.sh simple32 Aone_Sharp Aone_Feed Aone_Unit
python src/plain_edit.py --split test --start 32 --n 632
TRAJECTORIES=664 LIMIT=664 bash ops/evaluate.sh simple664 Aone_Sharp Aone_Feed Aone_Unit
for table in direct32 simple32 simple664
do
  python ops/extra.py "$table"
  python ops/rate_gap.py "$table"
  python ops/compare_a.py "$table"
  python ops/recheck.py --packets "$table"
done
~~~

表名包含 direct 的为在原版 A 上执行论文方法。simple 的 raw 行只实际交付唯一生成的文件。cap 行把唯一输出和 A 一起比较，需要多一个原始文件，但不存在多轮试探。direct 的 single_trial.csv 将每个停止点的输出分别单独列出，同时计算只允许该一个候选加原 A 回退时的结果。各早期步数的温度参数与 100 步试验一致。选出较好步数只用于提出下一次实验，不能把同一批样本的事后最大值算成预设方法。

## 固定五步的验证

2026-12-26 09:26 UTC。在核对原版 A 的前 32 张后，将 A 上的 Gao 可变主步长方案固定为 5 步。依据是这批探索图像中，限定只有 1 个候选时第 5 步可回退结果相对 A 改变约 +0.616 dB。不可将该增益视作对其余样本的无偏估计。之前曾在其他方法上查看这个测试集。末 632 张未用于确定本次停止步数。实际从头运行 5 步，先对前 32 张比较主整数、超整数、量化步长与真实文件字节。若不一致，保留全部结果另查原因。后续 632 张不查看中间目标指标选步数，不改变优化器、量化温度和码率策略。

固定报告两条路径。第一条只传第 5 步文件，不和 A 比较。第二条实际编码原版 A 和第 5 步文件。按原始字节、全图误差不超过 1.01 倍以及预测加权误差选择。在同一张图上只看 1 个候选。它仍要用梯度和 5 字节可变步长，和一次修正分开列出。主要看后 632 张相对 A 的目标像素、逐目标、背景、真实 bpp 和按图配对区间，完整测试集 664 张用于工程比较。

~~~bash
CE_GRAPH=0 python src/direct_a.py gao --steps 5 --n 32
python ops/checkpoints.py A100_gao A5_gao short_A_5 --count 32
CE_GRAPH=0 python src/direct_a.py gao --steps 5 --start 32 --n 632
TRAJECTORIES=664 LIMIT=664 bash ops/evaluate.sh five664 A5_gao
python ops/extra.py five664
python ops/rate_gap.py five664
python ops/compare_a.py five664
python ops/recheck.py --packets five664
~~~
