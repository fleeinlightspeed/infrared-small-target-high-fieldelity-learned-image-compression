# 补充验证 • IRSTD-1K

2026-12-26 07:44 UTC。基于首批 32 张 NUDT-SIRST 上 Z、Pair16 和 LongZ 的结果，增加一组跨数据集验证。仍然首先完成 NUDT-SIRST 的原定任务。用 BasicIRSTD 公开数据包内原始 IRSTD-1K 的 test_IRSTD-1K.txt 划分，保留 512 × 512 原始分辨率、原始 RGB 和真值连通域。按 SHA256("THU-HIT|20261226|"+含后缀文件名) 排序。前两张训练图只用于核对计算和资源。测试集按照同一固定顺序，先取前 32 张。预算允许时继续将整数搜索扩展到全 201 张，按完成的配对范围报告，保留前 32 张单独的表格。

主干、提示检测器和策略全部沿用 NUDT-SIRST，检测器用原来固定的 MSHNet 权重。独立运行在完整 512 像素图上，不将图裁成四块，不用 GT 辅助定位。保持 1.5 倍外包框、最小边长 16 像素，掩码阈值严格大于 0.5。框的尺寸按原始像素计算。检查大小与漏检分组时按当前图的 GT 连通域和预测核心。核心没有覆盖任何目标像素的对象视作预测漏检。无任何提示时整数搜索保留 L。各图只选择满足真实文件与整图误差限制的输出。

512 像素的超潜变量空间分辨率为 8 × 8，主潜变量为 32 × 32。原 skip_local 格式按每 256 个符号形成子块。整数搜索在估算码率时按这个粒度统计活跃块。一次最多完整前向 4 个候选以控制显存，成对组合时仍把一轮所有候选放在一起比较。项目原 A 仅作历史结构对照，Z、Pair16、LongZ、Pair32 均以当前 L 各自帧长为预算。两种 32 轮试验分别与自身的 16 轮版本共用相同前缀，16 轮版本只允许取前 16 轮候选。额外在前 32 张运行 Gao 可变主步长、Li 1∶0.2 各 100 步，分别检查原输出和逐图限长。全套 2,000 步七档仍只在主数据集上考察。

项目早期 3090 上的同名数据划分使用按数字重命名的文件，201 张的目标像素总和为 14,534。本次公开原图版本为 14,547 个目标像素。没有逐图确认对应关系，不与旧表混合，也不把它表述成首次从未用过的测试数据。不同数据集的 PSNR 和 bpp 只在各自数据集内对比。

## 实际复跑

使用 how-to.md 的确定性设置和 A、L、MSHNet 与 VGG 权重。训练和测试的原始图像保存在 inputs/native/raw.zip，独立的标注包 inputs/native/gt.zip 只在评测阶段读取。若已有 BasicIRSTD 的 published.zip 可以放入 cache，整包 SHA256 必须和 ops/prepare_native.py 中的值一致。先运行准备程序和训练图核验。各阶段在新的实验目录运行，保留每张图原文件名。

~~~bash
python ops/resources.py --data --detector --perception
python ops/prepare_native.py
mkdir -p checks runs tables
export CE_STRICT=1 CE_GRAPH=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 CE_THREADS=2 OPENBLAS_NUM_THREADS=1
CE_THREADS=1 CUDA_VISIBLE_DEVICES='' python src/native_hints.py
python src/native_check.py
python src/native.py --mode both --split train --n 2
python src/native.py --mode both --split test --n 32
python src/native_eval.py --table external --n 32
python ops/native_stats.py external32 32
python ops/native_masks.py 32
~~~

跨域整数搜索的其余 169 张沿用相同设置。不在后 169 张混入已提前结束的 100 步论文组。所有图像只使用预测图来生成和选择文件。

~~~bash
python src/native.py --mode search --split test --start 32 --n 169
python src/native_eval.py --table external --start 32 --n 169
python ops/native_stats.py external201 201
python ops/native_masks.py 201
~~~

native_stats.py 在本地读取量化整数、完整码流、选择依据和独立解码记录，可以脱离原图复算。native_masks.py 需要已核对的公开标注，按存储的像素坐标重算每次检测的真阳性、假阳性、假阴性、连通域数量、目标面积和命中数。命中要求预测至少覆盖一个目标像素。该指标不等于中心点距离小于 3 个像素的检测率。

整数搜索中的候选优先级仍沿用项目原来的活跃通道和梯度启发式。评估一个具体候选时，按每 256 个符号的子块计算近似码率。最终用实际写出的文件长度验收，包含超先验、头部、标记和补齐字节。公开 IRSTD-1K 中 512 × 512 的像素数是主数据集单图的四倍。相同的额外 5 字节对应的 bpp 随尺寸变化。
