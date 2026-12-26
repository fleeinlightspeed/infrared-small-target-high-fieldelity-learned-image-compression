# 文献与实际运行的关系

## 清华大学 AIR 与商汤

Gao 等，NeurIPS 2022，[主文第 2.5 节式（8）](https://proceedings.neurips.cc/paper_files/paper/2022/file/4f3820576130a8f796ddbf204c841487-Paper-Conference.pdf#page=4)定义按质量图加权的失真。[附录 A.2 和 A.3](https://proceedings.neurips.cc/paper_files/paper/2022/file/4f3820576130a8f796ddbf204c841487-Supplemental-Conference.pdf#page=1)讨论传输步长和固定超潜变量步长的变体，附录 B.2 给出分割图前景 1、背景 0.04 的例子。[附录 C](https://proceedings.neurips.cc/paper_files/paper/2022/file/4f3820576130a8f796ddbf204c841487-Supplemental-Conference.pdf#page=13)给出优化器、步数、步长和七档网格。Gao 提供的高对比度人工图案实验和红外预测掩码实验分属不同任务。

[徐通达公开仓库](https://github.com/tongdaxu/pytorch-improving-inference-for-neural-image-compression/tree/62c9724ab75f94e92ec57c8db03deeaf8fcf6900)说明其为作者论文部分代码。这里实际执行作者的 sga.py 与 net.py，只有熵模型接口兼容改动。实验驱动按照 main.py 的全图均方误差和概率码率运行。该仓库的基础版本固定量化步长，对 z 直接舍入，熵先验用连续 z 估计概率，硬取整值驱动超先验网络。报告作者的 bpp 估计时另列独立封包字节。为此额外实现以 0 为中心的超潜变量码表。红外扩展使用 CompressAI 的居中方式，按模型中位数为原点量化 z。用退火后的 z 估算超潜变量码率，硬量化候选再真实编码。

## 哈尔滨工业大学

Li 等，VCIP 2024，[第 II-B 至 II-C 节，式（2）、（5）至（7）](https://arxiv.org/pdf/2401.14007v2#page=2)。对 y 与 z 做 SGA，Δy 可学习，Δz 固定。硬量化符号估计总比特数超过目标时切换码率权重。使用 Charbonnier、VGG 感知与 16×16 特征块 Gram 风格损失，推理细化不加对抗项。原文训练时给出了 10、1、80、0.008 的比例，未给出完整的推理层选择、归一化、λ 对及迭代日程。这里沿用前三项比例与 Gao 日程。Charbonnier 的 ε=0.001，VGG16 输入按 ImageNet 均值方差标准化，取 relu2_2、relu3_3、relu4_3。不同层分别对齐预测图，按面积平均分配前景权重。Gram 以 256×通道数归一化。先算整图特征，再对空间误差及特征块误差加权。以上为明确的复现选项。未找到能核实来源的该论文完整训练权重或推理程序。以项目模型和公开 Ballé 模型测试论文的细化目标，未重新训练 HiFiC 加 ELIC 上下文的对抗式编解码器。

## 其他依据

- [Yang 等，NeurIPS 2020，第 3.2 节](https://arxiv.org/pdf/2006.04240#page=4)给出二类退火舍入。我们的二项计算用两个独立 Gumbel 变量之差的 logistic 分布，配套测试逐样本验证等价 softmax 的数值与梯度。
- [DISTS 官方实现](https://github.com/dingkeyan93/DISTS/tree/1267d8cb626c98706db3697422701c56a85ebf2e/DISTS_pytorch)用于独立评测，越低越好。官方示例对复算应约为 0.3347。它评价整体结构和纹理，不直接代表红外小目标保真度。
- [BasicIRSTD](https://github.com/XinyiYing/BasicIRSTD)公开的 NUDT-SIRST，使用项目已核实的 1_1 划分。[MSHNet](https://github.com/ying-fu/MSHNet)公开预测缓存，概率严格大于 0.5。此前未核实外部检测器训练时是否见过本测试图。

Li 原文[第 III-C 节与图 4](https://arxiv.org/pdf/2401.14007v2#page=3)的前景与背景权重取 1∶0、1∶0.2，与无 ROI 的全图方式对比。这里按权重数值报告，避免使用与本项目 L 模型易混淆的 L0、L1、L2。主文中 25∶1 只表示跨方法统一的项目设定。
