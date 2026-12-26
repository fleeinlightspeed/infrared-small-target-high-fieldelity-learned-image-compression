# 面向红外小目标重建的补充调研

本轮检索了 arXiv 的潜变量优化、ROI 比特分配、小目标检测损失与推理增强等方向，并对照 ECCV 公开论文目录。七个 arXiv 查询返回 162 个不同题录，包含无关命中。另结合经典论文选取 15 份 PDF，查阅摘要或相关方法部分。题录、原文版本和校验值在 papers/index.csv 和 papers/sources.csv 中。下列方法推演仅用于设计实验，论文在自然图像、感知质量或检测上的指标不能换算为本项目的增益。年份以预印本为准。

## 编码时改变量化结果

1. [Yang 等，Improving Inference for Neural Image Compression，§3.2](https://arxiv.org/abs/2006.04240v4) 说明一次前向推理和最终离散决策之间有优化空间，提出随机 Gumbel 退火。这里保留预训练网络和离散符号这一问题设定，直接试编码整数候选。
2. [Li 等，Semantic Ensemble Loss and Latent Refinement，式 2、7](https://arxiv.org/abs/2401.14007v2) 直接把 ROI 和潜变量优化结合起来，超出目标码率时加大惩罚。这是本次方法尤其需要对照的工作。我们关心红外原始亮度误差，使用预测核心、外圈与框分级加权，保留原主码流作逐图字节上限，完全复用 Q 的解码器。论文含感知、风格和对抗项，本项目没有引入这些损失。
3. [Perugachi-Diaz 等，Robustly overfitting latents，§3.2](https://arxiv.org/abs/2401.17789v3) 将舍入推广到三种选择。本次以当前整数为中心，每轮可留在原点或向梯度建议的一侧移动一个单位。每轮都复算上下文、潜变量修正和完整重建，查验最终候选的真实字节数。与其软随机退火过程有区别。
4. [Chen 等，Test-time adaptation with distribution regularization](https://arxiv.org/abs/2410.12191v1) 讨论测试时优化导致的分布变化。固定超先验、偏好已有非零通道、重新估算符号概率，是本项目控制代价的选择。估计概率仍忽略有限精度与部分包头细节，不能替代完整编码。
5. [Content Adaptive Latents and Decoder](https://arxiv.org/abs/2212.10132v2) 用内容自适应的通道取舍及解码器调整。若动态改变解码器，就需要同步和计费。当前实验把可变信息都放在 Q 已能解码的主潜变量中。

## 检测与损失设计

- [Sevim 与 Töreyin，SCR-Guided Difficulty-Aware Optimization，式 3 起](https://arxiv.org/abs/2606.18783v1) 用局部背景和前景构造训练权重。原文可把多个目标合并成单幅权重。S 改成逐连通域计算，只缩放超出教师误差的部分。用训练 GT 可以独立于检测器估计低可见度，实际漏检还可能源于纹理和运动，低对比不等于漏检。
- [Yang 等，Scale-based Dynamic Loss](https://arxiv.org/abs/2412.16986v1) 和 [Li 等，Revisiting the Scale Loss](https://arxiv.org/abs/2604.09991v1) 关注目标尺度和预测面积偏差。检测框定位损失与像素保真优化存在差别。这里分别汇报按像素、按实例和按尺度的结果，防止较大目标掩盖微小目标退化。
- [ILNet](https://arxiv.org/abs/2309.13646v1) 与 [RDANet](https://arxiv.org/abs/2608.20870v1) 提醒我们保留低层空间信息和局部对比。沿用原有多层 SFT，搜索直接以亮度误差衡量改动。U 的八视图投票属于本次独立的补框对照，并非上述论文的复现。
- [SIRST-5K](https://arxiv.org/abs/2403.05416v1) 关注负样本构造。补框也可能引入背景误报，因此要记录新增覆盖、空框、额外字节和原漏检目标的质量变化。

## 其他方向

[Implicit Bit Allocation](https://arxiv.org/abs/2511.08918v1) 通过掩码引导注意力隐式分配比特，[广义高斯 ROI 压缩](https://arxiv.org/abs/2602.01325v1) 关注非均匀质量导致的潜变量统计变化。本轮优先在同一个码流协议下隔离编码决策的贡献。后者需要改变概率表和解码端的一致性验证，可作为独立研究。[Bound-Conditioned Latent Inference](https://arxiv.org/abs/2610.30966v1) 面向渐进前缀解码，[Fast Test-Time Refinement](https://arxiv.org/abs/2608.15113v1) 面向鲁棒性。两者的优化目标与本次完整帧的区域失真有差距，未直接采用。

已有文献明确研究过 ROI 潜变量优化。若用于论文，可验证的研究点是预测误差下的多层区域权重、逐图真实码长约束和极小目标的配对评估，需要通过对照区分各部分贡献。
