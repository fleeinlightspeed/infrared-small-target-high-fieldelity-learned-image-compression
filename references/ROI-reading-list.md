# 红外小目标保真压缩 · 论文阅读清单

按我们当前的问题排列。优先看如何用有限码率保住原始标注里的微弱目标，再看能否少做编码端重建。检测、分割和感知质量单独看，不能折算成目标 PSNR。

想先看当前算法的近邻，读 01、02、07、40、41。想写红外小目标研究动机，读 13–15。想比较损失和结构，读 03–06。

读每篇时记下四点。推理掩码从哪里来？改了哪些潜变量，编码端重建几次？码率按估算概率还是完整文件计算？在相近码率下，目标、邻域边界与背景各有什么变化？

整理自项目已有文献和阅读笔记。ROI01–31 来自 ROI-references.bib，ROI32–52 来自 IJK-papers.csv。另收录代码编辑 2 篇、FTIC 补充 9 篇、初始交接 15 篇，重复题录只列一次。年份沿用项目记录，部分为预印本年份。阅读顺序是针对本项目的判断，不表示论文效果排名。题录待核项给出查阅问题，尚未核实全文结论。

## 01–12　优先精读 · 直接比较目标保真和潜变量修正

- [ ] **01** [Flexible Neural Image Compression via Code Editing](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4f3820576130a8f796ddbf204c841487-Abstract-Conference.html) · [PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/4f3820576130a8f796ddbf204c841487-Paper-Conference.pdf#page=4) · [附录](https://proceedings.neurips.cc/paper_files/paper/2022/file/4f3820576130a8f796ddbf204c841487-Supplemental-Conference.pdf)  
  Gao · NeurIPS 2022 · 代码编辑  
  §2.5 式 (8) 和附录 B.2、C。看质量图怎样改变潜变量优化的方向，单解码器如何复用。再数一数编码一张图要重建几次。

- [ ] **02** [Semantic Ensemble Loss and Latent Refinement for High-Fidelity Neural Image Compression](https://arxiv.org/abs/2401.14007v2) · [PDF](https://arxiv.org/pdf/2401.14007v2)  
  Daxin Li · VCIP 2024 · 代码编辑  
  §II-B、II-C，式 (2)、(5)–(7) 和图 4。看前背景权重和超预算时的处理。区分估算比特与最终文件字节，单独看感知质量和灰度误差。

- [ ] **03** [ROI-based Deep Image Compression with Swin Transformers](https://arxiv.org/abs/2305.07783v1) · [PDF](https://arxiv.org/pdf/2305.07783v1)  
  Li · 2023 · ROI08  
  §2.2 和图 3。区域权重相同时，特征调制比只改损失多带来多少收益？再比较真值掩码和预测掩码。

- [ ] **04** [Image Coding for Machines with Object Region Learning](https://arxiv.org/abs/2308.13984v1) · [PDF](https://arxiv.org/pdf/2308.13984v1)  
  Shindo · 2023 · ROI07  
  式 (3)–(5) 和图 8。看 Object-MSE 的分母、背景项的去留，以及目标 PSNR 上升时整图损失多少。推理只输入原图。

- [ ] **05** [Transformer-based Variable-rate Image Compression with Region-of-interest Control](https://arxiv.org/abs/2305.10807v3) · [PDF](https://arxiv.org/pdf/2305.10807v3)  
  Kao · 2023 · ROI10  
  式 (3)、§3 和图 3。分清全局码率和局部权重。将逐像素权重换算成只有几个目标像素时的总权重。

- [ ] **06** [TLIC: Learned Image Compression with ROI-Weighted Distortion and Bit Allocation](https://arxiv.org/abs/2401.08154v3) · [PDF](https://arxiv.org/pdf/2401.08154v3)  
  Jiang · 2024 · ROI37  
  §2.2 式 (2)–(4)。看池化后的显著图怎样调制部分潜通道。考虑一个只有几像素的弱目标经平均池化后还剩多少信号。

- [ ] **07** [Boosting Neural Image Compression for Machines Using Latent Space Masking](https://arxiv.org/abs/2112.08168v2) · [PDF](https://arxiv.org/pdf/2112.08168v2)  
  Fischer · 2021 · ROI20  
  图 5、§VI–VII。看学习式掩蔽如何把不重要的潜变量推近预测均值。它服务机器视觉，不能据此推断目标灰度更准。

- [ ] **08** [Customizable ROI-Based Deep Image Compression](https://arxiv.org/abs/2507.00373v3) · [PDF](https://arxiv.org/pdf/2507.00373v3)  
  Jin · 2025 · ROI11  
  式 (4)、图 5 和训练安排。比较只学掩码先验与联合微调，核对 ROI 和整图 PSNR 如何一起报告。

- [ ] **09** [Variable-Rate Deep Image Compression through Spatially-Adaptive Feature Transform](https://arxiv.org/abs/2108.09551v1) · [PDF](https://arxiv.org/pdf/2108.09551v1)  
  Song · 2021 · ROI09  
  式 (5)–(6)。看编码端如何用空间质量图调制特征，解码端如何从超先验得到条件。对照我们能否省掉显式掩码传输。

- [ ] **10** [Super-High-Fidelity Image Compression via Hierarchical-ROI and Adaptive Quantization](https://arxiv.org/abs/2403.13030v3) · [PDF](https://arxiv.org/pdf/2403.13030v3)  
  Luo · 2024 · ROI27  
  式 (6)–(8) 和 §6.1。看分级前景怎么定义。背景采用生成式损失时，要额外检查红外伪亮点和边界。

- [ ] **11** [Unified ROI-based Image Compression Paradigm with Generalized Gaussian Model](https://arxiv.org/abs/2602.01325v1) · [PDF](https://arxiv.org/pdf/2602.01325v1)  
  Hu · 2026 · ROI13  
  图 7、式 (16)–(17)。看前景 MSE 和全局约束如何兼顾，以及修改熵模型的代价。留意前景占比 8%–80% 的筛选。

- [ ] **12** [ROI-based Deep Image Compression with Implicit Bit Allocation](https://arxiv.org/abs/2511.08918v1) · [PDF](https://arxiv.org/pdf/2511.08918v1)  
  Hu · 2025 · ROI12  
  式 (2)、(9) 和 §IV-A。看特征增强与双解码融合，确认解码端怎样取得掩码。前景面积与红外点目标相差很大。

## 13–22　红外与小目标 · 研究动机、失真和可检测性

- [ ] **13** [Lost in Compression: the Impact of Lossy Image Compression on Variable Size Object Detection within Infrared Imagery](https://arxiv.org/abs/2205.08002v1) · [PDF](https://arxiv.org/pdf/2205.08002v1)  
  Bhowmik · 2022 · ROI01  
  看 FLIR 上不同尺寸目标随 JPEG 压缩强度变化的检测结果。适合说明小目标脆弱性，不能替代目标像素 PSNR。

- [ ] **14** [Learned Image Compression for Earth Observation: Implications for Downstream Segmentation Tasks](https://arxiv.org/abs/2512.01788v1) · [PDF](https://arxiv.org/pdf/2512.01788v1)  
  Mollière · 2025 · ROI51  
  §2–4。对照热红外火点分割和重建表现，检查两者是否同步改善。注意与单帧弱小目标的差异。

- [ ] **15** [FSIC: Frequency-separated image compression for small object detection](https://doi.org/10.1016/j.dsp.2024.104822)  
  Dai · 2025 · ROI05  
  优先补全文。题名直接涉及小目标检测与压缩，目前只核到题录。先确认是否报告目标区域重建质量、背景和真实码率。

- [ ] **16** [Research on infrared image compression based on region of interest automatic detected](https://doi.org/10.1109/icalip.2008.4590141)  
  Yuan · 2008 · ROI02  
  传统红外 ROI 压缩。先核对自动选区机制和漏检目标得到的编码质量。

- [ ] **17** [Detecting Automatically and Compression Algorithm for Infrared Image Based on Region of Interest](https://doi.org/10.1109/ifcsta.2009.19)  
  Hu · 2009 · ROI03  
  与上一项对读，检查自动选区、区域编码和背景处理分别贡献了什么。

- [ ] **18** [Target Driven Adaptive Loss For Infrared Small Target Detection](https://arxiv.org/abs/2506.01349v1) · [PDF](https://arxiv.org/pdf/2506.01349v1)  
  Shoji · 2025 · ROI32  
  §3 式 (1)–(4)。逐个目标统计面积和局部对比度，思考按目标平均与按像素平均的区别。原任务为检测。

- [ ] **19** [SCR-Guided Difficulty-Aware Optimization for Infrared Small Target Detection](https://arxiv.org/abs/2606.18783v1) · [PDF](https://arxiv.org/pdf/2606.18783v1)  
  FTIC 补充 · 2026  
  式 (3) 起。看用局部背景定义弱目标难度的方法，尤其是同一张图有多个明暗不同的目标时如何加权。

- [ ] **20** [Infrared Small Target Detection with Scale and Location Sensitivity](https://arxiv.org/abs/2403.19366v1) · [PDF](https://arxiv.org/pdf/2403.19366v1)  
  Liu · 2024 · ROI15  
  先看尺度与位置敏感性，再看 MSHNet 的定位误差怎样影响下采样后的 ROI。用于理解策略输入。

- [ ] **21** [Attentional Local Contrast Networks for Infrared Small Target Detection](https://arxiv.org/abs/2012.08573v1) · [PDF](https://arxiv.org/pdf/2012.08573v1)  
  Dai · 2020 · ROI14  
  看中心与邻域的亮度差怎样表达。适合设计压缩前后局部对比度的检查指标。

- [ ] **22** [Local Motion and Contrast Priors Driven Deep Network for Infrared Small Target Super-Resolution](https://arxiv.org/abs/2201.01014v5) · [PDF](https://arxiv.org/pdf/2201.01014v5)  
  Ying · 2022 · ROI16  
  看红外小目标超分辨率如何恢复局部对比度。把单帧可用的信息与多帧运动信息分开。

## 23–39　区域编码 · 掩码可靠性与码率分配

- [ ] **23** [End-to-End Optimized ROI Image Compression](https://ieeexplore.ieee.org/document/8943263/)  
  初始交接 · 题录待核  
  核对 ROI 加权目标、掩码传递路径和实验中的区域质量指标。

- [ ] **24** [Region-of-Interest and Channel Attention-Based Joint Optimization of Image Compression and Computer Vision](https://www.sciencedirect.com/science/article/abs/pii/S0925231222006063)  
  初始交接 · 题录待核  
  看通道注意力和区域权重怎样协同，区分视觉任务与像素质量。

- [ ] **25** [Region of Interest Enabled Learned Image Coding for Machines](https://ieeexplore.ieee.org/document/10337731)  
  初始交接 · 题录待核  
  检查机器任务导向的 ROI 压缩有没有另报区域重建质量。

- [ ] **26** [Region-of-Interest Based Neural Video Compression](https://arxiv.org/abs/2203.01978v2) · [PDF](https://arxiv.org/pdf/2203.01978v2)  
  Perugachi-Diaz · 2022 · ROI38  
  对照隐式掩码条件与显式空间量化尺度。视频有时间依赖，重点看区域控制。

- [ ] **27** [SigVIC: Spatial Importance Guided Variable-Rate Image Compression](https://arxiv.org/abs/2303.09112v1) · [PDF](https://arxiv.org/pdf/2303.09112v1)  
  Liang · 2023 · ROI48  
  §2.2–2.3。看空间重要性与浅层特征怎样影响量化，留意是否真正改变整数符号。

- [ ] **28** [Saliency-Driven Hierarchical Learned Image Coding for Machines](https://arxiv.org/abs/2302.13581v1) · [PDF](https://arxiv.org/pdf/2302.13581v1)  
  Fischer · 2023 · ROI22  
  §3、§5。比较理想掩码与推理预测掩码的差距，设计漏检敏感性实验。

- [ ] **29** [How Much Does Saliency Accuracy Matter for Saliency-Guided 360-degree Image Compression?](https://arxiv.org/abs/2611.21532v1) · [PDF](https://arxiv.org/pdf/2611.21532v1)  
  Ahmed · 2026 · ROI50  
  §VI。看如何人为扰动显著图并度量编码收益。不要照搬全景图像的阈值。

- [ ] **30** [MedROI: Codec-Agnostic Region of Interest-Centric Compression for Medical Images](https://arxiv.org/abs/2604.04511v1) · [PDF](https://arxiv.org/pdf/2604.04511v1)  
  Kim · 2026 · ROI49  
  §3.1–3.2。看保守扩框和元数据计费，区分目标部分落在框外与整目标漏检。

- [ ] **31** [Spatially-Adaptive Learning-Based Image Compression with Hierarchical Multi-Scale Latent Spaces](https://arxiv.org/abs/2307.06102v1) · [PDF](https://arxiv.org/pdf/2307.06102v1)  
  Brand · 2023 · ROI21  
  §4.2。重点看区域掩码如何计入完整可解码文件大小，作为实际 bpp 核算参考。

- [ ] **32** [Improving Image Coding for Machines through Optimizing Encoder via Auxiliary Loss](https://arxiv.org/abs/2402.08267v3) · [PDF](https://arxiv.org/pdf/2402.08267v3)  
  Iino · 2024 · ROI18  
  图 2、式 (5)、§4.1。看如何在训练时增加辅助监督，并在推理时移除辅助分支。

- [ ] **33** [Region-Adaptive Transform with Segmentation Prior for Image Compression](https://arxiv.org/abs/2403.00628v4) · [PDF](https://arxiv.org/pdf/2403.00628v4)  
  Liu · 2024 · ROI19  
  图 9。看分割先验如何从训练过渡到无标签推理，确认区域原型是否需要传输。

- [ ] **34** [Image Compression for Machine and Human Vision with Spatial-Frequency Adaptation](https://arxiv.org/abs/2407.09853v1) · [PDF](https://arxiv.org/pdf/2407.09853v1)  
  Li · 2024 · ROI35  
  §3.2–3.3。看能否冻结压缩主干，只训练轻量适配器。原文主要服务机器任务。

- [ ] **35** [A Region-Based Hierarchical Image Compression Method with Simulated Visual Perception](https://www.sciencedirect.com/science/article/pii/S1051200423004347)  
  初始交接 · 题录待核  
  核对区域分层的依据，检查是否同时衡量边界和背景失真。

- [ ] **36** [Ultra Low Bitrate Learned Image Compression by Selective Detail Decoding](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w7/Akutsu_Ultra_Low_Bitrate_Learned_Image_Compression_by_Selective_Detail_Decoding_CVPRW_2020_paper.pdf)  
  初始交接 · 题录待核  
  看选择性恢复细节需要哪些解码端信息，以及极低码率下的局部细节代价。

- [ ] **37** [Optimizing traffic signs and lights visibility for the teleoperation of autonomous vehicles through ROI compression](https://arxiv.org/abs/2404.02481v1) · [PDF](https://arxiv.org/pdf/2404.02481v1)  
  Dror · 2024 · ROI26  
  关注交通标志和信号灯等小区域的可见性。人眼可见不等于灰度保真。

- [ ] **38** [ROI-Packing: Efficient Region-Based Compression for Machine Vision](https://arxiv.org/abs/2512.09258v1) · [PDF](https://arxiv.org/pdf/2512.09258v1)  
  Eimon · 2025 · ROI25  
  核查区域打包、位置开销与还原边界。用于解释为什么需要评估接缝。

- [ ] **39** [TARGET-AIDED SAR IMAGE INTELLIGENT COMPRESSION](https://doi.org/10.2528/pierb10012401)  
  Yuan · 2010 · ROI04  
  对照 SAR 中目标引导的编码流程。传感器和噪声分布与红外不同。

## 40–50　潜变量优化与蒸馏 · 改进当前策略时可提前读

- [ ] **40** [Improving Inference for Neural Image Compression](https://arxiv.org/abs/2006.04240v4) · [PDF](https://arxiv.org/pdf/2006.04240v4)  
  Yang · 2020 · ROI28  
  §3.2。看固定模型下如何优化离散舍入，理解为什么一次常规量化可能还有提升空间。

- [ ] **41** [Robustly overfitting latents for flexible neural image compression](https://arxiv.org/abs/2401.17789v3) · [PDF](https://arxiv.org/pdf/2401.17789v3)  
  Perugachi-Diaz · 2024 · ROI29  
  §3.2。看三种舍入选择，和策略的减一、不变、加一对照。注意连续优化和逐步整数动作的差别。

- [ ] **42** [Test-time adaptation for image compression with distribution regularization](https://arxiv.org/abs/2410.12191v1) · [PDF](https://arxiv.org/pdf/2410.12191v1)  
  FTIC 补充 · 2024  
  看测试时修改潜变量如何改变概率分布，为什么估算码率和最终码长都需要检查。

- [ ] **43** [Training-Free Adaptive Quantization for Variable Rate Image Coding for Machines](https://arxiv.org/abs/2511.05836v3) · [PDF](https://arxiv.org/pdf/2511.05836v3)  
  Tatsumi · 2025 · ROI41  
  §III-C、D。对照按通道和空间改变步长与直接改整数符号，注意解码端是否能得到同一步长。

- [ ] **44** [FEDS: Feature and Entropy-Based Distillation Strategy for Efficient Learned Image Compression](https://arxiv.org/abs/2503.06399v2) · [PDF](https://arxiv.org/pdf/2503.06399v2)  
  Fu · 2025 · ROI45  
  §3.3。借鉴高信息量潜通道的蒸馏监督。原文蒸馏特征，不能直接当作序列策略模仿学习的证据。

- [ ] **45** [Substitutional Neural Image Compression](https://arxiv.org/abs/2105.07512v1) · [PDF](https://arxiv.org/pdf/2105.07512v1)  
  Wang · 2021 · ROI43  
  §2.4、§3.2–3.4。比较优化输入表示和编辑潜变量各需要多少次前向计算。

- [ ] **46** [Accelerating block-level rate control for learned image compression](https://arxiv.org/abs/2409.01009v1) · [PDF](https://arxiv.org/pdf/2409.01009v1)  
  Dong · 2024 · ROI42  
  §3.1–3.3。看块级码率控制怎样减少搜索，思考相邻区域的失真关系能否用于提前停止。

- [ ] **47** [Balanced Rate-Distortion Optimization in Learned Image Compression](https://arxiv.org/abs/2502.20161v2) · [PDF](https://arxiv.org/pdf/2502.20161v2)  
  Zhang · 2025 · ROI36  
  §3.2.2、§4。看码率与失真梯度的尺度失衡，考虑目标和背景梯度是否也存在类似现象。

- [ ] **48** [Progressive Neural Image Compression with Nested Quantization and Latent Ordering](https://arxiv.org/abs/2102.02913v1) · [PDF](https://arxiv.org/pdf/2102.02913v1)  
  Lu · 2021 · ROI30  
  §4。看如何为潜变量排序，估计每增加一比特能减少多少失真。原任务为渐进传输。

- [ ] **49** [Content Adaptive Latents and Decoder for Neural Image Compression](https://arxiv.org/abs/2212.10132v1) · [PDF](https://arxiv.org/pdf/2212.10132v1)  
  FTIC 补充 · 2022  
  区分调整潜通道和调整解码器所需的信息，核对同步代价。

- [ ] **50** [Fast Test-Time Refinement for Robust Learned Image Compression](https://arxiv.org/abs/2608.15113v1) · [PDF](https://arxiv.org/pdf/2608.15113v1)  
  FTIC 补充 · 2026  
  关注减少测试时细化开销的手段，并核对其鲁棒性目标能否迁移到区域保真。

## 51–59　目标误差与评估 · 按需要选读

- [ ] **51** [Ultra High Fidelity Image Compression with ℓ∞-constrained Encoding and Deep Decoding](https://arxiv.org/abs/2002.03482v1) · [PDF](https://arxiv.org/pdf/2002.03482v1)  
  Zhang · 2020 · ROI33  
  §IV-B 式 (9)。看超出允许误差后怎样强化惩罚。区分软惩罚与逐像素硬上界。

- [ ] **52** [Learning with Average Top-k Loss](https://arxiv.org/abs/1705.08826v2) · [PDF](https://arxiv.org/pdf/1705.08826v2)  
  Fan · 2017 · ROI34  
  §2。看最大 k 项损失的均值，思考如何避免少数严重退化目标被均值掩盖。

- [ ] **53** [Pinwheel-shaped Convolution and Scale-based Dynamic Loss for Infrared Small Target Detection](https://arxiv.org/abs/2412.16986v1) · [PDF](https://arxiv.org/pdf/2412.16986v1)  
  Yang · 2024 · ROI17  
  关注小目标尺度与损失权重的关系，区分检测面积误差和目标亮度误差。

- [ ] **54** [Revisiting the Scale Loss Function and Gaussian-Shape Convolution for Infrared Small Target Detection](https://arxiv.org/abs/2604.09991v1) · [PDF](https://arxiv.org/pdf/2604.09991v1)  
  FTIC 补充 · 2026  
  重点看尺度损失的偏差，检查按面积分组评估是否合理。

- [ ] **55** [Paying more attention to local contrast: improving infrared small target detection performance via prior knowledge](https://arxiv.org/abs/2411.13260v1) · [PDF](https://arxiv.org/pdf/2411.13260v1)  
  Wang · 2024 · ROI39  
  §3.2。看局部对比算子怎样和深层特征结合，作为弱目标先验备选。

- [ ] **56** [ILNet: Low-level Matters for Salient Infrared Small Target Detection](https://arxiv.org/abs/2309.13646v1) · [PDF](https://arxiv.org/pdf/2309.13646v1)  
  FTIC 补充 · 2023  
  关注低层空间特征，检查小目标在编码下采样后是否仍可定位。

- [ ] **57** [RDANet: Relative Degradation Aware Network for Infrared Small Target Detection](https://arxiv.org/abs/2608.20870v1) · [PDF](https://arxiv.org/pdf/2608.20870v1)  
  FTIC 补充 · 2026  
  查阅相对退化的定义，考虑如何区分目标变弱与邻域背景变化。

- [ ] **58** [SIRST-5K: Exploring Massive Negatives Synthesis with Self-supervised Learning for Robust Infrared Small Target Detection](https://arxiv.org/abs/2403.05416v1) · [PDF](https://arxiv.org/pdf/2403.05416v1)  
  FTIC 补充 · 2024  
  看负样本构造。检查恢复暗弱目标时是否也增加背景误报。

- [ ] **59** [The Bjøntegaard Bible -- Why your Way of Comparing Video Codecs May Be Wrong](https://arxiv.org/abs/2304.12852v2) · [PDF](https://arxiv.org/pdf/2304.12852v2)  
  Herglotz · 2023 · ROI52  
  写实验章节时看曲线重叠区间和插值误差。只有单个码率点时不能报告 BD-rate。

## 60–78　扩展路线 · 增强层、残差、机器任务与渐进编码

- [ ] **60** [Frequency-aware Learned Image Compression for Quality Scalability](https://arxiv.org/abs/2301.01290v1) · [PDF](https://arxiv.org/pdf/2301.01290v1)  
  Choi · 2023 · ROI23  
  式 (5)–(6)、图 6。看局部高频增强层和位置成本。注意与项目中的同名文件区分。

- [ ] **61** [Learning Scalable ℓ∞-constrained Near-lossless Image Compression via Joint Lossy Image and Residual Compression](https://arxiv.org/abs/2103.17015v1) · [PDF](https://arxiv.org/pdf/2103.17015v1)  
  Bai · 2021 · ROI44  
  §3.1–3.4。看有损基础层和残差码流如何共同保证最大误差，核算总字节。

- [ ] **62** [Deep Lossy Plus Residual Coding for Lossless and Near-lossless Image Compression](https://arxiv.org/abs/2209.04847v2) · [PDF](https://arxiv.org/pdf/2209.04847v2)  
  Bai · 2022 · ROI24  
  式 (8)–(9)。看逐像素误差界与残差成本，作为不发额外残差方案的对照。

- [ ] **63** [Decouple Distortion from Perception: Region Adaptive Diffusion for Extreme-Low Bitrate Perception Image Compression](https://doi.org/10.1109/CVPR52734.2025.01682)  
  初始交接 · 题录待核  
  核对扩散生成对局部细节的影响，关注误造弱目标的风险。

- [ ] **64** [Progressive Learning with Visual Prompt Tuning for Variable-Rate Image Compression](https://arxiv.org/abs/2311.13846v2) · [PDF](https://arxiv.org/pdf/2311.13846v2)  
  Qin · 2023 · ROI40  
  §3.2。看分层提示如何调节码率，区分全局质量控制与小区域保真。

- [ ] **65** [Prompt-ICM: A Unified Framework towards Image Coding for Machines with Task-driven Prompts](https://arxiv.org/abs/2305.02578v1) · [PDF](https://arxiv.org/pdf/2305.02578v1)  
  Feng · 2023 · ROI47  
  §3.3–3.4。看任务提示如何选择保留的信息，检查目标像素保真是否有独立约束。

- [ ] **66** [Towards Backward-Compatible Continual Learning of Image Compression](https://arxiv.org/abs/2402.18862v1) · [PDF](https://arxiv.org/pdf/2402.18862v1)  
  Duan · 2024 · ROI46  
  §4.1–4.2。关心更新模型后旧码流能否正确解码时选读。

- [ ] **67** [DPICT: Deep Progressive Image Compression Using Trit-Planes](https://arxiv.org/abs/2112.06334v2) · [PDF](https://arxiv.org/pdf/2112.06334v2)  
  Lee · 2021 · ROI31  
  看三进制位平面与面内率失真排序，理解细粒度渐进编码。

- [ ] **68** [Bound-Conditioned Latent Inference for Progressive Image Compression](https://arxiv.org/abs/2610.30966v1) · [PDF](https://arxiv.org/pdf/2610.30966v1)  
  FTIC 补充 · 2026  
  关注前缀解码时潜变量推断的约束，与整帧传输区分。

- [ ] **69** [DeepFGS: Fine-Grained Scalable Coding for Learned Image Compression](https://arxiv.org/abs/2412.00437) · [PDF](https://arxiv.org/pdf/2412.00437)  
  初始交接 · 题录待核  
  核查可伸缩码流怎样控制细粒度增量。

- [ ] **70** [Efficient Progressive Image Compression with Variance-Aware Masking](https://openaccess.thecvf.com/content/WACV2025/papers/Presta_Efficient_Progressive_Image_Compression_with_Variance-Aware_Masking_WACV_2025_paper.pdf)  
  初始交接 · 题录待核  
  看按方差掩蔽时，低对比的小目标能否保留。

- [ ] **71** [DeepHQ: Learned Hierarchical Quantizer for Progressive Deep Image Coding](https://doi.org/10.1145/3773994)  
  初始交接 · 题录待核  
  关注量化层级和可截断码流的关系。

- [ ] **72** [Autoregressive-based Progressive Coding for Ultra-Low Bitrate Image Compression](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a255ea760cfedf42a988d9de6ec902cf-Abstract-Conference.html)  
  初始交接 · 题录待核  
  核对自回归逐步编码的延迟和码率范围。

- [ ] **73** [Scalable Image Coding for Humans and Machines](https://pubmed.ncbi.nlm.nih.gov/35324440/)  
  初始交接 · 题录待核  
  看机器与人眼的重建需求怎样分层。

- [ ] **74** [Learned Disentangled Latent Representations for Scalable Image Coding for Humans and Machines](https://arxiv.org/abs/2301.04183) · [PDF](https://arxiv.org/pdf/2301.04183)  
  初始交接 · 题录待核  
  关注任务潜变量与重建潜变量的拆分方式。

- [ ] **75** [PICM-Net: Progressive Learned Image Compression for Machine Perception](https://arxiv.org/abs/2512.20070) · [PDF](https://arxiv.org/pdf/2512.20070)  
  初始交接 · 题录待核  
  核对渐进式机器感知任务的评价指标。

- [ ] **76** [Coarse-to-Fine: Progressive Image Compression for Semantically Hierarchical Classification](https://arxiv.org/abs/2605.08266) · [PDF](https://arxiv.org/pdf/2605.08266)  
  初始交接 · 题录待核  
  比较分类语义层级与像素保真层级的区别。

- [ ] **77** [CFNet: An Infrared and Visible Image Compression Fusion Network](https://www.sciencedirect.com/science/article/pii/S0031320324005259)  
  初始交接 · 题录待核  
  核对红外与可见光融合需要哪些额外输入。

- [ ] **78** [A Novel Visible-Infrared Image Compression Framework for High-Value Target Protection](https://doi.org/10.1109/lsp.2026.3673623)  
  Deng · 2026 · ROI06  
  摘要涉及高价值目标隐藏和授权重建。与单幅红外图像的弱点灰度保持目标不同。

## 项目资料

[原 19 篇排序](ROI-ranking.md) · [首批题录](ROI-references.bib) · [第二批笔记](IJK-papers.csv) · [代码编辑](../experiments/code-editing/docs/sources.md) · [FTIC 补充](../experiments/FTIC/literature.md) · [初始交接](../毕业论文目标与原版第二阶段损失交接.md)
