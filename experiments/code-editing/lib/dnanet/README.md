# DNANet 核查

来自 [YeRen123455/Infrared-Small-Target-Detection](https://github.com/YeRen123455/Infrared-Small-Target-Detection/tree/21584be00d19bc3080c78deee0953af250bed99b)。本目录中的 model_DNANet.py 与 LICENSE 是上述版本内的对应原件。权重请用 ops/resources.py --dna 从作者链接取得。

作者目录 dataset/NUDT-SIRST/50_50 中的 664 张测试图文件名与本项目的测试集完全一致，663 张训练图也一致。作者仓库列有多个 ResNet-18 结果。使用带 [Weights](https://drive.google.com/file/d/1NDvjOiWecfWNPaO12KeIgiJMTKSFS6wj/view) 链接的公开文件，按 test.py 的默认通道 three、残差块数 2/2/2/2、深监督最后一层输出。作者网页和下载文件的历史指标有差异，报告只采用实际推理的数值。载入时使用 weights_only 和兼容旧版指标字段所需的 NumPy 标量类。

本项目只在全部文件选定后用该模型进行检测。它没有参与质量图、搜索或候选选择。大小 256 × 256，不重采样。使用原始作者的归一化及 logit 严格大于 0 的判决。
