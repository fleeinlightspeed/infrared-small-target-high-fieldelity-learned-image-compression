# 单图实验包

这是给本项目组使用的离线推理副本。支持项目 L、Z、联合搜索和两篇论文的编码端迁移方案。网络参数保持冻结。只需一张 256 × 256 或 512 × 512 的 8 位灰度或 RGB 图片，默认在 CPU 上运行 MSHNet。运行前确认文件完整性。

~~~bash
sha256sum --quiet -c SHA256SUMS
~~~

## 运行环境

建议 Linux x86_64。在新环境中安装依赖。在两组命令中按设备选一组。使用与实际 PyTorch 版本相匹配的 torchvision。range-coder 需要可用的编译工具链。

CPU 复核使用 Python 3.12。

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
python -m pip install -r requirements-cpu.txt
~~~

4090 复核使用 Python 3.11 与 CUDA 12.4 版 PyTorch。

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124 torchvision==0.20.1+cu124
python -m pip install -r requirements-gpu.txt
~~~

## 先验证一张图的完整编解码

把文件名 sample.png 替换为要压缩的图像。输出目录需要尚不存在。请在同一环境下完成三行命令。

~~~bash
export CE_STRICT=1 CE_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/one_image.py sample.png out --methods Z Pair16 Pair32 LongZ
python src/decode_image.py out/*.bin --output readback --summary out/summary.json
~~~

out 中 L_base 是相同图片的基础文件。各方法的 .bin 可独立传输，解码时也能省略 --summary。复核建议同时读入记录以便检查环境、码流与浮点亮度。输入的原图、预测图和压缩时留存的整数都不参与码流解码。只用可信的本项目文件。算法对数值精度敏感，换机器、PyTorch 版本、计算后端或线程设置时可能出现不兼容。不要在不同设备上直接交换研究用码流。

## 512 × 512 图像

上一节中的命令可以直接用于这两种分辨率。脚本从图片或文件头读取分辨率，保留完整尺寸。512 × 512 还可以运行两篇论文的短程版，命令如下。

~~~bash
CE_GRAPH=0 python src/one_image.py sample512.png edit512 --methods Gao Li02 --steps 100
python src/decode_image.py edit512/*.bin --output check512 --summary edit512/summary.json
~~~

## 256 × 256 的其他方法

~~~bash
python src/one_image.py sample.png papers --methods Gao GaoFixed Li02 Li25 Switch --steps 100
python src/one_image.py sample.png grid --methods GaoGrid Li02 --steps 2000
~~~

七档实验每幅图包括 14,000 步优化，建议使用 GPU。原始输出和逐图限长输出分别为 raw、cap，两者各自是完整文件。在限长组中，无法满足字节和失真要求时允许回退到 L。更多参数见 docs/one-image.md。改变原文件名会改变退火随机种子。

## 随附材料

cache/L.pt 为本项目第 100 轮 L 推理参数。MSHNet.py 与 NUDT.pt 来自 [MSHNet 官方仓库](https://github.com/ying-fu/MSHNet)及其公开训练参数。vgg16-features.pt 截取自 PyTorch [VGG16 权重](https://download.pytorch.org/models/vgg16-397923af.pth)的特征层，用于 Li 的细化代价。来源和论文设定见 docs/sources.md。第三方材料沿用各自原有许可。此副本不含训练集、测试集、训练状态或远程连接配置。
