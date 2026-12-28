# FTIC 实验代码与复跑入口

> FTIC-L 的 S24、R2、R4、G32 和 DAgger 见[潜变量策略运行与校验指南](docs/policy_checkout.md)。以下是较早的 A 基线及残差实验。

在本目录运行代码。原始模型是本项目的 FTIC，工程沿用 `models/flic.py` 这个文件名。测试采用原版第二阶段 A 的第 100 轮权重。清华与哈工大的工作只迁移了编码优化方法，详见 [文献与实现](docs/sources.md)。

## 无模型检查

安装 NumPy 和 SciPy 后可执行以下测试。三条命令分别核对稀疏记录、定长残差块和取模记录。它们不读取测试集。

```bash
python3 ops/test_side.py
python3 ops/test_block.py
python3 ops/test_fold.py
```

## 单图实际编解码

1. 参照 [GPU 依赖](requirements-gpu.txt) 或 [CPU 依赖](requirements-cpu.txt) 建立相同的 Python 与 PyTorch 环境。GPU 版实验使用 Python 3.11，PyTorch 2.5.1 和 CUDA 12.4。PyTorch CUDA 软件包需从相应的官方索引安装。
2. 将项目推理权重放到 `cache/A.pt`，或令 `CE_A_CKPT` 指向原训练检查点。两种封装的校验值不同，[anchor_a.py](src/anchor_a.py) 中分别记录 SHA-256 和张量摘要。请勿把训练检查点改名冒充推理权重。
3. 除 A 和仅解码卷积外，输入端需要 [MSHNet](https://github.com/ying-fu/MSHNet) 的 `cache/MSHNet.py` 与 `cache/NUDT.pt`，来源和校验见 [check_prediction.py](src/check_prediction.py)。解码时不需要检测器。背景量化需要 `runs/extraA/calibration/fit.json`，也可把仓库中的 [校准记录](../../results/calibration/calibration/fit.json) 复制为 `cache/width.json`，读取的字段为 n 和 width。
4. 输入为单幅 8 位灰度或 RGB，尺寸 256×256 或 512×512。输出是浮点亮度和便于查看的 8 位 PNG。在同一软件栈和设备上使用自己生成的文件。下面的 `sample.png` 需自行放置，输出文件名须为空闲路径。

```bash
export CE_STRICT=1 CE_THREADS=1
python src/fast.py encode sample.png output/base.flx --method A
python src/fast.py decode output/base.flx output/base.png --npy
python src/fast.py encode sample.png output/block.flx --method Block
python src/fast.py decode output/block.flx output/block.png --npy
python src/fast.py encode sample.png output/budget.flx --method BudgetBlock
python src/fast.py decode output/budget.flx output/budget.png --npy
```

`One` 和 `Three` 对应单点和三点残差，`Block` 为小块残差，`BudgetBlock` 使用训练集固定宽度的背景量化再加小块残差。`Fold` 与 `BudgetFold` 用原图亮度余数取代残差。解码器参数已固定在代码里。显式指定方法便于复核。每个方法独立编码。命令可以写出诊断 JSON，记录摘要及运行环境，解码所需的附加信息在文件内。若用 `Blind`、`Guided` 或 `AlignedNet`，还需第 100 轮卷积权重、匹配的 model.json，且解码时应明确启用 `--post yes`。所有数字按真实二进制长度和完整精度重建计算，诊断文件不计费。

上例固定为 CPU 单线程复核条件。如果要复跑 4090 上的正式实验，应在编码与解码时都用 `CE_THREADS=2`。单线程和双线程在同一台 CPU 上也可能生成相同长度、不同内容的文件。保留同名日志可在解码前检查环境和摘要。

## 批量实验

* 训练、测试顺序在 [inputs](inputs/)。NUDT-SIRST 两份列表无重名。公开数据源为 [BasicIRSTD](https://github.com/XinyiYing/BasicIRSTD)。已发布表格保留列表顺序。前 32 张参与过方法探索，后 632 张单独统计。
* [无搜索实验](docs/residual.md)、[小块编码](docs/block.md)、[取模校准](docs/modulo.md) 依次说明结构、训练和判据。详细实验记录中的文件名以原实验目录为准。Git 只包含可移植的源码与轻量表格。原服务器的 `runs`、`tables`、`scratch`、`cache`、`checks` 和测试归档未随 Git 提交。
* 全套批处理还依赖原始输入归档、预测索引、A 的原文件和熵编码上下文。先用 `src/anchor_a.py` 得到同设备 A，再运行 `src/residual_data.py`、`src/residual_train.py` 和 `src/price_side.py`，之后用 `src/residual_eval.py` 与 `src/block_eval.py` 复核。定长误差块的阈值来自 `src/train_block.py`。对照时先固定所有编码选项，再读取真值。检测复核另需 DNANet 的官方权重，DISTS 评测另需其官方参数和 VGG16 特征。
* `ops/recheck.py --packets` 面向具备码流和审计文件的完整实验目录。只拿到 Git 的新对话从仓库根目录运行 `python3 tools/verify_handoff.py` 即可复算已保存的主要指标。
* 跨机器的算术编码可能受设备、浮点实现、线程、依赖版本影响。校验失败时先检查软件栈和权重身份，再核对初始 A 文件。不要跳过校验或混合不同版本的重建。

第三方工具的来源和许可见 [DISTS](lib/dists/SOURCE.md)、[DNANet](lib/dnanet/README.md)、[Xu 的 SGA 实现](lib/xu/SOURCE.md)。FTIC 实验代码保留了原有目录结构。历史脚本指向原实验目录，迁移时应在新目录核查路径，避免覆盖现有输出。

## 补充记录

[完整实验包复算](docs/how-to.md)和[项目补充实验](docs/project-run.md)面向持有原始模型与数据的工作目录。若只取得 Git 副本，优先使用仓库根目录的离线验证脚本。[单图 L 推理](docs/inference.md)使用另一套编码入口和 L 权重。[测试顺序](docs/test-plan.md)、[GPU 验证与中断记录](docs/GPU.md)、[局部更新设计](docs/project-pilot.md)和[补检测计划](docs/rescue.md)用于核对当时设定。实验计划不能作为已完成的证据。


## 用 Git 表格生成无搜索方案报告

从本目录运行 `python3 ops/fast_report.py FTIC-A --path ../../results`。生成的 `FTIC-A.pdf` 和 `FTIC-A.html` 仅包含已提交的汇总及逐图记录。需要 NumPy、Playwright、PyMuPDF、系统 Chromium 和中文字体。此入口不会访问模型、测试集或服务器。默认配置使用 Linux 的 `/usr/bin/chromium`。单纯复算数值只用根目录下的标准库脚本即可。

已交付的 `FTIC-A-fast.zip` 对应最初 13 种命令行选项，含 A、检测器和后处理所需的本地资源。使用取模扩展时，把该包内已核验的 `cache/` 放到当前 Git 代码目录，保留 Git 的新版 `src/` 和 `lib/`。不要将缓存提交到仓库。运行 `python src/fast.py encode sample.png output/fold.flx --method BudgetFold`，再执行 `python src/fast.py decode output/fold.flx output/fold.png --npy`。同一主文件用 `--post yes` 开关切换卷积的功能不适用于取模文件。
