# R4 分段 GRPO 单图推理

本目录面向 FTIC-L 的 256 × 256 输入。用户提供原图和从原图生成的 MSHNet 二值预测掩码。真实目标掩码只在离线训练或评价中使用。编码器输出普通 FLX1。解码器只需原版 FTIC-L 和码流。

## 配置与权重

解压到新的目录，在 `code` 下执行。实验用 Linux、Python 3.11、PyTorch 2.5.1 和 CUDA 12.4，完整依赖见 `requirements-gpu.txt`。CPU 可用 `requirements-cpu.txt`。安装 PyTorch 和 torchvision 时选择对应的官方 wheel。请将 `CE_L_CKPT` 指向原始 L 组 epoch 100 权重，`ROOT` 指向保存以下相对路径的原项目工作目录。文件校验值在 `compact.json` 和 `src/base.py`。

- `overnight-1227/impulse/impulses16.pt` 提供响应模板。
- `dynamic-1227/spatial/world.pt` 提供空间校准器。
- `dynamic-1227/linear/grpo_best.pt` 提供原始 Actor。

上述模型、原图和训练数据不随包分发。包中的 `weights` 包含初始误差估计和改动响应估计。完整选轮结束后，研究版推理包另含所选训练权重。加载器按 `jobs.json` 中的哈希在 `weights/estimators.json` 查找，找不到时才使用原项目路径。若从代码仓直接运行，另需把 `reduced-1228tex` 与 `r4-block-grpo-1228` 置于同一个工作根目录，或使用归档内的权重目录。

```bash
sha256sum --check --quiet SHA256SUMS
export ROOT=/FLIC/distill-z1
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export PYTHONPATH="$PWD/src:$ROOT/deps"
```

## 编码和解码

示例使用 A0。原图使用 8 位灰度或 RGB，掩码使用相同尺寸的 0/1 或 0/255 灰度 PNG。输出需为新文件。GPU 上 `--fast` 使用 CUDA Graph 和帧内熵参数缓存。CPU 请去掉 `--fast`。在 CPU 和 GPU 之间切换可能改变浮点计算结果。原版熵解码也依赖与编码时兼容的运行环境。

```bash
python3 src/reduced_infer.py \
  --config compact.json --suite jobs.json --root "$ROOT" --method A0 \
  --image input.png --prediction prediction.png --out encoded.flx \
  --fast --omit-synthesis
python3 src/dynamic_infer.py decode --packet encoded.flx --out reconstruction.png
```

`--omit-synthesis` 在完整权重通过校验并载入后，从编码实例中移除 FTIC 的 `g_s` 合成网络。零次配置可直接使用。解码由独立进程载入原模型。一次配置 B0 和 B1 需要保留合成层，使用时去掉该选项。Python 接口的等效写法如下。

```python
import os
import numpy as np
from PIL import Image
from pathlib import Path
from base import DEVICE
from reduced_infer import Encoder

encoder = Encoder('compact.json', 'jobs.json', 'A0', os.environ['ROOT'],
                  fast=DEVICE == 'cuda').omit_synthesis()
mask = np.asarray(Image.open('prediction.png').convert('L'))
packet, info = encoder.compress(Path('input.png').read_bytes(), mask)
assert packet[:4] == b'FLX1'
assert info['bytes'] <= info['baseline_bytes']
assert info['reconstructions'] == 0
```

复用一个 Encoder 串行处理多图可以摊薄加载和首次图捕获的开销。缓存不跨图共享熵参数。预测掩码为空时返回 L，真实合成次数为零。仅在候选码流实际不比本图 L 长时才交付。没有全图误差限制或真实目标质量保证。

## 方法编号

可直接使用的编号以本包 `jobs.json` 为准。阶段性推理包只提供 A0、B0，以免将尚未完成验证的模型用于推理。以下列出完整协议中的编号。

- A0 为未训练的零次起点，B0 为仅初始一次的起点。
- A1 采用当前块奖励，A2 先逐块标准化再折扣累计，A3 先以 0.9 累计再标准化，A4 先以 1.0 累计再标准化。A1 至 A4 均使用零次观察。
- B1 训练时和编码时都使用一次真实初始观察。B2 为第一阶段选中的 A 组模型，编号记录在 `selection.json` 的 `B2` 字段，请在命令中使用实际的 A 组编号。B3 额外训练联合变化估计器，仍为零次。
- `jobs.json` 中训练方法对应各自开发集最佳非零轮，这是研究对照清单。若 `selection.csv` 的 `include_zero_best` 为 0，则该方法在开发集上未优于起点，应按对应观察预算保留 A0 或 B0。不同方法共享一份接收端。
