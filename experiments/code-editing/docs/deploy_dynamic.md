# FTIC-L 动态潜变量策略

本包提供训练好的动作网络、通道响应模板、响应校准器，以及 256 或 512 方图的单图编码和独立解码程序。默认输出完整 FLX1 码流。接收端无需动作列表、检测掩码、残差图、教师或策略权重。

## 三档推理

默认 S24 使用一轮、最多 24 步。R2 和 R4 分别最多刷新两轮和四轮，默认总共 32 步。三档共享学生和空间校准器。指定 `--method R2 --steps 20` 时，每轮最多 10 步。指定 `--method S24 --steps 32` 可以在只调用一次决策网络的条件下使用 32 步。命令行 `--steps` 表示总上限，实际写入数取决于策略和文件检查。

从 [算法说明](dynamic_policy.md) 可以查到观测、打分、奖励和检查条件。解码仅需 L 主干权重和兼容的算术编码环境，编码端的策略文件不随压缩图像发送。主干使用环境变量 `CE_L_CKPT` 指定的检查点时，校验文件 SHA-256 为 `23a618729365fe6746870f5e59f2e4fa6b981be60307ac5431dfbe0bf2a34d80`。

## 运行环境

采用项目已有 FTIC-L 的第 100 轮检查点。原始主干权重、MSHNet 源文件和权重、红外图像与真实标注均未打包。编码端可提供预测掩码或直接使用项目的 MSHNet。源图必须是 8 位灰度或 RGB。解码器所用浮点熵模型需要与编码环境匹配。实测环境为 Linux x86-64、RTX 4090、PyTorch 2.5.1+cu124，详见 requirements-gpu.txt。跨硬件逐字节复现没有保证。

解压后进入 ftic-dynamic 目录。下面使用实验机现有环境，其他机器请替换为自己的路径。标准 Python 环境已经安装所有依赖时可省略 PYTHONPATH。

```bash
sha256sum -c SHA256SUMS
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export CE_THREADS=2
export CE_STRICT=0
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH=/FLIC/distill-z1/deps
PYTHON=/root/ce-venv-1226/bin/python
"$PYTHON" -c "import json; print([(r['name'], r['config']) for r in json.load(open('frozen.json'))])"
```

## 从原图编码

未指定策略名时采用清单第一项。指定 --method 选择其他条目。默认步数使用该条目的验证配置，--steps 可取 0 到 32 的任一整数。设为 0 或检测结果为空时直接交付原始 L 文件。算法可因 STOP、质量检查或文件长度检查而提前结束。程序拒绝覆盖已经存在的输出。

```bash
"$PYTHON" src/dynamic_infer.py encode --image input.png \
  --msh-cache /FLIC/ce-thu-hit-1226/cache --out result.flx
```

已有预测掩码时，提供同尺寸单通道 PNG，背景为 0、前景为 1 或 255。--trace 用于本地分析，输出记录不随码流传输。文件中的 selected 表示送去最后检查的编辑，实际是否生效请同时看 reason 和 integer_edits。

```bash
"$PYTHON" src/dynamic_infer.py encode --image input.png \
  --prediction predicted.png --steps 24 --out capped.flx --trace trace.json
```

选项 --reuse 在单张图片内复用超潜变量码流和已计算的上下文。标准路径还会读回码流，并核对主潜变量和超潜变量的整数值。控制台同时输出原始 L 字节数、最终字节数、回退原因、整数修改数量、策略调用次数和耗时。实验性的 --dy 改变量化步长，非单位步长使用显式记录步长的 CEL1 头，参照为同一量化步长下的 L。

## 独立解码

```bash
"$PYTHON" src/dynamic_infer.py decode --packet result.flx \
  --out reconstructed.png --float-out luma.npy
```

解码只需要码流、主干权重及软件环境。程序按帧头选择对应尺寸，重新编码校验文件，最后输出取整的 8 位亮度 PNG。可选的浮点亮度数组以 0 至 255 为单位，论文中的目标 PSNR 使用这种浮点值计算。若重新编码校验失败，请先确认检查点和熵编码环境。

主清单 frozen.json 只列本包提供的推理方案。evaluation/frozen.json 保存论文评测的完整清单，包含消融对照。二者都使用相对于解压目录的路径。

## 连续处理多张图片

可以创建一个只供单线程调用的编码对象，重复使用主干、检测器和策略。这个示例在解压后的包根目录运行。每张图都重新计算检测结果和比特预算。预测掩码可用第二个位置参数传入原始 PNG 字节。

```python
from pathlib import Path
import sys
sys.path.insert(0, "src")
from dynamic_infer import Encoder

encoder = Encoder(msh_cache="/FLIC/ce-thu-hit-1226/cache", reuse=True, graph=True)
for path in sorted(Path("images").glob("*.png")):
    packet, info = encoder.compress(path.read_bytes(), steps=24)
    with path.with_suffix(".flx").open("xb") as f:
        f.write(packet)
    print(path.name, len(packet), info["integer_edits"], info["reason"])
```

`graph=True` 只适用于 CUDA 上的固定形状打分。首次使用一种候选数和分段长度时会预热和录制，建议同一进程重复处理相同预算的图像。每轮仍按策略提前停止，图中填充的尾部只计算空操作。更换步数可能创建新的计算图。普通执行默认不开启此选项。`reuse=True` 仅复用当前图像内部的超潜变量码流与上下文。`encode_ms` 不含读取图片、预测检测掩码与末尾的解码核查。整个函数返回前还会检查一次解码得到的整数，该检查不会调整已选文件。
