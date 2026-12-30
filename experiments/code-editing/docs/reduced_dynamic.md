# FTIC-L 编码端减少合成次数

**当前入口**　请先看 [最新推理说明](reduced_followup.md)。独立推理包中该文档名为 `FOLLOWUP.md`。本页仅供复现首轮保留全图误差门槛的实验。

## 计数与码流

实验冻结 FTIC-L、动态策略、320 套响应模板和空间校准器。输入是原图和同一份 MSHNet 预测掩码。动作每次只修改一个主潜变量整数 ±1，同一坐标不重复，超潜变量保持不变。编码器先生成 L 的 FLX1 文件，最多再试编码一个候选，逐图文件更长就发 L。接收端沿用原解码器。

“重建”按决策时实际调用 FTIC-L 像素合成网络 `g_s` 的次数统计。真实整数写回、熵模型 TCA 重算和实际文件编码都保留。解码核验和统计在决策之后。零次版本仍计算亮度误差估计和局部亮度特征，计时包括这部分。接收端需正常解码。

## 决策

- `original` 使用发布版的初始合成、所有轮间刷新和末端检查。
- `initial` 用真实初始误差启动，不单独重建末端。配置中的 `refresh` 指定在哪几轮结束后再做一次真实重建。例如 `R4_initial_2` 在 4×8 步的第 2 轮之后刷新。轮内允许提前停止，因此未必正好是第 16 个动作。`R4_initial_13` 中的 13 表示第 1、3 轮。
- `endpoints` 在上述流程中再核验未测量的选中候选。若已有实测点，再从实测合格点中选优。已测量的候选不会重复合成。质量条件为预测区域加权误差下降且全图平方误差不超过本图 L 的 1.01 倍。
- `zero` 用误差估计代替首次合成，后续不执行真实像素合成。原始模板基线将 `q−y` 按各通道平均响应投影到亮度域。学习版只在离线训练时用冻结编解码器产生监督信号。

每次跳过中间合成时，把校准器对所选动作的有符号亮度响应累加到当前预测区域误差，再裁剪到有效亮度。区域外的邻域亮度沿用上次估计，全图误差由原全图预测分支传递。下一轮重新提候选和校准。每次真实刷新会清除更早的未验证点，保留已测量的候选。预计至少省 3 比特的合格点优先。码长最终按实际文件检查。

跳过末端检查的版本无法保证真实质量。应同时报告目标增益、全图误差超限图数、相对 L 的逐图退化数与逐图字节检查。即使真实质量检查通过，预测掩码与 GT 也可能不一致。

## 复核

- `ops/test_reduced_dynamic.py` 检查预算、早停、空预测、超长回退和质量回退。
- `ops/smoke_reduced_dynamic.py` 在 CPU 上用随机权重和合成图走完真实码流，不能用于比较质量。
- `ops/eval_reduced_dynamic.py` 轮换每张图的方法执行顺序，计时包括各方法分摊的同一份完整前处理时间，排除图像读取、检测和事后解码。`--fast` 对所有对照统一使用 CUDA Graph 和单帧内的熵上下文复用。预热在计时之外。每个不同的文件都要解码核对整数，并比对像素合成结果。GT 在所有方法选定文件后读取。
- `ops/report_reduced.py` 从逐图行重算汇总。每次按图有放回抽样，配对 5,000 次，按汇总 GT 平方误差比计算 PSNR 增益与百分位区间。区间不含多次选模型或训练随机性的影响。
- `ops/check_reduced_packets.py` 在保留码流的服务器上核对文件、汇总及旧版记录。输入为评测目录，可用 `--reference` 指定原始 `rows.json`。

## 训练与选点

拟合使用训练分区的前 583 张图。用旋转 0、90、180、270 度的数据分别经过冻结主干，计算实际亮度误差。学习版使用真实预测核心及扩框，核心附近的训练裁剪更密集。选择权重时用另外 64 张图计算核心区归一化误差加 0.3 倍的扩框区归一化误差。16 张 val 用作补充开发检查。开发集用于比较配置，不能计入历史测试集。

- `ops/fit_reduced_proxy.py` 以量化偏差、TCA 校正及二者在非零符号上的投影，配合多尺度原图高通、亮度和掩码预测亮度误差。使用 4 个残差块，输出一个有符号通道。
- `ops/fit_reduced_linear.py` 用训练图做岭回归，学习 3×3 潜变量邻域到 16×16 误差块的投影。三种特征各试四档正则系数。
- `ops/fit_reduced_bands.py` 按模板差分能量与自身能量之比排序，分成 8 组再投影。这个版本同时增加网络宽深、平滑项和训练时的空间偏移，不能把版本差异都归于分组。
- 两个卷积版本各训练 5,000 步，以开发评分选择保存点。训练用到的冻结合成网络仅产生误差监督。推理时误差预测器仍有额外计算，不能仅凭合成次数判断速度。

## 主要比较

在查看本次历史测试集结果之前，按开发集筛选以下策略。各方法用相同的动作网络和模板。S24 省略末次检查，R2 保留首次和第 1 轮后观测。R4 的主要候选为首次与第 2 轮后观测，分别比较保留与省略末端检查。另外比较第 1、3 轮后观测、仅首次以及只去掉末端检查。固定候选名单后再跑 664 张。比较各档的目标 PSNR、逐图误差、实际文件大小、重建次数和同步耗时。GT 目标 PSNR 的基线为本次同批原始 L。测试图在既往研究中用过多次，不构成独立外部验证。

## 在有 FTIC-L 权重的机器上编码一张图

归档的 `code` 目录包含推理和测评脚本、冻结的 `compact.json`、小型误差预测器及依赖清单。包中不含 FTIC-L 主干、原策略参数、原始图片、完整标注及检测器。原实验的 `/FLIC/distill-z1` 下已有配置使用的三个权重文件。其他机器需要按 `compact.json` 的相对路径放置参数。掩码是 MSHNet 在原图上产生的二值预测，灰度值使用 0、1 或 255。图和掩码均为 256 × 256。以下命令在解包后的 `code` 目录运行。

```bash
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export FTIC_DATA=/FLIC/distill-z1
python3 src/reduced_infer.py --config compact.json --suite ops/test_reduced.json \
  --root "$FTIC_DATA" --method R4_endpoints_2 \
  --image input.png --prediction predicted.png --out output.flx
```

`S24_initial` 和 `R2_initial_1` 分别最多一次与两次。R4 首次加第 2 轮刷新时，`R4_initial_2` 最多两次，`R4_endpoints_2` 最多三次且有实测保护。零次学习版 `S24_proxy`、`R2_proxy` 和 `R4_proxy` 可通过 `--proxy weights/proxy.pt` 使用包内预测器。`S24_zero` 只用响应模板，不需要新权重。未指定 `--fast` 时走普通路径。GPU 多图推理宜复用同一 Encoder，首次 CUDA Graph 录制时间不能直接与预热后的计时比较。

```python
from pathlib import Path
import numpy as np
from PIL import Image
from reduced_infer import Encoder  # PYTHONPATH=src

encoder = Encoder("compact.json", "ops/test_reduced.json", "R4_initial_2",
                  "/FLIC/distill-z1", fast=True)
with Image.open("predicted.png") as image:
    prediction = np.array(image.convert("L"))
packet, stats = encoder.compress(Path("input.png").read_bytes(), prediction)
print(stats["reconstructions"], stats["bytes"], stats["baseline_bytes"])
```

## 同配置评测

需要私有数据及对应权重。使用新的独立解包目录，设置 `FTIC_DATA`，把冻结清单所指的预测器放在 `$FTIC_DATA/reduced-1228a/proxy/proxy.pt`。预测器文件哈希必须匹配清单。原服务器上该文件已经存在。运行目录须能读取 `large/split.json`、`inputs`、`overnight-1227/masks`。无须向普通源码仓库复制任何私有数据。脚本仅在独立解包目录未设置 inputs 时创建链接。

```bash
code="$PWD"
export PYTHONPATH="$code/src:$FTIC_DATA/deps"
bash ops/run_reduced_dynamic.sh val "$code/new-validation" --suite schedule
bash ops/run_reduced_dynamic.sh test "$code/new-test" --fast \
    --suite "$code/ops/test_reduced.json" \
    --lock fa4c69a3ec4241b7a6aeab24cf5f05474b343dfb851f99e75e599fc4d7b3ebc0
python3 ops/check_reduced_packets.py "$code/new-test" \
    --reference "$FTIC_DATA/dynamic-1227/test/test/rows.json"
python3 ops/analyze_reduced.py "$code/new-test" "$code/output"
python3 ops/plot_reduced.py "$code/output/summary.csv" "$code/output/quality"
```

如果没有历史逐图表，省略 `--reference` 及其路径。断点恢复追加 `--resume`，只会复用配置一致且文件哈希核对成功的已完成图像。不要用 Python 的 -O 选项。若只有本次归档的逐图结果，可在 CPU 上直接运行最后两条命令，用包含 `config.json`、`summary.json` 和 `rows.json` 的结果目录代替 `new-test`。重算表格只需要 NumPy，制图额外需要 Matplotlib 及中文字体。
