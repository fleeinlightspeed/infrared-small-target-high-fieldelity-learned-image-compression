# S24、R2、R4 的低重建编码器

本轮沿用 FTIC-L、三份动态策略参数、预测掩码和单份 FLX1 码流。接收端用原解码器。编码器的重建次数指单图决策期间实际执行 FTIC-L 像素合成网络 `g_s` 的次数。误差估计、TCA、试编码和校验都有开销。评测阶段的解码单独统计。

## 当前方法

用 `ops/roi664_reduced.json` 和 `mode=roi`。最后一轮的动作前缀、跨轮选点和最终验收均不施加全图 1% 门槛。原策略参数保持冻结，保留它已学习的全图特征。优先选择预计能省至少 3 比特且检测区域误差改善的停点，最多再试编码一次。以真实文件长度与本图 L 比较，超长就发 L。接收端只收到一份标准文件。实测次数不含接收端或离线评测。

| 每图合成上限 | 方法名 | 真实观测时刻 |
|---:|---|---|
| 0 | `S24_roi_zero_*`、`R2_roi_zero_*`、`R4_roi_zero_*` | 估计初始误差。R2 与 R4 另估计联合变化 |
| 1 | `S24_roi_one`、`R2_roi_one`、`R4_roi_one` | 只在修改前 |
| 1 | `S24_roi_adapt50`、`R4_roi_adapt25`、`R4_roi_adapt50` | 按图在零次与首次实测之间选择 |
| 2 | `R2_roi_two`、`R4_roi_two` | 初始和第 1 轮后，或初始和第 2 轮后 |
| 3 | `R4_roi_three` | 初始、第 1 和第 3 轮后 |
| 3 | `R4_roi_three_blocks` | 8、16、8 步各段开始时 |
| 4 | `R4_roi_four` | 四个 8 步轮次各自开始时 |
| 2、3、5 | `S24_roi_ref`、`R2_roi_ref`、`R4_roi_ref` | 各轮开始时实测，末轮有候选时再做一次实测终检 |

`*_roi_ref` 是同口径参照。除参照外不强制对未实测的最终候选做末次合成。检测区域权重是预测核心、膨胀一像素的核心、扩张框分别乘 0.80、0.18、0.02 后相加。自适应分支先用初始误差估计器计算该区域加权误差，再除以预测核心像素数的平方根。达到开发集阈值时才用首次实测。名称里的 25 和 50 是开发集比例，部署时不需对其他图片排序。零次组仍估计像素误差、计算局部亮度特征。所有组都执行真实熵编码。

本轮正式清单中零次组的完整名称为 `S24_roi_zero_proxy`、`R2_roi_zero_split` 和 `R4_roi_zero_scaled`。另有仅初始实测的 `R4_roi_one_joint`，用卷积网络估计后续全部修改的联合变化，作为 `R4_roi_one` 的对照。只需现有策略和 FTIC-L、无需额外权重的版本包括 `S24_roi_one` 及 `R4_roi_one`、`R4_roi_two`、`R4_roi_three`、`R4_roi_three_blocks`、`R4_roi_four`。

## 单张图片

解包后进入 `code`。包里提供误差估计器、源码和配置。另备 FTIC-L 主干、`compact.json` 列出的三份原策略权重、256 × 256 原图和同尺寸二值检测预测掩码。无需用真实标注。默认环境的私有权重根目录为 `/FLIC/distill-z1`。更换路径时保留清单内的相对层级。解包前确认目标目录为空，避免覆盖已有项目。

```bash
sha256sum --check --quiet SHA256SUMS
export FTIC_DATA=/FLIC/distill-z1
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export PYTHONPATH="$PWD/src:$FTIC_DATA/deps"
python3 src/reduced_infer.py --config compact.json --root "$FTIC_DATA" \
  --suite ops/roi664_reduced.json --method R4_roi_one --fast \
  --image input.png --prediction predicted.png --out one.flx
```

单图命令拒绝覆盖已有输出。可换用表中其他方法。程序会核对模型哈希。新估计器按 `weights/estimators.json` 自动定位，也可以显式传 `--proxy` 和 `--refiner`。在源码仓库直接运行时，根据清单到私有数据根目录查找这两份文件。对于每张图都严格零次的配置，可在加载和校验完整权重后移除合成网络。命令行用 `--omit-synthesis`，Python 用 `encoder.omit_synthesis()`。按图选择是否重建的配置仍需保留该网络。主对照实测使用完整权重并记录真实调用计数。

多图场景在同一进程中串行复用 Encoder。首次使用不同步长的 CUDA Graph 会有额外开销。下面的 `stats` 包含码长、重建次数、候选是否实测和回退原因。当前自适应方案还返回 `branch` 和 `difficulty`。

```python
from pathlib import Path
from PIL import Image
import numpy as np
from reduced_infer import Encoder

encoder = Encoder("compact.json", "ops/roi664_reduced.json", "R4_roi_adapt50",
                  "/FLIC/distill-z1", fast=True)
with Image.open("predicted.png") as image:
    mask = np.asarray(image.convert("L"))
packet, stats = encoder.compress(Path("input.png").read_bytes(), mask)
assert len(packet) <= stats["baseline_bytes"]
print(stats)
```

## 低平均次数与改变观测时刻

使用 `ops/sparse664_reduced.json` 时，可选 `S24_roi_sparse`、`R2_roi_sparse` 或 `R4_roi_sparse`。它们从主对照里各自已锁定的零次与只实测首次的版本二选一。判别量与主对照自适应版本一致。阈值在 80 张开发图上固定，分别使 14、14、10 张调用一次合成，其余零次。实际覆盖率由输入分布决定。这三种配置仍有每图最多一次的开销，不适用于要求严格零次的情形。单图用法为

```bash
python3 src/reduced_infer.py --config compact.json --root "$FTIC_DATA" \
  --suite ops/sparse664_reduced.json --method R4_roi_sparse --fast \
  --image input.png --prediction predicted.png --out sparse.flx
```

以下三类是补充实验的实现说明。只有训练并生成 `ops/match_dev_reduced.json` 后才可使用对应权重与清单。主对照归档不含该补充训练的结果。

- `*_roi_zero_matched` 先把原图局部细节与量化误差估计分别投影到通道响应模板，再学习对每个系数的投影修正。使用 `weights/matched.pt`。编码期间不调用 FTIC-L 像素合成。
- `*_roi_delayed_*` 先用初始误差估计做有限次修改，在指定段结束后才实测一次。末尾数字代表实测前的累计动作上限。初始误差以这次实测的误差减去预计总变化重新估计。修改后曾实测的候选仍要和估计的 L 比。代码把 `observed_checkpoint` 和 `measured_guard` 分开记录。
- `R4_roi_two_joint`、`R4_roi_three_joint` 在未实测的轮次，采用相对最近一次真实观测的联合预测。两者的最高重建次数分别为 2 和 3。

## 分数很接近时如何复现

原始对照沿用浮点数直接选最小的规则。另有 `ops/stable664_reduced.json`，对应 `R4_stable_zero`、`R4_stable_adapt25`、`R4_stable_adapt50` 和 `R4_stable_sparse`。只有走到零次分支时才变更停点选择。满足区域改善和码率优先级的停点中，若最小的预测加权误差是 m，取不超过 m + 16 × 浮点机器精度 × max(1, |m|) 的第一个。其他条件沿用对应原方法。这个规则不保证跨设备或不同计算后端都得到相同文件。

`ops/replay_reduced_roundoff.py` 可在原服务器上核对发生差异的文件及候选停点。传入 `--config`、原主对照的 `--folder`、全新目录 `--out` 和从 0 编号的 `--indices 274 551`。该命令读取原码流，不读取真值。复核时对归档码流进行的解码不计入决策次数。

## 复核当前配置

完整复跑需要原始数据、预测缓存、私有权重和私有环境。单图程序能自动查找包内的误差估计器。批量评测则从 `FTIC_DATA` 读取清单中指定的相对路径。依赖已按原始布局保存的服务器可直接运行以下命令，另选未使用的输出路径。未设置 `FTIC_DATA` 时默认指向 `/FLIC/distill-z1`。这里沿用上面的环境变量。

```bash
python3 ops/test_reduced_roi.py
bash ops/run_reduced_dynamic.sh test "$PWD/replay-roi" --fast \
  --suite "$PWD/ops/roi664_reduced.json" --lock 30a96c3173a26754ab71fdf6e06c89a0aff6f06cc24703d39c50216376c53d8e
python3 ops/check_reduced_packets.py replay-roi \
  --reference "$FTIC_DATA/reduced-1228a/test664/rows.json" > replay-roi/audit.json
python3 ops/verify_reduced_roi.py replay-roi "$FTIC_DATA/reduced-1228tex/roichoice" \
  "$FTIC_DATA/reduced-1228a/test664" replay-stats
```

`ops/prepare_reduced_roi.py` 接收分解估计器权重与开发清单输出路径。使用生成的 26 组清单分别跑 hold 和 val。把两份结果目录以及新输出目录依次传入 `ops/select_reduced_roi.py`，可重现正式清单。完整结果包还提供仅需 CPU 和 NumPy 的 `ops/recheck_reduced.py`，在主对照归档根目录传入 `results --primary-only`。如已包含补充实验和独立计时，传入 `results`。计时随设备和运行负载变化。重新编码只在原硬件和软件组合下做逐字节核验。

补测使用相同的 `test` 命令，替换输出目录、清单与锁定哈希。稀疏分配清单的 SHA-256 为 `b846c3e3d50b8e27e6173cd9e2bcc468a699995f1f0db5356bf17856e16f2db6`。稀疏分配和观测时刻补测的 `--reference` 指向上述主对照的 `replay-roi/rows.json`，`verify_reduced_roi.py` 的第二个输入换成各自的选择目录，第三个输入换为 `replay-roi`。

`ops/fit_reduced_match.py` 从私有数据根目录运行，传绝对路径的 `--config`、`--initial` 和新的 `--out`。初始权重为 `weights/latent.pt`。完整评测使用 `reduced-1228tex/match/proxy.pt`。在与主对照相同的开发划分复跑时，先用 `ops/prepare_reduced_match.py` 写入权重哈希，再跑 hold 与 val。将四份开发结果按 `roihold`、`roival`、`matchhold` 和 `matchval` 的名称保存在共同的根目录下，训练产物目录名为 `match`。用 `ops/select_reduced_match.py` 传入共同的根目录与新的选择目录，即可决定哪些方案需要补测。生成稀疏分配清单时使用 `ops/fit_reduced_sparse.py`，共同根目录中另需 `roichoice`。

## 历史实验的方法

后面的旧实验均使用原全图门槛，或在该门槛下训练和选择估计器。复现时使用 `ops/follow664_reduced.json` 或明确指定的旧清单。

| 方法 | 可以省去的运算 | 质量检查 |
|---|---|---|
| `S24_prune`、`R2_prune`、`R4_prune` | 排除不可能入选的末端候选 | 沿用原版规则，逐图核对输出文件 |
| `R4_joint_endpoints_13` | 第 2 轮后的真实观测 | 保留终检，最多 4 次 |
| `S24_joint_endpoints_select`、`R2_joint_endpoints_1_select` | 低风险时的终检 | 部分候选由模型判断，有漏检风险 |
| `R4_joint_endpoints_select` | 全部中间观测和部分终检 | 最多 2 次，有漏检风险 |
| `R4_joint_endpoints_13_select` | 第 2 轮后的观测和部分终检 | 最多 4 次，有漏检风险 |
| `R2_proxy_joint`、`R4_latent_joint` | 所有真实合成 | 只用估计值，仍逐图比较真实字节 |
| `Route25`、`Route50`、`Route75`、`RouteAll` | 按预估误差分配每张图的预算 | 编辑走原版检查，前三种会直接发送部分 L 文件 |

第一轮实验的固定轮次方案见 [原始说明](reduced_dynamic.md)，解包后见同目录的 `README.md`。例如只保留第 2 轮后刷新和最终实测的 `R4_endpoints_2` 使用 `ops/test_reduced.json`，无需任何新模型。

## 旧实验怎样减少次数

**保持原始文件。** 只有最后候选有机会通过时，先做一次真实编码。如果它过长，两种终检结果都会发送 L。如果已有候选满足真实质量和预计至少省 3 比特的条件，新候选预计节省不足 3 比特就无法胜出。两种情况都可以省掉末次合成。满足条件的边界是小于等于 −3 比特。短路后可能把原来的质量回退标成字节回退，核对的是最终文件及其解码结果。

**联合预测改动。** 79,202 参数的卷积模型以最后一次真实测得的整数、TCA 校正量及误差为参照，合并考虑其后所有整数变化。输入包括响应模板的有符号叠加、变化能量、校正变化、原有误差和局部细节。模型预测亮度变化和方差，候选平方误差用预测残差的平方加估计方差。下一轮仍相对同一实测点计算，直到下一次真实刷新。零重建版本把初始误差预测作为固定参照。它们仍需估计亮度残差和局部特征。

**有条件终检。** 设全图初始实测平方误差为 B，预计候选平方误差为 P，预计方差之和为 V。P 已含一次 V。仅对未实测的入选候选，如果 (P−B+V)/B 小于 0.004 就省略终检，额外的 V 用于保守筛选。该分数是经验值，不能给出真实质量保证。在 64 张开发图的 5 个配置上，用 0.001 的间隔查看 0 至 0.010 的阈值。0.006 是没有漏掉已观察超限候选的最高档，正式配置再留出两档余量。各配置共享图像，不能把候选当作独立样本。

**按图分配。** 从初始亮度误差预测的平方计算检测区能量，权重为核心 0.80、膨胀核心 0.18 和扩张框 0.02。80 张开发图的四分位点约为 105.96、165.83 和 285.98。按得分从低至高，四档分别选用下表分支。表名中的百分比对应开发集设计，真实覆盖率随输入分布变化。

| 方案 | 最低四分位 | 第二档 | 第三档 | 最高四分位 |
|---|---|---|---|---|
| Route25 | L | L | L | R2 |
| Route50 | L | L | S24 | R4 |
| Route75 | L | S24 | R2 | R2 |
| RouteAll | S24 | S24 | R2 | R4 |

## 核对和复跑旧实验

CPU 可先运行 `python3 ops/test_reduced_dynamic.py`、`python3 ops/test_reduced_prune.py`、`python3 ops/test_reduced_delta.py` 和 `python3 ops/test_reduced_estimators.py`。模型和框架版本见随包清单。对照测试需要原数据、预测缓存和已有权重，命令从独立解包目录运行。若正式数据根目录已含对应路径，可直接使用。否则在该根下新建与配置一致的独立目录，并将 `weights/proxy.pt` 放在 `reduced-1228a/proxy/proxy.pt`、`weights/delta.pt` 放在 `reduced-1228tex/delta/delta.pt`、`weights/latent.pt` 放在 `reduced-1228tex/latent/proxy.pt`。不要覆盖任何已有权重。

```bash
bash ops/run_reduced_dynamic.sh test "$PWD/replay" --fast \
  --suite "$PWD/ops/follow664_reduced.json" \
  --lock aa7701f2d1a53bb4174eb0e850c9474ac19a34340d7feec705fbe635208acbdb
python3 ops/check_reduced_packets.py replay \
  --reference "$FTIC_DATA/reduced-1228a/test664/rows.json"
python3 ops/verify_reduced_followup.py replay "$FTIC_DATA/reduced-1228a/test664" report
```

`--resume` 核对已完成图像并继续。无需重新解码就能复核归档统计。将第三条命令中前两个目录分别换成随包的 `results/reduced-followup/follow664` 和 `results/reduced-1228/test664`。只有在服务器保有实际文件时才能运行第二条的码流复核。不要用 Python 的优化开关关闭断言。

## 训练划分

三种新增模型只用训练划分的 583 张拟合图训练。另 64 张开发图选点。评测使用已锁定的配置。卷积误差模型的监督来自离线真实合成。模型不接收 GT 掩码。按图预算只在 80 张开发图上确定四分位点。

| 脚本 | 内容 | 推理权重 |
|---|---|---|
| `ops/fit_reduced_texture.py` | 纹理分组与误差预测，开发对照 | `weights/texture.pt` |
| `ops/fit_reduced_delta.py` | 两种轨迹共 4,378 个训练状态，第 4,000 步入选 | `weights/delta.pt` |
| `ops/fit_reduced_latent.py` | 逐系数校准投影，10 个训练视图，第 4,800 步入选 | `weights/latent.pt` |
| `ops/fit_reduced_route.py` | 禁止调用合成网络的预算标定 | `gates/route.json` |

以上训练脚本从私有数据根目录启动，传入绝对路径的 `--config` 与新的 `--out`。预算标定另传 `--proxy reduced-1228a/proxy/proxy.pt`。原始记录的权重和锁定哈希可核对已有结果。跨 GPU、算子后端或重新训练时不保证逐比特相同。

## 补充配置

- `ops/area_reduced.json` 提供 Area25、Area50、Area75 和 AreaAll。分别在 Route 系列的能量上除以预测核心面积、面积、面积平方根和面积平方根。空检测面积按 1 处理，空掩码执行零修改。四分位点由 `ops/fit_reduced_area.py` 在 80 张开发图上重新标定。每次决定只看当前图。
- `ops/gain664_reduced.json` 提供 `R4_scaled_joint` 与 `R4_latent_joint`。前者沿用 79,202 参数的变化估计器，换用含局部上下文的 258,935 参数初始误差估计器，并在送入动作模块前乘 0.927127。后者仅使用逐系数校准，无此倍率。两者都不执行编码端 FTIC-L 合成。原始输入和估计误差可用于构造局部亮度特征。
- `ops/fit_reduced_gain.py` 在 583 张拟合图上训练 12 个视图，训练时需用 `--initial` 指定上一版 latent 权重。推理使用第 1,200 步与固定标定倍率。解包后的单图程序自动查找 `weights/gain.pt` 和 `weights/scaled.pt`。完整复跑的相对权重名分别为 `reduced-1228tex/gain/proxy.pt` 和 `reduced-1228tex/gain/scaled.pt`。测试仅需后一个。用 `ops/prepare_reduced_gain.py` 写入权重哈希，`ops/select_reduced_gain.py` 按合并开发集选择候选。所有真实合成监督来自离线训练和验证。
- `ops/profile_reduced.py` 对 16 张开发图分开计时，每种方法独立分析、建立熵上下文并编码。CUDA 事件记录合成、TCA、初始误差预测、联合变化估计四个区间。总时间用同步墙钟。余项含分析变换、超先验、动作选择、数据传输、真实编码和主机工作，不能单独归为某一项。

## 使用真实观测分配动作（仅开发集）

使用 `ops/block_dev_reduced.json`。只完成 80 张开发图比较和方案标定。配置中的 `programs` 列出各档动作上限，例如一档 [8, 8, 16] 表示分 3 轮，最多分别执行 8、8、16 步。配置 `B` 后的数字给出轮数，各下划线后的数字对应每轮预算。全部使用与 R4 相同的三份原参数。每轮开始时从当前整数取得一次真实观测，最后的待选结果按原版做真实检查，最多调用轮数加一次。遇到 STOP 或不可能入选时可提前退出。

由标定程序生成的 `Measured3` 和 `Measured4` 预案没有运行正式测试。它们在建立第一个候选表后读取本来就要用的初始加权误差，再除以预测核心面积的平方根。仅运行所选的一个分支。初始候选表复用，不重复调用合成网络，也无需额外学习模型。名称里的 3 和 4 为开发集设计时的平均预算。若要求每张图都不超过 3 次，使用 2 轮配置。复跑可先用 `ops/block_dev_reduced.json` 分别执行 hold 和 val，再将两个目录及新的输出目录依次传入 `ops/select_reduced_blocks.py`。

## 同时检查区域余量和全图余量（仅开发集）

仅完成 80 张开发图标定，没有运行 664 张测试。生成的设计方案使用 `ops/margin664_reduced.json` 的 `S24_margin`、`R2_margin`、`R4_margin`。保留全部非末轮实测。最后一轮的已有合成结果由一个临时前向钩子读取，使用后立即移除。联合变化模型估计末端候选的亮度误差和方差。比较目标会考虑已通过质量与码率检查的早期停点。仅当区域与全图的相对余量均严格大于校准值时才跳过末端合成。任一不足，回到原规则实测。它仍是一种近似策略。

使用 `ops/margin_dev_reduced.json` 在 64 和 16 张开发图上关闭经验省略，保留实际结果及预测值。将两个输出、第一轮含有 `hold3` 和 `val3` 的父目录及新的输出目录作为参数传给 `ops/fit_reduced_margins.py`。程序会先核对历史文件，再使用最后候选实际胜负进行标定。推理除原参数外仅需 `weights/delta.pt`。

## 分开预测连续偏差与舍入误差

`ops/roi_dev_reduced.json` 提供 `S24_roi_zero_split`、`R2_roi_zero_split`、`R4_roi_zero_split`。训练时将连续潜变量和实际量化潜变量对应的亮度误差分别用作辅助监督和主监督。推理时用原图的局部细节、量化前系数的对比度、舍入误差及校正量进行估计。网络内部已有冻结的逐系数模型，整体 810,023 参数，训练其中的 591,362 个。编码不需要运行合成网络。这是用于检验初始估计瓶颈的开发模型。完整评测权重路径为 `reduced-1228tex/split/proxy.pt`，单图入口自动使用 `weights/split.pt`。
