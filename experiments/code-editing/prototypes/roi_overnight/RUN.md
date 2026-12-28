# 如何核对和复跑

## 先读协议

参见 [PLAN.md](PLAN.md)。已有实验目录为 `/FLIC/distill-z1/roi-random-grpo-1228/primary`。所有训练数据都来自先前冻结的 FTIC-L、检测掩码、原始 G32 示范和拟合图。本目录是同仓库 `prototypes` 下的一个子目录，依赖同级的 `roi_markov`、`roi_joint` 和 `roi_policy_v1`。完整训练和编码还依赖项目的 `src`、编解码库、数据和模型文件。

`inference28.py` 是只做编码的入口。输入原图、检测掩码和压缩模型原本使用的扩张框。单次编码仅将一个标准 FLX1 文件交给接收端。诊断统计不会进入码流。

```python
from inference28 import encode, load_policy

policy = load_policy("policy.pt", device="cuda")
result = encode(model_L, coder_L, policy, image, detector_roi, detector_box, max_edits=32)
payload = result.packet
```

可把最大步数设为 0 到 32 之间的整数。策略可以提前结束。改变预算也会改变模型看到的剩余步数，因此 8 步预算与截取 32 步轨迹的前 8 步是两种不同的实验。

## 查看产物

| 位置 | 内容 |
| --- | --- |
| `C01/visits/plan.json` | 全程继续组首轮逐图动作、自然停止点和标注时间 |
| `*/labels.pt` | 对抽中状态给出的 G32 下一步分数 |
| `*/action/epoch_000.pt` 到 `epoch_030.pt` | 动作权重、优化器、抽样索引 |
| `*/endpoints/epoch_*.pt` | 训练用的前缀误差、估计比特、停止目标和路径 |
| `*/heads/epoch_*.pt` | 每次停止头训练从初值到第 60 个 epoch 的全部状态 |
| `*/policy/epoch_*.pt` | 动作网络及停止头组装成的可部署权重 |
| `*/epochs/epoch_*.json` | 80 张验证图逐图动作、原文件及试编码长度和误差 |
| `*/selection.json` | 测试前冻结的权重及校验值 |
| `*/test/frames` | 已选权重及基线的最终 FLX1 文件 |
| `*/test/rows.json` | 逐图解码质量、每一步修改、回退及文件哈希 |
| `rl_seed.json` | 各组最优验证分数和强化学习起点 |
| `grpo/*/config.json` | 各次强化学习实际采用的奖励和优化超参数 |
| `grpo/*/trace_*.pt` | 抽样动作、旧策略对数概率、真实重建误差、过程奖励和优势 |
| `grpo/*/block_*.pt` | 强化学习权重及优化器 |
| `grpo/selection.json` | 强化学习测试前冻结的权重 |

## 从头运行模仿阶段

在服务器使用新的工作目录，保留已完成的实验。下面的 `WORK` 对应一份含本次代码的新目录，`code` 保持原先的相对路径和库链接。已有实验的实际启动脚本与日志均在挂载盘上。

```bash
export PYTHON=/root/ce-venv-1226/bin/python
export DATA=/FLIC/distill-z1
export PRIOR=$DATA/roi-dagger30-1228/run1
export BASE=$DATA/roi-markov-1227/g32-v1
export WORK=$DATA/roi-random-grpo-1228/repeat
export S=$WORK/code/prototypes/roi_overnight
export PYTHONPATH=$DATA/deps
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export CE_THREADS=2 CE_STRICT=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd "$DATA"
"$PYTHON" -u "$S/dev28.py"
"$PYTHON" -u "$S/visits28.py" --cache "$BASE/encoded" --soft "$BASE/soft" \
    --config "$WORK/code/refs/frozen.json" --student "$BASE/stop/chosen.pt" \
    --seed 20101 --out "$WORK/C01/visits"
```

首轮 C 先执行上面的全长采集。然后按轮次计算三组。把 `rounds` 设为结果表实际包含的完整轮数。可以并行不同组的步骤，同组的下一轮须读取上一轮冻结的学生。更换 GPU 或数值实现可能影响接近并列的离散选择。

```bash
for i in $(seq 1 "$rounds"); do
    for a in C N M; do
        if [ "$i" != 1 ] || [ "$a" != C ]; then
            "$PYTHON" -u "$S/sample28.py" "$a" "$i"
        fi
        group=$(printf '%s%02d' "$a" "$i")
        "$PYTHON" -u "$S/../roi_markov/pack_labels.py" "$WORK/$group/visits" "$WORK/$group/labels.part"
        mv "$WORK/$group/labels.part" "$WORK/$group/labels.pt"
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PYTHON" -u "$S/actor28.py" "$a" "$i"
        "$PYTHON" -u "$S/select28.py" "$a" "$i"
        "$PYTHON" -u "$S/test28.py" "$a" "$i"
    done
done
```

实际收集中复用了其他已完成分支的部分标注。复用需要同一幅图、相同的整数变化集合、相同已用步数和同一冻结教师。没有复用的状态直接查询 G32。由于执行顺序可能影响缓存命中率，复核时以各组 `visits` 和 `labels.pt` 中的实际记录为准。

M 首轮完成后，下面三条命令分别训练、验证和评估继承初值的配对对照。W 只读取 M 采集的样本。其他轮次把三个 1 一起换成相应轮号。第 2 轮的 W 从第一轮 M 的验证选点开始，回放第二轮 M 的训练样本。

```bash
"$PYTHON" -u "$S/paired28.py" action 1
"$PYTHON" -u "$S/paired28.py" select 1
"$PYTHON" -u "$S/paired28.py" test 1
```

## 离线复核

将 `E` 设为解压的证据目录。CPU 复核使用 PyTorch 2.5.1 和 NumPy，可在没有 FTIC 权重或 GPU 的情况下核查索引、模型参数、哈希和统计。以下以 C01 为例。重新解码每个真实文件仍需要原 FTIC-L 依赖。

```bash
python -m unittest -v test_protocol28
python audit28.py "$E/C01" --parent "$E/reference/P.pt" \
  --labels "$E/reference/labels.json" --previous-test "$E/reference/previous_test.json" --endpoints
```

`analysis28.py` 按相同图像重新配对比较权重。`likelihood28.py` 使用编码缓存复算在固定教师路径上的动作拟合程度。`late28.py` 只在验证图上进行强制延长和固定共同起点的诊断。固定长度和共同起点的诊断不应用字节保护，不能作为可交付文件的成绩。相对自然停止前后 4 步的诊断独立做真实试编码和回退。


## 从冻结的模仿策略继续 GRPO

先确定需要参与选点的完整组列表。数字附录记录了每轮实际执行的组、训练批数、温度以及奖励参数。运行列表以复核包中的 `evidence/rl_seed.json` 和 `evidence/grpo/*/config.json` 为准。下面给出一种从已归档的配置打印命令的方法。它只读取配置并把可复跑的命令打印到终端。对照时先检查输出，再在新的工作目录下使用。需要按顺序运行有依赖关系的试验。

```bash
"$PYTHON" - "$E" <<'PY'
from pathlib import Path
import json, shlex, sys
read = lambda p: json.loads(p.read_text())
e = Path(sys.argv[1])
groups = [v["group"] for v in read(e/"rl_seed.json")["choices"]]
print('"$PYTHON" -u "$S/lock28.py"', shlex.join(groups))
runs = {}
for path in sorted((e/"grpo").glob("*/config.json")):
    trial = path.parent.name
    cfg = read(path)
    args = [trial, "--start", cfg["start"], "--seed", str(cfg["seed"]),
            "--blocks", str(len(list(path.parent.glob("validation_*.json")))),
            "--block-size", str(cfg["block_size"])]
    for fields in [cfg["options"], cfg["reward"]]:
        for name, value in fields.items():
            args.extend(["--"+name.replace("_", "-"), str(value)])
    runs[trial] = (cfg["start"].split("/")[0], args)
done = {"P", "best"}
while runs:
    name = next(k for k,(parent,_) in runs.items() if parent in done)
    print('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PYTHON" -u "$S/train_grpo28.py"',
          shlex.join(runs.pop(name)[1]))
    done.add(name)
print('"$PYTHON" -u "$S/finish_grpo28.py" freeze')
steps = read(e/"grpo/evaluation_lock.json")["steps"]
print('"$PYTHON" -u "$S/finish_grpo28.py" test --steps', *steps)
PY
```

`--blocks` 是要达到的保存点总数。在同一目录只增加此数会从最近一次写完验证记录的权重和优化器恢复。每个保存点在一轮训练内最多覆盖 `--block-size` 个图像批次。4 张图一批时，每个完整轮次处理 141 批，最后一批有 3 张。若每 32 批保存一次，则每轮有 5 个保存点。批数、参数优化次数、轨迹数和权重保存次数分别报告。

所有 GRPO 试验结束后，`freeze` 在已更新的权重中选择验证增益最高的一份，同时冻结该试验的最后一份。若两者相同，只测试一次。原始种子独立复测。即使所有强化学习权重都未超过种子，也会保留更新后的最高者用于诚实比较。不会把未更新的种子称为 GRPO 成果。

额外的诊断在权重冻结后运行。以下用 `$GROUPS_TO_CHECK` 表示空格分隔的模仿组号。分批执行时各次使用不同输出文件，再由 `stop_effect28.py` 合并。跨批次会核对重叠的 P 结果一致。

```bash
"$PYTHON" -u "$S/late28.py" --weights $GROUPS_TO_CHECK GRPO --out "$WORK/late.json"
"$PYTHON" -u "$S/compare_modules28.py"
"$PYTHON" -u "$S/check_encoder28.py" "$LOCKED_GRPO_WEIGHT" "$WORK/grpo/test" \
    "$WORK/grpo/encoder_check.json" --method Grpo
```

`compare_modules28.py` 只用验证集，固定一部分再更换另一部分。基础动作网络同时承担改动打分和初级停止判断，额外头也会读取动作网络当前给出的分数。因此固定头参数不等于固定停止时刻。实际运行了哪些诊断见复核包的记录和结果表。

## 从复核包重建所有表格

先按包内说明核对 SHA256 清单，分卷版合并到同一个父目录。进入 `FTIC-ROI-research` 后执行以下命令。建议输出到新目录。它校验已经保存的文件与记录，并从逐图数据重新计算表格、区间和离线交互页。请保留 Python 的断言检查。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python experiments/code-editing/prototypes/roi_overnight/recheck28.py evidence reproduced
```

复核包只包含验证图的编码缓存。它不含所有原始训练图、完整数据标注、G32 训练缓存、冻结编解码器权重和熵编码运行库。CPU 离线复核不调用真实解码器。逐文件实际编码和解码在实验服务器完成。


## 首轮运行记录

首轮全程继续组的 `train.log` 记录了动作模型训练完毕，以及第一次验证在第 2 个 epoch 的前缀重建阶段触发 CUDA 索引断言。原因是基础网络提前停止时，填充动作的位置记为 −1。虽然它的增量为零，张量运算仍会检查索引。修正后只在构建重放张量时把无效索引映射到 0，零增量保持不变，原始动作记录保留 −1。随后用同一组已经训练好的权重从第 1 个 epoch 重新完成全部验证，日志为 `selectc.log`。重算的第 1 个 epoch 增益同为 +0.527921 dB，字节差同为 −138，回退同为 5 张。之后的验证记录按当前脚本哈希保存。
