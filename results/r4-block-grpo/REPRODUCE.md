# 复现 R4 分段训练与评测

## 已完成实验的只读复核

在完整归档解压后的根目录运行。阶段性归档只有 A1、A2、A4 全量记录，第二条命令需在末尾加 `--phase progress`。该模式仅复算这三个训练组、计时、首步和交叉诊断及小批验证，不会尝试选择完整 A 组或生成正式测试结果。需要 Python 3.11 以上和 NumPy，无需访问服务器或查看任何原图。不要开启 Python 优化模式，核对程序依赖断言。

```bash
sha256sum --check --quiet SHA256SUMS
python3 experiments/code-editing/ops/recheck_block_grpo.py results/r4-block-grpo
```

复核程序从每组 8 条采样后缀的真实交付记录重新计算奖励、优势和训练统计，检查模型及源码哈希，独立重跑开发集选轮。随后从实际解码的逐图记录复算配对区间、停点、分块漂移、初始观测对照与分布敏感性，在临时目录生成新表与已有结果核对。它不能替代对私有原图、熵模型和完整码流的校验。服务器端逐文件审计由 `ops/audit_block_packets.py` 完成。首步抽样的精确计算还可用 `python3 experiments/code-editing/ops/test_block_exploration.py` 在小规模枚举问题上核验。

## 有受控服务器权限时重新训练

原实验工作目录为 `/FLIC/distill-z1`，结果子目录为 `r4-block-grpo-1228`。每组完成后应产生训练日志、各轮 Actor 和可能的 B3 双网络权重、优化器断点、逐图 JSON 和 FLX1 文件。以下为全程复跑方法，已完成的步骤见本目录实验结果。不要在原目录重复运行。以下命令在另一个具有同样私有依赖的工作根目录下运行，按相对路径读取权重。

- 将归档的 `experiments/code-editing` 作为 `$CODE`，其下 `inputs` 指向受控数据目录。它包含 `test.txt`、`raw.zip`、`prediction.z`、`gt.zip` 和 `correction` 下的训练图片、检测掩码等文件。
- 依赖原项目的 `large/split.json`、`overnight-1227/masks` 下的 `train_masks.zip` 与 `manifest.json`，以及 `compact.json` 中列出的模板、空间网络和初始 Actor。还需要 `reduced-1228tex/gain/scaled.pt` 与 `reduced-1228tex/delta/delta.pt`，归档中可从 `weights/estimators.json` 按哈希查找这两个文件。复核历史码流一致性另需 `reduced-1228tex/roi664` 和 `stable664` 下的 `rows.json`。
- 原版 FTIC-L 的 `CE_L_CKPT` 需另有权限。使用 `requirements-gpu.txt` 所列环境。所有实验共用同一台 4090，串行执行。每个训练过程只使用一块 GPU。
- 训练、确认选轮、首次独立验证、增量训练、冻结、开发与测试分开进行。采样使用固定种子，浮点和熵编码仍依赖硬件、CUDA、库版本和计算顺序。整套复现实验以独立输出为准。

```bash
set -eo pipefail
export FTIC_DATA="$PWD"
export RUN="$PWD/r4-block-grpo-1228"
export CODE="$RUN/code"
export PYTHONPATH="$CODE/src:$PWD/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CE_L_CKPT=/path/to/FTIC-L/epoch_100.pt
python3 "$CODE/ops/test_block_credit.py"
python3 "$CODE/ops/test_block_rollout.py"

train_r4_arm() {
    local name="$1" arm="$2"
    shift 2
    python3 -u "$CODE/ops/train_block_grpo.py" --config "$CODE/compact.json" \
      --out "$RUN/$name" --run "$name" --arm "$arm" "$@"
}
train_r4_arm A4 A4
train_r4_arm A1 A1
train_r4_arm A2 A2
train_r4_arm A3 A3

python3 "$CODE/ops/choose_block_grpo.py" "$RUN" "$RUN/chooseA" --phase A
eval_r4_suite() {
    local label="$1" suite="$2" split="$3"
    shift 3
    local jobs="$RUN/$suite/jobs.json"
    local digest
    digest=$(sha256sum "$jobs" | cut -d' ' -f1)
    python3 -u "$CODE/ops/eval_block_grpo.py" --config "$CODE/compact.json" \
      --suite "$jobs" --lock "$digest" --split "$split" --out "$RUN/$label"
    python3 "$CODE/ops/audit_block_packets.py" "$RUN/$label" "$@"
    python3 "$CODE/ops/report_block_grpo.py" "$RUN/$label" "$RUN/$suite" "$RUN/$label-report"
}
eval_r4_suite valA chooseA val
WINNER=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$RUN/chooseA/selection.json")
train_r4_arm B1 "$WINNER" --one
train_r4_arm B3 "$WINNER" --supervised
python3 "$CODE/ops/choose_block_grpo.py" "$RUN" "$RUN/chooseAB" --phase AB
eval_r4_suite devAB chooseAB dev
python3 "$CODE/ops/replay_block_anchors.py" "$RUN/devAB" "$CODE/compact.json" "$RUN/anchorAB"
python3 "$CODE/ops/analyze_block_anchors.py" "$RUN/devAB" "$RUN/anchorAB" "$RUN/anchorAB-report"
```

核对 `devAB-report/stage-C.csv`、`chooseAB/jobs.json` 和测试名单摘要。冻结后再使用下列命令评测。所有参数按训练和开发记录选择，不因测试结果变更。

```bash
eval_r4_suite testAB chooseAB test --prior "$PWD/reduced-1228tex"
```

如训练进程因环境中断，可在同一代码和完全相同参数下追加 `--resume`，它将从已保存的完整轮次恢复。评测的 `--resume` 按图检查已写入文件和哈希后继续。完整归档不含优化器断点或 FLX1 原文件，仅服务器保留。单图运行见 [编码指南](../../experiments/code-editing/docs/block_grpo.md)。

## 口径

1. `reconstructions` 为编码决策时 FTIC-L 的合成调用。计算训练监督、取得真实评价标签、接收端回读和轨迹诊断不计在内。编码器仍运行分析变换、熵上下文更新和小型预测网络。
2. `seconds` 为复用单图 L 分析与熵缓存时的计时。每种方案都加回共同分析耗时，计时不含检测、加载、GT、诊断或接收端解码。组间使用循环顺序，每个方法做图捕获预热。每组含少量记录开销，不能直接按单独批处理吞吐解读。
3. `target_psnr` 按 0～255 亮度和真实目标总平方误差计算。微小目标采用 8 连通分量、面积不超过 16，对每个目标先除以面积，再等权合并。先算总量比，再取对数。配对重采样以图像为单位，避免把同图多个目标视为独立。
4. `target_worse` 统计该块真实 GT 误差高于块首的图数。动作包括有效 STOP，空块终止。最后一块可能只保留部分前缀。实际交付可以选回以前的停点，也可能因长于 L 回退。轨迹的块末统计不等同于送达质量。
5. `before_byte_dB` 只将真实字节超限的文件换回其试发候选。因预测质量而未进入试发的文件仍为 L。`first-change.csv` 按第一次出现不同的整数动作划分，`prefix_only` 表示一条动作串是另一条的前缀。相同动作串也可能因分块、停点或字节回退产生不同文件。
6. `hold` 用于选择最佳训练轮次，`val` 用于核对方向，`dev` 为二者合并。多次运行相同图片产生的结果不能累加样本量。所有测试均为历史图片。完整选择流程见 [协议](PROTOCOL.md)。
