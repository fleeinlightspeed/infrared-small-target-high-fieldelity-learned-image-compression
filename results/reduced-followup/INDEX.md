# FTIC-L 减少编码端重建 · 复核包

先看 [实验一览](../../results/reduced-followup/EXPERIMENTS.md) 和 [取消全图门槛后的结果](../../results/reduced-followup/ROI.md)。[旧口径实验](../../results/reduced-followup/README.md) 和 [首轮固定轮次](../../results/reduced-1228/README.md) 保留作参考。各轮都用相同的 664 张历史测试图，不能把不同轮次合成更大的样本。各方法均按单图生成完整 FLX1 文件，检测掩码预先缓存。

- [中文总表](../../results/reduced-followup/current-primary.csv) 合并当前口径下不同批次的独立方法，附去掉前 32 张后的敏感性分析。不同批次的速度会有波动。
- [最新方案对照表](../../results/reduced-followup/roi-analysis/summary.csv)、[次数分布](../../results/reduced-followup/roi-analysis/counts.csv) 及 [逐图指标](../../results/reduced-followup/roi-analysis/per-image.csv) 汇总去掉全图门槛后的质量、码长、合成次数和耗时。
- [同次数随机分配对照](../../results/reduced-followup/allocation.csv) 比较按图分配和随机分配的增益，包括微小目标单独统计。
- [数值回放](../../results/reduced-followup/roundoff-analysis/summary.csv) 与 [分支文件复查](../../results/reduced-followup/stable-analysis/verification.json) 记录浮点分数接近时的处理。
- 本包以主对照、稀疏分配和数值复查为止。匹配估计器、延迟观测及新独立计时未执行，中文总表的相应计时列留空。
- 旧口径下的 [调用次数分布](../../results/reduced-followup/counts.csv)、[成对比较](../../results/reduced-followup/comparisons.csv) 和 [按目标大小比较](../../results/reduced-followup/coverage.csv) 可用于复核结论。
- [选择规则](../../results/reduced-followup/PROTOCOL.md) 和 [单图编码指南](../../experiments/code-editing/docs/reduced_followup.md) 说明各方案的差别及适用条件。

## 校验文件

在解包后的根目录运行。复算归档统计只需 Python 3.10 以上和 NumPy。单图编码另需 FTIC-L 主干、三份动态策略参数和对应环境。包内不含私有图像、检测器、GT、原始 FTIC-L 主干或测试码流。每张图的文件哈希、字节数、亮度哈希以及误差统计均保留。

```bash
sha256sum --check --quiet SHA256SUMS
python3 experiments/code-editing/ops/recheck_reduced.py results --primary-only
```

程序从 80 张开发图重新选择方法，核对固定清单与数据划分，再从 664 张逐图记录复算主表、配对区间与分支。可加 `--out new-summary` 将结果保留到新目录，加 `--history` 复核早期实验。真实 FLX1 文件保存在服务器实验目录。有对应文件时可额外运行 `ops/check_reduced_packets.py` 核对长度和哈希。运行时不要关闭 Python 的断言。

研究代码集中在 `experiments/code-editing/src/reduced_*.py` 和 `experiments/code-editing/ops/*reduced*.py`。不同试验使用的早期源码保存于 `results/reduced-1228/snapshots` 及 `results/reduced-followup/initial-sources`。只追踪推理时可优先阅读 `reduced_infer.py`、`reduced_roi.py`、`reduced_prune.py` 和 `reduced_dynamic.py`。

## 补充复核

以下命令分别检查独立计时、开发集轨迹、首轮零合成补测、面积校正和取消门槛的主实验。请与上面 `--out` 的目录分开执行。

```bash
export OPENBLAS_NUM_THREADS=1
d=results/reduced-followup
a=results/reduced-1228
ops=experiments/code-editing/ops
mkdir -p new-summary
python3 "$ops/verify_reduced_profile.py" results
python3 "$ops/fit_reduced_sparse.py" "$d" new-summary/sparse-choice
python3 "$ops/verify_reduced_roi.py" "$d/sparse664" "$d/sparsechoice" "$d/roi664" new-summary/sparse
python3 "$ops/verify_reduced_roi.py" "$d/stable664" "$d/stablechoice" "$d/roi664" new-summary/stable
python3 "$ops/verify_reduced_roundoff.py" "$d" new-summary/roundoff
python3 "$ops/report_reduced_current.py" "$d" new-summary --primary-only
python3 "$ops/analyze_reduced_allocation.py" "$d" new-summary
python3 "$ops/compare_reduced_traces.py" "$a/trace64" "$d/jointtrace" new-summary/trace.csv
python3 "$ops/verify_reduced_extra.py" "$d/gain664" "$d/follow664" new-summary/gain "$d/gainchoice"
python3 "$ops/verify_reduced_area.py" "$d/area664" "$d/follow664" new-summary/area
python3 "$ops/audit_reduced_s24.py" "$d/follow664" new-summary/s24 --energies "$d/s24check/energies.csv"
python3 "$ops/verify_reduced_roi.py" "$d/roi664" "$d/roichoice" "$a/test664" new-summary/roi
```
