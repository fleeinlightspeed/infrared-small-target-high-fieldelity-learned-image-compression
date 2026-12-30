# FTIC-L R4 分段 GRPO 阶段归档

2026-12-28 · 已同步并完整复核 A1、A2、A4 的 30 轮训练及冻结起点的交叉诊断。A3、B 组与最终测试未包含在此快照。**未用开发图结果更换实际推理权重。**

先看 [结论和接续点](./README.md)、[修改学习流程复查](./REVIEW.md) 和 [训练与验证计时](./COST.md)。[正式方案](./PROTOCOL.md) 与 [计划的补充诊断](./DIAGNOSTICS.md) 描述完整流程，实际完成范围以本页为准。

## 如何复核

解压后在根目录使用 Python 3.11 以上和 NumPy 运行下列命令，无需原图或 GPU。请保持断言开启。

```bash
sha256sum --check --quiet SHA256SUMS
python3 experiments/code-editing/ops/test_block_exploration.py
python3 experiments/code-editing/ops/recheck_block_grpo.py results/r4-block-grpo --phase progress
```

- [复现说明](./REPRODUCE.md) 和 [单图指南](../../experiments/code-editing/docs/block_grpo.md) 说明数据依赖和训练命令。归档的 `experiments/code-editing/jobs.json` 只提供 A0 与 B0 的推理配置。私有 FTIC-L、原策略及原图需另有权限。
- [交叉实验](./PIPELINE.md)、[逐个动作真实测量](./pipeline/rows.json)、[实际文件统计](./pipeline-report/summary.csv) 及 [配对差](./pipeline-report/contrasts.csv) 可以复核哪个环节受初始观测影响。用 Matplotlib 与 Noto Sans CJK 字体运行 `python3 experiments/code-editing/ops/plot_block_review.py results/r4-block-grpo` 重画图。
- [首动作排序](./pipeline-report/ranking.csv)、[首步抽样概率](./pipeline-report/sampling.csv)、[训练中不同文件数](./checks/training-diversity.csv) 区分初始和整条轨迹。
- [各轮目标](./checks/epoch-objectives.csv)、[同组重算优势](./checks/credit-combined.csv)、[字节影响](./checks/delivery.csv) 和 [逐张删除的选轮结果](./checks/selection-robustness.csv) 可检查奖励和部署目标是否一致。
- 各训练目录包含配置、逐轮留出文件指标、训练组账本与策略权重。检查结果在 [A1](./checks/A1/verified.json)、[A2](./checks/A2/verified.json)、[A4](./checks/A4/verified.json)。未装入原始训练数据、优化器断点和 FLX1 码流。
