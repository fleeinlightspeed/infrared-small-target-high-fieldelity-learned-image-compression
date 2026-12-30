# 红外小目标高保真学习式图像压缩

本项目研究在实际压缩码率接近基线时，如何提高红外小目标的重建质量。实验以工程中的 FTIC 模型为主，关注目标、背景和下游检测，也记录编码与解码的成本。

**12 月 28 日更新**　从 [S24、R2、R4 与 DAgger 交接](HANDOFF_S24_R2_R4_DAgger_2026-12-28.md) 和 [源码、测试及运行入口](experiments/code-editing/docs/policy_checkout.md) 开始。12 月 26 日及以前的实验见 [原交接](HANDOFF.md)。

## 工作入口

| 内容 | 路径 |
|---|---|
| 论文目标及第二阶段损失 | [原始交接](毕业论文目标与原版第二阶段损失交接.md) |
| 已有 ROI 模型、预测框对照 | [代码](experiments/roi/) · [结果](results/roi/) |
| A 到 S 的训练和 T 到 Z 的编码实验 | [FTIC](experiments/FTIC/) · [阶段结果](results/PQ/summary.csv) · [编码消融](results/night/summary.csv) |
| 论文方法迁移、少步优化与无搜索残差 | [代码和复跑提示](experiments/code-editing/README.md) · [结果](results/) |
| 待验证的潜变量修正方案 | [离散流匹配的两条路线、论文依据与验证计划](experiments/code-editing/docs/discrete_flow_matching.md) |
| 文献整理 | [文献筛选](references/ROI-ranking.md) · [论文来源与复现边界](experiments/code-editing/docs/sources.md) |

## 先做离线复核

近期策略运行 `python3 tools/verify_policy_sources.py`，按历史记录核对源码与冻结配置。早期实验在仓库根目录执行 `python3 tools/verify_handoff.py`。只需要 Python 标准库。它会从已提交的逐图和逐目标表重算误差、PSNR、bpp 和检测统计，不连接服务器。实际编码需要另外准备模型、数据和匹配的运行环境。Git 仓库不收录用户凭据、模型权重、数据集和完整码流。

云端新任务可以复用已发布的环境设置。各任务有独立的运行状态，当前 Git 版本和交接文档是跨对话共享的记录。请先确认目标分支为 `main` 并查看最新提交。
