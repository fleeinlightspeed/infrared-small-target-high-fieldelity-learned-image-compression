# FTIC-L 零重建修正交接 · 2026-12-30

**当前基线为 M07。新的统一网络已实现训练、评测和单图编码入口，尚未在真实数据上训练。** 接手时保留 M07 权重和默认流程。历史代码及阶段报告在提交 `9a347ee`。新方案优先检验一套网络能否每次读取当前状态，直接给出一次整数修改或停止。

## 已完成的实验

NUDT-SIRST 的主指标为与同图原始 FTIC-L 相比的目标亮度 PSNR 增益。先合并所有真值目标像素的平方误差，再取 `10 log10(ΣSSE_L / ΣSSE_交付)`。开发集、历史测试集已反复使用。

| 方案 | 开发 64 张 | 历史测试 664 张 |
|---|---:|---:|
| M07，单动作实测缓存，4 块 × 8 步 | +1.700 dB | +1.580 dB |
| E1，逐步真实重建奖励 | +1.623 dB | +1.554 dB |
| E2，逐步完整 Actor 前向 | +1.449 dB | +1.597 dB |
| E3W，仅加宽 | +1.620 dB | +1.498 dB |
| E3D，仅混合三数据集 | +1.479 dB | +1.561 dB |
| E3DW，混合数据并加宽 | +1.419 dB | +1.535 dB |

M07 在 664 张上从 568,707 字节降到 565,898 字节，7 张超长回退，57 张目标质量退化，平均保留 19.52 处修改，56 张改满 32 处。E1 训练约耗时 108 倍。E2 相对 M07 的配对差为 +0.018 dB，95% 区间为 [−0.072,+0.102]。这轮没有验证出稳定超过 M07 的方案。E2 仍用原候选和辅助模型，不能代表新统一网络。

- [三项验证与逐图数据](results/strategy-1230/README.md) · [复现方法](results/strategy-1230/REPRODUCE.md) · [训练归因](results/serial-1229/NECESSITY.md)
- [M07 直接训练](results/serial-1229/TRAIN_DIRECT.md) · [配套训练](results/serial-1229/UPSTREAM.md) · [候选与打分诊断](results/serial-1229/BLOCKS.md)
- [更早的全动作空间学生 P](HANDOFF_S24_R2_R4_DAgger_2026-12-28.md) 在 664 张上为 +0.642 dB。该版依赖 G32 示范，动作网络只有 1,995 个可训练参数。

M07 的动作策略从随机初始化出发，583 张图，32 条同图轨迹，每批优化两遍，共 3,374 次更新。训练用真实起始残差生成固定候选表，实测单动作响应近似多步奖励。部署用 Gain、128 个质量候选和 16 个省码候选、SpatialWorld、动态 Actor 与块末 Delta。Delta 用旧 R4 轨迹采集状态。初始残差来源和候选刷新频率存在训练与部署差异。M07 仍是可复现的比较基准。

## 新网络如何工作

- [统一策略](experiments/code-editing/src/unified_policy.py) 默认宽度 128，6 个残差块，含通道注意力，共 2,432,321 个参数。输入包括原图亮度与高频、检测预测和扩展框、量化前后潜变量、当前整数、初始熵参数及修正量、估计码率余额和剩余步数。
- 每次重新前向，对 320 × 16 × 16 个系数的两个方向打分。独立二元停止门控在推理时以 0.5 为阈值。动作 0 表示停止，1 到 81,920 表示减一，其余表示加一，按通道、行、列展开。执行后屏蔽该坐标的两个方向，最多 32 次决策。没有手工候选池或独立的 Gain、Delta、SpatialWorld。
- [训练](experiments/code-editing/src/unified_train.py) 每批一张图，默认同图采 32 条轨迹。真实 FTIC-L 在训练端对已访问整数状态重算 TCA 和图像合成，不做逐步熵编码。沿用 M07 的 70% GT 和 30% 预测区域收益、背景、步数、码率与末次风险惩罚。同图同深度用有效奖励和零参照归一化，再按 0.9 折扣回推。默认每批两次裁剪策略更新，另加 0.1 倍当前残差损失与 0.05 倍动作估计比特变化损失。两项权重为初始设定，尚未调优。
- [编码](experiments/code-editing/src/unified_codec.py) 不读取 GT，禁止调用图像合成器。策略用初始熵参数估计余额，真实长度以最终文件为准。先编码 L，有修改时最多一次额外试编码，超长就交付原 L。空预测或首步停止直接交付 L。无全图 1% 硬门槛。接收端仍使用原 FLX1 解码器。

## 验证与下一步

仓库根目录下运行。第一条只需 Python 标准库，第二条需要 PyTorch，第三条需要[完整编解码依赖](experiments/code-editing/requirements-cpu.txt)。

```bash
python3 tools/check_m07_baseline.py
python3 experiments/code-editing/ops/test_unified.py
python3 experiments/code-editing/ops/check_unified_ftic.py
```

本次复算了 M07 汇总，6 项 CPU 单元测试通过。用随机初始化的完整 FTIC-L 和合成图走通了 2 条轨迹 × 2 步、两次优化、原始和修改后 FLX1 的真实熵编解码及整数核对。第三条为这项检查的独立复跑入口。没有新方案的正式模型、GPU 延迟或真实数据质量结论。

正式运行使用[命令行入口](experiments/code-editing/ops/unified.py)。在服务器上将 REPO 指向检出的仓库，工作目录使用已有私有实验根。需要匹配的 FTIC-L 权重、`large/split.json`、`overnight-1227/masks`，并将项目 `experiments/code-editing/inputs` 对应的私有输入挂载好，包括 `raw.zip`、`prediction.z`、`correction/train.zip`、`correction/train_predictions.z` 和测试用 `gt.zip`。仓库保留代码、划分与主要结果，私有权重、逐轮运行目录及完整结果包另存。

```bash
REPO="$PWD"
cd /FLIC/distill-z1
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
ENTRY="$REPO/experiments/code-editing/ops/unified.py"
python3 "$ENTRY" train --out unified-pilot --batches 8 --group 4 --steps 4 --chunk 4
python3 "$ENTRY" evaluate --weights unified-pilot/final.pt --steps 4 --split hold --out unified-pilot-hold
```

以上是尚未启动的小规模检查，每个输出目录必须新建。先查训练日志是否数值正常、有无全停或动作单一，再看开发集 `summary.json`、`rows.json` 和 `frames/`。小样本只验证可训练性，不能与完整 M07 作等预算结论。单图推理使用 `encode --weights 权重路径 --steps 4 --image 输入.png --prediction 检测预测.png --out 输出.flx`，仅支持 256×256。一次做一个实验，完成后先分析再决定是否扩大，勿自动排队长训。
