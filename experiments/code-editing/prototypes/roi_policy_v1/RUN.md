# ROI 策略蒸馏复核

[原型说明](README.md) 介绍网络。[试验记录](../../../../results/roi-distill-1227/README.md) 说明本轮完成范围和依据。压缩包中保存的学生权重来自第一段离线实验，不能视为正式 32 步模型。模型在编码端读取当前整数，接收端无须加载策略。

## 代码检查

在本目录运行。前两条只依赖 PyTorch。

```bash
python -m unittest test_policy test_distill
python verify_feedback.py
python check_stream.py --checkpoint /path/to/heads/hard1729.pt
```

第三条还需项目的压缩依赖，加载随机主干和合成输入，检查 1、8、32 步编码期间没有调用图像合成网络。使用 FLX1 试编码和回读检查主潜变量、超潜变量与超长回退。没有训练好的主干时，这项检查不能评价压缩质量。

## 离线蒸馏

`run_replay.sh` 重建教师首段标签并训练学生，随后运行各项检查。设定环境变量时使用绝对路径。OUT 应是尚不存在的目录。依赖原项目中获授权的原图和实测响应缓存。压缩包不含原图或完整缓存。代码使用原划分中的 583 张图训练，64 张作诊断。16 张验证图缺少同样的探测表，未用于这次诊断。

| 变量 | 内容 |
|---|---|
| PYTHON | Python 解释器。复核使用 PyTorch 2.5.1 CPU |
| OUT | 试验输出目录 |
| ART | 包含 overnight-1227 文件夹的路径，其下为原教师、响应模板、校准模型和 path_G32/path.csv |
| CACHE | 含 bank/train、convbank/train 和 impulse/context 的目录 |
| ARCHIVE | 包括 NUDT-SIRST.zip 的原始 published.zip 或其保留同一条目的子集 |
| SPLIT | 原始 large/split.json |
| REFS | 可选，含 frozen.json 和 details.csv 的目录。项目中自动使用 results/overnight-1227 |

在云电脑本次工作目录可复跑以下命令，重新运行时更换输出路径。

```bash
PYTHON=/workspace/.student-venv/bin/python \
OUT=/workspace/scratch/roi-distill-1227/repeat-new \
ART=/workspace/scratch/night/artifacts \
CACHE=/workspace/scratch/response-cache \
ARCHIVE=/workspace/scratch/roi-distill-1227/training_source.zip \
SPLIT=/workspace/large/split.json \
bash run_replay.sh
```

原始压缩包为工作缓存，机器重建后可能需要恢复。先用项目内的授权副本。所有输出目录互相隔离，脚本不覆盖前次训练。

- `replay_first.py` 使用旧缓存和 G32 的固定权重，在首个状态恢复最多 8 次动作。用历史 G32 第 1 段实选记录核验坐标、符号及顺序。
- `train_bc.py --visual-control` 用真实图像与预测 ROI 学习下一步。头部的原始潜变量信息置空，当前整数与初始整数的差值仍逐步更新。第一段末尾可能进入第二段，没有额外添加停止监督。
- `imitate_check.py` 让学生自由运行并比较原始动作。视觉对照中所有初始参考值归零，另行检查将已知参考值填回时动作完全一致。
- `symbol_probe.py` 给定教师已选位置，用两个缓存中该格有数据的所有通道，训练是否读取符号特征的两组打分网络。每个通道的两个方向都可选。`direction_check.py` 和 `check_controls.py` 提供条件方向和简单规则对照。
- `soft_compare.py` 在共同的图像和状态特征上重训相同的区域、位置、通道和方向预测层，比较只教选中的动作和教整个得分分布。学习阶段从相同观测中读取每个符号的四项初始信息。温度 2，对应训练集上中位有效选项约 2 个。使用 1729、2718、3141 三个随机种子，分别计算结果，不按留出表现挑选。
- `replay_one.py` 和 `summarize_one.py` 在原来有实测记录的 72 个有方向的动作中选择一次，之后才读目标和背景误差。按图像配对、有放回抽样 10,000 次。均匀选择使用每张图全部 72 个动作的平均平方误差。

## 完整输入训练

使用 `run_full.sh`。它只负责完整输入流程，与前述诊断互相独立。运行时需要含原权重的 FTIC-L、真实编码器输入、数据划分和冻结 G32。用原工程的 `experiments/code-editing/inputs`，或者在新解压的工程中将缺失的 `inputs` 目录链接到当前服务器 `/FLIC/distill-z1/inputs`。原工程中如已存在非空输入目录，请保留它。若使用独立副本，在新副本设置链接。

```bash
export DATA=/FLIC/distill-z1
export OUT="$DATA/roi-distill-1227/run-01"
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export PYTHON=/root/ce-venv-1226/bin/python
bash run_full.sh check
bash run_full.sh development
```

解释器需与当前实例上的 PyTorch、CompressAI、range-coder 等依赖匹配。环境重启后可能需要换成当前 Python。check 检查接口及导入，不能替代实际检查点核验。development 包含下列三个可单独调用的阶段。

1. `collect` 根据已冻结的 G32 重新生成 583 张训练图的动作。开头用两张开发图重现教师结果，所有开发图核对文件摘要。只用教师最终交付的前缀。发生质量或字节回退的样本不训练，主动停止与预算耗尽分别处理。收集可以断点继续。
2. `fit` 训练完整网络 32 轮。训练时混合 1、4、8、16 和 32 步预算，达到上限不添加停止标签。16 张验证图只用于选择动作负对数似然最低的模型。未调用 GRPO。
3. `eval` 在 64 张留出图上检查自主动作，再在 16 和 64 张图上分别进行真实编码。相同图像的原始 L 及学生文件经过长度比较。学生决策结束后才读取标注和解码评分。输出包含逐图动作、完整文件、目标与背景 PSNR、码率、超长回退、动作次数与耗时。另做关闭区外动作的对照。不会自动触碰 664 张测试图的评价。

完整训练的默认目录在 DATA 下。脚本不会覆盖已有 student 目录。确认网络能够在自由预测时带来可靠收益后，再考虑固定配置和独立测试。
