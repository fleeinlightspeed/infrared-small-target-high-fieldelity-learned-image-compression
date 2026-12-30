# 运行与核验

原始实验树以 `/FLIC/distill-z1` 为工作目录。下面的命令假定存在相同的私有 FTIC-L 第 100 轮权重、原始数据、检测器和响应资产。所有策略从随机初始化开始。只沿用真实压缩主干、已训练的候选和误差配套模型以及历史 M07 的抽样日程。工作区中的 [原始项目说明](../serial-1229/TRAIN_DIRECT.md) 记录了 583 图缓存如何复建。

本目录对应服务器上的 `strategy-1230`。新运行请使用新的工作副本，保留已有记录。将本目录的 `code` 与项目的 [external_dynamic.py](../../experiments/code-editing/ops/external_dynamic.py)、[live_response.py](../../experiments/code-editing/ops/live_response.py) 放在服务器的 `strategy-1230/code` 中。这两份依赖仅用于原生 512 图像。一个命令只执行一项工作。启动程序使用本机文件锁防止重叠，重复编号不会覆盖原结果。

## 启动环境

```bash
cd /FLIC/distill-z1
source serial-1229/code/env.sh
export D=strategy-1230
export PYTHONPATH="$PWD/$D/code:$PYTHONPATH"
mkdir -p "$D/runs"
```

[环境脚本](../serial-1229/code/env.sh) 设置 FTIC-L、依赖和原始源代码目录。`serial-1229/clean_cache`、`serial-1229/runs/M07` 及其真实日程须与原记录一致。按实际机器调整数据根路径时保留权重摘要、划分与输入校验。所有结果以命令的退出码和核查为准。

## 第一项

先提取供评分使用的起始潜变量、超先验特征、原图亮度和检测与真值掩码。上下文目录含训练数据，保留在授权服务器。准备时逐张核对原始失真，训练时只重建采样实际访问的状态。

```bash
python3 -u "$D/code/contexts.py"
```

```bash
bash "$D/code/one.sh" E1 python3 -u "$D/code/fit_exact.py" --out "$D/runs/E1/fit"
```

训练记录在 `runs/E1/fit/batches`。每个 JSON 的 reward、advantage、adv_edit 和 adv_stop 数组依次保存有效数、可比较数、变号数、绝对差之和、原近似值之和、真实重建值之和。by_depth 是给定决策序号的同类统计。每一批保存训练状态，若进程异常终止可在确认已停止后用相同命令所调用的 `fit_exact.py --resume` 指向原 fit 目录恢复，另记新进程退出码。状态复用表只存在内存中，重启不会丢失优化进度，部分状态需重新实测。

完成训练后，执行该组评测，再根据结果记录判断。推理和评分接口分开。编码期间给整个 FTIC-L 合成网络加前置钩子，调用即报错。评测器写文件，立即对每张图的每个不同文件解码，核对主潜变量、超潜变量和像素合成。交付字节逐图不超过原 L。

```bash
bash "$D/code/one.sh" E1_eval python3 -u "$D/code/assess.py" --arm E1 --out "$D/runs/E1_eval"
```

## 第二项

与 M07 使用相同随机种子、批次和缓存奖励。所有参数都可训练。每一步重新生成动作和停止头的全部参数，动态项依然使用当前特征到块起点的位移。块内候选不重建。训练按四个时间步分段做反传以节省显存，每遍对完整轨迹只更新一次，采样后并不改变抽样支持集。

```bash
bash "$D/code/one.sh" E2 python3 -u "$D/code/fit_cached.py" --arm E2 --out "$D/runs/E2/fit"
```

```bash
bash "$D/code/one.sh" E2_eval python3 -u "$D/code/assess.py" --arm E2 --out "$D/runs/E2_eval"
```

## 第三项

[划分核验](code/split_audit.py) 在 CPU 上按原有项目种子 42 检查训练文件和掩码，排除像素重复或与留出样本过近的图。近邻筛查使用缩至 32×32 的亮度向量，去均值和归一化后相关性至少 0.999。此筛查不能保证所有场景完全独立。训练用相同 MSHNet 权重预测，真值掩码在候选与响应生成后用于监督。新增数据保留 512×512 尺寸，对每个空间通道按 256 个符号分组计算熵。预先读取的原生测试图只用于内容去重，不使用其质量指标调整模型。

```bash
python3 -u "$D/code/split_audit.py"
```

E3W 只加宽，不需要新增缓存。单项训练、评测、核验后再改 ARM。E3D 是混合数据、原始宽度，E3DW 同时使用两项变更。首次使用混合数据之前单独运行 `bash "$D/code/one.sh" More python3 -u "$D/code/collect_more.py"`。新增的单动作表同样保留在服务器。

```bash
ARM=E3W
bash "$D/code/one.sh" "$ARM" python3 -u "$D/code/fit_cached.py" --arm "$ARM" --out "$D/runs/$ARM/fit"
```

```bash
bash "$D/code/one.sh" "${ARM}_eval" python3 -u "$D/code/assess.py" --arm "$ARM" --out "$D/runs/${ARM}_eval"
```

## 工作区内复算

每个实验取回 `runs` 下对应的训练和评测目录，包括训练时记录的批次和评测时的 FLX1 文件。另取回上下文摘要、划分清单、额外缓存摘要和日志，无需将原始训练数据复制到工作区。使用 Python、NumPy 运行下列检查。最后一项完成后 `analysis.py` 会一并生成四格效应表。配对区间以图像为抽样单位，重复 10,000 次。表中的小目标质量先按对象计算每像素误差，再平均并转换为 dB。

```bash
cd results/strategy-1230
python3 code/training_audit.py
python3 code/analysis.py E1
```

把臂名换成 E2、E3W、E3D 或 E3DW 对对应结果复算。另有 [合成奖励测试](code/check_mechanics.py) 和 [原生分辨率检查](code/check_native.py)，需要 PyTorch、项目依赖和原始代码目录加入 PYTHONPATH。检查只使用合成输入，不能代替真实编解码和实际训练。

### 完整目录的离线检查

下载完整压缩包时，请在空目录解包，保留 `results/strategy-1230` 和 `results/serial-1229` 的相对路径。包内含两组旧对照的逐图记录、原始码流、M07 训练日程和本次实验的日志、历轮策略权重、逐图记录及码流。只包含复查所需的旧项目文件，完整复训仍需原项目、私有数据、模型和环境。可以在无 GPU 的机器上运行下列命令核对摘要、码流与配对统计。重新导出会覆盖包内同名派生表格，应先比对校验和。

```bash
sha256sum --check --quiet SHA256SUMS
cd results/strategy-1230
python3 code/training_audit.py
python3 code/analysis.py E1 E2 E3W E3D E3DW
python3 code/diagnostics.py
```

完整运行 `diagnostics.py` 核对 M07 和 CM07 原码流、时间顺序、同宽初始化、训练样本名与使用次数、每图实际交付和修改记录。复算只读取现有解码评分和码流，真正的熵解码及原图比对在服务器的 `assess.py` 中完成。可选执行 `python3 code/figure.py` 重画区间图，需要 Matplotlib 和 Noto Sans CJK 等中文字体。可执行 `python3 code/pack_results.py` 重新打包，包内校验清单逐项列出所用文件。

- [训练台账](training.csv) 的 start 是训练启动时间，end 是评测结束时间，process_s 是独立训练进程墙钟时长，logged_s 是训练内部记录。eval_process_s 含真实编解码、读写与核查。
- [采样计数](sampling.csv) 的 repeated_inputs 包括同图重复访问。no_candidate_visits 表示预测器没有产生可行动作的访问，仍占用统一的训练预算。
- [交付计数](delivery.csv) 的 full_calls 和 useful_calls 分别是固定执行图的整网调用次数和有效调用次数。decisions 包含有效 STOP。planned 是非停止动作数，attempted 是停点选定的改动数，delivered 是经过真实码长回退后交付的修改数。trials 是尝试额外编码一次的图数。
- [交付原因](reasons.csv) 以 M07 和各方案实际是否采用修改码流分组。sse_saved 表示相对 M07 节省的目标平方误差。正值代表改善。该分组属于结果描述，不能分离动作变化、码率和停点带来的因果作用。
- [检测重叠分解](overlap.csv) 按真值目标与检测核心区域是否有重叠事后分组。sum_sse_all_sizes 为全部尺寸的目标平方误差总和。sum_mse_area_le16 先对每个微小目标按面积求平均误差，再对这些均值求和。微小目标与全体的统计存在包含关系。
- [四格效应](factorial.csv) 的 wide_single、wide_mixed 分别对应固定原数据或混合数据时的加宽效果。data_48、data_96 分别对应固定宽度时的混合数据效果。combined 是两项都改与 M07 的差值。avg_data 和 avg_width 是每个因素在另一因素的两种条件下的等权平均。interaction 是混合数据后的加宽效果与原加宽效果之差。每个重采样使用同一组图像索引同时计算四个模型。

`E2_check_01` 的检查进程退出码为 1，原因和处理详见[逐步策略说明](STEP.md)。实际结果只使用独立的 E2 训练目录。服务器上的私有训练上下文、单动作缓存、原始输入和 GT 未打包。

新增缓存首次准备时，文件摘要函数接收了字符串路径，在加载模板时停止。该次未创建任何新增缓存文件，见 [More_check_01](runs/More_check_01/run.log)。改成 `Path` 后正式运行，先对照原训练图的全部 144 个候选，再和两张原生训练图的已存 MSHNet 输入核对。SIRST 验证集只有一张图含不超过 16 像素的目标，离线统计只报告这个子集的点估计，区间记为缺失。

[逐图表](per_image.csv) 将每个方案和对应的 M07、L 放在同一行。relative_path 指向该图的实际交付文件。gain_db 和 delta_db 是单张图的 dB，只用于定位案例。主指标应先对对应的 L_sse、M07_sse 或 arm_sse 求和，再对误差比值取对数。零目标误差的单图 dB 留空。
