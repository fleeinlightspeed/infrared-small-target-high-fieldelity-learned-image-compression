# FTIC-L 潜变量策略的仓库入口

[12 月 28 日交接](../../../HANDOFF_S24_R2_R4_DAgger_2026-12-28.md)记录了指标与结论。提交 `0caf014` 保存从正式发布包和 Bitahub 训练目录取回的 295 份原始文件，涵盖源码、测试、说明和冻结配置。原始数据、模型权重、预测缓存、逐图文件和码流不在这次提交中。

## 新工作区先做什么

在仓库根目录执行下列命令。第一条仅用 Python 标准库，第二条需要 [CPU 依赖](../requirements-cpu.txt)，全程不需要私有权重或训练数据。

```bash
python3 tools/verify_policy_sources.py
python3 tools/verify_policy_sources.py --cpu
```

第一条根据正式动态评测的 [sources.json](../../../results/dynamic-1227/sources.json)、从各轮动作训练与选点记录提取的 [roi_sources.json](../refs/roi_sources.json) 及停止头补测清单，核对 36、40、3 份代码。还会检查 G32、三档动态策略共享权重的标识、训练与测试划分及 N02 的补测设置。第二条逐文件运行合成数据测试，自动加入 `src` 搜索路径。保留 Python 断言。两条命令都不会实际重算 664 张图的 PSNR。

## 从哪里读代码

| 问题 | 入口 |
|---|---|
| S24、R2、R4 的训练与推理 | [算法](dynamic_policy.md)、[训练](../ops/train_dynamic.py)、[空间校准](../ops/train_spatial.py)、[动态打分](../src/dynamic_policy.py)、[轮间刷新](../src/dynamic_rounds.py)、[编码与检查](../src/dynamic_codec.py) |
| G32 教师和联合预测 | [教师推理](../src/response_infer.py)、[生成示范](../prototypes/roi_policy_v1/collect_teacher.py)、[软标签](../prototypes/roi_joint/collect_soft.py)、[联合打分](../prototypes/roi_joint/joint.py) |
| 无像素重建的学生 | [动作网络](../prototypes/roi_markov/aligned.py)、[附加停止头](../prototypes/roi_markov/halt.py)、[逐步推理与码长回退](../prototypes/roi_overnight/inference28.py) |
| 30% 访问状态抽样，继承训练六轮 | [实验协议](../prototypes/roi_markov/DAGGER30.md)、[采集与训练入口](../prototypes/roi_markov/run_fraction.py)、[选点后测试](../prototypes/roi_markov/score_fraction.py) |
| 20% 训练样本配比，两轮八组 | [实验计划](../prototypes/roi_overnight/PLAN.md)、[采集](../prototypes/roi_overnight/sample28.py)、[训练](../prototypes/roi_overnight/actor28.py)、[W 组](../prototypes/roi_overnight/paired28.py)、[逐期选点](../prototypes/roi_overnight/select28.py)、[真实编码测试](../prototypes/roi_overnight/test28.py) |
| 停止头长度与固定 10 步对照 | [设计](../prototypes/roi_epoch_stop/design.py)、[补测](../prototypes/roi_epoch_stop/server.py)、[固定 10 步](../prototypes/roi_epoch_stop/fixed.py) |
| 拟议的全动作空间 GRPO | [奖励与优势](../prototypes/roi_overnight/process28.py)、[环境](../prototypes/roi_overnight/rl_env28.py)、[训练入口](../prototypes/roi_overnight/train_grpo28.py)。没有完整在线训练结果 |

## 读取已有权重

三档共用 [冻结配置](../../../results/dynamic-1227/compact.json)。在实验机上，`--root` 指向包含 `dynamic-1227/` 和 `overnight-1227/` 的权重目录。以下为从仓库根目录调用 R4 的示例，使用已配置的 FTIC-L 运行环境。输出路径需尚未使用。另见[单图部署说明](deploy_dynamic.md)。

```bash
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
python3 experiments/code-editing/src/dynamic_infer.py encode \
    --config results/dynamic-1227/compact.json --root /FLIC/distill-z1 \
    --method R4 --image input.png --prediction predicted.png --out result.flx
```

可将方法改为 `S24` 或 `R2`。学生的 Python 接口见 [RUN.md](../prototypes/roi_overnight/RUN.md)。P 与 N02 E16 读取完整的动作网络和停止头，推理入口是 `inference28.encode`。

## 复跑时的路径约定

- 原服务器数据根目录为 `/FLIC/distill-z1`。训练代码依赖该目录下的 `large/split.json`、`inputs/`、`overnight-1227/` 等相对路径。复跑在新的输出目录中进行。将仓库的 `experiments/code-editing` 作为 `$WORK/code`，其中 `inputs` 需接入私有数据，仓库仅保存划分名单。不要覆盖已完成的实验。
- [生成 G32 示范的脚本](../prototypes/roi_policy_v1/run_full.sh) 可通过 `HISTORY` 指定 `$DATA/overnight-1227/path_G32/path.csv`，通过 `REFERENCE` 指定 `$DATA/roi-distill-1227/full01/code/refs/details.csv`。两份记录均已在挂载盘按 [labels.py](../prototypes/roi_policy_v1/labels.py) 的摘要核对。
- 六轮实验使用 `run_fraction.py --work "$WORK" --base "$BASE" --rounds 6 --long-from 4`。保留了[前三轮使用的原调度脚本](../prototypes/roi_markov/history/run_fraction12.py)和[随机初始化实验早期的训练脚本](../prototypes/roi_overnight/history/actor28_initial.py)，供历史记录比对。
- 两轮八组的完整命令见 [RUN.md](../prototypes/roi_overnight/RUN.md)。把轮数设为 2。第一轮 C 由 `visits28.py` 采集，其他采集使用 `sample28.py`。W 复用 M 的数据。停止头补测在原记录中从 `$WORK/stop0950` 读取 `plan.json`、`source.json` 和 `fixed10/protocol.json`，需要全部 16 份动作网络对应的训练产物。仓库将三份清单与脚本放在同一目录便于查阅。
- 补测后在旧云工作区编写的部分独立分析程序与私有复核包未随服务器训练目录保存。报告面板所需的 [demo28.py](../prototypes/roi_overnight/demo28.py) 是新补的兼容模块，调用原 [example28.py](../prototypes/roi_overnight/example28.py) 做 CPU 回放。它不参与训练、选点或编码。生成的本地报告含验证样图，应保留在受控存储中。
