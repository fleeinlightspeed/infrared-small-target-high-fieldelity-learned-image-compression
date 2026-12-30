# 直接训练动态学生

适用于保留原 R4 候选和推理条件、只想重新训练动作网络的情况。原项目和数据需已保存在 Bitahub 的 FTIC 实验目录。命令使用本次实验放在该目录下的 serial-1229/code 文件。此处列出独立的单次命令，输出目录要新建，以免覆盖实验。

## 训练输入

* 冻结的 FTIC-L、训练划分、检测预测、模板和通道校准。每幅图的检测区域供候选生成使用。GT 只在候选和观测生成后使用。
* 缓存由 [收集器](code/collect_dynamic.py) 生成。对 128 个局部候选和 16 个省码候选做单次修改的离线测量。保存候选的近似响应、实测响应、交叉项、码率和训练目标。它不是一串由搜索教师提供的最优动作。
* [K01](runs/K01/audit.json) 已在实际服务器重建这份表并和旧表核对。可复用 `serial-1229/clean_cache`。若需要从头准备，进入实验根目录执行下方第一段。这里使用的 frozen.json 是既有资产索引，导入的条目不加载教师动作参数。

```bash
cd /FLIC/distill-z1
source serial-1229/code/env.sh
mkdir serial-1229/rebuild_583
python3 -u "$N/code/collect_dynamic.py" --out "$N/rebuild_583" --count 583 --direct 128 --saving 16 --chunk 16
python3 "$N/code/cache_audit.py" dynamic-1227/wide "$N/rebuild_583" "$N/rebuild_583/audit.json"
```

## 短训和核验

从冻结的响应表和随机的 [DynamicActor](../../experiments/code-editing/src/dynamic_policy.py) 开始。动态斜率初始化为零，可训练。每个起始图产生一组 32 条轨迹，长度上限随机取 16、16 或 32。每批 16 图，583 张一轮为 37 批。每次采样在同一批轨迹上优化两遍。14 轮合计 518 批、1,036 次 AdamW 更新。训练不选检查点，也不读开发图。运行 1729 的复现命令如下。

```bash
cd /FLIC/distill-z1
source serial-1229/code/env.sh
python3 -u "$N/code/train_direct.py" --bank "$N/clean_cache" --out "$N/direct_short" --updates 1036 --seed 1729
sha256sum "$N/direct_short/final.pt"
```

在本次验证的环境内预期得到 `2396be873ebb5850bf4b94191afda9ea1c4c26a3d5f8a638f23be3bdd6b4deb6`。改用其他种子和独立目录可以核对训练波动。保持传给 `--weights` 的路径与工作目录一致，开发集的公共真实编解码命令为

```bash
bash "$N/code/one.sh" DIRECT_CHECK python3 -u "$N/code/evaluate.py" --weights "$N/direct_short/final.pt"
```

## 与完整链相同的更新预算

在同一实验目录中使用已经准备好的 583 张训练缓存，保留原假设，完整训练 3,374 步。下面只启动一次训练。末轮文件与本次 M07、K02 的哈希可以直接对照。训练不需要原教师动作。

```bash
python3 -u "$N/code/train_direct.py" --bank "$N/clean_cache" --out "$N/direct_long" --updates 3374 --seed 1729
sha256sum "$N/direct_long/final.pt"
```

种子 1729 对应的权重 SHA-256 为 `40a5f6af9785a680cf4761508d5b7151398b6d3a76ebc6492d92bad036563a61`。64 张开发图的验证可选两种设置。保留原 Delta 的 M07 复现用上面的 DIRECT_CHECK 命令，改用独立编号和 direct_long 权重。另一个设置直接去掉用旧 R4 轨迹训练的 Delta，见[开发集依赖核查](DIRECT_BOUNDARY.md)。

```bash
bash "$N/code/one.sh" DIRECT_LONG_PLAIN python3 -u "$N/code/evaluate.py" --weights "$N/direct_long/final.pt" --no-delta
```

## 奖励和执行

轨迹中的一个潜变量修改对应一步。训练观测用候选估计响应，奖励另用离线实测二次项近似累计误差。质量得分按 70% GT 和 30% 预测区域混合，使用相对初始误差的一阶增益。另有背景、码率、步长和末次可能超限的惩罚。背景惩罚阈值为 0.015 dB，仍是原来的软惩罚。没有恢复全图失真增加 1% 的交付硬限制。按同图、同深度有效动作奖励加一个零参照做标准化，然后按 0.9 折扣回推优势。具体见 [动态策略收集和更新](../../experiments/code-editing/src/dynamic_train.py) 及 [奖励定义](../../experiments/code-editing/src/response_train.py)。

部署时由 GainProxy、空间响应、Delta 和动作网络执行，不访问响应表和 GT。每块动作网络一次前向，依据当前状态逐步更新动作得分。单图最多四块，每块上限八步，块末回到初始锚点估计当前累计变化。候选刷新、预算、停点、原始 L 编码以及试编码回退均保留。接收端按正常 FTIC-L 解码。

## 需要摆脱原 Delta 时

**默认只更换动作网络。** 原 Delta 可以在多个学生之间复用。原 Delta 不存在，或者希望彻底不加载旧 R4 动作权重时，可以用当前学生生成训练状态。该操作另需真实合成监督与 6,000 次优化。M07 在 64 张开发图上配原 Delta、自采 Delta、关闭 Delta 分别为 +1.700、+1.428、+1.488 dB。自采 Delta 仅验证可行性。[比较与限制](NECESSITY.md)

下面使用已有的 `DIRECT_LONG_PLAIN` 运行生成的清单，或将其换成已经存在的 `$N/runs/M07/manifest.json`。先核对该清单中的 R4 指向要采集状态的学生。动作文件和清单都按原实验根目录解析。采集代码指定 `method='R4'`，其余条目不加载。每段命令单独执行，不要同时启动。以下为在原工程重新生成结果的命令，本次原始采集和验证记录见 [X09](code/necessary_delta.sh)。

```bash
cd /FLIC/distill-z1
source serial-1229/code/env.sh
cfg="$N/runs/DIRECT_LONG_PLAIN/manifest.json"
bash "$N/code/one.sh" DIRECT_SELF_FIT python3 -u "$C/ops/fit_reduced_delta.py" \
  --config "$cfg" --out "$N/runs/DIRECT_SELF_FIT/fit"
```

按原验证规则从检查点选出 `delta.pt`。核对采集数量、`fit.json`、`best.json` 和日志后再检查交付。若数据或种子有变，不要求复现本次第 4,000 步的选择。

```bash
bash "$N/code/one.sh" DIRECT_SELF_CHECK python3 -u "$N/code/evaluate.py" \
  --weights "$N/direct_long/final.pt" --delta "$N/runs/DIRECT_SELF_FIT/fit/delta.pt"
```

迁移到没有旧 R4 权重的完整实验环境时，仍需保留原 FTIC-L、掩码及数据划分、通道脉冲与标定、空间响应、配置模板和初始残差网络。使用新初始网络时显式给出 `--predictor`。X10 同时替换初始误差模型，X11 在此基础上关闭增量估计。两项均属于开发集诊断，未加入冻结的 664 张评估或推理包。

