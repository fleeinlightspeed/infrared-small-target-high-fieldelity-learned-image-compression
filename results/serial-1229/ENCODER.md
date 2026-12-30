# 复现用零次重建编码器

此目录包含原编码实现、所选动作网络、空间响应表、起始误差预测器及需要的 Delta。输入为 256×256 的 8 位灰度或 RGB 图和同尺寸黑底白前景的检测器二值预测。禁止把标注掩码传给编码器。各方案均保留逐图真实字节上限。原版使用 E00。快速两块使用 I06。复核重新训练的 Gain 和对数奖励末轮分别选 G01、D06，两者各自独立，不混合权重。接收端只需要原 FTIC-L 解码器、匹配的主干和熵编码环境。

| 参数 | 处理方式 |
|---|---|
| E00 | 复现原 4×8 动态学生，按旧规则选轮 |
| E03 | 保留 E00 的动作网络、初始 Gain 和空间响应，4×8，不加载 Delta |
| E04 | 4×8 手工动态打分，无动作网络、无 Delta |
| D03 | 同一教师链的第 11 轮蒸馏权重，后段 GRPO 起点 |
| U04 | 复制教师共有权重后直接蒸馏 12 轮，省去初始导数投影和学生 GRPO |
| D05 | 从 D03 继续用线性奖励训练学生，固定第 14 轮 |
| D06 | 从 D03 继续用对数奖励训练学生，固定第 14 轮 |
| D08 | D06 同一次训练的第 7 轮，和 E00 同轮对照 |
| T01 | 4×8 逐步模仿策略，只做 18 轮模仿 |
| U08 | 4×8 无教师直接 GRPO，固定第 14 轮 |
| M07 | 4×8 无教师直接 GRPO，延长到 3374 次更新的第一种子。此配置用于核对训练复现 |
| I01 | 单块 24 步，动态策略和同一 GainProxy，终点使用 Delta |
| I03 | 两块各 16 步，使用同一 GainProxy 和 Delta |
| I04 | 4×6，动态学生、初始 Gain 与 Delta，最多 24 步 |
| I06 | 两块各 16 步，使用同一 GainProxy，不用 Delta |
| P01 | E00 只移除旧 Gain 标量校准 |
| G01 | E00 换为继承 Latent 的重训 Gain，固定第 6,400 步 |
| G02 | 换为冻结锚点的 Split，单一残差监督 |
| G03 | G02 增加辅助损失 |
| G04 | G03 允许锚点更新 |
| G05 | 保留原动作网络和 Delta，单阶段 Gain 起点 |
| G06 | 保留原动作网络和 Delta，单阶段 Latent 起点 |
| H01 | 解析规则和空间响应，单阶段 Gain 起点，无 Delta |
| H02 | 解析规则和空间响应，单阶段 Latent 起点，无 Delta |

编码器加载原主干后删除合成网络。原始主干权重、检测器和用户图像不随包分发。已验证的 L 检查点 SHA-256 为 `23a618729365fe6746870f5e59f2e4fa6b981be60307ac5431dfbe0bf2a34d80`。请在匹配的 Linux、NVIDIA CUDA 及 Python 环境中运行，依赖版本列在 requirements-gpu.txt。解码前检查依赖、模型和文件完整性。编码程序拒绝覆盖已有输出。

```bash
sha256sum --check --quiet SHA256SUMS
export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 src/deploy.py --method E00 --image input.png --prediction mask.png --out result.flx
python3 src/dynamic_infer.py decode --packet result.flx --out reconstructed.png
```

测量重复编码时，在同一进程内复用 `open_encoder` 的返回值。初次调用包含 CUDA 图捕获和校验开销。模型实例仅供串行使用。编码统计的 reconstructions 只数编码侧合成调用，不含解码端。
