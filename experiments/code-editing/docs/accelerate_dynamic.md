# 连续编码的可选主干加速

先按 [README](deploy_dynamic.md) 配置 FTIC-L 权重、检测器和 CUDA 环境。加速包与普通部署包采用同一份策略与响应模板。示例调用下方的 Python 类。原有命令行保持普通执行，接收端直接沿用解码命令。

```python
import sys
from pathlib import Path
sys.path.insert(0, 'src')
from dynamic_backbone import ReplayedEncoder

encoder = ReplayedEncoder(method='S24', msh_cache='/FLIC/ce-thu-hit-1226/cache')
for path in sorted(Path('images').glob('*.png')):
    packet, info = encoder.compress(path.read_bytes(), steps=24)
    with path.with_suffix('.flx').open('xb') as f:
        f.write(packet)
    print(path.name, len(packet), info['integer_edits'], info['reason'])
print(encoder.graph_info())
```

已有二值检测掩码时可以不传 `msh_cache`，改为调用 `encoder.compress(source_png_bytes, mask_png_bytes, steps=24)`。预算表示可执行的总决策上限。R2 和 R4 默认合计最多 32 步。设置为 0 返回同一输入下的原始 L。

## 适用方式

* 适用于同一进程连续处理多张 8 位灰度或 RGB 图，单张 256 × 256 或 512 × 512。一个实例每次接受一张，串行使用。保持同一张 CUDA 卡和进程，使用推理模式和单精度，不启用混合精度。原始检测在 CPU 上运行。
* 首次遇到新的输入形状或步数需要预热录制，并占用持久的显存。第一张可能明显更慢。用 `graph_info()` 查看各模块的图数量、调用次数与配置时间。显存紧张或只处理一张图时可直接使用普通包的 `dynamic_infer.Encoder`。
* 已包含策略 CUDA Graph 和帧内上下文复用，不用再传 `graph` 或 `reuse`。另外捕获分析、超先验、上下文和合成变换。输入张量逐图复制，输出拷贝到独立存储，图像之间没有共享码流、潜变量或策略状态。策略每次仍需判断 STOP 和文件是否符合要求。
* 每组新形状先检查变换普通输出和图输出是否相同。算术编码、码长约束和解码读回使用原有实现。每次都独立核对解码整数。返回值 `encode_ms` 只包括编码时间，不含检测、读入和解码核验。遇到录制错误时，请用支持 CUDA Graph 的环境或原有普通编码路径。跨硬件和不同浮点库不能保证字节相同。

详细的算法、奖励与保护条件见 [method.md](dynamic_policy.md)。
