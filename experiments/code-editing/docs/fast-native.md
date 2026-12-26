# 原生 512 测试的无搜索对照

2026-12-26 11:04 UTC。此前已看过历史版 IRSTD-1K 和 NUDT 的结果。当前 201 张公开图的切分来自同一个外部数据集，早期资料与本次的 GT 像素计数不同。单独得到本机 A，沿用在 NUDT 选择的 MSHNet、宽度 0.008、误差块阈值 20 和取模系数。512 图像使用 3 字节地址，不对外部集重新校准。主结论要求报告真实码率差，不预设总量匹配。

保留原版 A 和只做背景量化的 Slim，分别搭配三点、误差块、亮度取模。三组扩展逐图等长。固定 MSHNet 原图预测作编码条件。先写完全部封包，再读取 GT 并重建。每幅图上相同的主文件完整解码一次，再分别解释不同的扩展记录。抽取首张和两幅训练图用独立单图接口核对码流、恢复的亮度和尺寸。DNANet 只复测四舍五入到 8 位的重建亮度。质量指标使用浮点重建。对比全部 GT 像素汇总、逐目标、面积不大于 16、预测核心没有相交的目标、背景与下游检测，保持与 256 测试相同的绝对阈值。按图配对重采样 5,000 次。

完整目录复跑时要具备原生数据和已校验的提示、A 推理权重与校准档，以及 MSHNet 和 DNANet 资源，见 [原生图像说明](native.md)。

```bash
export CE_STRICT=1 CE_THREADS=2
python src/quick_native.py verify
python src/quick_native.py encode
python src/quick_native.py evaluate
python ops/check_quick_native.py
python ops/check_quick_native.py --verify
```
