# 在自己的图像上运行一次

已准备好项目 L 的第 100 轮权重和相应依赖时，可以运行单图程序。它不需要数据集划分、标注、预存质量图或测试集归档。输入为 256 × 256 或 512 × 512 的 8 位灰度或 RGB 图片。它不自动改尺寸或把 16 位原始传感器数据转成 8 位。每次在新的空路径运行，避免覆盖已保存的实验。

~~~bash
python ops/resources.py --detector --perception
export CE_STRICT=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/one_image.py sample.png output_z --methods Z Pair16 Pair32 LongZ Mix
python src/one_image.py sample.png output_edit --methods Gao GaoFixed Li02 Li25 Switch --steps 100
python src/one_image.py sample.png output_full --methods GaoGrid Li02 --steps 2000
~~~

上面列出 256 × 256 的全套方法。512 × 512 支持 L、Z、Pair16、Pair32、LongZ、Mix，以及 100 步的 Gao 和 Li02。512 对应独立的整图编码路径，不需要切成小块。输出的 bpp 用真实文件比特数除以输入图像总像素数。解码器自动读取文件头中的尺寸。用外部预测掩码时尺寸必须与输入一致。没有前景时，整数搜索直接沿用 L 文件。下列命令展示两个示例。

~~~bash
CE_GRAPH=0 python src/one_image.py sample512.png out512 --methods Pair32 LongZ Gao Li02
python src/decode_image.py out512/*.bin --output check512 --summary out512/summary.json
~~~

默认由 CPU 上的公开 MSHNet 生成核心，概率严格大于 0.5。在环境中没有检测器文件时，也可显式传入同尺寸的预测掩码，例如 `--mask predicted.png`。二值灰度图的背景是 0，前景为 1 或 255。外包框由代码自动计算。不要把测试标注当成预测输入来复算本文数字。若只用 Z 或 Gao，可以省略 VGG 感知权重。文件名中的扩展名按 png 统一，名称其余部分参与生成退火随机种子。

L 总会输出作为参考。Z 的轮数上限是 16，Pair16 用六个同时改变两个整数的候选替换六个单点候选，Pair32 将同一联合策略延长至最多 32 轮，LongZ 把 Z 的上限设成 32，Mix 在 Z 和 Pair16 中按预测得分选一份。这五种方案只有同一轮搜索下的最终文件。Gao、GaoFixed、Li02、Li25 的默认步数为 100，可以换成 2,000。GaoGrid 固定为七档各 2,000。Switch 使用 100 步的项目局部温度方案。Gao 与 Li 相关选项和 Switch 同时输出直接结果 raw 及项目限长选择 cap，两个文件可分别测量，不需要一起传输。

每个方法的结果都单独保存。二进制 .bin 是传输文件，summary.json 和各自的 .json 给出字节与校验值，.png 是解码亮度四舍五入后的图，.npy 是未转 8 位的浮点亮度，.npz 存储独立复核用的整数与量化参数。只按 .bin 的大小计算 bpp。脚本在生成文件后立即解码并重新编码，验证字节一致。请保持匹配的设备、软件版本、模型检查点和熵编码端配置。若同时使用很多方法，可分开运行，减少显存占用。该脚本只支持 L 系列表，Ballé 的复跑命令在 how-to.md。

## 只用码流重新解码

在编码端和解码端使用同一软件栈与相同设置。务必显式保留 CE_THREADS。实测 CPU 线程从 1 改为 2 时，相同量化整数的 L 码流可能变成另一串字节，长度却相同。将线程数改回 1，原文件在另一个进程中成功解码。独立解码入口只使用相应主干权重及 .bin，输出目录必须是新的。

~~~bash
export CE_THREADS=2 CE_STRICT=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/one_image.py sample.png encode_z --methods Z
python src/decode_image.py encode_z/Z_raw.bin --output decode_z
python src/decode_image.py encode_z/*.bin --output verify_z --summary encode_z/summary.json
~~~

研究复核建议使用带 --summary 的最后一条命令。可选的 summary.json 记录依赖版本、设备、线程、码流散列和浮点亮度散列。提供它时会先校验环境和输入，再核对解码后的浮点亮度。它不提供任何解码符号。目录里还会生成 8 位亮度 PNG 便于查看。码流开头 FLX1 与 CEL1 对应这里的 L，BHP1 与 CEB1 对应本文的 Ballé。这一入口仅用于可信的实验文件，假设底层模型和熵编码实现匹配。其它实验生成的 FLX1 可能使用了完全不同的模型。

重现归档文件时，如设备不同，使用 how-to.md 中的 reconstruct.py 和整数快照重新封包。异机重封包与原文件独立解码的适用范围有区别。
