# 复算说明

## 只复核已有结果

完整版实验包含封包、量化整数、逐图和逐个连通域的误差表。解压后进入包的根目录。建议 Python 3.11 或更高版本和 NumPy 1.26 或更高版本。下列检查无需下载模型，也不使用 GPU。第一条命令核验文件内容，第二条命令从逐图误差重新计算所有主表与区间。

~~~bash
sha256sum --quiet -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 python ops/recheck.py --packets
~~~

也可以指定表名，例如 `python ops/recheck.py --packets paired32`。检查器验证真实文件的哈希、码流内部和外部头长度、量化步长、每组与原始 L 的一致性、按图选择、目标及背景误差、感知分数与配对区间。在统计阶段使用临时输出目录，不会重写归档的表格。该检查使用已记录的像素误差。独立解码需要相同的网络权重与运行环境。

## 从源文件重新执行

在新的工作目录中复制代码包里的 src、lib、ops、inputs 和 requirements-gpu.txt。保留已完成的实验包作为对照。不要把已归档的 runs、tables 或任务记录拷入新目录。优化器在已有结果时会按输出文件名恢复。

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124 torchvision==0.20.1+cu124
python -m pip install -r requirements-gpu.txt
mkdir -p cache checks runs tables
python ops/resources.py --data --balle --perception --detector --kodak
~~~

下载器只接受固定 SHA256 的文件。Google Drive 可能要求手动确认下载。已有完整文件时，将 BasicIRSTD 的 published.zip 和 MSHNet 的 NUDT.pt 放进 cache 后重跑同一命令。原始数据、完整网络权重和账户凭据不随代码发布。实验中沿用项目自己的 A 和 L。将单独提供的 A.pt、L.pt 放入 cache。也可以通过 CE_A_CKPT 与 CE_L_CKPT 分别指定配套的第 100 轮原始训练检查点。只使用其中一种加载方式。代码会验证文件及模型参数。

~~~bash
export CE_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export CE_STRICT=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/check_math.py
python src/test_losses.py
python src/test_joint.py
python src/check_cooling.py
python src/pack.py B L
python src/check_prediction.py
python src/anchor_a.py --limit 664 --tag originalA
~~~

### L 上的 100 步比较

主实验采用一张图一个随机数流。第 1 张使用普通前反向，第 2 张起使用 CUDA 图，严格模式下另行比较相同前缀。三个段落依次运行，避免同一目录被不同任务同时写入。

~~~bash
methods=gao,naive,li02,li,z
short=(L100_gao L100_naive L100_li02 L100_li Zlocal)
python src/paired.py --n 1 --steps 100 --prefix L100 --methods "$methods"
export CE_GRAPH=1
python src/paired.py --start 1 --n 31 --steps 100 --prefix L100 --methods "$methods"
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh paired32 "${short[@]}"
python src/paired.py --start 32 --n 632 --steps 100 --prefix L100 --methods "$methods"
TRAJECTORIES=1 LIMIT=664 bash ops/evaluate.sh main664 "${short[@]}"
~~~

### 真实封包的独立解码、索引变化与二次检测

~~~bash
python src/indices.py --n 664
python src/detect_eval.py main664 --n 664
for name in paired32 main664
do
  python ops/extra.py "$name"
  python ops/vs_a.py --table "$name"
  python ops/changes.py "$name"
  python ops/rate_gap.py "$name"
  python ops/task_scores.py "$name"
done
python ops/explorer.py main664 comparison.html
~~~

重建后检测使用了和编码提示相同的网络。离线网页只读预先解码的数据和目标区域亮度块，包含逐个目标的 PSNR。页面不上传数据，用户切换显示方式不会重新计算指标。

### 2,000 步、七档搜索与权重图消融

~~~bash
stops=1,5,10,25,50,75,100,200,500,700,701,1000,1500
CE_GRAPH=0 python src/paired.py --n 1 --steps 2000 --prefix Lfull --methods gao,li02 --save "$stops"
python src/paired.py --start 1 --n 31 --steps 2000 --prefix Lfull --methods gao,li02 --save "$stops"
python ops/checkpoints.py L100_gao Lfull_gao short_long_gao --count 32
python ops/checkpoints.py L100_li02 Lfull_li02 short_long_li --count 32
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh long32 Lfull_gao Lfull_li02 "${short[@]}"
python src/gridstudy.py --arch L --tag L7 --n 32
python ops/checkpoints.py L7 Lfull_gao L7_long_L --count 32
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh grid32 L7 Lfull_gao Lfull_li02 Zlocal
python src/gridstudy.py --arch B --tag B7 --n 32
python src/paired.py --arch B --prefix Bfull --steps 2000 --methods li02 --n 32 --save "$stops"
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh balle32 B7 Bfull_li02
python src/paired.py --n 32 --steps 100 --prefix W100 --methods gao,naive,li --mask Z
python src/paired.py --n 32 --steps 100 --prefix L100 --methods li00,li10
TRAJECTORIES=1 LIMIT=32 bash ops/evaluate.sh weights32 W100_gao W100_naive W100_li L100_gao L100_naive L100_li02 L100_li L100_li00 L100_li10 Zlocal
for table in long32 grid32 balle32 weights32
do
  python ops/extra.py "$table"
  python ops/rate_gap.py "$table"
done
~~~

运行相同设备上的检查时，`ops/checkpoints.py` 比较相同 Δz、相同步数的主潜变量、超潜变量、Δy 以及整段码流。不同软件版本、GPU 或数学内核有可能产生差异，跨设备比较时要分别重新编码和解码，保存独立的汇总表。增减迭代步数时请同时修改标签名。

### 单图查看与跨设备复核

带整数索引的结果包可用 `src/reconstruct.py` 检查 L 系列结果。先在包内放置 cache/L.pt，安装匹配的 CPU 或 GPU 依赖。只读选定文件、归档的整数和压缩器，无须准备原图和检测器。示例如下。

~~~bash
python src/reconstruct.py --table paired32 --name 001114 --tag Zlocal --kind raw --output viewed
python src/reconstruct.py --table paired32 --name 001114 --tag L100_gao --kind raw --output viewed
python src/reconstruct.py --table paired32 --name 001114 --tag L100_li02 --kind cap --output viewed
~~~

工具首先在本机用同一组主码、超先验整数和步长重编码。如果字节流与归档相同，程序解码归档原件。默认的 portable 模式在字节流不同时改用本机重新封装的流，检查还原的全部整数，并在输出 JSON 中写明来源、摘要和字节数。只接受原始字节流时加 `--mode original`，不兼容时会停止。输出的 NPY 是浮点亮度，PNG 为取整后的查看版本。使用另一个输出目录避免覆盖旧结果。

本次前 3 张图各取 L 与 Z，固定 4090 上的整数在 CPU 上重编码。6 个文件的外层头、内部头、超先验和总长度相同，但主码流字节均有差异。标准算术解码需要双方概率表一致。原始整数 NPZ 仅为独立实验核查保留，不是实际传输的数据，不能用它证明任意两台机器可直接读取彼此的压缩文件。主表都使用原设备的真实文件。

### 作者基础实现的独立检查

作者实现说明和许可证放在 lib/xu 下。另开 CPU 环境，使用 requirements-cpu.txt，采用相同的公共文件与 inputs。下面的命令仅运行全图 SGA。实验驱动和真实封包核验均由项目提供。

~~~bash
export CUDA_VISIBLE_DEVICES='' CE_THREADS=2 OMP_WAIT_POLICY=PASSIVE
python src/author.py --key 001114.png --steps 2000
python src/audit_author.py 001114.png 2000
python src/repack_aux.py 001114.png 2000
python src/author.py --image cache/kodim01.png --key kodim01.png --steps 2000
python src/audit_author.py kodim01.png 2000
python src/repack_aux.py kodim01.png 2000
~~~

最后两组中，repack_aux.py 是本项目的诊断。把编辑过的主码整数固定，分别使用优化的超先验、原始超先验、从量化主码重新分析的超先验，以及从连续主潜变量重新分析的超先验。每个文件独立解码，逐元素检查主码与重建一致。原版 Ballé 的超先验只提供主码熵编码所需的尺度。L 的超先验参与解码校正，不能由此推断在 L 上替换超先验也可保持重建。

### 计算口径

目标像素 PSNR 先汇总所有真值目标像素的亮度平方误差再取对数。逐目标 PSNR 先将每个八连通域的均方误差等权平均再取对数。目标命中使用预测核心与该目标是否有交集。小目标的面积上限为 16 像素。全图与背景使用固定峰值 255。bpp 是完整文件总字节数乘 8 再除以实际像素数。包头、量化步长字段及超先验均计入，图像无须额外裁补。每张图只交付一个文件，质量图只在编码器使用。解码器须预先知道配套主干和协议，浮点 Δy 或额外 Δz 需要支持本项目的扩展头。

不确定性按图像配对重采样 5,000 次，用第 2.5 与 97.5 百分位数，不校正多重比较。原始输出按最后一步，Gao 七档取末步估计率失真最小者。限长版从已封包候选和原始帧中按预测加权误差选择。所选文件不超过该图基线字节数，全图亮度 SSE 不超过基线的 1.01 倍。原始帧也纳入统计。七档、不同步数、不同主干与原 Z 的优化代价并不相同。

额外的训练切分筛选、局部退火、联合编辑及计时流程见 [项目补充实验](project-run.md)。弱小目标分组见 [重建复查](detection.md)。
