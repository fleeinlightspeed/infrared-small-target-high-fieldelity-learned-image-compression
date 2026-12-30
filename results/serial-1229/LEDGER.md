# 逐项实验记录

按服务器实际执行顺序排列。点击编号看本次判断，点击名称看开展前登记的问题和条件。训练日志和导出的权重存放在各项 runs 目录。

目标增益以同图 L 为基准，单位为 dB。配对差值为本项减去所列对照。胜、平、负比较同图 GT 平方误差，恶化张数以 L 为基准。耗时是含 L 的编码均值。重建列是编码端平均图像合成次数。表内所有文件均按图限长并实际解码。

[协议](PROTOCOL.md)　[范围](COVERAGE.md)　[指标](metrics.csv)　[配对结果](pairs.csv)

| 编号 | 实验 | 图数 | 目标增益 | 对照 | 配对差及 95% 区间 | 胜/平/负 | 比 L 差 | ms | 重建 | 核验 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| [E00](notes/E00.md) | [固定零重建基线](notes/E00-plan.md) | 64 | +1.718 | L | +1.718 [+1.232, +2.246] | 55/1/8 | 8 | 204 | 0.00 | [明细](runs/E00/hold/verified.json) |
| [E01](notes/E01.md) | [历史测试基线核验](notes/E01-plan.md) | 664 | +1.619 | L | +1.619 [+1.440, +1.809] | 602/10/52 | 52 | 208 | 0.00 | [明细](runs/E01/test/verified.json) |
| [E02](notes/E02.md) | [完全移除学习动作策略](notes/E02-plan.md) | 64 | +1.507 | E00 | -0.212 [-0.430, -0.018] | 30/0/34 | 11 | 200 | 0.00 | [明细](runs/E02/hold/verified.json) |
| [E03](notes/E03.md) | [原动态学生移除 Delta](notes/E03-plan.md) | 64 | +1.433 | E00 | -0.285 [-0.565, -0.009] | 31/1/32 | 9 | 205 | 0.00 | [明细](runs/E03/hold/verified.json) |
| [E04](notes/E04.md) | [手工动作且无 Delta](notes/E04-plan.md) | 64 | +1.579 | E02 | +0.072 [-0.091, +0.260] | 36/3/25 | 8 | 195 | 0.00 | [明细](runs/E04/hold/verified.json) |
| [T01](notes/T01.md) | [原逐步策略只做模仿的固定末轮](notes/T01-plan.md) | 64 | +1.688 | E02 | +0.182 [-0.149, +0.530] | 34/4/26 | 8 | 209 | 0.00 | [明细](runs/T01/hold/verified.json) |
| [T02](notes/T02.md) | [原逐步教师接过程 GRPO](notes/T02-plan.md) | 64 | +1.520 | T01 | -0.169 [-0.505, +0.173] | 28/0/36 | 9 | 200 | 0.00 | [明细](runs/T02/hold/verified.json) |
| [T03](notes/T03.md) | [固定采样的逐步 GRPO，继承模仿](notes/T03-plan.md) | 64 | +1.534 | T01 | -0.154 [-0.618, +0.309] | 29/0/35 | 9 | 198 | 0.00 | [明细](runs/T03/hold/verified.json) |
| [T04](notes/T04.md) | [固定采样的逐步 GRPO，从随机权重开始](notes/T04-plan.md) | 64 | +1.365 | T03 | -0.169 [-0.497, +0.116] | 25/1/38 | 11 | 202 | 0.00 | [明细](runs/T04/hold/verified.json) |
| [T05](notes/T05.md) | [只模仿复验，种子 2718](notes/T05-plan.md) | 64 | +1.654 | T01 | -0.034 [-0.386, +0.306] | 28/8/28 | 11 | 199 | 0.00 | [明细](runs/T05/hold/verified.json) |
| [T06](notes/T06.md) | [只模仿复验，种子 3141](notes/T06-plan.md) | 64 | +1.498 | T01 | -0.190 [-0.459, +0.063] | 23/11/30 | 11 | 199 | 0.00 | [明细](runs/T06/hold/verified.json) |
| [D01](notes/D01.md) | [教师权重和一阶斜率投影](notes/D01-plan.md) | 64 | +1.432 | T02 | -0.088 [-0.283, +0.088] | 28/7/29 | 10 | 201 | 0.00 | [明细](runs/D01/hold/verified.json) |
| [D02](notes/D02.md) | [动态学生 12 轮蒸馏末轮](notes/D02-plan.md) | 64 | +1.509 | D01 | +0.077 [-0.106, +0.257] | 35/2/27 | 8 | 198 | 0.00 | [明细](runs/D02/hold/verified.json) |
| [D03](notes/D03.md) | [原蒸馏入选轮](notes/D03-plan.md) | 64 | +1.569 | D02 | +0.061 [-0.079, +0.203] | 13/38/13 | 7 | 205 | 0.00 | [明细](runs/D03/hold/verified.json) |
| [D04](notes/D04.md) | [从复现的蒸馏权重重走线性奖励 GRPO](notes/D04-plan.md) | 64 | +1.718 | D03 | +0.149 [-0.036, +0.342] | 38/2/24 | 8 | 206 | 0.00 | [明细](runs/D04/hold/verified.json) |
| [D05](notes/D05.md) | [线性 GRPO 固定末轮](notes/D05-plan.md) | 64 | +1.507 | D03 | -0.062 [-0.242, +0.118] | 34/1/29 | 9 | 214 | 0.00 | [明细](runs/D05/hold/verified.json) |
| [D06](notes/D06.md) | [控制相同起点的对数奖励 GRPO 末轮](notes/D06-plan.md) | 64 | +1.506 | D05 | -0.002 [-0.129, +0.136] | 24/7/33 | 8 | 213 | 0.00 | [明细](runs/D06/hold/verified.json) |
| [D07](notes/D07.md) | [原连续训练对数 GRPO 分支复现](notes/D07-plan.md) | 64 | +1.416 | D03 | -0.153 [-0.328, +0.018] | 24/4/36 | 8 | 204 | 0.00 | [明细](runs/D07/hold/verified.json) |
| [D08](notes/D08.md) | [对数奖励固定第 7 轮](notes/D08-plan.md) | 64 | +1.380 | D04 | -0.339 [-0.528, -0.159] | 17/3/44 | 8 | 207 | 0.00 | [明细](runs/D08/hold/verified.json) |
| [U01](notes/U01.md) | [动态学生从零直接模仿解析规则](notes/U01-plan.md) | 64 | +1.082 | E02 | -0.425 [-0.940, +0.067] | 25/1/38 | 9 | 199 | 0.00 | [明细](runs/U01/hold/verified.json) |
| [U02](notes/U02.md) | [随机学生直接蒸馏已完成 GRPO 的教师](notes/U02-plan.md) | 64 | +1.443 | U01 | +0.362 [-0.139, +0.844] | 39/1/24 | 8 | 189 | 0.00 | [明细](runs/U02/hold/verified.json) |
| [U03](notes/U03.md) | [随机学生只蒸馏模仿教师](notes/U03-plan.md) | 64 | +1.276 | U02 | -0.168 [-0.618, +0.253] | 25/3/36 | 9 | 191 | 0.00 | [明细](runs/U03/hold/verified.json) |
| [U04](notes/U04.md) | [蒸馏前复制逐步教师权重，斜率为零](notes/U04-plan.md) | 64 | +1.650 | U02 | +0.206 [-0.093, +0.484] | 34/4/26 | 9 | 201 | 0.00 | [明细](runs/U04/hold/verified.json) |
| [U05](notes/U05.md) | [同条件加入导数投影](notes/U05-plan.md) | 64 | +1.629 | U04 | -0.021 [-0.219, +0.178] | 35/3/26 | 7 | 199 | 0.00 | [明细](runs/U05/hold/verified.json) |
| [U06](notes/U06.md) | [模仿教师复制给动态学生后蒸馏](notes/U06-plan.md) | 64 | +1.550 | U04 | -0.100 [-0.413, +0.208] | 34/0/30 | 10 | 204 | 0.00 | [明细](runs/U06/hold/verified.json) |
| [U07](notes/U07.md) | [蒸馏时固定全部动态斜率为零](notes/U07-plan.md) | 64 | -0.039 | U04 | -1.689 [-2.321, -1.078] | 10/0/54 | 15 | 153 | 0.00 | [明细](runs/U07/hold/verified.json) |
| [D09](notes/D09.md) | [部署时移除动态动作和停止斜率](notes/D09-plan.md) | 64 | -0.018 | E00 | -1.736 [-2.150, -1.377] | 7/1/56 | 11 | 188 | 0.00 | [明细](runs/D09/hold/verified.json) |
| [D10](notes/D10.md) | [只关闭动作动态斜率](notes/D10-plan.md) | 64 | -0.013 | E00 | -1.731 [-2.140, -1.374] | 8/1/55 | 9 | 191 | 0.00 | [明细](runs/D10/hold/verified.json) |
| [D11](notes/D11.md) | [只关闭停止动态斜率](notes/D11-plan.md) | 64 | +1.663 | E00 | -0.055 [-0.160, +0.026] | 17/25/22 | 9 | 214 | 0.00 | [明细](runs/D11/hold/verified.json) |
| [U08](notes/U08.md) | [动态学生直接线性奖励 GRPO](notes/U08-plan.md) | 64 | +1.558 | E00 | -0.160 [-0.389, +0.060] | 25/1/38 | 7 | 206 | 0.00 | [明细](runs/U08/hold/verified.json) |
| [U09](notes/U09.md) | [完全相同的 GRPO 预算，继承原蒸馏起点](notes/U09-plan.md) | 64 | +1.698 | U08 | +0.140 [-0.147, +0.404] | 40/1/23 | 8 | 214 | 0.00 | [明细](runs/U09/hold/verified.json) |
| [U10](notes/U10.md) | [只模仿解析规则后做线性 GRPO](notes/U10-plan.md) | 64 | +1.536 | U08 | -0.022 [-0.247, +0.194] | 28/3/33 | 8 | 212 | 0.00 | [明细](runs/U10/hold/verified.json) |
| [U11](notes/U11.md) | [从投影初值直接进入 GRPO，跳过学生蒸馏](notes/U11-plan.md) | 64 | +1.493 | U09 | -0.205 [-0.446, +0.032] | 34/2/28 | 9 | 207 | 0.00 | [明细](runs/U11/hold/verified.json) |
| [U12](notes/U12.md) | [只继承教师共有权重后直接做 GRPO](notes/U12-plan.md) | 64 | +1.655 | U11 | +0.162 [-0.098, +0.405] | 27/1/36 | 11 | 215 | 0.00 | [明细](runs/U12/hold/verified.json) |
| [U13](notes/U13.md) | [只拷贝模仿教师再训练动态策略](notes/U13-plan.md) | 64 | +1.589 | U12 | -0.066 [-0.257, +0.124] | 33/0/31 | 9 | 211 | 0.00 | [明细](runs/U13/hold/verified.json) |
| [U14](notes/U14.md) | [零斜率拷贝后，蒸馏和 GRPO 都做](notes/U14-plan.md) | 64 | +1.462 | U12 | -0.193 [-0.436, +0.099] | 33/0/31 | 9 | 208 | 0.00 | [明细](runs/U14/hold/verified.json) |
| [U15](notes/U15.md) | [投影初值后蒸馏和 GRPO](notes/U15-plan.md) | 64 | +1.496 | U14 | +0.034 [-0.182, +0.221] | 34/1/29 | 9 | 213 | 0.00 | [明细](runs/U15/hold/verified.json) |
| [U16](notes/U16.md) | [无教师直接模仿规则，与单阶段 GRPO 同更新数](notes/U16-plan.md) | 64 | +1.419 | U08 | -0.139 [-0.485, +0.194] | 28/1/35 | 12 | 206 | 0.00 | [明细](runs/U16/hold/verified.json) |
| [U17](notes/U17.md) | [同更新预算的逐步教师蒸馏](notes/U17-plan.md) | 64 | +1.621 | U16 | +0.201 [-0.188, +0.605] | 38/2/24 | 6 | 205 | 0.00 | [明细](runs/U17/hold/verified.json) |
| [U18](notes/U18.md) | [种子 2718](notes/U18-plan.md) | 64 | +1.574 | U08 | +0.016 [-0.141, +0.167] | 26/3/35 | 7 | 210 | 0.00 | [明细](runs/U18/hold/verified.json) |
| [U19](notes/U19.md) | [种子 3141](notes/U19-plan.md) | 64 | +1.685 | U08 | +0.126 [-0.018, +0.265] | 33/3/28 | 7 | 217 | 0.00 | [明细](runs/U19/hold/verified.json) |
| [V01](notes/V01.md) | [2718 线性第 7 轮](notes/V01-plan.md) | 64 | +1.565 | D04 | -0.153 [-0.373, +0.060] | 19/14/31 | 8 | 214 | 0.00 | [明细](runs/V01/hold/verified.json) |
| [V02](notes/V02.md) | [2718 对数第 7 轮](notes/V02-plan.md) | 64 | +1.544 | V01 | -0.021 [-0.133, +0.083] | 26/8/30 | 8 | 208 | 0.00 | [明细](runs/V02/hold/verified.json) |
| [V03](notes/V03.md) | [V01 第 14 轮](notes/V03-plan.md) | 64 | +1.597 | V01 | +0.031 [-0.127, +0.189] | 24/18/22 | 8 | 216 | 0.00 | [明细](runs/V03/hold/verified.json) |
| [V04](notes/V04.md) | [V02 第 14 轮](notes/V04-plan.md) | 64 | +1.555 | V03 | -0.042 [-0.287, +0.178] | 28/6/30 | 8 | 208 | 0.00 | [明细](runs/V04/hold/verified.json) |
| [V05](notes/V05.md) | [3141 线性第 7 轮](notes/V05-plan.md) | 64 | +1.529 | D04 | -0.189 [-0.405, +0.000] | 22/10/32 | 9 | 208 | 0.00 | [明细](runs/V05/hold/verified.json) |
| [V06](notes/V06.md) | [3141 对数第 7 轮](notes/V06-plan.md) | 64 | +1.500 | V05 | -0.029 [-0.319, +0.282] | 31/4/29 | 8 | 210 | 0.00 | [明细](runs/V06/hold/verified.json) |
| [V07](notes/V07.md) | [V05 第 14 轮](notes/V07-plan.md) | 64 | +1.673 | V05 | +0.144 [-0.012, +0.306] | 27/12/25 | 7 | 213 | 0.00 | [明细](runs/V07/hold/verified.json) |
| [V08](notes/V08.md) | [V06 第 14 轮](notes/V08-plan.md) | 64 | +1.560 | V07 | -0.113 [-0.308, +0.111] | 32/5/27 | 8 | 208 | 0.00 | [明细](runs/V08/hold/verified.json) |
| [M01](notes/M01.md) | [2718 教师末轮](notes/M01-plan.md) | 64 | +1.580 | T05 | -0.075 [-0.322, +0.149] | 37/0/27 | 8 | 196 | 0.00 | [明细](runs/M01/hold/verified.json) |
| [M02](notes/M02.md) | [2718 投影和蒸馏末轮](notes/M02-plan.md) | 64 | +1.469 | M01 | -0.111 [-0.261, +0.030] | 24/11/29 | 9 | 196 | 0.00 | [明细](runs/M02/hold/verified.json) |
| [M03](notes/M03.md) | [2718 末段 GRPO](notes/M03-plan.md) | 64 | +1.649 | M02 | +0.180 [-0.080, +0.455] | 32/6/26 | 8 | 213 | 0.00 | [明细](runs/M03/hold/verified.json) |
| [M04](notes/M04.md) | [3141 教师末轮](notes/M04-plan.md) | 64 | +1.632 | T06 | +0.134 [-0.227, +0.520] | 34/0/30 | 7 | 207 | 0.00 | [明细](runs/M04/hold/verified.json) |
| [M05](notes/M05.md) | [3141 投影和蒸馏末轮](notes/M05-plan.md) | 64 | +1.497 | M04 | -0.135 [-0.271, -0.017] | 25/5/34 | 8 | 197 | 0.00 | [明细](runs/M05/hold/verified.json) |
| [M06](notes/M06.md) | [3141 末段 GRPO](notes/M06-plan.md) | 64 | +1.460 | M05 | -0.037 [-0.213, +0.129] | 33/2/29 | 9 | 200 | 0.00 | [明细](runs/M06/hold/verified.json) |
| [M07](notes/M07.md) | [全流程等更新预算，全部用于无教师 GRPO](notes/M07-plan.md) | 64 | +1.700 | U08 | +0.141 [-0.037, +0.332] | 32/3/29 | 9 | 208 | 0.00 | [明细](runs/M07/hold/verified.json) |
| [M08](notes/M08.md) | [种子 2718](notes/M08-plan.md) | 64 | +1.457 | U18 | -0.117 [-0.343, +0.110] | 36/1/27 | 7 | 220 | 0.00 | [明细](runs/M08/hold/verified.json) |
| [M09](notes/M09.md) | [种子 3141](notes/M09-plan.md) | 64 | +1.524 | U19 | -0.160 [-0.347, +0.038] | 29/1/34 | 7 | 219 | 0.00 | [明细](runs/M09/hold/verified.json) |
| [K02](notes/K02.md) | [精简脚本重现无教师直接训练](notes/K02-plan.md) | 64 | +1.700 | M07 | +0.000 [+0.000, +0.000] | 0/64/0 | 9 | 205 | 0.00 | [明细](runs/K02/hold/verified.json) |
| [S01](notes/S01.md) | [历史静态学生重新蒸馏 12 轮](notes/S01-plan.md) | 64 | +0.023 | D02 | -1.486 [-1.979, -0.980] | 6/1/57 | 12 | 154 | 0.00 | [明细](runs/S01/hold/verified.json) |
| [S02](notes/S02.md) | [静态蒸馏学生追加 14 轮线性 GRPO](notes/S02-plan.md) | 64 | +0.633 | S01 | +0.610 [+0.244, +0.988] | 45/2/17 | 16 | 208 | 0.00 | [明细](runs/S02/hold/verified.json) |
| [I01](notes/I01.md) | [同初始预测和 Delta 的单块 S24](notes/I01-plan.md) | 64 | +1.093 | E00 | -0.625 [-0.881, -0.349] | 20/2/42 | 8 | 137 | 0.00 | [明细](runs/I01/hold/verified.json) |
| [I02](notes/I02.md) | [单块 32 步](notes/I02-plan.md) | 64 | +1.190 | I01 | +0.097 [-0.003, +0.331] | 3/59/2 | 8 | 140 | 0.00 | [明细](runs/I02/hold/verified.json) |
| [I03](notes/I03.md) | [两块 R2 同 32 步](notes/I03-plan.md) | 64 | +1.458 | I02 | +0.267 [+0.071, +0.441] | 30/8/26 | 6 | 160 | 0.00 | [明细](runs/I03/hold/verified.json) |
| [I04](notes/I04.md) | [四块共 24 步](notes/I04-plan.md) | 64 | +1.530 | I01 | +0.437 [+0.198, +0.655] | 36/2/26 | 8 | 206 | 0.00 | [明细](runs/I04/hold/verified.json) |
| [I05](notes/I05.md) | [单块 S24 不调用 Delta](notes/I05-plan.md) | 64 | +1.092 | I01 | -0.001 [-0.004, +0.000] | 0/63/1 | 9 | 135 | 0.00 | [明细](runs/I05/hold/verified.json) |
| [I06](notes/I06.md) | [两块 R2 不调用 Delta](notes/I06-plan.md) | 64 | +1.523 | I03 | +0.066 [-0.142, +0.255] | 36/2/26 | 8 | 164 | 0.00 | [明细](runs/I06/hold/verified.json) |
| [I07](notes/I07.md) | [单块 32 步不调用 Delta](notes/I07-plan.md) | 64 | +1.189 | I02 | -0.001 [-0.004, +0.000] | 0/63/1 | 9 | 137 | 0.00 | [明细](runs/I07/hold/verified.json) |
| [I08](notes/I08.md) | [四块共 24 步不调用 Delta](notes/I08-plan.md) | 64 | +1.386 | I04 | -0.144 [-0.416, +0.106] | 32/1/31 | 11 | 206 | 0.00 | [明细](runs/I08/hold/verified.json) |
| [W01](notes/W01.md) | [保留原权重，关闭空间逐点分支](notes/W01-plan.md) | 64 | +1.604 | E00 | -0.114 [-0.361, +0.127] | 21/1/42 | 7 | 204 | 0.00 | [明细](runs/W01/hold/verified.json) |
| [W02](notes/W02.md) | [独立训练的通道校准](notes/W02-plan.md) | 64 | +1.613 | W01 | +0.008 [-0.217, +0.221] | 32/1/31 | 10 | 201 | 0.00 | [明细](runs/W02/hold/verified.json) |
| [W03](notes/W03.md) | [改成固定模板响应](notes/W03-plan.md) | 64 | +1.478 | W02 | -0.134 [-0.366, +0.091] | 33/0/31 | 8 | 197 | 0.00 | [明细](runs/W03/hold/verified.json) |
| [W04](notes/W04.md) | [手工规则去掉空间逐点分支](notes/W04-plan.md) | 64 | +0.754 | E04 | -0.825 [-1.074, -0.568] | 15/0/49 | 12 | 195 | 0.00 | [明细](runs/W04/hold/verified.json) |
| [W05](notes/W05.md) | [手工规则和固定模板响应](notes/W05-plan.md) | 64 | +1.121 | E04 | -0.458 [-0.758, -0.162] | 23/0/41 | 8 | 194 | 0.00 | [明细](runs/W05/hold/verified.json) |
| [W06](notes/W06.md) | [关闭 Delta 的动态学生再关逐点分支](notes/W06-plan.md) | 64 | +1.105 | E03 | -0.328 [-0.654, -0.040] | 21/0/43 | 14 | 193 | 0.00 | [明细](runs/W06/hold/verified.json) |
| [W07](notes/W07.md) | [手工打分保留 Delta 再关逐点分支](notes/W07-plan.md) | 64 | +1.307 | E02 | -0.200 [-0.440, +0.074] | 25/2/37 | 11 | 204 | 0.00 | [明细](runs/W07/hold/verified.json) |
| [O01](notes/O01.md) | [起点真实重建，后续用 Delta](notes/O01-plan.md) | 64 | +3.430 | E00 | +1.712 [+1.375, +2.060] | 58/0/6 | 4 | 219 | 1.00 | [明细](runs/O01/hold/verified.json) |
| [O02](notes/O02.md) | [起点真实重建，只用模板递推](notes/O02-plan.md) | 64 | +3.240 | O01 | -0.190 [-0.405, +0.026] | 25/0/39 | 4 | 214 | 1.00 | [明细](runs/O02/hold/verified.json) |
| [O03](notes/O03.md) | [起点和第二块后各实测一次](notes/O03-plan.md) | 64 | +4.206 | O02 | +0.965 [+0.610, +1.353] | 51/3/10 | 2 | 246 | 1.98 | [明细](runs/O03/hold/verified.json) |
| [O04](notes/O04.md) | [起点和第一、第三块后实测](notes/O04-plan.md) | 64 | +4.197 | O03 | -0.009 [-0.387, +0.370] | 35/1/28 | 2 | 264 | 2.91 | [明细](runs/O04/hold/verified.json) |
| [O05](notes/O05.md) | [原 R4 全程实测](notes/O05-plan.md) | 64 | +4.161 | O03 | -0.044 [-0.583, +0.399] | 35/1/28 | 3 | 295 | 4.78 | [明细](runs/O05/hold/verified.json) |
| [O06](notes/O06.md) | [起点和终点实测，中间沿用 Delta](notes/O06-plan.md) | 64 | +3.430 | O01 | +0.000 [+0.000, +0.000] | 0/64/0 | 4 | 242 | 2.00 | [明细](runs/O06/hold/verified.json) |
| [O07](notes/O07.md) | [唯一一次实测放在第二块后](notes/O07-plan.md) | 64 | +3.142 | O01 | -0.288 [-0.550, +0.011] | 27/0/37 | 4 | 237 | 0.98 | [明细](runs/O07/hold/verified.json) |
| [O08](notes/O08.md) | [起点和第一块后实测](notes/O08-plan.md) | 64 | +3.925 | O03 | -0.280 [-0.663, +0.070] | 20/1/43 | 3 | 241 | 2.00 | [明细](runs/O08/hold/verified.json) |
| [O09](notes/O09.md) | [起点和第三块后实测](notes/O09-plan.md) | 64 | +3.994 | O03 | -0.212 [-0.525, +0.099] | 24/4/36 | 2 | 237 | 1.89 | [明细](runs/O09/hold/verified.json) |
| [O10](notes/O10.md) | [每个中间块后实测，无终检](notes/O10-plan.md) | 64 | +4.284 | O03 | +0.078 [-0.386, +0.480] | 36/1/27 | 3 | 278 | 3.91 | [明细](runs/O10/hold/verified.json) |
| [O11](notes/O11.md) | [起点及第一、二块后实测](notes/O11-plan.md) | 64 | +4.161 | O04 | -0.035 [-0.441, +0.333] | 24/7/33 | 3 | 264 | 2.98 | [明细](runs/O11/hold/verified.json) |
| [O11B](notes/O11B.md) | [补齐旧三块配置 8+16+8](notes/O11B-plan.md) | 64 | +4.140 | O04 | -0.057 [-0.434, +0.300] | 21/9/34 | 0 | 233 | 2.98 | [明细](runs/O11B/hold/verified.json) |
| [O12](notes/O12.md) | [保留 Delta，在真实起点上增加中点测量](notes/O12-plan.md) | 64 | +3.696 | O01 | +0.266 [-0.441, +0.927] | 40/4/20 | 2 | 241 | 2.00 | [明细](runs/O12/hold/verified.json) |
| [O13](notes/O13.md) | [真实起点，只选最后一个块候选](notes/O13-plan.md) | 64 | +3.318 | O02 | +0.078 [-0.000, +0.205] | 6/56/2 | 4 | 222 | 1.00 | [明细](runs/O13/hold/verified.json) |
| [O14](notes/O14.md) | [真实起点和第二块后实测，只用最后候选](notes/O14-plan.md) | 64 | +4.113 | O13 | +0.795 [+0.381, +1.218] | 51/2/11 | 2 | 245 | 1.98 | [明细](runs/O14/hold/verified.json) |
| [O15](notes/O15.md) | [S24 单次起点实测](notes/O15-plan.md) | 64 | +3.156 | I05 | +2.064 [+1.622, +2.513] | 58/1/5 | 2 | 157 | 1.00 | [明细](runs/O15/hold/verified.json) |
| [O16](notes/O16.md) | [S24 原实测和终检](notes/O16-plan.md) | 64 | +3.156 | O15 | +0.000 [+0.000, +0.000] | 0/64/0 | 2 | 178 | 2.00 | [明细](runs/O16/hold/verified.json) |
| [O17](notes/O17.md) | [R2 只测起点](notes/O17-plan.md) | 64 | +3.183 | I06 | +1.660 [+1.204, +2.131] | 57/0/7 | 3 | 182 | 1.00 | [明细](runs/O17/hold/verified.json) |
| [O18](notes/O18.md) | [R2 真实起点和第一块后实测](notes/O18-plan.md) | 64 | +3.917 | O17 | +0.734 [+0.119, +1.289] | 46/5/13 | 1 | 194 | 2.00 | [明细](runs/O18/hold/verified.json) |
| [O19](notes/O19.md) | [R2 原三次实测](notes/O19-plan.md) | 64 | +3.971 | O18 | +0.054 [-0.002, +0.177] | 3/60/1 | 1 | 211 | 2.98 | [明细](runs/O19/hold/verified.json) |
| [F01](notes/F01.md) | [4 块 delta](notes/F01-plan.md) | 64 | +1.718 | E00 | +0.000 [+0.000, +0.000] | 0/64/0 | 8 | 204 | 0.00 | [明细](runs/F01/hold/verified.json) |
| [F02](notes/F02.md) | [4 块 mean](notes/F02-plan.md) | 64 | +1.684 | F01 | -0.035 [-0.102, +0.023] | 5/52/7 | 9 | 204 | 0.00 | [明细](runs/F02/hold/verified.json) |
| [F03](notes/F03.md) | [4 块 full](notes/F03-plan.md) | 64 | +1.463 | F02 | -0.221 [-0.478, +0.026] | 29/2/33 | 9 | 210 | 0.00 | [明细](runs/F03/hold/verified.json) |
| [F04R](notes/F04R.md) | [32 块 delta](notes/F04R-plan.md) | 64 | +1.541 | F01 | -0.178 [-0.377, +0.011] | 19/2/43 | 8 | 505 | 0.00 | [明细](runs/F04R/hold/verified.json) |
| [F05](notes/F05.md) | [32 块 full](notes/F05-plan.md) | 64 | +1.446 | F04R | -0.095 [-0.363, +0.175] | 30/2/32 | 11 | 569 | 0.00 | [明细](runs/F05/hold/verified.json) |
| [F06](notes/F06.md) | [32 块 delta](notes/F06-plan.md) | 64 | +1.583 | F04R | +0.042 [-0.173, +0.266] | 35/4/25 | 8 | 748 | 0.00 | [明细](runs/F06/hold/verified.json) |
| [F07](notes/F07.md) | [32 块 full](notes/F07-plan.md) | 64 | +1.616 | F06 | +0.033 [-0.187, +0.253] | 31/0/33 | 13 | 758 | 0.00 | [明细](runs/F07/hold/verified.json) |
| [P01](notes/P01.md) | [reduced-1228tex/gain/proxy.pt](notes/P01-plan.md) | 64 | +1.527 | E00 | -0.192 [-0.382, +0.013] | 24/4/36 | 10 | 206 | 0.00 | [明细](runs/P01/hold/verified.json) |
| [P02](notes/P02.md) | [reduced-1228tex/latent/proxy.pt](notes/P02-plan.md) | 64 | +1.589 | P01 | +0.062 [-0.223, +0.316] | 33/0/31 | 11 | 201 | 0.00 | [明细](runs/P02/hold/verified.json) |
| [P03](notes/P03.md) | [reduced-1228tex/split/proxy.pt](notes/P03-plan.md) | 64 | +1.478 | P02 | -0.111 [-0.346, +0.125] | 26/1/37 | 11 | 205 | 0.00 | [明细](runs/P03/hold/verified.json) |
| [P04](notes/P04.md) | [reduced-1228tex/tex/proxy.pt](notes/P04-plan.md) | 64 | +1.378 | P02 | -0.211 [-0.524, +0.083] | 30/0/34 | 10 | 203 | 0.00 | [明细](runs/P04/hold/verified.json) |
| [P05](notes/P05.md) | [reduced-1228a/proxy/proxy.pt](notes/P05-plan.md) | 64 | +1.439 | P04 | +0.061 [-0.296, +0.434] | 34/0/30 | 7 | 210 | 0.00 | [明细](runs/P05/hold/verified.json) |
| [P05B](notes/P05B.md) | [reduced-1228a/proxy/proxy.pt](notes/P05B-plan.md) | 64 | +1.439 | P05 | +0.000 [+0.000, +0.000] | 1/63/0 | 7 | 211 | 0.00 | [明细](runs/P05B/hold/verified.json) |
| [P06](notes/P06.md) | [reduced-1228a/bands2/proxy.pt](notes/P06-plan.md) | 64 | +1.357 | P05 | -0.081 [-0.380, +0.235] | 34/0/30 | 10 | 204 | 0.00 | [明细](runs/P06/hold/verified.json) |
| [P07](notes/P07.md) | [reduced-1228a/linear/linear.pt](notes/P07-plan.md) | 64 | +0.705 | P06 | -0.652 [-1.079, -0.278] | 15/0/49 | 25 | 211 | 0.00 | [明细](runs/P07/hold/verified.json) |
| [P08](notes/P08.md) | [直接把 q−y 用脉冲模板投影到图像](notes/P08-plan.md) | 64 | +0.844 | P07 | +0.139 [-0.286, +0.555] | 35/0/29 | 20 | 201 | 0.00 | [明细](runs/P08/hold/verified.json) |
| [P09](notes/P09.md) | [原 R4 的浮点平局规则](notes/P09-plan.md) | 64 | +1.718 | E00 | +0.000 [+0.000, +0.000] | 0/64/0 | 8 | 213 | 0.00 | [明细](runs/P09/hold/verified.json) |
| [P10](notes/P10.md) | [原 S24 零重建发布配置](notes/P10-plan.md) | 64 | +1.293 | I05 | +0.201 [-0.180, +0.524] | 30/3/31 | 6 | 136 | 0.00 | [明细](runs/P10/hold/verified.json) |
| [P11](notes/P11.md) | [原 R2 零重建发布配置](notes/P11-plan.md) | 64 | +1.565 | I03 | +0.108 [-0.215, +0.392] | 26/0/38 | 8 | 168 | 0.00 | [明细](runs/P11/hold/verified.json) |
| [P12](notes/P12.md) | [S24 使用 Latent](notes/P12-plan.md) | 64 | +1.198 | P10 | -0.095 [-0.316, +0.128] | 27/2/35 | 11 | 136 | 0.00 | [明细](runs/P12/hold/verified.json) |
| [P13](notes/P13.md) | [S24 使用 Split](notes/P13-plan.md) | 64 | +1.269 | P12 | +0.070 [-0.074, +0.223] | 27/11/26 | 10 | 137 | 0.00 | [明细](runs/P13/hold/verified.json) |
| [P14](notes/P14.md) | [R2 使用首版 Proxy](notes/P14-plan.md) | 64 | +1.492 | P11 | -0.073 [-0.376, +0.224] | 30/0/34 | 6 | 163 | 0.00 | [明细](runs/P14/hold/verified.json) |
| [P15](notes/P15.md) | [R2 使用 Latent](notes/P15-plan.md) | 64 | +1.403 | P11 | -0.162 [-0.295, -0.025] | 28/1/35 | 10 | 169 | 0.00 | [明细](runs/P15/hold/verified.json) |
| [G01](notes/G01.md) | [同条件重训 Gain，继承 Latent](notes/G01-plan.md) | 64 | +1.698 | P01 | +0.172 [-0.164, +0.472] | 30/2/32 | 9 | 206 | 0.00 | [明细](runs/G01/hold/verified.json) |
| [G02](notes/G02.md) | [同条件重训 Split，冻结 Latent 锚点](notes/G02-plan.md) | 64 | +1.573 | G01 | -0.126 [-0.486, +0.203] | 29/0/35 | 12 | 207 | 0.00 | [明细](runs/G02/hold/verified.json) |
| [G03](notes/G03.md) | [Split 加连续偏差及量化扰动辅助监督](notes/G03-plan.md) | 64 | +1.547 | G02 | -0.025 [-0.343, +0.288] | 31/0/33 | 13 | 216 | 0.00 | [明细](runs/G03/hold/verified.json) |
| [G04](notes/G04.md) | [Split 使用相同辅助损失，解冻原 Latent 锚点](notes/G04-plan.md) | 64 | +1.580 | G03 | +0.033 [-0.334, +0.466] | 37/0/27 | 10 | 212 | 0.00 | [明细](runs/G04/hold/verified.json) |
| [G05](notes/G05.md) | [Gain 单阶段训练，不预训练 Latent](notes/G05-plan.md) | 64 | +1.278 | G01 | -0.420 [-0.795, -0.058] | 29/0/35 | 14 | 205 | 0.00 | [明细](runs/G05/hold/verified.json) |
| [G06](notes/G06.md) | [只训练 Latent，不再训练 Gain 或 Split](notes/G06-plan.md) | 64 | +1.105 | G05 | -0.174 [-0.465, +0.120] | 30/0/34 | 13 | 210 | 0.00 | [明细](runs/G06/hold/verified.json) |
| [H01](notes/H01.md) | [单段 Gain + 规则，无动作网络、无 Delta](notes/H01-plan.md) | 64 | +0.806 | E04 | -0.773 [-1.169, -0.407] | 21/0/43 | 14 | 193 | 0.00 | [明细](runs/H01/hold/verified.json) |
| [H02](notes/H02.md) | [单段 Latent + 规则，无动作网络、无 Delta](notes/H02-plan.md) | 64 | +1.152 | E04 | -0.427 [-0.781, -0.047] | 25/0/39 | 10 | 203 | 0.00 | [明细](runs/H02/hold/verified.json) |
| [Z01](notes/Z01.md) | [原 Z 搜索 1 轮只限真实字节](notes/Z01-plan.md) | 64 | +0.688 | E00 | -1.030 [-1.455, -0.579] | 15/0/49 | 12 | 428 | 26.00 | [明细](runs/Z01/hold/verified.json) |
| [Z02](notes/Z02.md) | [原 Z 搜索 16 轮只限真实字节](notes/Z02-plan.md) | 64 | +3.615 | Z01 | +2.927 [+2.418, +3.459] | 62/0/2 | 1 | 3994 | 397.88 | [明细](runs/Z02/hold/verified.json) |
| [Z03](notes/Z03.md) | [原 Z 搜索 16 轮保留旧全图门槛](notes/Z03-plan.md) | 64 | +3.615 | Z02 | +0.000 [+0.000, +0.000] | 1/63/0 | 1 | 4055 | 397.88 | [明细](runs/Z03/hold/verified.json) |
| [Z04](notes/Z04.md) | [原 Z 搜索 1 轮保留旧全图门槛](notes/Z04-plan.md) | 64 | +0.688 | Z01 | +0.000 [+0.000, +0.000] | 0/64/0 | 12 | 434 | 26.00 | [明细](runs/Z04/hold/verified.json) |
| [Z05](notes/Z05.md) | [解析规则 16 步](notes/Z05-plan.md) | 64 | +1.364 | E04 | -0.215 [-0.422, -0.010] | 24/0/40 | 10 | 576 | 0.00 | [明细](runs/Z05/hold/verified.json) |
| [Z06](notes/Z06.md) | [pilot](notes/Z06-plan.md) | 64 | +0.923 | Z05 | -0.441 [-0.830, -0.033] | 29/0/35 | 11 | 450 | 0.00 | [明细](runs/Z06/hold/verified.json) |
| [Z07](notes/Z07.md) | [align](notes/Z07-plan.md) | 64 | +0.495 | Z06 | -0.428 [-1.274, +0.239] | 33/0/31 | 15 | 628 | 0.00 | [明细](runs/Z07/hold/verified.json) |
| [Z08](notes/Z08.md) | [dense](notes/Z08-plan.md) | 64 | +1.070 | Z07 | +0.575 [-0.014, +1.342] | 32/6/26 | 14 | 593 | 0.00 | [明细](runs/Z08/hold/verified.json) |
| [Z09](notes/Z09.md) | [hard](notes/Z09-plan.md) | 64 | +1.065 | Z08 | -0.005 [-0.217, +0.242] | 32/2/30 | 10 | 523 | 0.00 | [明细](runs/Z09/hold/verified.json) |
| [Z10](notes/Z10.md) | [只交付学生自身的轨迹](notes/Z10-plan.md) | 64 | +0.927 | Z09 | -0.137 [-0.287, +0.011] | 21/1/42 | 8 | 506 | 0.00 | [明细](runs/Z10/hold/verified.json) |
| [Z11](notes/Z11.md) | [全池只尝试一次](notes/Z11-plan.md) | 64 | +0.654 | Z09 | -0.411 [-0.800, -0.053] | 6/36/22 | 4 | 470 | 0.00 | [明细](runs/Z11/hold/verified.json) |
| [Z12](notes/Z12.md) | [每个新状态重跑完整 GainProxy](notes/Z12-plan.md) | 64 | +0.969 | Z09 | -0.096 [-0.545, +0.282] | 27/8/29 | 12 | 519 | 0.00 | [明细](runs/Z12/hold/verified.json) |
| [Z13](notes/Z13.md) | [原学生配冻结 SplitProxy](notes/Z13-plan.md) | 64 | +0.397 | Z09 | -0.668 [-1.388, -0.070] | 26/3/35 | 15 | 536 | 0.00 | [明细](runs/Z13/hold/verified.json) |
| [Z14](notes/Z14.md) | [只更新动作](notes/Z14-plan.md) | 64 | +0.038 | Z13 | -0.359 [-0.768, +0.120] | 24/2/38 | 16 | 596 | 0.00 | [明细](runs/Z14/hold/verified.json) |
| [Z15](notes/Z15.md) | [同时更新动作与残差](notes/Z15-plan.md) | 64 | -0.131 | Z14 | -0.168 [-0.551, +0.332] | 40/6/18 | 13 | 591 | 0.00 | [明细](runs/Z15/hold/verified.json) |
| [Z15H](notes/Z15H.md) | [历史联合权重逐图复核](notes/Z15H-plan.md) | 64 | -0.131 | Z15 | +0.000 [+0.000, +0.000] | 0/64/0 | 13 | 566 | 0.00 | [明细](runs/Z15H/hold/verified.json) |
| [Z16](notes/Z16.md) | [自主运行最多 32 步](notes/Z16-plan.md) | 64 | +0.107 | Z09 | -0.958 [-2.588, +0.214] | 14/32/18 | 10 | 722 | 0.00 | [明细](runs/Z16/hold/verified.json) |
| [Y01](notes/Y01.md) | [规则](notes/Y01-plan.md) | 64 | +2.361 | O15 | -0.795 [-1.226, -0.445] | 24/1/39 | 5 | 152 | 1.00 | [明细](runs/Y01/hold/verified.json) |
| [Y02](notes/Y02.md) | [教师 BC 18](notes/Y02-plan.md) | 64 | +2.455 | Y01 | +0.094 [-0.140, +0.321] | 28/17/19 | 2 | 158 | 1.00 | [明细](runs/Y02/hold/verified.json) |
| [Y03](notes/Y03.md) | [教师 GRPO 14](notes/Y03-plan.md) | 64 | +3.126 | Y02 | +0.671 [+0.276, +1.130] | 44/1/19 | 1 | 157 | 1.00 | [明细](runs/Y03/hold/verified.json) |
| [Y04](notes/Y04.md) | [学生初始投影](notes/Y04-plan.md) | 64 | +3.026 | Y01 | +0.665 [+0.326, +1.043] | 35/3/26 | 2 | 156 | 1.00 | [明细](runs/Y04/hold/verified.json) |
| [Y05](notes/Y05.md) | [学生蒸馏 11](notes/Y05-plan.md) | 64 | +3.224 | Y04 | +0.197 [-0.034, +0.439] | 34/5/25 | 1 | 151 | 1.00 | [明细](runs/Y05/hold/verified.json) |
| [Y06](notes/Y06.md) | [原对数 GRPO 2](notes/Y06-plan.md) | 64 | +3.069 | Y05 | -0.154 [-0.385, +0.095] | 19/12/33 | 1 | 151 | 1.00 | [明细](runs/Y06/hold/verified.json) |
| [Y07](notes/Y07.md) | [规则](notes/Y07-plan.md) | 64 | +1.033 | I05 | -0.059 [-0.397, +0.259] | 23/2/39 | 10 | 139 | 0.00 | [明细](runs/Y07/hold/verified.json) |
| [Y08](notes/Y08.md) | [教师 BC 18](notes/Y08-plan.md) | 64 | +1.224 | Y07 | +0.191 [-0.115, +0.544] | 23/26/15 | 9 | 136 | 0.00 | [明细](runs/Y08/hold/verified.json) |
| [Y09](notes/Y09.md) | [教师 GRPO 14](notes/Y09-plan.md) | 64 | +1.204 | Y08 | -0.020 [-0.374, +0.337] | 33/3/28 | 7 | 139 | 0.00 | [明细](runs/Y09/hold/verified.json) |
| [Y10](notes/Y10.md) | [学生初始投影](notes/Y10-plan.md) | 64 | +1.281 | Y07 | +0.248 [-0.054, +0.590] | 34/4/26 | 7 | 135 | 0.00 | [明细](runs/Y10/hold/verified.json) |
| [Y11](notes/Y11.md) | [学生蒸馏 11](notes/Y11-plan.md) | 64 | +1.253 | Y10 | -0.028 [-0.336, +0.266] | 32/8/24 | 7 | 139 | 0.00 | [明细](runs/Y11/hold/verified.json) |
| [Y12](notes/Y12.md) | [原对数 GRPO 2](notes/Y12-plan.md) | 64 | +1.287 | Y11 | +0.034 [-0.135, +0.198] | 27/6/31 | 7 | 135 | 0.00 | [明细](runs/Y12/hold/verified.json) |
| [Y13](notes/Y13.md) | [规则](notes/Y13-plan.md) | 64 | +2.361 | O16 | -0.795 [-1.226, -0.445] | 24/1/39 | 5 | 171 | 2.00 | [明细](runs/Y13/hold/verified.json) |
| [Y14](notes/Y14.md) | [学生初始投影](notes/Y14-plan.md) | 64 | +3.026 | Y13 | +0.665 [+0.326, +1.043] | 35/3/26 | 2 | 176 | 2.00 | [明细](runs/Y14/hold/verified.json) |
| [Y15](notes/Y15.md) | [学生蒸馏 11](notes/Y15-plan.md) | 64 | +3.224 | Y14 | +0.197 [-0.034, +0.439] | 34/5/25 | 1 | 174 | 2.00 | [明细](runs/Y15/hold/verified.json) |
| [Y16](notes/Y16.md) | [原对数 GRPO 2](notes/Y16-plan.md) | 64 | +3.069 | Y15 | -0.154 [-0.385, +0.095] | 19/12/33 | 1 | 177 | 2.00 | [明细](runs/Y16/hold/verified.json) |
| [Y17](notes/Y17.md) | [S32](notes/Y17-plan.md) | 64 | +3.217 | O16 | +0.061 [+0.017, +0.112] | 9/55/0 | 2 | 170 | 2.00 | [明细](runs/Y17/hold/verified.json) |
| [Y18](notes/Y18.md) | [S24 关闭平局容差](notes/Y18-plan.md) | 64 | +1.092 | I05 | +0.000 [+0.000, +0.000] | 0/64/0 | 9 | 135 | 0.00 | [明细](runs/Y18/hold/verified.json) |
| [Q01](notes/Q01.md) | [初始状态 64 张模仿 10 轮](notes/Q01-plan.md) | 64 | -0.017 | E00 | -1.735 [-2.264, -1.252] | 8/0/56 | 3 | 98 | 0.00 | [明细](runs/Q01/hold/verified.json) |
| [Q01H](notes/Q01H.md) | [第一代 64 张历史权重核对](notes/Q01H-plan.md) | 64 | -0.006 | Q01 | +0.011 [+0.000, +0.030] | 3/61/0 | 2 | 101 | 0.00 | [明细](runs/Q01H/hold/verified.json) |
| [Q02](notes/Q02.md) | [首状态 583 张模仿 30 轮](notes/Q02-plan.md) | 64 | -0.056 | Q01 | -0.039 [-0.148, +0.058] | 4/46/14 | 13 | 110 | 0.00 | [明细](runs/Q02/hold/verified.json) |
| [C02](notes/C02.md) | [冻结确认 E02](notes/C02-plan.md) | 664 | +1.602 | E01 | -0.017 [-0.120, +0.084] | 293/3/368 | 54 | 216 | 0.00 | [明细](runs/C02/test/verified.json) |
| [C03](notes/C03.md) | [冻结确认 E03](notes/C03-plan.md) | 664 | +1.634 | E01 | +0.016 [-0.075, +0.105] | 335/9/320 | 55 | 216 | 0.00 | [明细](runs/C03/test/verified.json) |
| [C04](notes/C04.md) | [冻结确认 E04](notes/C04-plan.md) | 664 | +1.562 | C02 | -0.039 [-0.139, +0.064] | 316/42/306 | 47 | 211 | 0.00 | [明细](runs/C04/test/verified.json) |
| [CW04](notes/CW04.md) | [冻结确认 W04](notes/CW04-plan.md) | 664 | +1.427 | C04 | -0.135 [-0.249, -0.028] | 276/7/381 | 74 | 198 | 0.00 | [明细](runs/CW04/test/verified.json) |
| [CW07](notes/CW07.md) | [冻结确认 W07](notes/CW07-plan.md) | 664 | +1.390 | C02 | -0.212 [-0.317, -0.107] | 263/14/387 | 66 | 203 | 0.00 | [明细](runs/CW07/test/verified.json) |
| [CW06](notes/CW06.md) | [冻结确认 W06](notes/CW06-plan.md) | 664 | +1.513 | C03 | -0.121 [-0.229, -0.016] | 249/2/413 | 83 | 218 | 0.00 | [明细](runs/CW06/test/verified.json) |
| [CW01](notes/CW01.md) | [冻结确认 W01](notes/CW01-plan.md) | 664 | +1.599 | E01 | -0.020 [-0.125, +0.087] | 301/8/355 | 57 | 220 | 0.00 | [明细](runs/CW01/test/verified.json) |
| [CI01](notes/CI01.md) | [冻结确认 I01](notes/CI01-plan.md) | 664 | +1.371 | E01 | -0.247 [-0.355, -0.141] | 221/21/422 | 53 | 149 | 0.00 | [明细](runs/CI01/test/verified.json) |
| [CI02](notes/CI02.md) | [冻结确认 I02](notes/CI02-plan.md) | 664 | +1.369 | CI01 | -0.003 [-0.021, +0.015] | 24/607/33 | 52 | 151 | 0.00 | [明细](runs/CI02/test/verified.json) |
| [CI03](notes/CI03.md) | [冻结确认 I03](notes/CI03-plan.md) | 664 | +1.577 | CI02 | +0.209 [+0.130, +0.292] | 401/63/200 | 53 | 178 | 0.00 | [明细](runs/CI03/test/verified.json) |
| [CI04](notes/CI04.md) | [冻结确认 I04](notes/CI04-plan.md) | 664 | +1.619 | CI01 | +0.248 [+0.160, +0.340] | 418/17/229 | 46 | 223 | 0.00 | [明细](runs/CI04/test/verified.json) |
| [CI06](notes/CI06.md) | [冻结确认 I06](notes/CI06-plan.md) | 664 | +1.590 | CI03 | +0.012 [-0.069, +0.089] | 324/38/302 | 48 | 176 | 0.00 | [明细](runs/CI06/test/verified.json) |
| [CT01](notes/CT01.md) | [冻结确认 T01](notes/CT01-plan.md) | 664 | +1.548 | E01 | -0.071 [-0.176, +0.033] | 297/3/364 | 53 | 224 | 0.00 | [明细](runs/CT01/test/verified.json) |
| [CT05](notes/CT05.md) | [冻结确认 T05](notes/CT05-plan.md) | 664 | +1.599 | E01 | -0.019 [-0.125, +0.088] | 299/3/362 | 51 | 222 | 0.00 | [明细](runs/CT05/test/verified.json) |
| [CT06](notes/CT06.md) | [冻结确认 T06](notes/CT06-plan.md) | 664 | +1.619 | E01 | +0.000 [-0.109, +0.111] | 302/5/357 | 51 | 215 | 0.00 | [明细](runs/CT06/test/verified.json) |
| [CU08](notes/CU08.md) | [冻结确认 U08](notes/CU08-plan.md) | 664 | +1.520 | E01 | -0.099 [-0.202, -0.000] | 269/3/392 | 55 | 217 | 0.00 | [明细](runs/CU08/test/verified.json) |
| [CU18](notes/CU18.md) | [冻结确认 U18](notes/CU18-plan.md) | 664 | +1.511 | E01 | -0.108 [-0.258, +0.015] | 283/3/378 | 59 | 219 | 0.00 | [明细](runs/CU18/test/verified.json) |
| [CU19](notes/CU19.md) | [冻结确认 U19](notes/CU19-plan.md) | 664 | +1.565 | E01 | -0.053 [-0.146, +0.041] | 272/1/391 | 58 | 215 | 0.00 | [明细](runs/CU19/test/verified.json) |
| [CU15](notes/CU15.md) | [冻结确认 U15](notes/CU15-plan.md) | 664 | +1.574 | CU08 | +0.054 [-0.041, +0.153] | 363/7/294 | 52 | 210 | 0.00 | [明细](runs/CU15/test/verified.json) |
| [CM03](notes/CM03.md) | [冻结确认 M03](notes/CM03-plan.md) | 664 | +1.558 | CU18 | +0.047 [-0.058, +0.184] | 335/9/320 | 54 | 211 | 0.00 | [明细](runs/CM03/test/verified.json) |
| [CM06](notes/CM06.md) | [冻结确认 M06](notes/CM06-plan.md) | 664 | +1.531 | CU19 | -0.035 [-0.136, +0.062] | 357/5/302 | 54 | 207 | 0.00 | [明细](runs/CM06/test/verified.json) |
| [CM07](notes/CM07.md) | [冻结确认 M07](notes/CM07-plan.md) | 664 | +1.580 | CU15 | +0.006 [-0.081, +0.096] | 321/8/335 | 57 | 217 | 0.00 | [明细](runs/CM07/test/verified.json) |
| [CM08](notes/CM08.md) | [冻结确认 M08](notes/CM08-plan.md) | 664 | +1.563 | CM03 | +0.005 [-0.060, +0.071] | 349/6/309 | 56 | 220 | 0.00 | [明细](runs/CM08/test/verified.json) |
| [CM09](notes/CM09.md) | [冻结确认 M09](notes/CM09-plan.md) | 664 | +1.572 | CM06 | +0.041 [-0.052, +0.139] | 357/10/297 | 60 | 212 | 0.00 | [明细](runs/CM09/test/verified.json) |
| [CD03](notes/CD03.md) | [冻结确认 D03](notes/CD03-plan.md) | 664 | +1.594 | E01 | -0.025 [-0.118, +0.070] | 298/16/350 | 61 | 213 | 0.00 | [明细](runs/CD03/test/verified.json) |
| [CU04](notes/CU04.md) | [冻结确认 U04](notes/CU04-plan.md) | 664 | +1.633 | CD03 | +0.039 [-0.023, +0.101] | 330/36/298 | 55 | 218 | 0.00 | [明细](runs/CU04/test/verified.json) |
| [CD05](notes/CD05.md) | [冻结确认 D05](notes/CD05-plan.md) | 664 | +1.643 | CD03 | +0.049 [-0.045, +0.138] | 344/14/306 | 48 | 213 | 0.00 | [明细](runs/CD05/test/verified.json) |
| [CD06](notes/CD06.md) | [冻结确认 D06](notes/CD06-plan.md) | 664 | +1.708 | CD05 | +0.065 [-0.016, +0.150] | 340/38/286 | 51 | 214 | 0.00 | [明细](runs/CD06/test/verified.json) |
| [CD08](notes/CD08.md) | [冻结确认 D08](notes/CD08-plan.md) | 664 | +1.551 | E01 | -0.068 [-0.144, +0.004] | 286/41/337 | 49 | 204 | 0.00 | [明细](runs/CD08/test/verified.json) |
| [CP01](notes/CP01.md) | [冻结确认 P01](notes/CP01-plan.md) | 664 | +1.614 | E01 | -0.005 [-0.101, +0.087] | 323/34/307 | 64 | 212 | 0.00 | [明细](runs/CP01/test/verified.json) |
| [CG01](notes/CG01.md) | [冻结确认 G01](notes/CG01-plan.md) | 664 | +1.779 | CP01 | +0.165 [+0.069, +0.263] | 358/10/296 | 55 | 213 | 0.00 | [明细](runs/CG01/test/verified.json) |
| [CG02](notes/CG02.md) | [冻结确认 G02](notes/CG02-plan.md) | 664 | +1.701 | CG01 | -0.078 [-0.177, +0.023] | 307/8/349 | 55 | 216 | 0.00 | [明细](runs/CG02/test/verified.json) |
| [CG03](notes/CG03.md) | [冻结确认 G03](notes/CG03-plan.md) | 664 | +1.685 | CG02 | -0.016 [-0.099, +0.066] | 329/15/320 | 65 | 213 | 0.00 | [明细](runs/CG03/test/verified.json) |
| [CG04](notes/CG04.md) | [冻结确认 G04](notes/CG04-plan.md) | 664 | +1.748 | CG03 | +0.063 [-0.033, +0.157] | 352/5/307 | 60 | 211 | 0.00 | [明细](runs/CG04/test/verified.json) |
| [CG05](notes/CG05.md) | [冻结确认 G05](notes/CG05-plan.md) | 664 | +1.536 | CG01 | -0.243 [-0.354, -0.131] | 244/2/418 | 76 | 217 | 0.00 | [明细](runs/CG05/test/verified.json) |
| [CG06](notes/CG06.md) | [冻结确认 G06](notes/CG06-plan.md) | 664 | +1.471 | CG05 | -0.066 [-0.175, +0.043] | 349/3/312 | 64 | 213 | 0.00 | [明细](runs/CG06/test/verified.json) |
| [CH01](notes/CH01.md) | [冻结确认 H01](notes/CH01-plan.md) | 664 | +1.451 | CG05 | -0.085 [-0.186, +0.018] | 316/3/345 | 71 | 204 | 0.00 | [明细](runs/CH01/test/verified.json) |
| [CH02](notes/CH02.md) | [冻结确认 H02](notes/CH02-plan.md) | 664 | +1.489 | CG06 | +0.019 [-0.099, +0.136] | 306/1/357 | 70 | 206 | 0.00 | [明细](runs/CH02/test/verified.json) |
| [Q03](notes/Q03.md) | [首状态 583 张第 10 轮](notes/Q03-plan.md) | 64 | -0.077 | Q01 | -0.061 [-0.155, +0.004] | 5/52/7 | 5 | 110 | 0.00 | [明细](runs/Q03/hold/verified.json) |
| [Q04](notes/Q04.md) | [同一首状态任务续到 100 轮](notes/Q04-plan.md) | 64 | -0.046 | Q02 | +0.010 [-0.124, +0.141] | 18/40/6 | 6 | 111 | 0.00 | [明细](runs/Q04/hold/verified.json) |
| [Q05](notes/Q05.md) | [再监督 2 轮](notes/Q05-plan.md) | 64 | -0.013 | Q02 | +0.043 [-0.053, +0.152] | 14/45/5 | 5 | 107 | 0.00 | [明细](runs/Q05/hold/verified.json) |
| [Q06](notes/Q06.md) | [补实测困难动作 2 轮](notes/Q06-plan.md) | 64 | -0.020 | Q05 | -0.007 [-0.107, +0.077] | 8/48/8 | 7 | 103 | 0.00 | [明细](runs/Q06/hold/verified.json) |
| [Q07](notes/Q07.md) | [单步采样更新 2 轮](notes/Q07-plan.md) | 64 | -0.062 | Q05 | -0.049 [-0.188, +0.084] | 9/39/16 | 15 | 120 | 0.00 | [明细](runs/Q07/hold/verified.json) |
| [Q08](notes/Q08.md) | [单次前向并行 32 步](notes/Q08-plan.md) | 64 | -0.082 | Q02 | -0.026 [-0.102, +0.026] | 3/56/5 | 12 | 103 | 0.00 | [明细](runs/Q08/hold/verified.json) |
| [Q09](notes/Q09.md) | [单次预测固定后逐次合法选择](notes/Q09-plan.md) | 64 | -0.014 | Q08 | +0.068 [+0.012, +0.158] | 7/56/1 | 5 | 165 | 0.00 | [明细](runs/Q09/hold/verified.json) |
| [Q10](notes/Q10.md) | [每步更新前向并允许停止](notes/Q10-plan.md) | 64 | -0.170 | Q09 | -0.156 [-0.363, -0.011] | 2/55/7 | 8 | 559 | 0.00 | [明细](runs/Q10/hold/verified.json) |
| [Q11](notes/Q11.md) | [关闭主动停止，32 步上限](notes/Q11-plan.md) | 64 | -0.170 | Q10 | +0.000 [+0.000, +0.000] | 0/64/0 | 8 | 558 | 0.00 | [明细](runs/Q11/hold/verified.json) |
| [Q12](notes/Q12.md) | [每步更新，4 步上限](notes/Q12-plan.md) | 64 | -0.049 | Q10 | +0.120 [-0.106, +0.376] | 23/19/22 | 24 | 169 | 0.00 | [明细](runs/Q12/hold/verified.json) |
| [Q13](notes/Q13.md) | [4 步顺序训练，2 轮](notes/Q13-plan.md) | 64 | -0.253 | Q12 | -0.204 [-0.452, -0.000] | 26/14/24 | 21 | 166 | 0.00 | [明细](runs/Q13/hold/verified.json) |
| [Q14](notes/Q14.md) | [32 步顺序训练，2 轮](notes/Q14-plan.md) | 64 | -0.073 | Q10 | +0.097 [-0.181, +0.376] | 10/48/6 | 7 | 558 | 0.00 | [明细](runs/Q14/hold/verified.json) |
| [Q15](notes/Q15.md) | [顺序策略梯度，64 图短训](notes/Q15-plan.md) | 64 | -0.163 | Q10 | +0.007 [-0.023, +0.049] | 4/55/5 | 7 | 562 | 0.00 | [明细](runs/Q15/hold/verified.json) |
| [Q16](notes/Q16.md) | [早期过程 GRPO，64 图短训](notes/Q16-plan.md) | 64 | -0.092 | Q15 | +0.071 [-0.019, +0.210] | 5/54/5 | 8 | 587 | 0.00 | [明细](runs/Q16/hold/verified.json) |
| [R10](notes/R10.md) | [bc](notes/R10-plan.md) | 64 | -0.076 | E00 | -1.794 [-2.405, -1.293] | 6/1/57 | 6 | 199 | 0.00 | [明细](runs/R10/hold/verified.json) |
| [R11](notes/R11.md) | [mainT0](notes/R11-plan.md) | 64 | -1.298 | R10 | -1.222 [-1.668, -0.801] | 14/8/42 | 44 | 195 | 0.00 | [明细](runs/R11/hold/verified.json) |
| [R12](notes/R12.md) | [mainT2](notes/R12-plan.md) | 64 | -1.301 | R11 | -0.004 [-0.296, +0.282] | 24/5/35 | 43 | 190 | 0.00 | [明细](runs/R12/hold/verified.json) |
| [R13](notes/R13.md) | [mainT4](notes/R13-plan.md) | 64 | -1.337 | R12 | -0.035 [-0.407, +0.401] | 31/5/28 | 42 | 195 | 0.00 | [明细](runs/R13/hold/verified.json) |
| [R14](notes/R14.md) | [convT2](notes/R14-plan.md) | 64 | -0.904 | R12 | +0.397 [+0.044, +0.830] | 35/9/20 | 30 | 167 | 0.00 | [明细](runs/R14/hold/verified.json) |
| [R40](notes/R40.md) | [R10 固定第 32 轮](notes/R40-plan.md) | 64 | -0.394 | R10 | -0.318 [-0.595, -0.064] | 5/37/22 | 20 | 182 | 0.00 | [明细](runs/R40/hold/verified.json) |
| [R41](notes/R41.md) | [R11 固定第 32 轮](notes/R41-plan.md) | 64 | -0.614 | R40 | -0.219 [-0.581, +0.150] | 22/12/30 | 35 | 171 | 0.00 | [明细](runs/R41/hold/verified.json) |
| [R42](notes/R42.md) | [R12 固定第 32 轮](notes/R42-plan.md) | 64 | -0.671 | R41 | -0.057 [-0.394, +0.301] | 27/7/30 | 34 | 165 | 0.00 | [明细](runs/R42/hold/verified.json) |
| [R43](notes/R43.md) | [R13 固定第 32 轮](notes/R43-plan.md) | 64 | -1.005 | R42 | -0.335 [-0.729, +0.099] | 26/4/34 | 39 | 165 | 0.00 | [明细](runs/R43/hold/verified.json) |
| [R44](notes/R44.md) | [R14 固定第 32 轮](notes/R44-plan.md) | 64 | -0.261 | R42 | +0.410 [-0.038, +0.937] | 32/12/20 | 19 | 159 | 0.00 | [明细](runs/R44/hold/verified.json) |
| [R15](notes/R15.md) | [control1](notes/R15-plan.md) | 64 | -0.959 | R12 | +0.342 [+0.068, +0.678] | 30/11/23 | 42 | 207 | 0.00 | [明细](runs/R15/hold/verified.json) |
| [R16](notes/R16.md) | [state1](notes/R16-plan.md) | 64 | -2.221 | R15 | -1.262 [-1.955, -0.620] | 22/11/31 | 38 | 213 | 0.00 | [明细](runs/R16/hold/verified.json) |
| [R17](notes/R17.md) | [R15 第 12 轮](notes/R17-plan.md) | 64 | -0.727 | R15 | +0.232 [-0.023, +0.469] | 33/10/21 | 38 | 200 | 0.00 | [明细](runs/R17/hold/verified.json) |
| [R18](notes/R18.md) | [R16 第 12 轮](notes/R18-plan.md) | 64 | -1.347 | R17 | -0.620 [-1.288, -0.020] | 23/11/30 | 31 | 207 | 0.00 | [明细](runs/R18/hold/verified.json) |
| [R19](notes/R19.md) | [aoffline](notes/R19-plan.md) | 64 | +0.180 | R12 | +1.482 [+1.082, +1.949] | 48/4/12 | 26 | 171 | 0.00 | [明细](runs/R19/hold/verified.json) |
| [R20](notes/R20.md) | [mild](notes/R20-plan.md) | 64 | +0.185 | R19 | +0.004 [-0.345, +0.356] | 33/6/25 | 22 | 177 | 0.00 | [明细](runs/R20/hold/verified.json) |
| [R21](notes/R21.md) | [align1](notes/R21-plan.md) | 64 | -0.246 | R19 | -0.427 [-1.061, +0.121] | 23/8/33 | 26 | 176 | 0.00 | [明细](runs/R21/hold/verified.json) |
| [R22](notes/R22.md) | [align2](notes/R22-plan.md) | 64 | -0.570 | R20 | -0.755 [-1.055, -0.456] | 17/4/43 | 41 | 171 | 0.00 | [明细](runs/R22/hold/verified.json) |
| [R23](notes/R23.md) | [guide1](notes/R23-plan.md) | 64 | -0.004 | R20 | -0.189 [-0.619, +0.253] | 26/6/32 | 25 | 176 | 0.00 | [明细](runs/R23/hold/verified.json) |
| [R24](notes/R24.md) | [guide2](notes/R24-plan.md) | 64 | -0.013 | R22 | +0.557 [+0.138, +0.966] | 41/3/20 | 30 | 182 | 0.00 | [明细](runs/R24/hold/verified.json) |
| [R25](notes/R25.md) | [R19 第 18 轮](notes/R25-plan.md) | 64 | +0.097 | R19 | -0.084 [-0.250, +0.057] | 27/11/26 | 25 | 173 | 0.00 | [明细](runs/R25/hold/verified.json) |
| [R26](notes/R26.md) | [R20 第 18 轮](notes/R26-plan.md) | 64 | -0.108 | R25 | -0.205 [-0.597, +0.217] | 30/7/27 | 23 | 173 | 0.00 | [明细](runs/R26/hold/verified.json) |
| [R27](notes/R27.md) | [R21 第 18 轮](notes/R27-plan.md) | 64 | -0.349 | R25 | -0.446 [-0.849, +0.000] | 26/7/31 | 29 | 172 | 0.00 | [明细](runs/R27/hold/verified.json) |
| [R28](notes/R28.md) | [R22 第 18 轮](notes/R28-plan.md) | 64 | -0.572 | R26 | -0.464 [-0.788, -0.181] | 17/3/44 | 35 | 176 | 0.00 | [明细](runs/R28/hold/verified.json) |
| [R29](notes/R29.md) | [R23 第 18 轮](notes/R29-plan.md) | 64 | -0.313 | R26 | -0.205 [-0.477, +0.063] | 21/7/36 | 34 | 173 | 0.00 | [明细](runs/R29/hold/verified.json) |
| [R30](notes/R30.md) | [R24 第 18 轮](notes/R30-plan.md) | 64 | -0.076 | R28 | +0.497 [+0.078, +0.983] | 37/2/25 | 30 | 171 | 0.00 | [明细](runs/R30/hold/verified.json) |
| [R31](notes/R31.md) | [R19](notes/R31-plan.md) | 64 | +0.671 | R19 | +0.491 [+0.249, +0.802] | 46/1/17 | 15 | 152 | 0.00 | [明细](runs/R31/hold/verified.json) |
| [R32](notes/R32.md) | [R22](notes/R32-plan.md) | 64 | +0.878 | R22 | +1.448 [+0.939, +2.000] | 54/0/10 | 14 | 154 | 0.00 | [明细](runs/R32/hold/verified.json) |
| [R01](notes/R01.md) | [30% 路线](notes/R01-plan.md) | 64 | +0.841 | R32 | -0.037 [-0.365, +0.292] | 28/5/31 | 17 | 151 | 0.00 | [明细](runs/R01/hold/verified.json) |
| [R02](notes/R02.md) | [30% 路线](notes/R02-plan.md) | 64 | +0.744 | R01 | -0.097 [-0.481, +0.248] | 30/2/32 | 14 | 150 | 0.00 | [明细](runs/R02/hold/verified.json) |
| [R03](notes/R03.md) | [30% 路线](notes/R03-plan.md) | 64 | +0.477 | R02 | -0.267 [-0.520, -0.027] | 29/4/31 | 23 | 159 | 0.00 | [明细](runs/R03/hold/verified.json) |
| [R04](notes/R04.md) | [30% 路线](notes/R04-plan.md) | 64 | +0.268 | R03 | -0.209 [-0.507, +0.063] | 33/5/26 | 20 | 153 | 0.00 | [明细](runs/R04/hold/verified.json) |
| [R05](notes/R05.md) | [30% 路线](notes/R05-plan.md) | 64 | +0.348 | R04 | +0.080 [-0.196, +0.312] | 26/15/23 | 22 | 153 | 0.00 | [明细](runs/R05/hold/verified.json) |
| [R06](notes/R06.md) | [30% 路线](notes/R06-plan.md) | 64 | +0.567 | R05 | +0.220 [-0.062, +0.514] | 35/6/23 | 16 | 156 | 0.00 | [明细](runs/R06/hold/verified.json) |
| [N11](notes/N11.md) | [N01 动作 last，停点 60](notes/N11-plan.md) | 64 | +0.641 | R32 | -0.236 [-0.623, +0.150] | 21/3/40 | 19 | 149 | 0.00 | [明细](runs/N11/hold/verified.json) |
| [N12](notes/N12.md) | [C01 动作 last，停点 60](notes/N12-plan.md) | 64 | +0.886 | N11 | +0.245 [-0.049, +0.575] | 34/2/28 | 15 | 154 | 0.00 | [明细](runs/N12/hold/verified.json) |
| [N13](notes/N13.md) | [M01 动作 last，停点 60](notes/N13-plan.md) | 64 | +0.717 | N11 | +0.076 [-0.228, +0.436] | 32/3/29 | 18 | 154 | 0.00 | [明细](runs/N13/hold/verified.json) |
| [N14](notes/N14.md) | [W01 动作 last，停点 60](notes/N14-plan.md) | 64 | +0.736 | N13 | +0.019 [-0.235, +0.296] | 27/2/35 | 21 | 162 | 0.00 | [明细](runs/N14/hold/verified.json) |
| [N21](notes/N21.md) | [N02 动作 last，停点 60](notes/N21-plan.md) | 64 | +0.787 | N11 | +0.145 [-0.129, +0.446] | 38/2/24 | 15 | 152 | 0.00 | [明细](runs/N21/hold/verified.json) |
| [N22](notes/N22.md) | [C02 动作 last，停点 60](notes/N22-plan.md) | 64 | +0.693 | N12 | -0.194 [-0.506, +0.109] | 28/2/34 | 22 | 150 | 0.00 | [明细](runs/N22/hold/verified.json) |
| [N23](notes/N23.md) | [M02 动作 last，停点 60](notes/N23-plan.md) | 64 | +0.669 | N13 | -0.049 [-0.251, +0.137] | 30/3/31 | 18 | 151 | 0.00 | [明细](runs/N23/hold/verified.json) |
| [N24](notes/N24.md) | [W02 动作 last，停点 60](notes/N24-plan.md) | 64 | +0.523 | N23 | -0.146 [-0.371, +0.056] | 26/2/36 | 20 | 152 | 0.00 | [明细](runs/N24/hold/verified.json) |
| [N25](notes/N25.md) | [N02 动作 16，停点 60](notes/N25-plan.md) | 64 | +1.018 | N21 | +0.232 [+0.008, +0.478] | 34/4/26 | 10 | 152 | 0.00 | [明细](runs/N25/hold/verified.json) |
| [N26](notes/N26.md) | [N02 动作 16，停点 30](notes/N26-plan.md) | 64 | +1.018 | N25 | -0.001 [-0.045, +0.049] | 12/38/14 | 13 | 154 | 0.00 | [明细](runs/N26/hold/verified.json) |
| [N27](notes/N27.md) | [N02 动作 16，停点 120](notes/N27-plan.md) | 64 | +0.992 | N25 | -0.027 [-0.091, +0.015] | 10/38/16 | 14 | 153 | 0.00 | [明细](runs/N27/hold/verified.json) |
| [N28](notes/N28.md) | [N02 动作 16，停点 240](notes/N28-plan.md) | 64 | +0.961 | N25 | -0.057 [-0.141, +0.003] | 20/25/19 | 14 | 154 | 0.00 | [明细](runs/N28/hold/verified.json) |
| [B01](notes/B01.md) | [仅当前块](notes/B01-plan.md) | 64 | +1.635 | E00 | -0.084 [-0.205, +0.026] | 24/12/28 | 8 | 225 | 0.00 | [明细](runs/B01/hold/verified.json) |
| [B02](notes/B02.md) | [逐块标准化后折扣 0.9](notes/B02-plan.md) | 64 | +1.630 | E00 | -0.088 [-0.231, +0.032] | 20/16/28 | 8 | 223 | 0.00 | [明细](runs/B02/hold/verified.json) |
| [B03](notes/B03.md) | [先折扣 0.9 后标准化](notes/B03-plan.md) | 64 | +1.688 | E00 | -0.030 [-0.109, +0.055] | 18/20/26 | 8 | 211 | 0.00 | [明细](runs/B03/hold/verified.json) |
| [B04](notes/B04.md) | [先全程累加后标准化](notes/B04-plan.md) | 64 | +1.684 | E00 | -0.035 [-0.114, +0.049] | 23/18/23 | 8 | 215 | 0.00 | [明细](runs/B04/hold/verified.json) |
| [J07](notes/J07.md) | [重新生成 Delta 后的原版交付](notes/J07-plan.md) | 64 | +1.639 | E00 | -0.080 [-0.183, +0.003] | 7/48/9 | 8 | 214 | 0.00 | [明细](runs/J07/hold/verified.json) |
| [X01](notes/X01.md) | [直接长训关闭原 Delta，种子 1729](notes/X01-plan.md) | 64 | +1.488 | M07 | -0.212 [-0.492, +0.044] | 32/2/30 | 7 | 219 | 0.00 | [明细](runs/X01/hold/verified.json) |
| [X02](notes/X02.md) | [直接长训关闭原 Delta，种子 2718](notes/X02-plan.md) | 64 | +1.380 | M08 | -0.077 [-0.411, +0.260] | 29/0/35 | 8 | 214 | 0.00 | [明细](runs/X02/hold/verified.json) |
| [X03](notes/X03.md) | [直接长训关闭原 Delta，种子 3141](notes/X03-plan.md) | 64 | +1.423 | M09 | -0.101 [-0.310, +0.120] | 28/1/35 | 7 | 213 | 0.00 | [明细](runs/X03/hold/verified.json) |
| [X04](notes/X04.md) | [只固定动作斜率](notes/X04-plan.md) | 64 | +1.106 | M07 | -0.594 [-0.923, -0.282] | 22/0/42 | 8 | 208 | 0.00 | [明细](runs/X04/hold/verified.json) |
| [X05](notes/X05.md) | [只固定停止斜率](notes/X05-plan.md) | 64 | +1.540 | M07 | -0.160 [-0.361, +0.036] | 29/5/30 | 9 | 207 | 0.00 | [明细](runs/X05/hold/verified.json) |
| [X06](notes/X06.md) | [连续 Gain 12800 步](notes/X06-plan.md) | 64 | +1.215 | G05 | -0.063 [-0.402, +0.284] | 31/0/33 | 12 | 208 | 0.00 | [明细](runs/X06/hold/verified.json) |
| [X07](notes/X07.md) | [Gain 接 Gain](notes/X07-plan.md) | 64 | +1.294 | X06 | +0.078 [-0.127, +0.305] | 27/11/26 | 13 | 204 | 0.00 | [明细](runs/X07/hold/verified.json) |
| [X08](notes/X08.md) | [Latent 接 Gain](notes/X08-plan.md) | 64 | +1.427 | X07 | +0.133 [-0.190, +0.458] | 33/0/31 | 12 | 206 | 0.00 | [明细](runs/X08/hold/verified.json) |
| [X09](notes/X09.md) | [直接学生自己产生轨迹](notes/X09-plan.md) | 64 | +1.428 | M07 | -0.272 [-0.660, +0.062] | 33/6/25 | 9 | 209 | 0.00 | [明细](runs/X09/hold/verified.json) |
| [X10](notes/X10.md) | [自采 Delta](notes/X10-plan.md) | 64 | +1.432 | X09 | +0.004 [-0.293, +0.246] | 34/1/29 | 11 | 209 | 0.00 | [明细](runs/X10/hold/verified.json) |
| [X11](notes/X11.md) | [无 Delta](notes/X11-plan.md) | 64 | +1.047 | X10 | -0.385 [-0.642, -0.118] | 22/2/40 | 11 | 203 | 0.00 | [明细](runs/X11/hold/verified.json) |

## 单独核查与异常

这些任务不计入上面的全量文件对比。成功任务记录数据、权重或独立打包核验。未成功项保留日志与原因。

| 编号 | 任务 | 状态 | UTC 起止 | 日志 |
|---|---|---|---|---|
| [K01](notes/K01.md) | [仅用训练 583 图重建单动作响应库](notes/K01-plan.md) | 完成 | 2026-12-28T18:53:14Z 至 2026-12-28T19:02:57Z | [日志](runs/K01/run.log) |
| [F04](notes/F04.md) | [32 块 delta](notes/F04-plan.md) | 中断 1 | 2026-12-28T19:46:36Z 至 2026-12-28T19:46:45Z | [日志](runs/F04/run.log) |
| [ZC1](notes/ZC1.md) | [重新采集 Z 的 384 个教师父状态](notes/ZC1-plan.md) | 完成 | 2026-12-28T21:02:57Z 至 2026-12-28T21:06:42Z | [日志](runs/ZC1/run.log) |
| [ZC2](notes/ZC2.md) | [Z 对 223 个学生候选集合重新实测重标](notes/ZC2-plan.md) | 完成 | 2026-12-28T21:08:30Z 至 2026-12-28T21:11:34Z | [日志](runs/ZC2/run.log) |
| [Z17](notes/Z17.md) | [32 次动作网络前向的独立计时](notes/Z17-plan.md) | 完成 | 2026-12-28T21:39:33Z 至 2026-12-28T21:39:38Z | [日志](runs/Z17/run.log) |
| [LT01](notes/LT01.md) | [同图完整编码和相同输入下的 8 步策略延迟](notes/LT01-plan.md) | 完成 | 2026-12-29T02:34:22Z 至 2026-12-29T02:35:44Z | [日志](runs/LT01/run.log) |
| [LT02](notes/LT02.md) | [拆解原版零重建编码延迟](notes/LT02-plan.md) | 完成 | 2026-12-29T02:42:41Z 至 2026-12-29T02:43:21Z | [日志](runs/LT02/run.log) |
| [LT03](notes/LT03.md) | [同动作权重刷新次数与延迟的交错复测](notes/LT03-plan.md) | 完成 | 2026-12-29T02:58:11Z 至 2026-12-29T02:59:58Z | [日志](runs/LT03/run.log) |
| [K03](notes/K03.md) | [FTIC-L 与训练和评测的原始像素划分检查](notes/K03-plan.md) | 完成 | 2026-12-29T06:34:37Z 至 2026-12-29T06:34:52Z | [日志](runs/K03/run.log) |
| [PKE00](notes/PKE00.md) | [独立推理核验 E00](notes/PKE00-plan.md) | 完成 | 2026-12-29T06:37:50Z 至 2026-12-29T06:38:06Z | [日志](runs/PKE00/run.log) |
| [PKG01](notes/PKG01.md) | [独立推理核验 G01](notes/PKG01-plan.md) | 完成 | 2026-12-29T06:38:26Z 至 2026-12-29T06:38:40Z | [日志](runs/PKG01/run.log) |
| [PKD06](notes/PKD06.md) | [独立推理核验 D06](notes/PKD06-plan.md) | 完成 | 2026-12-29T06:38:53Z 至 2026-12-29T06:39:08Z | [日志](runs/PKD06/run.log) |
| [PKI06](notes/PKI06.md) | [独立推理核验 I06](notes/PKI06-plan.md) | 完成 | 2026-12-29T06:39:18Z 至 2026-12-29T06:39:32Z | [日志](runs/PKI06/run.log) |
| [PKE03](notes/PKE03.md) | [独立推理核验 E03](notes/PKE03-plan.md) | 完成 | 2026-12-29T06:39:43Z 至 2026-12-29T06:39:59Z | [日志](runs/PKE03/run.log) |
| [PKI04](notes/PKI04.md) | [独立推理核验 I04](notes/PKI04-plan.md) | 完成 | 2026-12-29T06:40:12Z 至 2026-12-29T06:40:26Z | [日志](runs/PKI04/run.log) |
| [PKI01](notes/PKI01.md) | [独立推理核验 I01](notes/PKI01-plan.md) | 完成 | 2026-12-29T06:40:43Z 至 2026-12-29T06:40:56Z | [日志](runs/PKI01/run.log) |
| [PKI03](notes/PKI03.md) | [独立推理核验 I03](notes/PKI03-plan.md) | 完成 | 2026-12-29T06:41:12Z 至 2026-12-29T06:41:25Z | [日志](runs/PKI03/run.log) |
| [PKE04](notes/PKE04.md) | [独立推理核验 E04](notes/PKE04-plan.md) | 完成 | 2026-12-29T06:41:41Z 至 2026-12-29T06:41:55Z | [日志](runs/PKE04/run.log) |
| [PKT01](notes/PKT01.md) | [独立推理核验 T01](notes/PKT01-plan.md) | 完成 | 2026-12-29T06:42:05Z 至 2026-12-29T06:42:19Z | [日志](runs/PKT01/run.log) |
| [PKU08](notes/PKU08.md) | [独立推理核验 U08](notes/PKU08-plan.md) | 完成 | 2026-12-29T06:42:34Z 至 2026-12-29T06:42:48Z | [日志](runs/PKU08/run.log) |
| [PKM07](notes/PKM07.md) | [独立推理核验 M07](notes/PKM07-plan.md) | 完成 | 2026-12-29T06:42:58Z 至 2026-12-29T06:43:12Z | [日志](runs/PKM07/run.log) |
| [PKD03](notes/PKD03.md) | [独立推理核验 D03](notes/PKD03-plan.md) | 完成 | 2026-12-29T06:43:22Z 至 2026-12-29T06:43:42Z | [日志](runs/PKD03/run.log) |
| [PKU04](notes/PKU04.md) | [独立推理核验 U04](notes/PKU04-plan.md) | 完成 | 2026-12-29T06:43:51Z 至 2026-12-29T06:44:10Z | [日志](runs/PKU04/run.log) |
| [PKD05](notes/PKD05.md) | [独立推理核验 D05](notes/PKD05-plan.md) | 完成 | 2026-12-29T06:44:34Z 至 2026-12-29T06:44:52Z | [日志](runs/PKD05/run.log) |
| [PKD08](notes/PKD08.md) | [独立推理核验 D08](notes/PKD08-plan.md) | 完成 | 2026-12-29T06:45:05Z 至 2026-12-29T06:45:20Z | [日志](runs/PKD08/run.log) |
| [PKP01](notes/PKP01.md) | [独立推理核验 P01](notes/PKP01-plan.md) | 完成 | 2026-12-29T06:45:35Z 至 2026-12-29T06:45:48Z | [日志](runs/PKP01/run.log) |
| [PKG02](notes/PKG02.md) | [独立推理核验 G02](notes/PKG02-plan.md) | 完成 | 2026-12-29T06:46:04Z 至 2026-12-29T06:46:20Z | [日志](runs/PKG02/run.log) |
| [PKG03](notes/PKG03.md) | [独立推理核验 G03](notes/PKG03-plan.md) | 完成 | 2026-12-29T06:46:34Z 至 2026-12-29T06:46:49Z | [日志](runs/PKG03/run.log) |
| [PKG04](notes/PKG04.md) | [独立推理核验 G04](notes/PKG04-plan.md) | 完成 | 2026-12-29T06:47:02Z 至 2026-12-29T06:47:16Z | [日志](runs/PKG04/run.log) |
| [PKG05](notes/PKG05.md) | [独立推理核验 G05](notes/PKG05-plan.md) | 完成 | 2026-12-29T06:47:27Z 至 2026-12-29T06:47:41Z | [日志](runs/PKG05/run.log) |
| [PKG06](notes/PKG06.md) | [独立推理核验 G06](notes/PKG06-plan.md) | 完成 | 2026-12-29T06:47:50Z 至 2026-12-29T06:48:06Z | [日志](runs/PKG06/run.log) |
| [PKH01](notes/PKH01.md) | [独立推理核验 H01](notes/PKH01-plan.md) | 完成 | 2026-12-29T06:48:16Z 至 2026-12-29T06:48:35Z | [日志](runs/PKH01/run.log) |
| [PKH02](notes/PKH02.md) | [独立推理核验 H02](notes/PKH02-plan.md) | 完成 | 2026-12-29T06:48:49Z 至 2026-12-29T06:49:04Z | [日志](runs/PKH02/run.log) |
| [J01](notes/J01.md) | [重训原配套网络 world](notes/J01-plan.md) | 完成 | 2026-12-29T11:12:11Z 至 2026-12-29T11:12:47Z | [日志](runs/J01/run.log) |
| [J02](notes/J02.md) | [重训原配套网络 spatial](notes/J02-plan.md) | 完成 | 2026-12-29T11:13:07Z 至 2026-12-29T11:14:20Z | [日志](runs/J02/run.log) |
| [J03](notes/J03.md) | [重训原配套网络 latent](notes/J03-plan.md) | 完成 | 2026-12-29T11:14:47Z 至 2026-12-29T11:19:23Z | [日志](runs/J03/run.log) |
| [J04](notes/J04.md) | [重训原配套网络 gain](notes/J04-plan.md) | 完成 | 2026-12-29T11:19:40Z 至 2026-12-29T11:25:03Z | [日志](runs/J04/run.log) |
| [J05](notes/J05.md) | [重训原配套网络 split](notes/J05-plan.md) | 完成 | 2026-12-29T11:25:24Z 至 2026-12-29T11:30:21Z | [日志](runs/J05/run.log) |
| [J06](notes/J06.md) | [重训原配套网络 delta](notes/J06-plan.md) | 完成 | 2026-12-29T11:30:48Z 至 2026-12-29T11:37:14Z | [日志](runs/J06/run.log) |
| [SA01](notes/SA01.md) | [alternative TControl18](notes/SA01-plan.md) | 中断 1 | 2026-12-29T11:42:06Z 至 2026-12-29T11:44:48Z | [日志](runs/SA01/run.log) |
| [SA01R](notes/SA01R.md) | [导出 TControl18](notes/SA01R-plan.md) | 完成 | 2026-12-29T11:45:21Z 至 2026-12-29T11:45:38Z | [日志](runs/SA01R/run.log) |
| [SA02](notes/SA02.md) | [alternative TPair16](notes/SA02-plan.md) | 完成 | 2026-12-29T11:45:52Z 至 2026-12-29T11:49:02Z | [日志](runs/SA02/run.log) |
| [SA03](notes/SA03.md) | [alternative TLongZ](notes/SA03-plan.md) | 完成 | 2026-12-29T11:49:18Z 至 2026-12-29T11:54:38Z | [日志](runs/SA03/run.log) |
| [SA04](notes/SA04.md) | [alternative TPair32](notes/SA04-plan.md) | 完成 | 2026-12-29T11:54:54Z 至 2026-12-29T11:59:42Z | [日志](runs/SA04/run.log) |
| [SA05R](notes/SA05R.md) | [alternative Aone_Sharp](notes/SA05R-plan.md) | 完成 | 2026-12-29T15:41:53Z 至 2026-12-29T15:45:18Z | [日志](runs/SA05R/run.log) |
| [SA06](notes/SA06.md) | [alternative Aone_Feed](notes/SA06-plan.md) | 完成 | 2026-12-29T16:24:36Z 至 2026-12-29T16:28:43Z | [日志](runs/SA06/run.log) |
| [SA07](notes/SA07.md) | [alternative Aone_Unit](notes/SA07-plan.md) | 完成 | 2026-12-29T16:29:01Z 至 2026-12-29T16:33:41Z | [日志](runs/SA07/run.log) |
| [SA08](notes/SA08.md) | [alternative A5_gao](notes/SA08-plan.md) | 完成 | 2026-12-29T16:34:00Z 至 2026-12-29T16:50:55Z | [日志](runs/SA08/run.log) |
| [SA09](notes/SA09.md) | [cnn](notes/SA09-plan.md) | 完成 | 2026-12-29T16:51:22Z 至 2026-12-29T16:52:22Z | [日志](runs/SA09/run.log) |
| [SA10](notes/SA10.md) | [block](notes/SA10-plan.md) | 完成 | 2026-12-29T16:52:35Z 至 2026-12-29T16:52:44Z | [日志](runs/SA10/run.log) |
| [SA11](notes/SA11.md) | [fold](notes/SA11-plan.md) | 完成 | 2026-12-29T16:52:56Z 至 2026-12-29T16:53:08Z | [日志](runs/SA11/run.log) |
| [SA12](notes/SA12.md) | [rate](notes/SA12-plan.md) | 完成 | 2026-12-29T16:53:20Z 至 2026-12-29T16:54:29Z | [日志](runs/SA12/run.log) |
| [SA13](notes/SA13.md) | [run A](notes/SA13-plan.md) | 完成 | 2026-12-29T16:54:41Z 至 2026-12-29T16:57:17Z | [日志](runs/SA13/run.log) |
| [SA14](notes/SA14.md) | [run Blind](notes/SA14-plan.md) | 完成 | 2026-12-29T16:57:40Z 至 2026-12-29T17:00:17Z | [日志](runs/SA14/run.log) |
| [SA15](notes/SA15.md) | [run One](notes/SA15-plan.md) | 完成 | 2026-12-29T17:00:37Z 至 2026-12-29T17:03:46Z | [日志](runs/SA15/run.log) |
| [SA16](notes/SA16.md) | [run Three](notes/SA16-plan.md) | 完成 | 2026-12-29T17:04:10Z 至 2026-12-29T17:07:19Z | [日志](runs/SA16/run.log) |
| [SA17](notes/SA17.md) | [run Guided](notes/SA17-plan.md) | 完成 | 2026-12-29T17:07:39Z 至 2026-12-29T17:10:50Z | [日志](runs/SA17/run.log) |
| [SA18](notes/SA18.md) | [run Block](notes/SA18-plan.md) | 完成 | 2026-12-29T17:11:27Z 至 2026-12-29T17:14:34Z | [日志](runs/SA18/run.log) |
| [SA19](notes/SA19.md) | [run Center](notes/SA19-plan.md) | 完成 | 2026-12-29T17:15:09Z 至 2026-12-29T17:17:46Z | [日志](runs/SA19/run.log) |
| [SA20](notes/SA20.md) | [run Fold](notes/SA20-plan.md) | 完成 | 2026-12-29T17:18:17Z 至 2026-12-29T17:20:59Z | [日志](runs/SA20/run.log) |
| [SA21](notes/SA21.md) | [run Slim](notes/SA21-plan.md) | 完成 | 2026-12-29T17:21:31Z 至 2026-12-29T17:24:12Z | [日志](runs/SA21/run.log) |
| [SA22](notes/SA22.md) | [run Aligned](notes/SA22-plan.md) | 完成 | 2026-12-29T17:24:52Z 至 2026-12-29T17:28:02Z | [日志](runs/SA22/run.log) |
| [SA23](notes/SA23.md) | [run AlignedNet](notes/SA23-plan.md) | 完成 | 2026-12-29T17:28:34Z 至 2026-12-29T17:31:44Z | [日志](runs/SA23/run.log) |
| [SA24](notes/SA24.md) | [run BudgetBlock](notes/SA24-plan.md) | 完成 | 2026-12-29T17:32:11Z 至 2026-12-29T17:35:20Z | [日志](runs/SA24/run.log) |
| [SA25](notes/SA25.md) | [run BudgetCenter](notes/SA25-plan.md) | 完成 | 2026-12-29T17:35:52Z 至 2026-12-29T17:38:30Z | [日志](runs/SA25/run.log) |
| [SA26](notes/SA26.md) | [run BudgetFold](notes/SA26-plan.md) | 完成 | 2026-12-29T17:38:57Z 至 2026-12-29T17:41:35Z | [日志](runs/SA26/run.log) |

## 未写出结束记录的任务

仅保留启动记录和已知进度，不估计完成时间，不计入上面的结果。

* [Q02cut](notes/Q02cut.md) 于 2026-12-28T21:59:45Z 启动。[原计划](notes/Q02cut-plan.md) · [最后的日志](runs/Q02cut/run.log)
* [SA05](notes/SA05.md) 于 2026-12-29T11:59:59Z 启动。[原计划](notes/SA05-plan.md) · [最后的日志](runs/SA05/run.log)

## 逐项判断

### E00　固定零重建基线

64/64 张与原始 R4 稳定停点第 0 轮完全一致，包括 L 对应图、输出文件哈希、解码值哈希、修改数和 GT SSE。L 41.7070 dB、52182 B，E00 43.4254 dB、52016 B，提升 1.71836 dB，背景下降 0.02233 dB，8 张目标误差增加，没有文件超出 L。平均 203.76 ms，含基线，编码端 0 次图像重建。可作为后续共同对照。下一项核对历史 664 张的完整外部基线，防止开发集和测试口径混用。

### E01　历史测试基线核验


2026-12-28 17:15:16 UTC

664 张和历史 stable664 的 L 与输出逐图码流哈希、解码哈希、SSE、修改数都相同。实际 566874 B 对 568707 B，零重建，目标 +1.61869 dB，95% 配对区间 [+1.4395, +1.8087]，背景 −0.0265 dB。602 张改善、10 张持平、52 张恶化，9 次试编码过长、1 次预计质量不足，均回退原始 L。208.13 ms/图。锁定为历史测试参照。下一项只换策略打分器，检查是否能整段取消策略训练。

### E02　完全移除学习动作策略


2026-12-28 17:16:15 UTC

同一 R4 零重建条件，原手工规则 +1.50664 dB。相对 E00 −0.21172 [−0.4298, −0.0177]，逐张删除仍损失 0.169～0.245 dB，30 胜 34 负，已有策略能带来一定价值。规则并未省掉 GainProxy、Delta 和空间响应网络，200.45 vs 203.76 ms 的单次差别不足以认定加速。暂不主推完全删除动作学习。先做 Delta 在原策略和规则中的 2×2 检查，随后定位需要的训练阶段。

### E03　原动态学生移除 Delta


2026-12-28 17:17:20 UTC

原动态学生去掉 Delta 后 +1.43293 dB，较 E00 −0.28543 [−0.5646, −0.0088]。31 胜 1 平 32 负，按图等权 dB 差反而 +0.012。总体像素指标支持保留 Delta，普遍改善的说法没有依据。删除任一图仍损失至少 0.193。下一项检查这一现象是否依赖动作网络。

### E04　手工动作且无 Delta


2026-12-28 17:18:25 UTC

规则无 Delta 为 +1.57893 dB，较规则带 Delta +0.0723 [−0.0915, +0.2597]。四格中动作学习平均差 +0.033、Delta +0.107，区间都跨 0。二者的差中差 +0.3577 [+0.1362, +0.5799]。当前只能把原策略与 Delta 作为有效组合。去掉二者后较 E00 −0.1394，精度不足以确认可替换。E00 相对 E03 节省的 576.30 SSE 中，按 L 误差最高四分位贡献 +588.92，低两组反向。冻结这四格作最终 664 诊断。接下来从原逐步教师开始真正重训。

### T01　原逐步策略只做模仿的固定末轮


2026-12-28 17:20:07 UTC

在 583 张前缀缓存上重训原逐步网络，只做 18 轮模仿。18/18 个检查点哈希逐字节重现，缓存峰值仍在第 7 轮。末轮部署得 +1.68814 dB，较 E00 −0.0302 [−0.3706, +0.3472]，背景 −0.0114，8 张更差。较手工 +0.1815 [−0.1486, +0.5300]。单阶段是可信候选，尚无法确认保真，需重复种子及锁定确认。下一项用原顺序重训教师 GRPO，对照同一第 18 轮起点。

### T02　原逐步教师接过程 GRPO


2026-12-28 17:23:01 UTC

前 18 轮与 T01 完全相同，32 个训练检查点全与历史一致。额外 14 轮过程 GRPO 在缓存评分第 14 轮最高，零重建交付 +1.51953 dB，较 T01 −0.16861 [−0.5054,+0.1725]。不能确认这一步对零重建有利。下一项用同一 BC18 重置随机序列，随后做配对的随机初始化 GRPO，避免把有无模仿和前 18 轮耗掉的随机数混为一谈。

### T03　固定采样的逐步 GRPO，继承模仿


2026-12-28 17:25:26 UTC

单独重置随机状态的 GRPO 末轮 +1.53390 dB，较模仿末轮 −0.1542 [−0.6182, +0.3089]，与 T02 方向一致。686 次采样批、每批两次更新，采样记录 SHA256 以 fbfba455 开头。下一项从同一随机种子省掉 BC，核对采样记录一致。

### T04　固定采样的逐步 GRPO，从随机权重开始


2026-12-28 17:27:48 UTC

686 批的图片、候选规格和每批采样前 CUDA 随机状态与 T03 逐字节相同。从随机权重直接 GRPO 得 +1.36510 dB，低于预模仿起点 0.1688 [−0.4972,+0.1161]，低于 E00 0.3533，且较 T03 为 25 胜 1 平 38 负。单种子不足以下定论，成本与点估计都不支持将此作为首选。下两项重复评估最短的 18 轮模仿，预先固定种子 2718、3141，统一取末轮。

### T05　只模仿复验，种子 2718


2026-12-28 17:29:25 UTC

种子 2718 的模仿末轮权重与历史文件一致，交付 +1.65423，较 E00 −0.0641 [−0.3132,+0.1935]。第二个种子点估计仍接近，实际字节均合规，11 张较 L 恶化。继续预先计划的 3141 复验。

### T06　只模仿复验，种子 3141


2026-12-28 17:31:05 UTC

种子 3141 末轮哈希与历史一致，+1.49799 dB，4 次过长回退，11 张变差。三种子 +1.688 / +1.654 / +1.498，均值 +1.6135，种子标准差 0.1014。对固定 E00 平均差 −0.1049，配对图片区间 [−0.3621,+0.1700]。仅模仿值得保留为廉价对照，不能说训练链已经可以全部删除。下一项检查只从逐步网络提取块内动态读出。

### D01　教师权重和一阶斜率投影


2026-12-28 17:32:13 UTC

复现初始投影检查点逐字节一致。每块一次前向的初始学生 +1.43186 dB，相对逐步 T02 为 −0.0877 [−0.2829,+0.0881]，相对 E00 为 −0.2865。两者整图耗时 201.4 与 199.9 ms 接近，不能根据网络调用少了推断实际节省相同比例。下一项单加 12 轮蒸馏。

### D02　动态学生 12 轮蒸馏末轮


2026-12-28 17:33:38 UTC

初始权重与 D01 一致，12 轮每个检查点及分数都复现。末轮 +1.50856 dB，较 D01 +0.07670 [−0.1057,+0.2567]，较 E00 −0.2098。蒸馏单独增加的质量证据较弱。原开发评分选择了第 11 轮，下一项不再训练，只换到该轮，便于归因后续变化。

### D03　原蒸馏入选轮


2026-12-28 17:34:36 UTC

原第 11 轮交付 +1.56917 dB，比末轮高 0.06061 [−0.0790,+0.2027]，逐图 13 胜 38 平 13 负。这个差异来自检查点选择。以该权重继续重训线性 GRPO，先重建原入选文件，再看固定末轮。

### D04　从复现的蒸馏权重重走线性奖励 GRPO


2026-12-28 17:36:20 UTC

教师模仿 18 轮、教师过程 GRPO 14 轮、投影、蒸馏 12 轮、从第 11 轮接线性 GRPO 14 轮的全部 58 个训练轮权重和投影初值均复现。线性第 7 轮权重 b940b4f8… 与 E00 同一文件，64 个实际交付码流逐字节相同。入选轮比 D03 +0.14919 [−0.0359,+0.3421]，38 胜 2 平 24 负，能复现不代表每个阶段都值得保留。下一项换到第 14 轮。

### D05　线性 GRPO 固定末轮


2026-12-28 17:37:22 UTC

线性第 14 轮 +1.50725 dB，较选出的第 7 轮 −0.2111 [−0.3764,−0.0400]。较真实起点 D03 −0.0619，较蒸馏末轮 D02 −0.0013。之前看起来的 +0.1492 依赖选轮，不能归为训练满 14 轮的确定收益。下一项同一独立起点和种子训练对数奖励，固定相同末轮。

### D06　控制相同起点的对数奖励 GRPO 末轮


2026-12-28 17:39:10 UTC

同一蒸馏起点、647 张缓存哈希、种子、采样与 1036 次优化，除输出位置和 linear_mix 外参数全同。对数奖励固定第 14 轮 +1.50561，线性 +1.50725，差 −0.00164 [−0.1289,+0.1360]。两者都比 D03 低约 0.06。当前不能把历史优势归因于线性公式。冻结 D06 做最终确认。下一项按原来连续跑的随机流和择优规则复现旧对数权重，分开列出。

### D07　原连续训练对数 GRPO 分支复现


2026-12-28 17:41:24 UTC

原连续训练的对数分支也完全复现，投影及 26 个检查点全部一致。按缓存选第 2 轮，零重建交付 +1.41588。对比历史线性入选轮低 0.3025 [−0.4512,−0.1612]，与固定末轮同随机序列的 0.0016 差别很大。原始入选轮混有种子流、选轮和奖励三项差别。下一项评估同起点同随机流的对数第 7 轮，直接与原线性第 7 轮比。

### D08　对数奖励固定第 7 轮


2026-12-28 17:42:27 UTC

同起点同随机流，对数第 7 轮 +1.37977，低于线性 0.33859 [0.1595,0.5282]。第 14 轮仅差 0.00164。线性优势与轮次的交互 +0.3370 [0.1046,0.5811]。这说明在种子 1729 的较早位置确实能观察到奖励差异。第 7 轮源自线性择优，对线性有利。现在冻结第 7、14 轮，以另两个随机种子和 664 核验，不扩展轮次搜索。先开始无需训练教师的学生。

### U01　动态学生从零直接模仿解析规则


2026-12-28 17:43:49 UTC

无教师动态学生 300 次更新、6996 次图像曝光，+1.08157 dB，比固定规则直接执行还低 0.4251 [−0.9400,+0.0673]，比 E00 低 0.6368。8 张因过长回退，平均只改 12.91 次。排除当前训练量下直接模仿规则的做法。接下来保留精确相同的初始化、采样日程和学习率，只把标签换为 T02。

### U02　随机学生直接蒸馏已完成 GRPO 的教师


2026-12-28 17:45:13 UTC

初始参数哈希和每批顺序与 U01 一致。只换为 T02 提供决策标签，+1.44330 dB，相对 U01 +0.3617 [−0.1386,+0.8443]，39 胜 1 平 24 负，过长由 8 降至 3 张。但相对 E00 仍低 0.2751。下一项将标签换到未做 GRPO 的 T01，检验是否需要训练教师的强化学习阶段。

### U03　随机学生只蒸馏模仿教师


2026-12-28 17:46:43 UTC

初始化和 300 批完全相同，仅换成模仿教师给标签，+1.27566，较 U02 −0.1676 [−0.6182,+0.2532]。10 次过长回退。T01 自己部署为 +1.688，但未经继承的学生学完只有 +1.276。直接用哪个教师好和谁的输出更易被拟合应区分。下一项只继承 T02 的特征、动作和停止头，仍不拟合导数。

### U04　蒸馏前复制逐步教师权重，斜率为零


2026-12-28 17:48:10 UTC

只复制教师特征和两个打分头，未投影斜率。与 U02 逐批顺序相同，交付 +1.64969，增加 0.2064 [−0.0929,+0.4837]，仅 1 张过长回退。相对 E00 −0.0687，按图均值低 0.260。提示初始化比某些后续强化学习更可能有用，仍需要判断导数能否省略。

### U05　同条件加入导数投影


2026-12-28 17:49:41 UTC

导数投影将末轮训练动作一致率从 74.05% 提至 84.09%，但实际 +1.62893，较不投影 −0.0208 [−0.2193,+0.1781]，均值 dB 反向 +0.173。已验证初始共有参数完全相同，U05 投影权重等于 D01。只换训练随机流，U05 对 D02 高 0.1204。保留学习斜率，初始导数可列为删除候选，需复核。下一项同时把复制源和标签源换成 BC18，直接验证省略教师 GRPO 的短流程。

### U06　模仿教师复制给动态学生后蒸馏


2026-12-28 17:51:11 UTC

复制模仿教师 + 蒸馏为 +1.54962。相对 U03 增加 0.2740，较完整教师复制的 U04 低 0.1001。四格平均，继承 +0.2402 [−0.0235,+0.4998]，教师预先强化学习 +0.1339 [−0.1254,+0.4038]。两种教师上继承方向相同，但未能确认教师 GRPO 必需。下一项锁住 U04 的斜率为零，检查动态更新本身的贡献。

### U07　蒸馏时固定全部动态斜率为零


2026-12-28 17:52:34 UTC

U04 和 U07 的初始权重、300 个批次完全一致。训练全程冻结动作和停止动态斜率后，+1.64969 变成 −0.03944，下降 1.68913 [1.0778,2.3210]。54 张变差，10 张改善，平均仅完成 3.02 次修改，28 张交付 L，训练动作一致率从 74.05% 降至 12.03%。强烈支持保留动态读出。下一步在已训练好的完整 E00 上只关斜率，区分训练适配和运行时依赖。

### D09　部署时移除动态动作和停止斜率


2026-12-28 17:53:29 UTC

完整 E00 仅在推理关掉两类斜率，目标 −0.01772，较 E00 低 1.7361 [1.3773,2.1498]，56 张变差。平均计划决策 31.56 次，但 33 张预计质量不达标而回退，失效表现与 U07 的过早停止不同。下一项单独去掉动作斜率。

### D10　只关闭动作动态斜率


2026-12-28 17:54:22 UTC

仅关闭动作读出的动态项，保留停止读出的动态项，交付 −0.01273，较 E00 −1.7311 [−2.1399,−1.3743]。55 张更差，33 张因预测质量回退。损失与同时关闭两者很接近。下一项只关闭停止动态项。

### D11　只关闭停止动态斜率


2026-12-28 17:55:25 UTC

仅去掉停止动态斜率仍有 +1.66345，较 E00 −0.0549 [−0.1596,+0.0261]，25 张文件完全一致。四格平均，动作动态项 +1.7061 [1.3589,2.1020]，停止动态项仅 +0.0300 [−0.0126,+0.0851]。大头是更新每个动作的边际收益。保留停止头和前缀选择，未证明能删除 STOP。下项测试动态模型直接线性 GRPO，能否省掉所有动作预训练。

### U08　动态学生直接线性奖励 GRPO


2026-12-28 17:57:09 UTC

不使用任何教师、蒸馏或模仿，直接从随机初值做线性 GRPO 14 轮为 +1.55850 dB。仅训练 37.92 秒，复用离线响应表。比 E00 低 0.1599 [−0.3892,+0.0599]，尚未达到暂定门槛。与 D05 固定末轮接近，但随机流不同。下一项用同一新训练器和相同逐批调度，从 D03 继续 14 轮作严格配对。

### U09　完全相同的 GRPO 预算，继承原蒸馏起点


2026-12-28 17:59:01 UTC

继承 D03 同步做 1036 次 GRPO 更新为 +1.69812。518 批调度逐一相同，较随机起点 U08 +0.1396 [−0.1474,+0.4036]，40 胜 1 平 23 负。对同起点同种子但随机数消耗顺序不同的 D05，末轮差 +0.1909。训练随机流需要作为实验条件记录。接下来仅预先模仿解析规则，再用完全相同的 GRPO 测能否跳过上游教师。

### U10　只模仿解析规则后做线性 GRPO


2026-12-28 18:00:49 UTC

从 U01 的直接规则模仿继续 同预算 GRPO，最终 +1.53644。较 U08 从零训练 −0.0221 [−0.2467,+0.1943]，较 U09 −0.1617。增加 300 次预训练没有明显回报，暂时不建议保留这一路。下一项去掉整个学生蒸馏，直接从原教师投影初值进入 GRPO。

### U11　从投影初值直接进入 GRPO，跳过学生蒸馏


2026-12-28 18:03:46 UTC

跳过 12 轮蒸馏，只从投影权重进入相同的 1036 次 GRPO，降至 +1.493。相对 U09 少 0.205 dB，区间 [−0.446,+0.032]。对比从零训练也没有明显优势。下一步去掉投影保留权重拷贝，以区分投影和蒸馏的作用。

### U12　只继承教师共有权重后直接做 GRPO


2026-12-28 18:07:09 UTC

只复制共有权重，斜率从零开始，+1.655。比加投影的 U11 高 0.162，但逐图只有 27 胜 36 负，区间跨零。与 U04 的 300 次蒸馏仅差 0.005，多出的 736 次更新没有清楚收益。下一步把拷贝源换为纯模仿的 T01，检查教师强化学习成本。

### U13　只拷贝模仿教师再训练动态策略


2026-12-28 18:08:56 UTC

教师只做 BC 再拷贝，动态学生交付 +1.589。对比 T02 拷贝少 0.066，33 胜 31 负，区间跨零。比完全从零的 U08 高 0.030，低于直接使用教师 T01。不能证明前置教师 GRPO 是必选。随后在同一拷贝起点加回蒸馏。

### U14　零斜率拷贝后，蒸馏和 GRPO 都做


2026-12-28 18:10:44 UTC

同样拷贝 T02 并从零斜率出发，先蒸馏再强化为 +1.462，单蒸馏 +1.650，单强化 +1.655。前两项配对差 −0.188 [−0.474,+0.145]。两段叠加没有稳定的正收益，不能把各项的单独结果相加。换为投影初值复核交互。

### U15　投影初值后蒸馏和 GRPO


2026-12-28 18:12:37 UTC

同预算两段训练 +1.496。固定蒸馏，投影平均效应仅 +0.007 [−0.127,+0.140]，增加后段 GRPO 平均 −0.161 [−0.353,+0.060]。固定 GRPO，增加中段蒸馏平均 −0.095 [−0.248,+0.094]。两项均不足以证明必需。后续比较总更新数固定时的简单学习路线。

### U16　无教师直接模仿规则，与单阶段 GRPO 同更新数


2026-12-28 18:14:36 UTC

同 1,036 次优化和完全相同初值，规则直接模仿从短训的 +1.082 提高至 +1.419，仍比直接 GRPO 低 0.139 [−0.485,+0.194]，比直接执行规则 E04 低 0.159。28 遍模仿耗时 47.8 秒，14 遍 GRPO 37.9 秒。暂不保留用学生逼近手工打分的训练。下一项只将标签改为 T02。

### U17　同更新预算的逐步教师蒸馏


2026-12-28 18:16:40 UTC

从零蒸馏 T02，学生 1,036 步 +1.621，相对 U16 多 0.201 [−0.188,+0.605]，相对 U08 多 0.062 [−0.244,+0.346]。教师另需 2,038 次更新，动作训练合计 164 秒，而 U08 38 秒，且本组 5 次试编码超长回退。没有足够收益支持这条长训练路线。下一步按登记复核直接 GRPO 的种子稳定性。

### U18　种子 2718


2026-12-28 18:18:23 UTC

2718 直接做 GRPO 为 +1.574，较 1729 多 0.016，较同种子逐步模仿 T05 少 0.080。两次训练都在 +1.56 附近。按原登记完成最后一个 3141 种子后汇总，避免选种子。

### U19　种子 3141


2026-12-28 18:20:17 UTC

无教师直接 GRPO 3141 得 +1.685。1729、2718、3141 按先验全部纳入，平均 +1.606、训练种子标准差 0.069；逐步纯模仿均值 +1.613、标准差 0.101。直接强化相对纯模仿平均 −0.008 [−0.280,+0.245]，相对 E04 规则仅多 0.027 [−0.230,+0.261]。不选 3141 作为唯一代表，冻结三种子整体对照。接下来复核奖励与选轮。

### V01　2718 线性第 7 轮


2026-12-28 18:22:05 UTC

换 2718，线性奖励第 7 轮 +1.565，相比共同起点 D03 仅 −0.004 [−0.189,+0.194]。原种子第 7 轮的高点未重现。下一项保持全部条件改对数。

### V02　2718 对数第 7 轮


2026-12-28 18:23:47 UTC

核验 647 份输入与起点相同。对数奖励 +1.544，较线性低 0.021 [−0.133,+0.083]。该种子没有复现 1729 第 7 轮的 0.338 差距。接着固定末轮看两种奖励方向是否一致。

### V03　V01 第 14 轮


2026-12-28 18:24:46 UTC

线性第 14 轮 +1.597，比第 7 轮高 0.031 [−0.127,+0.189]。1729 的提前停止优势没有复现。按登记独立编码对数末轮。

### V04　V02 第 14 轮


2026-12-28 18:25:44 UTC

2718 对数末轮 +1.555，较线性少 0.042 [−0.287,+0.178]。在两轮次等权比较，线性平均多 0.032 [−0.112,+0.185]，早停平均低 0.021。两种奖励都没有给出可确信的增量。继续最后一对种子。

### V05　3141 线性第 7 轮


2026-12-28 18:27:31 UTC

线性奖励第 7 轮三个种子为 +1.718、+1.565、+1.529。后两者均没有超过初始 D03 的 +1.569。原第 7 轮好看的结果不能视为固定优化增益。换对数复核。

### V06　3141 对数第 7 轮


2026-12-28 18:29:17 UTC

3141 对数第 7 轮 +1.500，线性高 0.029，图像区间 [−0.282,+0.319]。两组独立于原选轮的种子，线性只高 0.021 和 0.029。检查末轮后合并三组。

### V07　V05 第 14 轮


2026-12-28 18:30:15 UTC

3141 线性末轮 +1.673，较第 7 轮高 0.144 [−0.012,+0.306]，27 胜、12 平、25 负。1729 提前 7 轮更好，另两个种子均以末轮更好。不建议固定第 7 轮。下一项为最后一个对数末轮。

### V08　V06 第 14 轮


2026-12-28 18:31:14 UTC

3141 对数末轮 +1.560。固定 D03 起点，线性相对对数三个种子第 7 轮平均 +0.130 [−0.015,+0.278]、第 14 轮 +0.052 [−0.069,+0.163]，各次同向但幅度不稳。线性延长到末轮的均值变化 −0.012，三个种子 −0.211、+0.031、+0.144。若保留 GRPO 可沿用线性，不能把 1.7 归给它或固定在第 7 轮。接下来用共同末轮对齐整个流程。

### M01　2718 教师末轮


2026-12-28 18:34:10 UTC

2718 重新训练的 18 轮 BC 每轮权重都与 T05 一致。随后教师 GRPO 末轮 +1.580，较 T05 −0.075 [−0.322,+0.149]，逐图却有 37 胜 27 负。像素汇总与逐图胜率有差别。完整检验继续把教师末轮传给学生，暂不据此剪掉后续。

### M02　2718 投影和蒸馏末轮


2026-12-28 18:35:35 UTC

同种子 2718 的教师末轮传给动态学生，投影和 12 轮蒸馏后 +1.469，低于教师 0.111 [−0.261,+0.030]。相同阶段的 1729 是 +1.629。两组排序不同，继续以统一后段对照直接训练。

### M03　2718 末段 GRPO


2026-12-28 18:37:19 UTC

最后一段让蒸馏后 +1.469 回升到 +1.649，但完整流程和最初的单阶段 T05（+1.654）相差 −0.005。对比直接 GRPO 多 +0.075 [−0.246,+0.395]，训练 171.6 对 40.5 秒，后段 518 批顺序、起点来源和计数均已核验。冻结 M03，继续 3141 全流程。

### M04　3141 教师末轮


2026-12-28 18:40:11 UTC

确认 18 个相同模仿权重。3141 的教师 GRPO 后 +1.632，比同种子 BC 高 0.134 [−0.227,+0.520]。这是三次里首次看到正增量，说明不能解释为教师训练必然有害。按同一标准传递末轮。

### M05　3141 投影和蒸馏末轮


2026-12-28 18:41:36 UTC

3141 投影及蒸馏固定末轮 +1.497，较教师末轮低 0.135 [−0.271,−0.017]。三组中两组由逐步教师改为分块动态学生后降低。此次改变含动作参数化及训练过程，不能全归因于蒸馏损失。最后按登记进行同条件后段。

### M06　3141 末段 GRPO


2026-12-28 18:43:28 UTC

三个种子均确认 18 轮模仿前缀和学生训练的 518 批采样安排。完整流程取末轮的三组平均 +1.535，单阶段模仿 +1.613、直接学生 GRPO +1.606。完整流程三次均未高于单模仿，平均差 −0.078 [−0.348,+0.165]；末段对蒸馏的增量仅 +0.003 [−0.161,+0.159]。未证明短路线更优，现有证据不足以支持额外阶段。冻结 M06，最后补相同更新步数对照。

### M07　全流程等更新预算，全部用于无教师 GRPO


2026-12-28 18:46:40 UTC

固定 3,374 次优化全做直接 GRPO，前 1,036 次与 U08 的全部检查点相同。+1.700，较短训多 0.141 [−0.037,+0.332]，较相同总步数 U15 高 0.204，较 E00 少 0.019 [−0.238,+0.194]。动作训练 109.3 秒，无教师、无投影、无蒸馏。首次达到开发集 1.7 的单阶段值得独立复核，新增且仅新增同预算的 2718、3141，不改变学习率或选轮。最终锁定三者，不选最高。

### M08　种子 2718


2026-12-28 18:49:51 UTC

第二次提到 3,374 步得到 +1.457，较 U18 的 +1.574 低 0.117 [−0.343,+0.111]，比同预算全流程低 0.192。14 轮前缀检查均通过。首个种子 +1.700 不能脱离本结果宣传。继续最后一个种子，结束后不加轮次。

### M09　种子 3141


2026-12-28 18:53:07 UTC

三个长训种子 +1.700、+1.457、+1.524，均值 +1.560，种子间标准差 0.125。相对 1,036 步短训平均 −0.045 [−0.176,+0.087]，相对全流程平均 +0.025 [−0.118,+0.164]。三者均核对短训前缀。把预算从 1,036 扩到 3,374 未见稳定获益，优先短训练。M07 只用于核对新脚本的实现等价，不据此选择该种子。

### K01　仅用训练 583 图重建单动作响应库


2026-12-28 19:03:06 UTC

仅重新收集前 583 张训练图，所有训练响应与上下文共 1,166 个文件都和原表逐字节相同。实际测量循环 569.57 秒。无需先创建教师、训练教师或读取开发集目标，但依赖冻结的响应模板、校准模型和离线合成。下一项只用这份表和精简程序训练学生，比较 46 个快照及最终 64 个码流。

### K02　精简脚本重现无教师直接训练


2026-12-28 19:06:15 UTC

精简无教师实现完整复现 U08 的第 1,036 次更新（37.37 秒）、M07 的第 3,374 次更新（113.91 秒），46 个快照哈希全部一致。末轮 +1.69983 dB，64 个码流和亮度逐个相同。效果高的这个单种子用来验证实现，不代表继续训练有普遍收益。保留短训方案作为待确认选项，下一项复查静态版本。

### S01　历史静态学生重新蒸馏 12 轮


2026-12-28 19:07:32 UTC

原静态蒸馏初值和 12 个检查点全部复现。按原代理规则选第 3 轮，目标仅 +0.02280，36 张交付了 L。较动态末轮 D02 −1.486，较同为入选轮的 D03 −1.546 [−2.058,−1.026]。这一失败在不同静态训练复现，接着检查 14 轮强化能否补救。

### S02　静态蒸馏学生追加 14 轮线性 GRPO


2026-12-28 19:09:14 UTC

14 个 GRPO 权重全部复现。静态版选第 13 轮 +0.63267，较 S01 提高 +0.610 [0.244,0.988]，说明强化训练能部分补救。对比同样按旧规则选轮的 E00 仍差 1.086 [0.778,1.448]，对比 D05 末轮也差 0.875。静态策略排除。下面锁定 E00 的动作和残差模型，只换块数和总步数。

### I01　同初始预测和 Delta 的单块 S24


2026-12-28 19:10:06 UTC

1×24 为 +1.09312，较 E00 −0.625 [−0.881,−0.349]，平均 137.0 ms。完整预测和动态策略前向各一次，Delta 平均 0.984 次。平均只执行 10.06 次决策，最终留下 8.56 次修改。下一项保留单块，把上限调至 32。

### I02　单块 32 步


2026-12-28 19:10:58 UTC

1×32 得 +1.19035，较 1×24 多 +0.097 [−0.003,+0.331]，59/64 文件完全相同，去掉单张影响最大的样本差值可变为 −0.0004。平均决策只增加 0.09 次。上限从 24 拉至 32 不能解释较 E00 少的 0.528 dB。下一项固定 32 步分两块。

### I03　两块 R2 同 32 步


2026-12-28 19:11:52 UTC

R2 的 64 个输出与旧的同起始预测版本完全相同。2×16 为 +1.45763，较 1×32 +0.267 [0.071,0.441]。平均保留 15.59 次，比单块多 6.73 次。R4 又高 0.261 [0.086,0.423]。R2 是有时间限制时的备选。下一项交叉核对 24 步预算分成 4 块。

### I04　四块共 24 步


2026-12-28 19:12:52 UTC

4×6 得 +1.53016，较 1×24 +0.437 [0.198,0.655]。四项配对平均，从一块变四块 +0.483 [0.261,0.665]，从最多 24 到 32 步 +0.143 [0.024,0.291]。分块差异含重新生成候选、刷新误差、再次调用策略和停止规则。比 4×8 平均并未节省时间，仍保留 4×8。下一项在单块 S24 上关掉 Delta。

### I05　单块 S24 不调用 Delta


2026-12-28 19:13:43 UTC

单块关闭 Delta 后 +1.09212，复现旧 S24 标定版本的全部文件。相对打开仅 −0.0010，63 个文件相同，另一张由回退变为提交且目标变差。单块可以省掉 Delta。转到有中途反馈的两块。

### I06　两块 R2 不调用 Delta


2026-12-28 19:14:41 UTC

2×16 去掉 Delta 为 +1.52332，较有 Delta 的 R2 高 0.066 [−0.142,+0.255]，64 张全部提交修改。对比 E00 仍少 0.195 [−0.478,+0.055]。没有足够证据判断前者更好，可以作为少一网络的低时延候选纳入确认。补齐同 32 步的单块无 Delta。

### I07　单块 32 步不调用 Delta


2026-12-28 19:15:33 UTC

1×32 无 Delta +1.18933，与打开 Delta 仍有 63/64 文件相同。2×16 无 Delta 较它高 0.334 [0.095,0.565]，说明即使没有神经变化估计，分块和重新决策也有贡献。继续补最后一格 4×6。

### I08　四块共 24 步不调用 Delta


2026-12-28 19:16:34 UTC

4×6 无 Delta +1.38569，较 I04 −0.144 [−0.416,+0.106]。合并两个预算，无 Delta 时从一到四块仍有 +0.269 [0.022,0.519]。同 32 步下，增加分块带来的收益在有 Delta 时高 0.284 [0.007,0.564]。保留重新决策，Delta 则根据块数和动作策略选择。下一组在 E00 上检查候选响应的空间校准。

### W01　保留原权重，关闭空间逐点分支


2026-12-28 19:17:33 UTC

只关原空间校准的逐点分支后 +1.60446，较完整少 0.114 [−0.361,+0.127]，21 胜 1 平 42 负。这里仍生成原特征，时间不能代表完全裁剪。去掉分支的证据不足。下一项替换为单独训练的通道网络。

### W02　独立训练的通道校准


2026-12-28 19:18:29 UTC

独立通道校准 +1.61274，比 W01 高 0.008 [−0.217,+0.221]，逐图 32 胜 1 平 31 负。和 E00 比较少 0.106，21 胜 1 平 42 负。单独训练这个通道模型没有明确好处。继续移除响应学习，保留原脉冲模板。

### W03　改成固定模板响应


2026-12-28 19:19:28 UTC

完全关闭学习的响应校准为 +1.47844，较 E00 少 0.240 [0.016,0.465]。换成固定响应的代价超过暂定界线，背景下降也从 0.022 增至 0.032 dB。原策略先保留空间响应，继续检查这种依赖是否也存在于更简单的 E04 手工规则。

### W04　手工规则去掉空间逐点分支


2026-12-28 19:20:24 UTC

手工打分并去掉逐点校准降到 +0.75386，较 E04 少 0.825 [0.568,1.074]，49 张变差。E04 高增益受益于已学习的候选响应和残差估计，不能称为整个系统都免训练。再检查全部固定响应。

### W05　手工规则和固定模板响应


2026-12-28 19:21:22 UTC

规则和完全固定的响应公式 +1.12113，比仅删逐点分支 W04 好 +0.367 [0.020,0.740]，但较 E04 仍低 0.458 [0.162,0.758]。不可推断校准分支可以和动作网络一起移除。补足两个严格同条件对照，以区分 Delta 和动作学习的作用。

### W06　关闭 Delta 的动态学生再关逐点分支


2026-12-28 19:22:19 UTC

同时去掉 Delta 和逐点分支的动态学生 +1.10484。相对 E03 的逐点分支代价 0.328 [0.040,0.654]，相对 W01 的 Delta 代价 0.500 [0.201,0.794]。动作网络相对 W04 能补回 0.351 [0.034,0.703]。下一项保留 Delta 配合手工规则，补完三因素的最后一格。

### W07　手工打分保留 Delta 再关逐点分支


2026-12-28 19:23:19 UTC

手工规则加 Delta、不做逐点校准为 +1.30661。八格平均效应为逐点校准 +0.367 [0.196,0.549]、动作学习 +0.179 [0.005,0.364]、Delta +0.316 [0.080,0.562]。逐点校准与后两者有负交互，三重交互 +0.411 [0.036,0.830]。不能把三个平均值相加解释 1.718。尤其要避免 E04 再砍校准。下面只用真实观测诊断误差来自哪里。

### O01　起点真实重建，后续用 Delta


2026-12-28 19:24:20 UTC

初始位真实合成一次，后续沿用 Delta，+3.43033，较 E00 高 1.712 [1.375,2.060]，58 胜 6 负。64 个文件和旧记录逐张相同。由此初始残差值得优先处理，但真实合成只作诊断，不混入零次推理。下一项去掉 Delta。

### O02　起点真实重建，只用模板递推


2026-12-28 19:25:19 UTC

真实起点但仅模板递推 +3.24038，较相同无 Delta 的 E03 高 1.807 [1.430,2.169]。这复核了起点影响，与有无 Delta 无关。固定起点后，Delta 增加 0.190 [−0.026,0.405]，64 张上证据偏弱。继续只在第二块后测量一次。

### O03　起点和第二块后各实测一次


2026-12-28 19:26:22 UTC

起点和第二块后重建为 +4.20569，较只在起点测量的 O02 提高 +0.965 [0.610,1.353]，51 胜 3 平 10 负。平均 1.984 次重建，因为有提前停的图片。旧记录全部复现。起点很重要，但修正中途状态也有收益。继续测量第一、三块后的组合。

### O04　起点和第一、第三块后实测


2026-12-28 19:27:26 UTC

起点及第 1、3 块后重建 +4.19661，较只在第 2 块后增加测量 −0.009 [−0.387,+0.370]。均值接近，逐图只有 1 个文件相同，不能视作同一方案。平均合成 2.91 次，增加次数未见收益。对照全程实测。

### O05　原 R4 全程实测


2026-12-28 19:28:30 UTC

按旧入口实测全程平均重建 4.78 次，交付 +4.16140。比 O03 两次少 0.044 [−0.583,+0.399]，差异不确定。平均编码耗时 295.1 ms，前者两次为 246.4 ms。文件均复现。继续只在 O01 上给最终候选加一次真实质量校验。

### O06　起点和终点实测，中间沿用 Delta


2026-12-28 19:29:30 UTC

终点真实质量检查覆盖 64 张，但 64 个文件均未改变。编码均值从 219.4 ms 增至 241.8 ms。四张 GT 比 L 差的图仍被接纳，因为检查只能使用预测区。当前协议不优先做终检。下一项把唯一一次测量推迟到第二块后。

### O07　唯一一次实测放在第二块后


2026-12-28 19:30:30 UTC

唯一一次重建延迟至第二块后为 +3.14239，仍比 E00 高 1.424，但比起点即实测低 0.288 [−0.550,+0.011]。两次方案 O03 又高 1.063。延迟版均值未见额外好处且起始两块仍可能做错，单次优先选初始。下面固定初始实测，改变额外实测时机。

### O08　起点和第一块后实测


2026-12-28 19:31:31 UTC

起点与第一块后实测 +3.92542，较仅起点多 0.685 [0.329,1.058]。比第二块后少 0.280 [−0.663,+0.070]，仅有 20 张更好，时机偏早可能限制后半段校正。再试第三块后。

### O09　起点和第三块后实测


2026-12-28 19:32:32 UTC

起点及第三块后 +3.99389，较只测起点高 0.754 [0.465,1.088]。三种位置的点估计顺序为第 2 块、第 3 块、第 1 块，差值区间都跨零。首选中点作为诊断位置，不据此声称精确时机最优。下一步测每个中间块，不加终检。

### O10　每个中间块后实测，无终检


2026-12-28 19:33:38 UTC

起点和 3 个中间块后实测，不测最后一块，+4.28384。相比 O03 的 +0.078 [−0.386,+0.480] 不确定。与 O05 的 64 张决策、计划动作数一致，去掉最后一次实测最终改变了 6 个码流，其中 5 张更好。按检测区域重新选择最后候选并不保证真实目标提高。再看第一和第二块后测量。

### O11　起点及第一、二块后实测


2026-12-28 19:34:43 UTC

固定 4×8，实测起点和前两个块后得 +4.16127，较 O04 −0.035 [−0.441,+0.333]。历史 R4_roi_three_blocks 对照只有 11 张相同。检查清单发现原项目额外指定了 8+16+8，之前按名称将它读成 4×8 内三个测量点，漏看了 periods。这一项保留为同分块对照。立即按真正的历史分块复做并逐文件核对。

### O11B　补齐旧三块配置 8+16+8


2026-12-28 19:35:46 UTC

按真正的 8+16+8 分块复现，64/64 个文件、亮度和目标误差相同，+4.14000，63 张提升 1 张超长回退。较基本相同测量位置的 O04 差 −0.057 [−0.434,+0.300]。均值相近掩盖了 O11 的 53 个文件差异，后续继续按文件和配置核对。下一个组合保留 Delta 并进行中点测量。

### O12　保留 Delta，在真实起点上增加中点测量


2026-12-28 19:36:48 UTC

已有 Delta 再测量一次中点为 +3.69643，较 O01 +0.266 [−0.441,+0.927]。没有 Delta 时这一步为 +0.965，两者差中差 −0.699 [−1.318,−0.126]。它们有部分替代关系，不能按加法预期收益。接下来移除跨块历史选点，只留最终候选。

### O13　真实起点，只选最后一个块候选


2026-12-28 19:37:48 UTC

仅真实起点、强制使用最后一个可用块候选 +3.31810，较原跨块选点多 0.078 [−0.0003,+0.205]。64 张决策数、提议动作数和观测次数均一致，8 张更换最终提交，其中 6 张变好。下一项按同一选择规则加第二块后实测。

### O14　真实起点和第二块后实测，只用最后候选


2026-12-28 19:38:50 UTC

两边均只能用最后一个可用块候选时，增加中点测量从 +3.31810 到 +4.11315，提高 0.795 [0.382,1.218]。允许跨块历史选点时为 +0.965，交互 +0.170 [0.009,0.436]。中点收益大部分不依赖历史选点，路径和后续估计均起作用，块内前缀和质量回退仍在。下面对照 S24 的初始实测入口。

### O15　S24 单次起点实测


2026-12-28 19:39:47 UTC

S24 只测起点 +3.15604，较同动作且初始标定预测的 I05 多 2.064 [1.622,2.513]，58 张变好。对照 R4 同样无 Delta 且只测起点的 O02，相差 −0.084 [−0.438,+0.284]，平均编码约少 57 ms。检查单块终检。

### O16　S24 原实测和终检


2026-12-28 19:40:45 UTC

S24 加终检仍为 +3.15604。相同动作计数，64 个文件与 O15 全部相同，平均增加 20.76 ms。去掉终检在此开发集上不损失。继续 R2 起点实测。

### O17　R2 只测起点


2026-12-28 19:41:42 UTC

R2 只测起点 +3.18286，较 I06 提高 1.660 [1.204,2.131]。对无 Delta 且同样只测起点，S24 +3.156、R2 +3.183、R4 +3.240，三者差值不明确。分块对初始预测有误时可能更重要。补测 R2 中点。

### O18　R2 真实起点和第一块后实测


2026-12-28 19:42:38 UTC

R2 额外实测中点后 +3.91717，较起点单次 +0.734 [0.119,1.289]，平均保留动作 18.42 对比 18.48，改善不依赖增加修改数量。与相同两次实测上限的 R4 O03 相比少 0.289 [−0.813,+0.105]，速度快约 52 ms。下一项原 R2 终检。

### O19　R2 原三次实测


2026-12-28 19:43:36 UTC

R2 从起点和中点再加终检得 +3.97106，较 O18 多 0.054 [−0.002,0.177]。60 个文件相同，3 张更好，1 张变差。这里增益小且不确定，终检优先级低。实测诊断结束，下一组恢复零次重建，核对残差网络的调用次数。

### F01　4 块 delta


2026-12-28 19:44:34 UTC

带额外计数的运行器与 E00 的 64 个文件完全相同，平均增益 +1.71836。实际每图完整初始预测 1.00 次、Delta 3.78 次、动作网络 3.91 次，最大分别为 1、4、4，编码端图像合成零次。平均最终 19.12 次修改。先只关方差项，给整网重算建立公平的对照。

### F02　4 块 mean


2026-12-28 19:45:32 UTC

关掉 Delta 的预测方差，+1.68352，较 F01 −0.035 [−0.102,+0.023]，52 个文件相同。实际提议计数相同，最终平均多留下 1.59 次修改，收益没有相应提高。保留为无方差的公平对照。下一项全网评估当前 q 及其真实熵上下文。

### F03　4 块 full


2026-12-28 19:46:32 UTC

4×8 逐块整网重新预测为 +1.46296，平均 4.80 次完整前向（含起点），对相同无方差的 F02 差 −0.221 [−0.478,+0.026]，较原版差 −0.255 [−0.527,+0.011]。没有展示出替代 Delta 的收益。逐图等权和合并像素方向不同，以登记主指标为准。下一项设为每步都重新推理，先以 Delta 为对照。

### F04　32 块 delta


2026-12-28 19:47:07 UTC

原发布配置仅允许 1 至 8 个块，构造 32 块配置时就被校验拦住，未进入评分。保留失败日志。为测试用户的每步刷新设想，在单独实验脚本中沿用原 R4 通过校验的全部参数，只把分块设为 32，不改发布代码或总动作预算。

### F04R　32 块 delta


2026-12-28 19:48:25 UTC

逐步刷新 Delta，平均动作网络 16.97 次，Delta 16.17 次，最大各 32 次。增益 +1.54070，较同样用 Delta 的 4 块版低 0.178 [−0.377,+0.011]，耗时由 204.5 升至 504.7 ms。逐步决策并不保证多做有效修改。下一项完整重算。

### F05　32 块 full


2026-12-28 19:49:48 UTC

每步都用完整 GainProxy，平均预测 17.75 次，上限 33，平均决策 17.52 次，+1.44597，569.3 ms。较相同剩余一步设置的 Delta 差 −0.095 [−0.363,+0.175]，对 4×8 整网 F03 少 0.017，耗时多 359 ms。需要排除剩余一步限制的影响，按预登记只再做一对 8 步时域诊断。

### F06　32 块 delta


2026-12-28 19:51:23 UTC

使用最多 8 步的特征和合法性，但每步都重新决策。Delta 版平均决策 24.78 次，保留 19.64 次，较单步限制 F04R 多 5.52 次保留动作，却仅提高 0.042 [−0.173,+0.266]，仍比同样使用 Delta 的 4×8 少 0.136，耗时增加 544 ms。下一项同设定完整预测。

### F07　32 块 full


2026-12-28 19:53:00 UTC

完整逐步预测加 8 步时域版本为 +1.61565，完整预测 24.66 次，决策 24.36 次，保留 21.81 次修改。比相同设定的 Delta 高 0.033 [−0.187,+0.253]，比 E00 低 0.103 [−0.362,+0.176]。编码 758 ms 对 204 ms，13 张变差对 8 张。不继续投入每步整网重算。转到初始误差模型，先核对同一个 Gain 的标定影响。

### P01　reduced-1228tex/gain/proxy.pt


2026-12-28 19:54:03 UTC

两份 Gain 检查点 35 个张量完全一致，唯一的额外字段是 0.927127 倍。去掉该系数，开发集从 +1.71836 降到 +1.52655，差 −0.192 [−0.382,+0.014]，60 个文件改变。该系数曾用开发数据标定，本组不能证明泛化收益。冻结未校准版本，最终与原版本在同 664 图复核。

### P02　reduced-1228tex/latent/proxy.pt


2026-12-28 19:55:01 UTC

旧版 Latent +1.58876，较未标定 Gain +0.062 [−0.223,+0.317]，原 64 个码流一致。仅由这两组不能支持增加网络复杂度。后面的同预算重训还需剥离初始化和训练步骤。下一项接入冻结的 Split。

### P03　reduced-1228tex/split/proxy.pt


2026-12-28 19:55:59 UTC

旧 Split 接入冻结 R4 为 +1.47753，64/64 复现。较 Latent −0.111 [−0.346,+0.125]，较未校准 Gain −0.049 [−0.282,+0.148]。与标定 Gain 约差 0.241，但原有步数、视图、初始化和标定都不同，不能据此否定 Split 结构。下一项同一执行器测纹理版。

### P04　reduced-1228tex/tex/proxy.pt


2026-12-28 19:56:54 UTC

旧纹理版 +1.37798，较 E00 少 0.340 [0.081,0.670]，较 Latent 少 0.211，差异不够稳定。当前没有理由换入这套现成权重。继续更早的卷积预测。

### P05　reduced-1228a/proxy/proxy.pt


2026-12-28 19:57:52 UTC

初版预测器 +1.43879，较标定 Gain 差 0.280。原历史 64 张中 63 个文件相同，差异约 0.000001 dB。设置比较只差 stable_ties。依照逐文件核验要求，单独再跑原来的浮点平局规则。

### P05B　reduced-1228a/proxy/proxy.pt


2026-12-28 19:58:51 UTC

只去掉平局容差后 64 个码流与旧记录全部相同。001117.png 最终保留 7 个修改，真实目标 SSE 从 4.658478 变回 4.657356，整体 dB 几乎不变。统一对照仍保留稳定平局，以 P05 为主。继续 Bands。

### P06　reduced-1228a/bands2/proxy.pt


2026-12-28 19:59:47 UTC

Bands +1.35743，较初版预测少 0.081 [−0.380,+0.235]，较 E00 少 0.361 [−0.613,−0.132]，时间接近。现成权重不选。继续最简单的拟合投影。

### P07　reduced-1228a/linear/linear.pt


2026-12-28 20:00:47 UTC

线性拟合投影 +0.70550，比 E00 低 1.013 [0.666,1.432]，25 张目标退化。即使仍有动作、空间和 Delta 网络也不能修好初始误差，排除作为默认估计器。接着测完全不拟合的 q−y。

### P08　直接把 q−y 用脉冲模板投影到图像


2026-12-28 20:01:46 UTC

原始 q−y 的模板投影为 +0.84423，较 P07 高 0.139 [−0.286,+0.555]，较 E00 少 0.874 [0.517,1.329]，20 张目标退化。即便无学习起点仍取得一部分增益，但直接删初始预测的损失太大。继续核对 R4 旧平局规则。

### P09　原 R4 的浮点平局规则


2026-12-28 20:02:46 UTC

稳定平局处理在当前标定 Gain 的 64 张 R4 上未改变任何文件，完全复现原版。结合 P05 和 P05B，不能把一致推广到其他预测器。下一项复查原始 S24 零重建配置。

### P10　原 S24 零重建发布配置


2026-12-28 20:03:39 UTC

原 S24 +1.29271，平均 136.0 ms，64/64 复现。比统一标定 Gain 下的 S24 多 0.201 [−0.180,+0.524]。同一估计器在 R4 上排在前面不等于放到单块仍占优。继续原 R2 的 Split。

### P11　原 R2 零重建发布配置


2026-12-28 20:04:38 UTC

原 R2 的 Split +1.56544，平均 168.1 ms，64/64 全部相同。比同一 R2 的 Gain +0.108 [−0.215,+0.392]，比 R4 加 Split 高 0.088 [−0.086,+0.275]。交互不应被当成某一权重在所有方案上占优。补齐 S24 和 R2 的 4 个剩余起点。

### P12　S24 使用 Latent


2026-12-28 20:05:31 UTC

S24 的 Latent +1.19804，较首版 Proxy 差 0.095 [−0.316,+0.128]，有 11 张比 L 差。历史 64 张相同。在单块上没有看到替换的理由。下一项同一 S24 配 Split。

### P13　S24 使用 Split


2026-12-28 20:06:25 UTC

S24 的 Split +1.26854，较 Latent 高 0.070 [−0.074,+0.223]，与首版 Proxy 仅差 −0.024，64 个历史输出相同。单块下没有稳定领先。余下两个 R2 预测组合逐一复做。

### P14　R2 使用首版 Proxy


2026-12-28 20:07:20 UTC

R2 的第一版 Proxy +1.49231，较 Split −0.073 [−0.376,+0.224]，6 张较 L 差，全部旧数据逐图相同。这两套冻结预测器在两块时难分高下。继续 R2 的 Latent。

### P15　R2 使用 Latent


2026-12-28 20:08:19 UTC

R2 的 Latent +1.40298，较 R2 的 Split 少 0.162 [0.025,0.295]。26 个旧 ROI 设置的 1,664 个交付文件及亮度和误差逐个复现。四项采用稳定平局，其余完全相同。R4 相对 R2 的优势在标定 Gain 与 Split 之间差 0.349 [0.131,0.571]，匹配比预期重要。冻结预测器比较结束，开始同条件训练。

### G01　同条件重训 Gain，继承 Latent


2026-12-28 20:14:34 UTC

相同 583×10 视图、6,400 步的 Gain 未做额外标量校准，真实文件 +1.6982 dB，较 E00 −0.0202 [−0.3775,+0.2560]。检测区 MSE 比值从 0.455 到 0.474，说明预测误差与最终目标增益不能直接互换。相对旧未校准 Gain 的 +0.172 仍跨零，不能归因为减少步数。下一项只比较共享 Latent 起点的 Split 冻结方案，暂不开辅助监督。

### G02　同条件重训 Split，冻结 Latent 锚点


2026-12-28 20:20:18 UTC

训练观测与裁块摘要完全相同，冻结锚点的 Split +1.5725 dB，较同起点 Gain −0.1257 [−0.4860,+0.2030]，尚不能分辨真实差值。两者初始检测区误差比均为 0.455。不能因可训练参数 59.1 万高于 25.9 万给 Split 优先。任务正常退出，首次取回时归档工具报告目录变化，重取后逐文件及权重核验通过。下一项只加原辅助监督。

### G03　Split 加连续偏差及量化扰动辅助监督


2026-12-28 20:27:23 UTC

同一起点同抽样，加入连续偏差和量化扰动的辅助损失后 +1.5471 dB，G03−G02 为 −0.0254 [−0.3425,+0.2884]，31 张变好、33 张变坏。两组固定锚点的 218,661 个参数均未变化，暂无迹象表明额外信号值得保留。下载时目录时间戳变化，已独立核对全部服务器及本地文件 SHA-256。保留辅助损失再仅解冻锚点。

### G04　Split 使用相同辅助损失，解冻原 Latent 锚点


2026-12-28 20:35:40 UTC

解冻时 218,661 个锚点参数全部变化，最大变化 0.11978。相同损失下 +1.5804 对 +1.5471，差 +0.0333 [−0.3341,+0.4659]。相对没有任何辅助项的初始 Split 仅 +0.0079。训练和收集耗时由 G03 的 289 秒升至 390 秒。扩大可训练范围并未给出明确收益。接下来检验更直接的初始误差学习，去掉 Gain 之前的 Latent 初始化。

### G05　Gain 单阶段训练，不预训练 Latent


2026-12-28 20:41:59 UTC

同样 6,400 步、相同增强和裁块，Gain 不继承 Latent 得 +1.2784。相对继承版 G01 低 0.4198 dB [0.0580,0.7951]，逐一留出任何一图差值仍低于 −0.290 dB。检测区误差比从 1.171 降到 0.556，高于 G01 的 0.474。现有 Gain 预算不宜直接删去预训练；该差别也含以往预训练的额外步数，不能推断相同总训练预算下两段一定更优。按约定试从零训练较小的 Latent，不延长 Gain 步数。

### G06　只训练 Latent，不再训练 Gain 或 Split


2026-12-28 20:47:40 UTC

单段 Latent 交付 +1.1045，较 G05 少 0.174 [−0.465,+0.120]，较 E00 少 0.614 [−0.995,−0.269]。检测区 MSE 比 0.518 好于 G05 的 0.556，目标文件表现仍较低，进一步说明只优化预测验证指标有风险。旧 Latent 的训练数据、预算和选轮不同。按计划把两套从零预测器接上规则、不用 Delta，检查同时删减会否改变结论。

### H01　单段 Gain + 规则，无动作网络、无 Delta


2026-12-28 20:48:37 UTC

从零的 Gain 再与无动作网络、无 Delta 组合后只保留 +0.8059。相对同一预测器 G05 下降 0.4725 [0.1421,0.7634]，相对同一规则 E04 下降 0.7730 [0.4069,1.1687]。这两种简化不宜直接叠加。继续预定单段 Latent 组合。

### H02　单段 Latent + 规则，无动作网络、无 Delta


2026-12-28 20:49:37 UTC

单段 Latent 规则 +1.1515，较 H01 多 0.3456 [0.0051,0.6621]。较同预测器 G06 的 +0.0470 不确定，较 E04 仍低 0.4274 [0.0466,0.7814]。高度依赖预测器的规则路线不宜叠加删除预测预训练。至此 38 条测试确认分支的权重和条件已锁定，不再增加。下一项核算 Z 的真实单轮开销。

### Z01　原 Z 搜索 1 轮只限真实字节


2026-12-28 20:50:55 UTC

同一 64 图下原 Z 只做一轮，去掉全图门槛，平均 427.94 ms，单独搜索及提交 334.6 ms。每幅实际向图像合成器送入 1 个起始、1 个求导、24 个待评动作，共 26 张、3 次批调用。平均 1.31 次试编码，最多 4 次。每图恰改一个，增益 +0.6880，12 张恶化。不能把 24 个候选当作 24 次独立 Python 调用。继续同口径原 16 轮。

### Z02　原 Z 搜索 16 轮只限真实字节


2026-12-28 20:56:09 UTC

Z 放开全图硬门槛，16 轮 +3.6155 dB，63 张改善，1 张变差。实际均值 15.88 轮，397.9 个合成样本、32.8 次批合成，最多 401 个样本；最终保留 14.34 处修改。平均 3,994 ms，约为 E00 的 19.6 倍。相对真实观测版 R4 O05 差值 −0.546 [−0.969,+0.028]，上限和目标不同。下一项仅恢复旧全图门槛，检查历史标签源与本次目标是否一致。

### Z03　原 Z 搜索 16 轮保留旧全图门槛


2026-12-28 21:01:28 UTC

旧全图门槛恢复后 +3.61547；仅 000896.png 改变，两边都 361 字节、16 处修改，目标 SSE 从 13.4410 变为 13.4376。额外硬门槛在这批图中没有解释训练落差。保留无全图门槛的 Z02 为主参照，复查旧单轮。

### Z04　原 Z 搜索 1 轮保留旧全图门槛


2026-12-28 21:02:49 UTC

原 Z 一轮带旧门槛 434.1 ms，单次搜索部分 340.6 ms，64 张逐文件和 Z01 相同。计时重测方向一致。实际教师旧缓存匹配 Z02 的全部 8 张验证交付。接着逐轮核对教师提供的每个候选、动作和停止，而非只检查最后的文件。

### ZC1　重新采集 Z 的 384 个教师父状态


2026-12-28 21:08:23 UTC

教师侧 384 个父状态的 Z 候选、实测分数、选择、24 个终点哈希均精确一致。严格原位比较有 676 个字段或数组差异，保留失败记录。按有符号动作核对，384 套候选均相同，2 处各一对相邻候选换位，x 最大绝对差 0.000477，规则分数 0.000427，所有规则首选不变，开发侧 18,432 个实测三元组逐个一致。下一项用再采集状态补齐训练分数。

### ZC2　Z 对 223 个学生候选集合重新实测重标


2026-12-28 21:11:57 UTC

逐图重放 16 个教师终点一致，4,474 次原 Z 分数复用，27,638 次补测。按索引一张表换位，按系数和方向对齐后全部 32,112 个三元组精确匹配。223 个训练标签有 133 个改写，原 18 个本轮不改变成 0 个。留出 128 个状态中 78 个存在比 Z 更优的学生池动作。保留原缓存排序复训，先看只有解析决策时同一交付方式的结果。

### Z05　解析规则 16 步


2026-12-28 21:13:21 UTC

解析规则在逐步更新与 Z 式估计候选池下得 +1.364 dB，576 ms，64 张中 37 张交付了池中另一个动作。比 E04 低 0.215 [−0.422,−0.011]，两者同时改变候选频率、步数、Delta 和交付规则，只是路线对比。以下更换动作头，保持 Z05 的估计方式和交付不变。

### Z06　pilot


2026-12-28 21:15:09 UTC

原始映射标签复训权重完全一致，固定状态平均单步 +0.253，后半程 −11.231。闭环只有 +0.923 dB，比同一机制的解析规则低 0.441 [−0.830,−0.033]。前 8 张的 128 个父状态只有 11 个在已核对的共同前缀内，且 64 张有 62 张最终用了池中非自身路径的动作。下一项只改成同池标签。

### Z07　align


2026-12-28 21:17:08 UTC

同池重标后固定状态均值从 +0.253 升到 +15.366，后半程 −5.186。权重哈希一致。64 图没有一次本轮不改，全部跑满。闭环 +0.495 dB，较 Z06 为 −0.428 [−1.274,+0.239]，33 胜 31 负。000247.png 的目标 SSE 从 L 的 692.77 到 2070.12，起始同一系数连续 +1 三次。去掉单张的配对差可变为 +0.059，不能断言重标本身造成退化，也没有文件收益支持替换。检查密集监督能否缓解。

### Z08　dense


2026-12-28 21:19:00 UTC

复训精确匹配。密集监督固定父状态的后半程均值 −4.826，有害动作 38/64。闭环有 72 次不改，20 张回到过旧状态，+1.070 dB，较 Z07 多 0.575 [−0.014,+1.342]。000247.png 的新增 SSE 从 1,377 降到 245，仍是最大失误。比解析规则少 0.293 且区间跨零，不能据此保留额外实测开销。下一项复训困难负样本。

### Z09　hard


2026-12-28 21:20:51 UTC

困难负样本固定状态均值升至 +17.581，后半程 −0.819，43/64 次有害。复训权重逐字节一致。循环图由 20 到 6，但自主交付 +1.065 dB，较密集监督 −0.005 [−0.218,+0.242]，较解析规则 −0.299 [−0.758,+0.210]。63/64 张最后一笔来自池内非路径动作。保持动作序列不变，核对限制交付到自身前缀有无影响。

### Z10　只交付学生自身的轨迹


2026-12-28 21:22:07 UTC

64 条动作和停滞序列分别完全一致。只交付路径前缀时 +0.927，较全候选池少 0.137 [−0.287,+0.011]，42 张失去优势、21 张反而更好、1 张文件相同。4 张无预期改善，2 张超长回退。历史池有帮助的迹象，不能解释学生全部收益。下一项保留完整候选池但只试一次。

### Z11　全池只尝试一次


2026-12-28 21:23:20 UTC

同 64 条路径、同一池的首份试编码逐图一致。只允许一次时 28 张回退，+0.654 dB，较 Z09 低 0.411 [−0.800,−0.053]。多次尝试改变 28 张，22 张变好、6 张变差。估计池的码率筛选不够稳，不能把试编码收益算入动作学习。继续验证全量残差刷新。

### Z12　每个新状态重跑完整 GainProxy


2026-12-28 21:24:39 UTC

每步完整预测平均 13.17 次，零重建。闭环 +0.969，较 Z09 为 −0.096 [−0.545,+0.282]。总耗时 519 与 523 ms 很接近，试编码量 1.67 对 2.12，同时发生变化，不能解释成两个残差模块速度相同。无证据支持把默认 Delta 改成每步重跑。下一步单换 Split 初始预测。

### Z13　原学生配冻结 SplitProxy


2026-12-28 21:26:01 UTC

原学生直接换 Split 初始预测后为 +0.397，较原 Gain 的 Z09 少 0.668 [−1.388,−0.070]，删任一张差值仍为负。000247.png 的新增 SSE 1,338，贡献较大。该结果含输入分布改变的影响，须比较按 Split 输入重新拟合以及联合训练。

### Z14　只更新动作


2026-12-28 21:28:49 UTC

冻结 Split，仅重训动作。40 个去时长日志、首批分数、权重及训练轨迹完全匹配，280 次更新。闭环 +0.038 dB，48 张比 L 好，但 000247.png 新增 1,916 SSE。较 Z13 −0.359 [−0.768,+0.121]，较 Gain Z09 −1.027。没有证据说明只做输入适配能解决问题。按相同批次与初始动作复训联合分支。

### Z15　同时更新动作与残差


2026-12-28 21:36:23 UTC

同一签名输入、16 张、223 个父状态、280 次更新，动作和 591,362 个 Split 参数联合。64 图 +0.038 降为 −0.131，较冻结 Δ −0.168 [−0.551,+0.332]，40 胜 6 平 18 负。000247.png 一张比 L 增加 2614.19 目标 SSE。训练并非逐值复现，初始分数最大差 5.87e−6，末轮动作权重 2.23e−4，Split 1.94e−7，困难索引一致。保留严格比较失败。为判断是否影响交付，只补一次旧权重的原样闭环核对。

### Z15H　历史联合权重逐图复核


2026-12-28 21:37:48 UTC

原联合权重与重训权重的训练困难动作 8920/8920 一致，训练 top1 为 8918/8920。自主运行的 64 条路径、64 个文件及解码结果都一致。两张试编码长度序列、一张选取的深度不同，说明数值差异存在但没有改变此处结论。下一项只把 Z09 的步数上限改为 32。

### Z16　自主运行最多 32 步


2026-12-28 21:39:25 UTC

16 步权重外推 32，平均实际做 20.67 步，722 ms，+0.107 dB，较 Z09 −0.958 [−2.588,+0.215]，32 张相同。000580.png 多损失 2506 SSE。29 张实际走满 32 步，平均 1057 ms，同图一轮真实 Z 为 440 ms。整套流程并没有比原 Z 一轮快，需要单独核实动作网络本身。

### Z17　32 次动作网络前向的独立计时


2026-12-28 21:39:51 UTC

8,498 参数动作网络在已备好的特征上连续 32 次前向与选最大值，150 组同步计时中位 21.919 ms，p90 22.010 ms，远小于 Z01 一次真实搜索。已核对输入与动作权重哈希、32 个选择。Z16 的整套重复生成代价才是障碍。下面只按历史证据分别重算固定输入的残差、Split 和每步完整预估。

### Y01　规则


2026-12-28 21:41:34 UTC

实测起点一次，单块 24 步，解析规则 +2.361，5 张变差、6 张因码长回退。比同观测最终线性模型低 0.795 [−1.226,−0.445]。接着检查第一阶段模仿是否提供主要收益。

### Y02　教师 BC 18


2026-12-28 21:42:27 UTC

真实起点下教师 BC18 为 +2.455，比规则多 0.094 [−0.140,+0.321]，28 胜 17 平 19 负。比 L 差的图从 5 到 2，但平均收益的不确定性大。接教师 GRPO14，保持同一观测。

### Y03　教师 GRPO 14


2026-12-28 21:43:22 UTC

教师 GRPO14 在真实起点升到 +3.126，较 BC18 多 0.671 [+0.276,+1.130]，44 张获益，也比解析多 0.765。这个结果依赖实测起点，后续与 Y09 同权比较。下一步接原学生初始化投影。

### Y04　学生初始投影


2026-12-28 21:44:14 UTC

动态学生初始投影得 +3.026，较规则 +0.665 [+0.326,+1.043]，较逐步教师末轮少 0.100 [−0.290,+0.073]。将逐步教师换成块级前向学生仍保留了明显高于规则的收益。下一项检查后续蒸馏。

### Y05　学生蒸馏 11


2026-12-28 21:45:06 UTC

蒸馏第 11 轮 +3.224，比初始投影多 0.197 [−0.034,+0.439]。教师末轮与学生蒸馏的差只有 0.097，22 图同文件。未证实单独的蒸馏能稳步超过教师。继续原对数和既有线性两种后训练。

### Y06　原对数 GRPO 2


2026-12-28 21:46:00 UTC

对数入选轮下 +3.069，较蒸馏少 0.154 [−0.385,+0.095]，较线性入选少 0.087 [−0.179,−0.019]。这两种选轮不同，仅能判断已保存权重。真实起点的教师过程强化收益最明显，验证预测起点下能否保留。

### Y07　规则


2026-12-28 21:46:52 UTC

预测起点规则 +1.033，较实测同规则少 1.328。与同样起点原线性末段入选的 I05 比，仅少 0.059 [−0.397,+0.259]。实测时两者相差 0.795，这里训练途径对质量的影响明显缩小。检查 BC18。

### Y08　教师 BC 18


2026-12-28 21:47:42 UTC

BC18 预测起点 +1.224，比规则 +0.191 [−0.115,+0.544]，26 张同文件。比起实测少 1.231。现在补齐教师强化在两种观测下的配对。

### Y09　教师 GRPO 14


2026-12-28 21:48:37 UTC

教师加 GRPO 在预测起点得 +1.204，比 BC 少 0.020 [−0.374,+0.337]。由实测起点到预测起点，教师强化的额外收益缩小 0.691 [+0.079,+1.294]。同权重的真实观测优势 1.922。初步定位了此前两种实验结论不一致的原因。接着复查动态投影。

### Y10　学生初始投影


2026-12-28 21:49:26 UTC

初始投影在预测起点 +1.281，比解析多 0.248 [−0.054,+0.590]，比教师强化末轮 +0.077 [−0.281,+0.444]。即便不继续蒸馏和后段强化已有正增益。接着看蒸馏。

### Y11　学生蒸馏 11


2026-12-28 21:50:19 UTC

预测起点蒸馏入选 +1.253，比初始化低 0.028 [−0.336,+0.266]，逐图 32 胜 8 平 24 负。比逐步教师仅多 0.049，不能将投影后的蒸馏视为必需。接对数入选，再比较两个后训练。

### Y12　原对数 GRPO 2


2026-12-28 21:51:13 UTC

预测起点对数入选 +1.287，较蒸馏多 0.034 [−0.135,+0.198]。线性相对对数在真实起点 +0.087、预测起点 −0.194，交互 +0.281 [+0.011,+0.550]。两侧是历史入选轮，不代表等轮次的奖励效果。接着核对真实终检影响。

### Y13　规则


2026-12-28 21:52:05 UTC

S24 规则加真实终检后从每图 1 次变成 2 次重建，64/64 文件与不加终检 Y01 一致，平均多 19 ms。下一项检查投影策略。

### Y14　学生初始投影


2026-12-28 21:52:59 UTC

投影学生 +3.026，平均增加约 20 ms，64 张再次和 Y04 完全相同。终点观测不会进入下一次候选计算。继续核对蒸馏。

### Y15　学生蒸馏 11


2026-12-28 21:53:52 UTC

S24 蒸馏后加终检仍为 +3.224，64 个文件与 Y05 一致，平均多 23 ms。接对数入选。

### Y16　原对数 GRPO 2


2026-12-28 21:54:52 UTC

原对数后训练加终检，64/64 文件与 Y06 一致。加上已有线性 O16/O15 共 5 种配置、320 对单块文件无差异。接着把单块从 24 放到 32 步，与 R2/R4 同上限。

### Y17　S32


2026-12-28 21:55:49 UTC

单块上限从 24 到 32 步，+3.217，较 O16 +0.061 [+0.017,+0.112]，9 图变好、55 图相同。仍比同样 32 步的 R2、R4 分别低 0.754、0.944，支持刷新起重要作用。最后复查平局规则。

### Y18　S24 关闭平局容差


2026-12-28 21:56:43 UTC

去平局容差的 S24 线性入选仍为 +1.092，64/64 文件与稳定版相同。观察到的 2.064 dB 起点差异不能归给这项实现细节。其他权重未逐一翻转平局模式。结束这组，开始第一代搜索学生重放。

### Q01　初始状态 64 张模仿 10 轮


2026-12-28 21:59:01 UTC

原 pilot 64 图，4,604 个首状态标签，640 次更新。末轮损失 28.2783 对旧 28.2744，权重最大差 0.00810，未逐值复现。真实交付相对 L −0.0166，40 张无动作、19 张超长回退，只有 5 张成功改文件。补一次历史 pilot 权重同条件验证。

### Q01H　第一代 64 张历史权重核对


2026-12-28 21:59:40 UTC

历史 pilot 末轮交付 −0.0056 dB，59/64 张原样交付 L，与重训有 61/64 文件相同，3 个不同。首轮损失差 1.0e−7，到末轮差 0.00390。严格复现有差异，两个版本都没有学到有用的并行 16 动作。下一项统一 583 张重新收集并训练 30 轮，另取第 10 轮检查规模影响。

### Q02　首状态 583 张模仿 30 轮


2026-12-29 02:04:44 UTC

重启后验证主干、四个关键脚本和 29 份权重，34 项哈希全同。583 张只在训练使用。41,921 个修改与 583 个初态，制标 414 秒。重合的 4,604 个动作位置方向相同，64 个最高收益选择全同，收益最大差 0.01807，比特最大差 0.00397。训练 30 轮 17,490 次更新，开发 −0.056 [−0.163,+0.037]。30 张无修改，20 张超长，14 张改动中仅 1 张改善。首状态监督未解决并行交付。保留第 10 轮等旧支线复核，先在锁定的 664 张上核验主线的低成本对照。

### C02　冻结确认 E02


2026-12-29 02:12:56 UTC

冻结哈希与 E02 相同，只切换到历史 664 张。去掉动作网络，保留 Delta 得 +1.60184 dB，较 E01 −0.01685 [−0.1203,+0.0842]，293 胜、3 平、368 负。27 张超长回退，54 张较 L 变差。平均差比开发的 −0.212 小，但区间下端仍略低于 −0.10。C02 未证明等效，下一步保留动态动作，单独删除 Delta。

### C03　冻结确认 E03


2026-12-29 02:19:55 UTC

相同动作权重去掉 Delta，在 664 图上 +1.63432，较 E01 +0.01563 [−0.0754,+0.1052]，335 胜、9 平、320 负。满足暂定 −0.10 dB 保真界线，方向与 64 图的 −0.285 不同。55 张较 L 差，背景 −0.0307，超长回退 6 图。按此重放，保留动作网络也能删掉 Delta。差异区间过零，未证明删后更优。下一项同时去掉动作网络与 Delta，补全四格。

### C04　冻结确认 E04


2026-12-29 02:26:53 UTC

规则、无 Delta、保留空间响应，+1.56234 dB，背景 −0.0158。比原版低 0.0563 [−0.1627,+0.0467]，低于暂定界线的风险仍存在。593 胜、24 平、47 负，24 张试码过长回退。完整四格中动作平均贡献 +0.044、Delta 平均 +0.012、交互 −0.055 [−0.172,+0.063]。开发集的强交互没有复现，不能据此要求捆绑两模块。下一项关闭位置分支，检验最简规则对它的依赖。

### CW04　冻结确认 W04


2026-12-29 02:33:48 UTC

规则、不用 Delta，关闭逐位置分支后 +1.42739，较 C04 −0.135 [−0.249,−0.028]。图像变差数从 47 到 74，背景 −0.0131，超长回退 18 张。位置分支的作用可见，幅度远小于开发集的 0.825。下一项按用户提出的延迟问题，先在开发集同图交错核算四个既定编码配置和同一候选池的耗时。测量后继续 CW07 检验有 Delta 时的位置作用。

### LT01　同图完整编码和相同输入下的 8 步策略延迟


2026-12-29 02:35:56 UTC

RTX 4090 同进程、按图平衡顺序，64 张各串行四种既有配置。原版 213.91，换规则 207.70，去 Delta 205.74，同时移除 199.62 毫秒。全部 256 个文件逐字节复现。换规则节约 6.20 [2.52,10.00] 毫秒，包含轨迹改变的费用。同输入 244 个块重放，含图执行、合法性和 8 步状态更新，原动态策略 1.033 毫秒、规则 0.651 毫秒。平均每图打分执行差 1.46 毫秒，不能把整段 6.20 毫秒归给网络本身。保留网络作为主线，继续用规则区分学习价值。下一项 CW07。

### CW07　冻结确认 W07


2026-12-29 02:42:36 UTC

规则、保留 Delta，关闭逐位置分支后 +1.38994，较 C02 −0.21190 [−0.3165,−0.1071]，原版对照 −0.229。66 张比 L 差，33 张超长回退。在关闭逐位置分支的规则下，增加 Delta 较 CW04 −0.0375 [−0.1379,+0.0625]，改善未见。两个规则对照均支持保留位置分支。先拆解用户关心的完整编码延迟，随后按冻结计划核查原网络 CW06。

### LT02　拆解原版零重建编码延迟


2026-12-29 02:43:29 UTC

原版 64 张，分段测量总计 228.37 ms，正常 227.59，差 +0.78 [−0.54,+2.10]。两次均完全复现文件。原 L 87.34 ms，额外成本主要在块后熵模型上下文 46.03、候选和响应 44.48、试码 29.67。按块动作计算 4.71、初始预测 3.21、Delta 合计 5.79。动作打分只占约 2%，若以速度优先应考虑减少分块刷新和上下文调用。继续 CW06，随后观察预登记的 S24、R2、R4 交付代价。

### CW06　冻结确认 W06


2026-12-29 02:50:43 UTC

保留动作网络、不用 Delta、关闭逐位置分支，+1.51349。对 C03 −0.1208 [−0.2294,−0.0164]，249 胜、2 平、413 负。比 L 变差的图数从 55 升至 83。关闭逐点校准时单加动作网络相对 CW04 +0.0861 [−0.0178,+0.1887]。三个位置消融方向一致，下一格执行 CW01，核实在原版全部组件中能否成立。

### CW01　冻结确认 W01


2026-12-29 02:58:07 UTC

原版只关位置分支 +1.59882，较 E01 −0.0199 [−0.1253,+0.0871]，在完整原版内差异较小。位置关闭时保留 Delta，动作网络比规则多 +0.2089 [0.0956,0.3230]。八格中四种上下文等权，位置 +0.1219、动作网络 +0.0960，区间都在零以上，Delta +0.0179 [−0.0430,+0.0808]。保留动作网络，优先审视 Delta。下一项按同一时段平衡顺序复测现有分块配置耗时，再对冻结的 664 张配置做质量确认。

### LT03　同动作权重刷新次数与延迟的交错复测


2026-12-29 03:00:08 UTC

64 张、同一动作权重、同进程按图平衡顺序，512 份文件全部复现。R4 222.58 ms，R2 175.37，S24 147.78，分别较 R4 节约 47.21 [43.72,50.16] 和 74.80 [70.90,78.39]。单块 32 与单块 24 仅差 1.39，四块 24 和四块 32 仅差 0.36。减少分块比单纯减少步数或删动作打分更能节省时间。下一项 CI01 先评估 S24 的质量代价。

### CI01　冻结确认 I01


2026-12-29 03:06:23 UTC

单块 S24 测试 +1.37127，较原版 −0.2474 [−0.3548,−0.1412]，超过暂设的 0.10 dB 容忍。平均 10.78 次决策、9.15 次提交，背景 −0.0074，36 张超长回退。完整 148.88 ms，与交错计时的 147.78 接近。用其换速度需要接受已观察到的质量损失。下一项把单块上限改到 32。

### CI02　冻结确认 I02


2026-12-29 03:12:45 UTC

单块上限 32，+1.36854。比 CI01 的 24 步 −0.0027 [−0.0207,+0.0153]，24 胜、607 张文件相同、33 负。决策只从 10.78 增为 10.95，实际提交 9.28 次。单块给足 32 步几乎不改变输出。下一项保留累计 32 步和 Delta，使用两块看再生成候选与中间更新的作用。

### CI03　冻结确认 I03


2026-12-29 03:19:29 UTC

R2 两块、最多 32 步，+1.57744。较 CI02 +0.2089 [0.1298,0.2916]，提交从 9.28 到 16.35，超长回退从 37 到 18。较 E01 −0.0413 [−0.1192,+0.0363]，同机交错省 47.21 ms。与开发集 −0.261 相比，测试损失明显收窄，但仍未满足预先的 −0.10 下限。列为速度备选。下一项四块各 6 步补齐 24 与 32 步的交叉。

### CI04　冻结确认 I04


2026-12-29 03:26:55 UTC

四块各 6 步得到 +1.61929，较 E01 +0.0006 [−0.0790,+0.0808]。比 CI01 同样 24 步高 +0.2480 [0.1604,0.3398]。四格中分块从 1 到 4 平均 +0.249 [0.159,0.341]，步数从 24 到 32 平均 −0.002 [−0.042,+0.038]。比 L 变差 46 张，平均提交 16.50，满足暂设质量界线。比原版保留修改更少，但同图延迟仅差 0.36 ms。下一项检验 R2 两块去 Delta。

### CI06　冻结确认 I06


2026-12-29 03:33:43 UTC

R2 不用 Delta，+1.58985。比保留 Delta 的 CI03 +0.0124 [−0.0690,+0.0888]，同图省 3.01 ms。比 E01 −0.0288 [−0.1232,+0.0659]，同图省 50.22 [46.74,53.18] ms，604 张改善、12 张超长回退、48 张变差。作为速度备选，不能排除损失大于 0.10 dB。下一阶段按锁定的种子 1729、2718、3141 评估不同训练路径，先从只做逐步模仿的 CT01 开始。

### CT01　冻结确认 T01


2026-12-29 03:40:54 UTC

只做 666 次逐步模仿，1729，+1.54791。对 E01 −0.0708 [−0.1757,+0.0328]，对 C02（相同 Delta 的规则）−0.0539 [−0.1301,+0.0264]。开发集上为 +1.688，较规则更好的观察没有在该种子复现。32 张超长回退，平均保留 17.17 次。按原约定执行第二颗种子 CT05。

### CT05　冻结确认 T05


2026-12-29 03:48:06 UTC

同一模仿训练 2718，+1.59919。相对 E01 −0.0195 [−0.1249,+0.0884]，对 C02 −0.0026 [−0.0877,+0.0848]，286 胜、96 平、282 负。与首颗种子差 +0.0513，24 张超长回退。聚合成绩接近规则，但交付文件大多不同。继续冻结第三颗种子。

### CT06　冻结确认 T06


2026-12-29 03:55:05 UTC

第三颗种子 3141，+1.61900，31 张超长回退。三颗等权平均 +1.5887，较原版 −0.0300 [−0.1300,+0.0711]，把种子波动也纳入是 [−0.138,+0.077]。相对相同 Delta 的 C02 −0.0131 [−0.0860,+0.0651]，与两者都不用的 C04 只差 +0.0264 [−0.0621,+0.1162]。模仿接近教师表现，尚无稳定提升。下一项 CU08，直接从零训练动态策略。

### CU08　冻结确认 U08


2026-12-29 04:01:56 UTC

1729、无教师直接 1,036 次更新，+1.51994。对 E01 −0.0988，95% 区间约 [−0.202,0.000]。同颗种子比 CT01 −0.0280 [−0.1386,+0.0777]，比 C02 −0.0819 [−0.2047,+0.0388]。566 千字节以下、仅 3 张因长度回退，17.22 次实际提交，尚无目标改善优势。单种子不能决定短流程是否保留。下一项 CU18。

### CU18　冻结确认 U18


2026-12-29 04:08:55 UTC

2718 无教师短训 +1.51090。与 E01 差 −0.1078 [−0.2576,+0.0153]，同图逐一删除后的范围 [−0.129,−0.058]。与 CT05 差 −0.0883，与 C02 差 −0.0909，均跨零。回退仅 2 张，但目标下降 59 张，背景 −0.0330。第三种子 CU19 用原条件完成汇总。

### CU19　冻结确认 U19


2026-12-29 04:15:53 UTC

3141 无教师短训 +1.56548，1 张超长回退。三颗平均 +1.5321，对 E01 −0.0866 [−0.1884,+0.0063]，种子和图像同时重采样为 [−0.2033,+0.0118]。对相同 Delta 规则 C02 −0.0697 [−0.183,+0.0382]。对模仿平均 −0.0566 [−0.1499,+0.0314]，三颗方向均负，总字节和回退数也更低。短训不证明目标质量优势。下一项完整训练路径末轮 CU15，和 CU08 的最后 1,036 次更新条件对齐。

### CU15　冻结确认 U15


2026-12-29 04:22:40 UTC

完整链 1729 固定末轮 +1.57405，较 CU08 +0.0541 [−0.0412,+0.1526]，较 CT01 +0.0261 [−0.0772,+0.1266]，较 E01 −0.0446。与短训最后一段保持相同训练次序。单种子有小幅正变化，但该对照尚不能确认教师或蒸馏的必要性。下一项第二种子 CM03。

### CM03　冻结确认 M03


2026-12-29 04:29:33 UTC

完整链 2718 固定末轮 +1.55818。比 CU18 +0.0473 [−0.0582,+0.1845]，逐图留一范围 [−0.0027,+0.0574]。比 CT05 −0.0410 [−0.1377,+0.0547]，与第一颗相比方向改变。单图平均提交仅 14.70，背景 −0.0172。下一项第三种子 CM06 汇总比较。

### CM06　冻结确认 M06


2026-12-29 04:36:28 UTC

第三颗 3141 完整链 +1.53089，较 CU19 −0.0346。三颗完整链均值 +1.5544。相对短训 +0.0223 [−0.0537,+0.1083]，相对逐步模仿 −0.0343 [−0.1226,+0.0524]，相对相同 Delta 的规则 −0.0475。相对原版 −0.0643，图像区间 [−0.1225,−0.0074]，图像和种子区间 [−0.1323,+0.0001]。没有看到额外阶段稳定换回质量。下一项 CM07 给无教师路线同样的 3,374 次更新。

### CM07　冻结确认 M07


2026-12-29 04:43:28 UTC

长训 1729，+1.57962。与同预算完整链 CU15 差 +0.0056 [−0.0808,+0.0960]，比同前缀的 CU08 +0.0597 [−0.0147,+0.1430]。开发集曾到 +1.700，测试差距比开发集小。与相同 Delta 规则 C02 比 331 胜、2 平、331 负。下一项 CM08 核对长训的种子影响。

### CM08　冻结确认 M08


2026-12-29 04:50:25 UTC

2718 长训 +1.56318，较同预算 CM03 多 +0.0050 [−0.0601,+0.0707]，两条路线的平均保留修改分别为 21.51、14.70。比短训 CU18 +0.0523 [−0.0526,+0.1907]，和第一颗一样略高。下一项 CM09 完成四种训练方式的三种子矩阵。

### CM09　冻结确认 M09


2026-12-29 04:57:36 UTC

第三颗长训 +1.57180，比同预算完整链 CM06 多 +0.0409 [−0.0518,+0.1390]。长训三颗平均 +1.5715，较直接短训 +0.0394 [−0.0224,+0.1141]，较同预算完整链 +0.0172 [−0.0447,+0.0812]。没有证据保留复杂路径，延长短训也未证明稳定获益。四条训练路线与相同 Delta 的规则比较，三颗平均差都在零下，区间均过零。下一组核对单种子投影、蒸馏和选轮，先用 CD03。

### CD03　冻结确认 D03


2026-12-29 05:04:31 UTC

历史蒸馏入选第 11 轮 +1.59369，较 E01 −0.0250 [−0.1181,+0.0700]，相对 CT01 +0.0458、C02 −0.0082。61 图比 L 差。后段选轮 GRPO 的均值提升小于开发集上的 +0.149。下一项 CU04 观察不用投影的一条整路。CU04 训练用第 12 轮，随机流也不同，CD03 与它的差不归为投影单效应。严格投影对照限于 U04 与 U05。

### CU04　冻结确认 U04


2026-12-29 05:11:41 UTC

复制教师共有权重，初始斜率为零，训练中斜率可更新，300 次蒸馏后停止。含教师共 2,338 次更新。+1.63256，对原版 +0.0139 [−0.0707,+0.1041]，对 CD03 +0.0389 [−0.0227,+0.1006]，对 C02 +0.0307。368 个小目标合计 +2.462，低于原版。整条路线通过单项均值筛查，未证实投影有害，只有种子 1729。下一项固定 D03 起点，把线性奖励学生 GRPO 训到末轮。

### CD05　冻结确认 D05


2026-12-29 05:18:36 UTC

历史同一条线性 GRPO 从蒸馏 D03 开始，取第 14 轮 +1.64317。对第 7 轮 E01 +0.0245 [−0.0615,+0.1086]，开发上曾落后 0.211。对 D03 +0.0495 [−0.0452,+0.1376]，未证明末段确定提升。对 CU15 +0.0691，不能忽略上游权重、随机流和检查点的差异。下一项保持同起点的对数奖励第 14 轮。

### CD06　冻结确认 D06


2026-12-29 05:25:33 UTC

相同蒸馏权重、种子 1729 与 1,036 次更新，对数奖励末轮 +1.70821 [1.5331,1.8928]，比起点 CD03 +0.1145 [0.0362,0.1955]。对 E01 +0.0895 [0.0090,0.1719] 是单项区间。对同轮线性 CD05 +0.0650 [−0.0156,+0.1500]，不能确认为对数公式优势。604 胜、9 平、51 负，背景 −0.0310，8 张超长回退。保留该冻结结果和检查点作复核，历史测试上不再据此调参。下一项 CD08 对数第 7 轮。

### CD08　冻结确认 D08


2026-12-29 05:32:17 UTC

同次对数奖励第 7 轮 +1.55088，较线性同轮低 0.0678 [−0.1443,+0.0045]。与自身第 14 轮差 −0.1573 [−0.2526,−0.0667]。两轮平均线性比对数 +0.0014 [−0.0529,+0.0568]，早轮 × 奖励交互 +0.1329 [0.0214,0.2478]。不能把 CD06 达到 +1.708 的全部优势归给奖励公式。奖励比较闭合，下一项 CP01 只去掉 Gain 的 0.927127 系数。

### CP01　冻结确认 P01


2026-12-29 05:39:04 UTC

去除 Gain 输出的 0.927127 倍，其他 35 个张量不变。664 张 +1.61383，较原版 −0.0049 [−0.1013,+0.0873]。323 胜、34 平、307 负，较 L 差 64 张。开发图 −0.192 的变化未重现。缩放已合入原检查点，对推理时间成本极小，原权重可照用，不能把它当作主要贡献。下一组固定新预测器训练预算，从继承 Latent 的 CG01 开始。

### CG01　冻结确认 G01


2026-12-29 05:46:01 UTC

继承原 Latent，固定 6,400 步新训 Gain，不做标量校准。664 张 +1.77903 [1.6109,1.9623]，较 E01 +0.1603 [0.0421,0.2758]，较旧未标定的 CP01 +0.1652 [0.0688,0.2627]。598 张改善、11 平、55 负，背景 −0.0289。相同下游部署，仅更换起始预测器，有比多数策略训练更大的均值变化。新旧预测器的训练条件不同，不能归因于任一项训练细节。按计划对照 CG02。

### CG02　冻结确认 G02


2026-12-29 05:52:56 UTC

相同 6,400 步、冻结 Latent 锚点、只监督残差的 Split +1.70129。对同条件 Gain −0.0777 [−0.1774,+0.0227]，对 E01 +0.0826 [−0.0182,+0.1824]。55 张较 L 差，7 张试码超长。尚无 Split 比继承 Gain 有优势的证据。下一项只加连续偏差和量化扰动辅助监督。

### CG03　冻结确认 G03


2026-12-29 05:59:47 UTC

冻结锚点，只加额外两项辅助监督 +1.68534。对 CG02 −0.0160 [−0.0987,+0.0655]，对 CG01 −0.0937 [−0.1948,+0.0089]。比 L 差 65 图，辅助监督未见稳定收益。下一项 CG04 保持损失，允许锚点更新。

### CG04　冻结确认 G04


2026-12-29 06:06:33 UTC

同辅助损失、允许锚点更新 +1.74840。对 CG03 +0.0631 [−0.0325,+0.1575]，对无辅助的冻结版 CG02 +0.0471，对 CG01 −0.0306 [−0.1192,+0.0577]。没有证据认为增加 Split 的可训练参数及辅助损失优于更小的 Gain。下一项保持 Gain 结构、初始化改为随机。

### CG05　冻结确认 G05


2026-12-29 06:13:36 UTC

随机初始化训练 Gain +1.53649，较继承旧 Latent 的同结构 CG01 −0.2425 [−0.3537,−0.1305]，244 胜、2 平、418 负。比 L 差 76 张。固定后续 6,400 步的条件下，继承初始化提供清晰的额外收益。旧 Latent 自身的训练开销未计入本轮等后段预算，不能延伸到等累计预训练成本。下一项直接训练 Latent。

### CG06　冻结确认 G06


2026-12-29 06:20:32 UTC

相同训练步数的单阶段 Latent +1.47051，较随机 Gain −0.0660 [−0.1746,+0.0432]。较两段训练 CG01 −0.3085 [−0.4449,−0.1745]。后续预算相同，原 Latent 预训练成本仍应额外列出。仅按预测端误差不能代表解码收益。下一项 CH01 使用随机 Gain、规则和模板更新，分别对 CG05 和 C04。

### CH01　冻结确认 H01


2026-12-29 06:27:19 UTC

单阶段 Gain + 规则 + 无 Delta + 空间响应，+1.45120，较 E01 −0.1675 [−0.3135,−0.0215]，较 CG05 −0.0853，较 C04 −0.1111。71 图变差。估计器与策略一起简化没有保持原版质量。最后一项 CH02，换为单阶段 Latent。

### CH02　冻结确认 H02


2026-12-29 06:34:07 UTC

单阶段 Latent + 规则 + 无 Delta + 空间响应 +1.48908。与 E01 差 −0.1296 [−0.2590,−0.0022]，与保留动作和 Delta 的 CG06 差 +0.0186 [−0.0989,+0.1360]。与 CH01 +0.0379，70 张比 L 差。至此 38 个冻结条件全部执行，无新增条件。下一项复核实测索引、冻结哈希与像素划分。

### K03　FTIC-L 与训练和评测的原始像素划分检查


2026-12-29 06:35:27 UTC

四个不重名集合 583/16/64/664，共 1,327 个实际加载的 256×256 RGB 数组，去重仍有 1,327 项。把八种直角旋转、镜像视为等价后仍全部唯一。与训练和评测名单逐项相符。只排除这种精确像素重复，不能排除同场景的相邻帧，也不能消除历史选轮带来的偏差。下一步单独核对打包后实际编码的一致性。

### PKE00　独立推理核验 E00


2026-12-29 06:38:22 UTC

独立编码器 E00 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4743 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。先核对重训 Gain 的 G01。

### PKG01　独立推理核验 G01


2026-12-29 06:38:49 UTC

独立编码器 G01 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4746 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。下一项换为对数奖励第 14 轮 D06 的权重核验。

### PKD06　独立推理核验 D06


2026-12-29 06:39:13 UTC

独立编码器 D06 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4743 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。下一项核对低延迟两块版本 I06。

### PKI06　独立推理核验 I06


2026-12-29 06:39:39 UTC

独立编码器 I06 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4743 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。两块且无 Delta 能独立运行。下一项核对四块无 Delta。

### PKE03　独立推理核验 E03


2026-12-29 06:40:08 UTC

独立编码器 E03 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4741 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。下一项保留原动作、Delta，使用显式 4×6 上限 I04。

### PKI04　独立推理核验 I04


2026-12-29 06:40:38 UTC

独立编码器 I04 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4746 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。已核对按 6 步重放 CUDA 图，继续单块 I01。

### PKI01　独立推理核验 I01


2026-12-29 06:41:08 UTC

独立编码器 I01 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4745 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。单块限制有效。下一项 I03 两块带 Delta。

### PKI03　独立推理核验 I03


2026-12-29 06:41:37 UTC

独立编码器 I03 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4739 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。分块变体均已核验。下一项规则模式 E04。

### PKE04　独立推理核验 E04


2026-12-29 06:42:01 UTC

独立编码器 E04 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4748 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。规则对照没有动作权重依赖。下一项只做逐步模仿的 T01。

### PKT01　独立推理核验 T01


2026-12-29 06:42:30 UTC

独立编码器 T01 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4750 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。逐步策略入口可复用相同字节限制。下一项无教师短训 U08。

### PKU08　独立推理核验 U08


2026-12-29 06:42:54 UTC

独立编码器 U08 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4731 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。U08 同一固定网络无教师训练入口已核验。继续同种子长训 M07。

### PKM07　独立推理核验 M07


2026-12-29 06:43:18 UTC

独立编码器 M07 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4726 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。完整长训权重通过，下一项检查旧蒸馏终点 D03。

### PKD03　独立推理核验 D03


2026-12-29 06:43:47 UTC

独立编码器 D03 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4751 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。原蒸馏起点可完整加载，下一条用无初始导数投影的 U04。

### PKU04　独立推理核验 U04


2026-12-29 06:44:30 UTC

独立编码器 U04 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4748 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。无导数初始化版本独立运行，下一条验证学生线性末轮 D05。

### PKD05　独立推理核验 D05


2026-12-29 06:45:01 UTC

独立编码器 D05 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4741 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。末轮线性确认。继续对数奖励第 7 轮 D08，避免混淆两个检查点。

### PKD08　独立推理核验 D08


2026-12-29 06:45:31 UTC

独立编码器 D08 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4748 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。线性和对数的第 7、14 轮入口核验完毕。下一项去标量校准的 P01。

### PKP01　独立推理核验 P01


2026-12-29 06:46:00 UTC

独立编码器 P01 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4742 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。独立加载原未标量校准预测器成功。下一项冻结 Split 的 G02。

### PKG02　独立推理核验 G02


2026-12-29 06:46:30 UTC

独立编码器 G02 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4748 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。冻结锚点加载成功。下一项多任务监督的 G03。

### PKG03　独立推理核验 G03


2026-12-29 06:46:58 UTC

独立编码器 G03 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4746 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。核对辅助监督权重与推理入口。下一项锚点解冻的 G04。

### PKG04　独立推理核验 G04


2026-12-29 06:47:22 UTC

独立编码器 G04 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4745 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。三个 Split 权重都已核验。下一项单阶段 Gain 和完整动作网络 G05。

### PKG05　独立推理核验 G05


2026-12-29 06:47:46 UTC

独立编码器 G05 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4743 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。随机初始化的 Gain 训练结果已验证，继续单阶段 Latent 的 G06。

### PKG06　独立推理核验 G06


2026-12-29 06:48:11 UTC

独立编码器 G06 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4738 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。同用原动作网络的估计器替换都已复现。下一项 H01 用相同 Gain 配规则。

### PKH01　独立推理核验 H01


2026-12-29 06:48:44 UTC

独立编码器 H01 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4749 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。Gain、规则和空间响应的简化部署可执行。最后一项 H02 使用单阶段 Latent。

### PKH02　独立推理核验 H02


2026-12-29 06:49:13 UTC

独立编码器 H02 在固定五张真实开发图上逐帧复现。读取独立包源码和正式主干，移除编码侧合成网络。交付合计 4749 / 4753 字节，文件和解码亮度哈希匹配，解码后重编码完全一致。仅作部署一致性核验，不将同图重复纳入性能样本。24 种独立入口全部完成，每种 5 个固定位置。下一阶段回到原计划的早期首状态学生，先评估 Q03。

### Q03　首状态 583 张第 10 轮


2026-12-29 06:50:07 UTC

583 张早期首状态模仿第 10 轮（直接复用 Q02 第 5,830 次更新）。相对 L −0.07746，仅 3 胜、56 平、5 负。34 图试码超长，22 图没有改动，实际交付修改只剩 8 张。对 Q01 同 10 轮的 64 图小训 −0.0609，较 Q02 的第 30 轮 −0.0214，均未确认改善。下一项从 Q02 第 30 轮续训至第 100 轮，检验增加相同标签更新能否解决问题。

### Q04　同一首状态任务续到 100 轮


2026-12-29 07:00:29 UTC

从 30 轮末的权重重启 AdamW，保持原图序续 70 轮，共 58,300 次更新。训练损失从 13.19 降到 6.44，64 张交付相对 L 仍为 −0.0461，第 100 轮减第 30 轮仅 +0.0100 [−0.124,+0.141]。31 张无动作，20 张超长，剩余 13 张交付的目标误差合计增大 5.37%。不靠堆叠首状态监督轮数解决。下面用 Q02 同权重和相同顺序两轮普通监督作短训对照。

### Q05　再监督 2 轮


2026-12-29 07:02:40 UTC

从 Q02 以 0.0001 继续监督两轮，1,166 次更新、0 次新合成。这是 Q06 和 Q07 的同预算控制项。相对 L −0.0130，30 张未改、26 张超长，3 胜 56 平 5 负。相对 Q02 +0.0431 [−0.053,+0.152]，主要仍接近原样交付。下一项对学生首选的 8 个困难动作再实测并混入。

### Q06　补实测困难动作 2 轮


2026-12-29 07:05:45 UTC

同 Q05 训练图序、更新数、初始权重，补测首选的 8 个候选并与原损失各占一半。额外合成 10,494 张（含基线），终端打包 0 次。较 Q05 −0.0066 [−0.107,+0.077]，8 胜、48 平、8 负；实际交付相对 L −0.0195。当前没有理由为首状态困难动作增加合成开销。下一项只切换到 8 个采样的单步更新。

### Q07　单步采样更新 2 轮


2026-12-29 07:08:32 UTC

首状态监督损失另加单步采样，包含 STOP，实测合成 7,226 张。与 Q05 同 1,166 次更新及同序。试做从 4.84 增到 8.72 个系数，34 张超长。22 张实际交付中 7 胜 15 负，整体比监督 −0.0495 [−0.188,+0.084]，没能解决动得越多越偏。停止这类补训，固定 Q02 权重，先把并行上限从 16 提到 32。

### Q08　单次前向并行 32 步


2026-12-29 07:09:17 UTC

同一 Q02 权重、一次前向，并行修改上限从 16 改到 32。30 张无动作、22 张超长，12 张改写全部比 L 差。相对 L −0.0819 [−0.175,−0.024]。相对上限 16 差 −0.0258 [−0.102,+0.026]。固定权重与上限，看静态分数按合法性逐次执行。

### Q09　单次预测固定后逐次合法选择


2026-12-29 07:10:03 UTC

不改变权重，使用顺序执行器，分数只推理一次。64 张都试了 32 步，其中 59 张超长、5 张实际改动全部变差。尽管比 Q08 的整体统计高 +0.0681 [0.012,0.158]，相对 L 仍为 −0.0138，原因含更多交付回退。不能说静态顺序选得更好。下一项只切换到逐步前向。

### Q10　每步更新前向并允许停止


2026-12-29 07:11:18 UTC

同一顺序执行器改为每步重算。平均 32 次学生前向，耗时约 559 ms。56 张超长，8 张交付全变差，较静态版 −0.1558 [−0.363,−0.011]，相对 L −0.1697。仅限首状态学生。下一项移除主动停止，验证走满是否与停点失效一致。

### Q11　关闭主动停止，32 步上限


2026-12-29 07:12:30 UTC

去掉主动停止后，64 张交付文件与 Q10 逐字节一致，平均前向与实际尝试都是 32。首状态学生虽有 STOP，未在这批图提早停。将其上限压到 4 步，检查是否在早段就有退化。

### Q12　每步更新，4 步上限


2026-12-29 07:13:25 UTC

4 步仍全部用完，超长 21 张、实际改写 43 张（19 胜、24 负），整体 −0.0493 [−0.213,+0.093]。短上限改善文件通过率，但首状态学习本身未能在早段产生稳定净收益。下面用相同起点、相同 4 步、每组 4 条轨迹复训顺序策略两轮。

### Q13　4 步顺序训练，2 轮


2026-12-29 07:19:14 UTC

相同初始化的 4 步顺序策略两轮，共 1,166 次更新、4,664 条轨迹。奖励训练合成 19,822 张，无终端熵编码。交付 −0.253 [−0.554,−0.031]，低于训练前 Q12 约 0.204 [0.0003,0.452]。对 Q12 胜 26、负 24；较大损伤使合并误差上升。下一项保持同样组数和图序，只延长训练和评估时域到 32，直接与同上限的 Q10 配对。

### Q14　32 步顺序训练，2 轮


2026-12-29 07:46:11 UTC

同 4,664 条轨迹，32 步上限合成 141,630 张，约为 Q13 的 7.15 倍，无训练终端编码。交付仍全部试足 32 步，53 张超长、11 张改写，其中 4 胜 7 负。相对 L −0.073 [−0.310,+0.121]，虽较训练前改善 +0.097，区间跨零。超长中位数多 4 B，只有 12 张仅差 1 B。已不足以继续放大训练。为核对未跑完的历史过程 GRPO，下一项在 64 组短训预算下给出匹配的策略梯度对照。

### Q15　顺序策略梯度，64 图短训


2026-12-29 07:49:27 UTC

在 583 张训练池按固定打乱顺序只取前 64 张，每图 4 条 32 步轨迹，学习率 0.00003。1 遍 64 次更新，8,156 张训练合成。57 图超长，7 图改写全部变差，较 Q10 +0.007 [−0.023,+0.049]。只作为短训起点对照。下一项保持图像、学习率、轨迹数与初始权重，换历史过程 GRPO，含终端码长和两遍更新。

### Q16　早期过程 GRPO，64 图短训


2026-12-29 07:54:03 UTC

固定 Q15 的同一训练前缀、学习率、起始权重和 256 条轨迹，原过程奖励，两遍合计 128 次更新。训练侧实际合成 8,204 张，真实打包 319 次（64 个 L、255 个非空末态）。55 图超长、1 胜 8 负。比 Q15 +0.0708 [−0.019,+0.211]，仍比 L 低 0.0918。一次比较改变了奖励、归一化、码长修正、更新目标与次数，不能独立归因给折扣或熵编码。早期首状态分支到此为止。转入原 ROI 模仿和补标路线。

### R10　bc


2026-12-29 07:59:09 UTC

G32 初代模仿，原始 32 轮，初始文件及数据相同，配置只改路径。第 1 轮训练 NLL 相同，验证 NLL 差约 2.75×10⁻⁶。两次均选第 23 轮，存档权重仅初始相同，选中张量最大绝对差 0.16066。新旧分别 −0.0761、−0.2596，45/64 交付文件相同，差 +0.183 [−0.067,+0.427]。本次 55 张超长。不能声称逐值复现。转到联合选择，先用硬标签 T0。

### R11　mainT0


2026-12-29 08:02:52 UTC

联合头 T0 硬动作标签，32 轮。与旧版初始化逐字节相同，训练脚本重设每种温度的种子。原先三种温度同一命令改为逐项运行，记录的额外诊断脚本清单不同。选第 10 轮，原版为 8。原版 −0.9474，重训 −1.2978 [−1.779,−0.882]，交付只有 4 文件相同。相对 R10 超长从 55 降至 9，55 张改写中 44 张变差。不能只优化通过率。接下来 T2，末轮另做同轮对照。

### R12　mainT2


2026-12-29 08:06:26 UTC

T2 的历史和本次都选第 10 轮，重训比历史低 0.0400，10 份文件完全一致。和 R11 同为第 10 轮，交付 −1.3014，与 T0 相差 −0.0036 [−0.296,+0.282]。本次 53 张改动中 43 张恶化。不能将联合头的失败归给是否用软标签。继续测试原先 T4 及同温度换头。

### R13　mainT4


2026-12-29 08:09:36 UTC

T4 仍在第 10 轮选中，旧版 −1.450，本次 −1.337，7 张超长、57 张交付改写。比同轮 T2 −0.035 [−0.407,+0.401]，比 T0 −0.039 [−0.416,+0.367]。当前差异明显小于各自相对 L 的损伤。不在这支上继续调温度。接下来 T2 直接卷积头。

### R14　convT2


2026-12-29 08:12:32 UTC

同温度 T2 换卷积头，按 NLL 第 4 轮对原版第 4 轮，历史 −1.014、重训 −0.904。比当前联合头第 10 轮高 +0.397 [0.044,0.830]，同时回退 26 张，对方 11 张。由于有选轮差异，下面依次用已有的五个末轮权重做同轮对照。

### R40　R10 固定第 32 轮


2026-12-29 08:13:25 UTC

初代 BC 末轮比所选第 23 轮低 0.318 [0.064,0.595]。超长回退由 55 降到 39，改写的 25 张中 20 张更差。更多成功改写加深负效应。下面对照联合硬标签同末轮。

### R41　R11 固定第 32 轮


2026-12-29 08:14:22 UTC

T0 末轮 −0.614，较按 NLL 选的第 10 轮 +0.684 [0.260,1.144]。真实交付与代理选轮不一致。虽改善，48 张改写中仍 35 张变差。固定第 32 轮比较 T2。

### R42　R12 固定第 32 轮


2026-12-29 08:15:17 UTC

T2 第 32 轮 −0.671，较本身第 10 轮 +0.631 [0.211,1.089]，同轮较 T0 −0.057 [−0.394,+0.301]。代理选轮影响比软化标签更明显。核对 T4 同末轮。

### R43　R13 固定第 32 轮


2026-12-29 08:16:12 UTC

T4 末轮 −1.005。同第 32 轮比 T2 低 0.335，比 T0 低 0.392，两个区间均跨零。50 余张改动仍有 39 张变差。验证不到提高标签温度的必要性。比较同温度 T2 第 32 轮的卷积头。

### R44　R14 固定第 32 轮


2026-12-29 08:17:05 UTC

卷积头 T2 第 32 轮 −0.261，比联合 T2 同轮 +0.410 [−0.038,+0.937]。但它有 39/64 张超长，联合只有 14 张；25 个成功文件仍有 19 张更差。两种头和三种温度都没得到可用的正交付结果。以下换状态版，两支使用相同的归档 T2 初始化，R12 只作完整路线参考。

### R15　control1


2026-12-29 08:21:19 UTC

归档的 T2 初始化，状态版 12 轮，无学生补标。新旧均选第 3 轮，64 份文件逐字节一致，−0.9592。50 个权重张量仅 1 个完全相同，选中张量最大绝对差 0.006414。归档训练后源目录已增加 aligned 等分支及参数，当前运行与原状态版网络描述相同，不能说源码或权重完全一致。下一项保持现有源码和同初始化，混入 r0 的学生状态。

### R16　state1


2026-12-29 08:23:55 UTC

同状态版、同一初态，加入 r0 共 2,252 个学生访问标签，训练配比 50%。选第 1 轮，−2.2210，64 份交付与原记录逐字节一致。相对未补标版本 −1.262 [−1.955,−0.620]，但选轮不同。先评估无补标第 12 轮，再测同轮加入 r0。

### R17　R15 第 12 轮


2026-12-29 08:24:52 UTC

无补标固定第 12 轮为 −0.7271。比第 3 轮选中权重增加 +0.232 [−0.023,+0.469]，仍有 38/64 比 L 差。下一项固定相同轮次，直接分离加入已访问状态的效果。

### R18　R16 第 12 轮


2026-12-29 08:25:56 UTC

加入 r0 的同第 12 轮交付 −1.347，相比自身按 NLL 所选第 1 轮好 +0.874，但仍比无补标的同轮 −0.620 [−1.288,−0.020]。全部走满 32，28 张超长。状态版的 50% 访问混合未救回路线。下面用对齐版的统一新起点，先测纯离线，不沿用这个状态版权重。

### R19　aoffline


2026-12-29 08:30:23 UTC

对齐版离线起点，不加载学生访问池，18 轮 4,356 次更新、195,192 个状态。第 14 轮交付 +0.180 [−0.164,+0.513]，64 个文件和原记录一致。较 R12 的跨结构增益不可拆成单一参数效应。下一项保持初始化、图序和更新次数，按 20% 概率替换成 r0 学生状态。

### R20　mild


2026-12-29 08:34:03 UTC

初始权重、图序与 4,356 次更新均和 R19 相同。按原采样器重放，195,192 份训练状态中替换为 r0 的有 39,177 份，20.07%。第 16 轮 +0.1848，64 份交付对上旧档。相对纯离线仅 +0.0044 [−0.345,+0.356]，不支持为此独立增加补标。下面按原 50% 替换。

### R21　align1


2026-12-29 08:37:41 UTC

50% 混合按同序重放为 97,763 / 195,192，实际 50.09%。初始检查点、图序、训练更新数及 NLL 所选第 14 轮都与 R19 相同。64 张文件复现原档。相对 L −0.2461，比纯离线 −0.4266 [−1.061,+0.121]。10 张额外的超长回退也说明多加访问标签不一定解决预算。下一项回到 20% ，使用 r0 和 r1 两轮访问。

### R22　align2


2026-12-29 08:41:27 UTC

18 轮的被替换总数和 R20 完全相同，39,177 份中 22,471 份来自 r0，16,706 份来自 r1。选第 16 轮时累计 34,766 份，两臂同起点、同批次、同学习率和图序。64 个文件复现历史。第二批访问替换一部分第一批后，−0.570 对 +0.185，相差 −0.755 [−1.055,−0.456]。两组都几乎或完全走满。只能判断无附加停止头下这份池的替换受损，未证明所有 DAgger 有害。跟进原有提示输入和独立停止头的作用。

### R23　guide1


2026-12-29 08:45:10 UTC

r0 20% 配比，固定的导数提示分支增加 534 个参数，动作可训练参数仍为 1,995 个。第 16 轮 64 文件再现，−0.0039，25 胜、14 平、25 负。同轮比无提示 R20 低 0.189 [−0.619,+0.253]。不单独推广提示。看相同提示在两轮访问上是否改变结果。

### R24　guide2


2026-12-29 08:49:48 UTC

相同两轮访问与 20% 份额，冻结导数提示，与 R22 同选第 16 轮。原档 64 份全一致。相对无提示 +0.557 [0.138,0.966]，但相对 L −0.013，也和一轮提示相差仅 −0.009。提示在这一条件能缓解退化，尚不能产生正净收益。接下来复用已有第 18 轮存档验证六种组合。

### R25　R19 第 18 轮


2026-12-29 08:50:44 UTC

纯离线对齐版末轮为 +0.0966，较选中的第 14 轮 −0.084 [−0.250,+0.057]。作为下一组同 4,356 次更新的离线基准。

### R26　R20 第 18 轮


2026-12-29 08:51:39 UTC

r0 20% 末轮 −0.1080。和无补标同轮均超长 11 张，差 −0.205 [−0.597,+0.217]，仍无收益证据。比较自身第 16 轮下降 0.293 [0.046,0.546]。检查高比例。

### R27　R21 第 18 轮


2026-12-29 08:52:31 UTC

r0 50% 末轮 −0.349，较纯离线 −0.446 [−0.849,+0.001]，较 20% −0.241 [−0.596,+0.109]。均跨零，不支持加大该份额。接下来对照同 20% 的两轮访问。

### R28　R22 第 18 轮


2026-12-29 08:53:31 UTC

两轮池 20% 第 18 轮 −0.572。较同一轮 r0 20% −0.464 [−0.788,−0.181]，较离线 −0.669 [−1.106,−0.221]。第 16 轮和第 18 轮方向一致。新增访问池在本条件不值得保留。下面核对同预算导数提示。

### R29　R23 第 18 轮


2026-12-29 08:54:30 UTC

r0 20% 第 18 轮用导数提示 −0.313，比无提示 −0.205 [−0.477,+0.063]，比提示版第 16 轮 −0.309 [−0.840,+0.187]。未见添加这项额外训练的正增量。核对最后一个两轮带提示条件。

### R30　R24 第 18 轮


2026-12-29 08:55:28 UTC

两轮池 20% 带提示第 18 轮 −0.076，比同配置无提示高 +0.497 [0.079,0.983]，仍未超过 L。提示的价值依赖于基础动作策略是否已受第二轮状态损伤。下一项只训练停点头，冻结 R19 入选动作。参数文件与旧档不同，因此依据这次的权重重新采集训练停点标签，确保每个标签适用于这一次的动作。

### R31　R19


2026-12-29 08:58:05 UTC

按新动作权重重采训练 563 张、验证 16 张的标签，核对 16 个冻结张量原样保留，只更新 273 参数。按原方法训练 60 轮，选第 2 轮。64 份实际交付与历史完全相同。相对 R19 +0.491 [0.249,0.802]，达到 +0.671，64 张均缩短，超长 10 → 4。若去掉旧教师标注时对全图的 1% 限制，标签会改变 28/563 和 1/16。交付不用该限制。下一项在两轮访问动作 R22 上同样单独加停止头。

### R32　R22


2026-12-29 09:00:59 UTC

R22 上只加 273 参数的停点头，选择第 54 轮，16 个动作权重张量逐值不变。历史 64 文件全部复现。相对 R22 多 +1.448 [0.939,2.000]，达 +0.878。全部缩短，尝试 32 → 10.42，实际交付 29 → 9.58。去除标注阶段的全图门槛会改变 18/563 和 0/16 标签。和同样有停点的 R31 差 +0.207 [−0.084,+0.481]，不足以说明额外状态补标稳定有效。以下独立复做原 30% 采集分支，从各轮的原始父策略出发。

### R01　30% 路线


2026-12-29 09:04:43 UTC

原有学生访问池抽取 1,974 / 6,580 例。首轮重训从归档 align2 出发，动作第 1 轮、停止第 54 轮，与存档完全一致，9 个权重和 64 个交付文件逐字节一致。相对 R32 −0.037 [−0.366,+0.292]，与 R31 差 +0.169，区间也跨零。暂不认为追加标签有效。接续历史第 2 轮访问缓存。

### R02　30% 路线


2026-12-29 09:08:06 UTC

第二轮累计 3,984 个访问标签。重训按动作第 2 轮、停止第 59 轮选择，9 份权重及 64 份交付均重现。+0.744，较 R01 −0.097 [−0.481,+0.248]，较 R32 −0.134。标注量增加后点估计继续下行。复查同样动作预算的最后一轮。

### R03　30% 路线


2026-12-29 09:12:38 UTC

第三轮 5,828 个访问标签，学生状态在每轮训练中的实际占比升至 35.0%。动作和停止取第 8、59 轮。9 个权重及 64 份交付全同。+0.477，较 R02 −0.267 [−0.520,−0.027]，较起点 R32 −0.401 [−0.799,−0.033]。R04 起原动作训练由 12 改为 30 轮，此后按整轮路线核验，不解释成标签剂量单因素。

### R04　30% 路线


2026-12-29 09:18:45 UTC

新增至 7,833 个累计访问状态，动作训练预算也从 12 改为 30 轮，选择第 28 轮，停止第 60 轮。12 个存档及 64 个交付文件完全相同。+0.268，较 R03 −0.209 [−0.507,+0.063]，较 R32 −0.610 [−1.074,−0.200]。未见加预算逆转退化。核对历史第五轮。

### R05　30% 路线


2026-12-29 09:26:00 UTC

9,743 个累计访问状态，动作 30 轮只入选第 1 轮，头取第 60 轮。12 权重、64 份交付全同。+0.348，比 R04 回升 0.080 [−0.196,+0.312]，低于 R32 0.530 [0.125,0.974]。依旧缺少延长这条路线的证据。按原预算只完成第六轮，之后核查原始随机初始化分支。

### R06　30% 路线


2026-12-29 09:34:22 UTC

最后一轮动作第 18、停止第 1 轮。12 份权重和 64 份文件相同。+0.567，比 R05 +0.220 [−0.062,+0.514]，比起点 R32 −0.310 [−0.843,+0.144]。全分支共 11,665 个累计访问状态，63 份权重和 384 份文件比对成功，六轮实际结果均未超过起点。到此结束累计 30% 分支，转原先随机初始化的同标注预算对照。

### N11　N01 动作 last，停点 60


2026-12-29 09:39:20 UTC

原 N01，从随机初值学习，采集池保留学生会主动停止的状态。训练索引、每轮更新及配置已核对。31 个动作检查点（含初始化）中 4 个逐值同，末轮有差异，已用新动作重新生成停点再训练。相对 L +0.641，64 文件与解码亮度均对上历史。低于 R32 0.236 [−0.150,0.623]，跨体系差不能归入单一变量。下一项仅更换强制 32 步的访问池。

### N12　C01 动作 last，停点 60


2026-12-29 09:44:17 UTC

C01 采集忽略两种停止信号，训练仍每轮 13,555 状态、30 轮，推理有正常停止。动作只有初始完全相同，新模型重算停点。交付和解码 64 份均复现。+0.886，比 N11 高 0.245 [−0.049,+0.575]，比 R32 只高 0.009。先看半数训练图强制延长能否呈现同一方向。

### N13　M01 动作 last，停点 60


2026-12-29 09:49:20 UTC

M01 采集时 282 图强制走满，281 图正常。模型末轮偏离旧权重，已重算停点。新 +0.7173，旧 +0.7230；60 份交付、60 个亮度哈希相同。4 张不同均两边实际改写，非回退切换。比正常高 0.076，比全部延长低 0.169，区间都跨零。下面保持这个池和逐轮抽样一致，检查继承动作权重而非随机初始。

### N14　W01 动作 last，停点 60


2026-12-29 09:54:31 UTC

同一 M01 标注池、同状态索引、同学习率，两个动作学生都更新 4,515 次，其中 t≥16 状态读入同为 30,494 次。继承权重而非随机起步，+0.736，差 +0.019 [−0.235,+0.296]。64 张交付和亮度重现历史，末轮参数不完全一致。继续第二轮正常采集，核对累计访问是否改变态势。

### N21　N02 动作 last，停点 60


2026-12-29 09:59:32 UTC

N02 同一 30+60 末轮口径，重复正常停止的访问池，+0.787。比第一轮 +0.145 [−0.129,+0.446]。动作初值改为第二轮配对种子，访问采集策略也变了，不能独立归因给池扩大。64 份交付和亮度均一致，31 份动作参数只有 2 个完全相同。核对同一新起点的强制延长。

### N22　C02 动作 last，停点 60


2026-12-29 10:04:29 UTC

C02 强制延长采集，64 份交付和亮度相同，+0.6925。比第一轮降 0.194 [−0.109,+0.506]，比同轮 N21 低 0.094 [−0.243,+0.411]。第一轮强制延长点估计较高，第二轮反向，不宜设为默认。以下复核半数延长。

### N23　M02 动作 last，停点 60


2026-12-29 10:09:24 UTC

M02 半数延长，重新训练末轮得到 +0.669。比上一轮 −0.049，比同轮正常 −0.118，比同轮全延长 −0.024，配对区间均跨零。64 份交付完全复现。下一项在相同混合池上仅换继承初始化。

### N24　W02 动作 last，停点 60


2026-12-29 10:14:30 UTC

W02 与同轮 M02 保持访问索引、学习率及 4,520 次更新完全相同，末轮 +0.523，对 M02 −0.146 [−0.371,+0.056]。第一轮与第二轮继承方向相反。八组真实交付与归档验证哈希重合 508/512，全部末轮动作参数有微差，均按本次动作再采停点。下一项单独固定历史 N02 选中的第 16 轮，对照 60 轮停止头。

### N25　N02 动作 16，停点 60


2026-12-29 10:15:44 UTC

历史 N02 第 16 轮动作固定，仅重训停止头第 60 轮。权重、64 份交付、解码亮度均逐值相同。+1.018，比新末轮 N21 多 +0.232 [0.009,0.478]。这 64 张原来属于 80 张选轮集，不能据此把 +1.018 当作未见评测。固定该原始动作和同一停点缓存对照第 30 轮。

### N26　N02 动作 16，停点 30


2026-12-29 10:16:54 UTC

同一历史 N02 第 16 轮、同端点缓存，停点头仅训练 30 轮为 +1.0178。比 60 轮 −0.0007 [−0.045,+0.049]，38 份交付相同。减半已接近原均值。检查原记录中的 120 轮。

### N27　N02 动作 16，停点 120


2026-12-29 10:18:07 UTC

延长至 120 轮后 +0.9919，比 60 轮 −0.0266 [−0.091,+0.015]。虽少 2 张超长，整体没有改善。保留唯一剩下的旧配置 240 轮作最终核对。

### N28　N02 动作 16，停点 240


2026-12-29 10:19:34 UTC

N02 的第 16 轮与 30 至 240 轮停点共用同一份端点数据，最后的 240 轮 +0.962，比 60 轮 −0.057 [−0.141,+0.003]。历史 664 同样无单调改善。可以保留及时停止这个机制，排除反复延长停止头训练。ROI 直接动作分支到此。以下只从同一起点重做 R4 原四种分块奖励各两个训练轮。

### B01　仅当前块


2026-12-29 10:32:54 UTC

只用当前块。原先与重训均从同一权重起跑，除轮数与整段日程哈希外配置一致，训练源码、图序和采样种子逐项同。第 1、2 轮中训练交付分别有 2、1 条不同，9,328 个优势均无超过 10⁻⁶ 的差异，重算新轨迹奖励与优势最大误差 8.3×10⁻¹¹。权重最大绝对差 3.54×10⁻⁵。第 0、1、2 轮的三批开发文件全部和历史一致。第 2 轮 +1.635，相对起点 −0.084 [−0.205,+0.026]。检查逐块归一化后折扣。

### B02　逐块标准化后折扣 0.9


2026-12-29 10:45:52 UTC

逐块归一化后折扣。训练源码、初始参数、图序和种子同旧档。第 1 轮 12、第二轮 896 份后缀交付与旧档不同，优势有 88、2,712 项差异大于 10⁻⁶。重算优势最大误差不到 7×10⁻¹¹。第 1 轮开发同 62 张，第 2 轮同 43 张，重训 +1.630，较原记录 +0.081。新结果比 B01 −0.005 [−0.108,+0.073]，比 E00 −0.088。按非逐值复现记录，不拿差异当公式收益。比较先折扣再归一化。

### B03　先折扣 0.9 后标准化


2026-12-29 10:58:41 UTC

先对原始回报按 0.9 折扣，再做组内标准化。第 1、2 轮相对旧档训练后缀改 4 与 294 份，优势差超过 10⁻⁶ 的有 40 和 1,415 项，按记录重算最大误差 5.6×10⁻¹¹。开发同 64 与 54 张，重训末轮 +1.688，比档案 +0.0068。比起点 −0.030 [−0.109,+0.055]，对 B02 +0.058 [−0.042,+0.189]，暂未发现先归一化或先折扣的稳定优势。最后核对无折扣。

### B04　先全程累加后标准化


2026-12-29 11:12:04 UTC

无折扣累计后标准化。前两轮后缀交付有 2 和 1 份与原记录不符，开发文件 128 份全部一致。第 2 轮 +1.684，B04−B03 −0.0045 [−0.044,+0.033]，相对起点 −0.035。四种公式的同预算重训均低于起点，保留旧 38 轮交叉核对，不再延长这些分块奖励。转入对原版响应、残差、Delta 配套参数的独立复现。

### J01　重训原配套网络 world


2026-12-29 11:13:02 UTC

卷积标定训练 40 轮，含初始化的 41 份指标去掉计时后全部一致。7 个张量、world.pt 和 65 MB 的 estimates.pt 都逐字节相同。记录中的 train_response.py、impulse.py、template_world.py 源码哈希和历史有差异，功能结果仍精确一致。用这份新 world 继续原空间响应标定。

### J02　重训原配套网络 spatial


2026-12-29 11:14:41 UTC

以 J01 逐字节复现的 world 为初始化，32 轮训练及第 0 轮共 33 条指标完全一致。15 个张量及模型文件、208 MB 空间响应表全部逐字节核对。原位置响应可直接复用。接下来重建 Latent 初始误差预测器。

### J03　重训原配套网络 latent


2026-12-29 11:19:32 UTC

Latent 的 10 视图 8000 步重训与历史保存的 22 条指标全部一致。第 4800 步重新入选，31 个张量和权重文件逐字节相同。接下来直接用本次 J03 产物独立重训 Gain。

### J04　重训原配套网络 gain


2026-12-29 11:25:18 UTC

用新 J03 接 12 个视图、8000 次更新，原算法仍选第 1200 步。23 条精度、损失和选轮记录均一致，校准前后各 35 个张量及两份文件在服务器和工作区逐字节核对通过。这确认了 E00 中原版 Gain 的来源。下一个复现历史 Split，和同预算干预的 G02 至 G04 分开。

### J05　重训原配套网络 split


2026-12-29 11:30:42 UTC

旧 Split 训练 6400 步，按原验证指标入选第 100 步。19 条记录、77 个张量及文件完全相同，也正是 P03、P11 和 P13 使用的文件。它和本次 G02 至 G04 的末轮策略有明显选轮差异。原版复现通过。下一项重做 R4 的 Delta 增量网络。

### J06　重训原配套网络 delta


2026-12-29 11:37:32 UTC

训练脚本、R4 配置、4378/235 条样本数、6000 步和选中第 4000 步都一致。首步的 uncertainty_ratio 已有约 6×10⁻⁸ 差异。17 条记录没有一条逐字段相等，入选损失评分差 +0.000123，21 个权重张量最大差 0.01378。按配套网络核验方案，仅用这份重训 Delta 换入 E00，检查 64 张实际交付。保留差异，不重复训练。

### J07　重新生成 Delta 后的原版交付


2026-12-29 11:38:40 UTC

只换重训 Delta 后，64 张交付有 48 张逐字节相同。提升由 +1.71836 变为 +1.63867 dB，差 −0.0797 [−0.1831,+0.0031]，7 张改善、9 张变差。和不启用 Delta 的 E03 相比，点估计高 +0.206，区间含零。归因分析保留冻结原版，重训结果单列。随后按预先登记的开发集核查，排查直接学生对旧增量网络的依赖。

### X01　直接长训关闭原 Delta，种子 1729


2026-12-29 11:39:45 UTC

1729 同一权重下，去掉原 Delta 后 +1.488，较 M07 −0.212 [−0.492,+0.044]，32 胜、2 平、30 负，说明大误差图主导方向。两份文件相同，交付无超长。依预登记对下一种子 2718 复查。

### X02　直接长训关闭原 Delta，种子 2718


2026-12-29 11:40:52 UTC

2718 关闭 Delta 后 +1.380，比同权重的 M08 −0.077 [−0.411,+0.260]，29 胜 35 负。两个种子点估计都下降，但效应大小不同。按既定上限只再核对 3141，并用三组配对结果共同判断。

### X03　直接长训关闭原 Delta，种子 3141


2026-12-29 11:41:57 UTC

3141 为 +1.423，较 M09 −0.101 [−0.311,+0.120]。合计三个不带 Delta 的同权重版本平均 +1.430，低于保留 Delta 时的 +1.560，图像和种子同时重采样的差值区间 [−0.392,+0.128]。纯动作直训可以运行，但目前不把删除旧 Delta 也算作无损。按计划停止本项，转回周六独立路线。

### SA01　alternative TControl18


2026-12-29 11:45:15 UTC

原版 32 张搜索全部写完。独立导出时 Python 优先导入了主线同名的 fit.py，导致找不到 dynamic_train。保留状态码 1 和日志。仅修复后处理的模块路径，另设 SA01R 从已经完成的文件重读解码，不再执行搜索。

### SA01R　导出 TControl18


2026-12-29 11:45:46 UTC

旧 L 每轮 18 个单动作、上限 16 轮，32 张全部跑满。512 轮轨迹和 32 个文件与归档完全一致，+4.7631 [4.1365,6.0459] dB。每图平均求解 3.96 秒，合成 305 个样本，平均试码 1.5 次，11 张选择较早的候选。下一组固定 16 轮，增加 6 个配对候选。

### SA02　alternative TPair16


2026-12-29 11:49:12 UTC

加入 6 个配对候选后提升到 +5.5742，较 SA01R +0.8111 [0.459,1.077]，30 胜 2 负。504 轮轨迹及 32 个最终文件完全复现。每图平均 4.51 秒、合成 394.75 个样本、21.09 个净修改。候选总量和一次可改坐标数都变了。下一组按旧方案将直接与省码候选增至 16 和 8，运行上限 32 轮的长 Z。

### SA03　alternative TLongZ


2026-12-29 11:54:48 UTC

原长 Z 32 图 +6.1107 [5.438,7.237] dB，每图 8.58 秒、中位 8.73 秒、P90 8.83 秒。1000 轮轨迹和文件全部相同，平均执行 31.25 轮，合成 782.25 个样本、真实候选试码约 1.7 次。18 张的交付点早于末轮。下一项用相同 32 轮上限、每轮 24 个候选的配对搜索，对照候选构成。

### SA04　alternative TPair32


2026-12-29 11:59:53 UTC

与 SA02 相同的 504 个前缀逐轮一致。32 轮上限 +6.6742，相对 16 轮 +1.100 [0.639,1.485]，相对每轮同 24 个候选的长 Z 多 +0.564 [0.098,0.963]。851 个轨迹步骤和全部码流复现。平均提前终止到 26.59 轮，每图 7.55 秒，中位数 8.56 秒。质量和搜索代价都高，不能直接当作廉价学生的性能。转入旧 A 上的单次变换。

### SA05R　alternative Aone_Sharp


2026-12-29 15:45:33 UTC

重新编码和解码的 664 个候选全部与旧文件一致，断线之前的前 32 个也逐字节相同。无回退 −1.734，560 张超长，单纯回退 −0.204 [−0.289,−0.131] dB。输入锐化不再保留。按用户恢复后提出的问题，先顺序执行事前登记的训练必要性对照，再继续 A 复现。

### X04　只固定动作斜率


2026-12-29 15:48:33 UTC

与 M07 初始模型和 3374 次更新的图像顺序、候选数量及长度一致。固定动作动态斜率、让停止修正继续学习时仍得 +1.106，比 M07 低 0.594 [0.282,0.923]，22 胜 42 负，平均保留修改 19.27 → 6.33。完整重训能弥补部分即时关闭的退化，但没有保住主要质量。下一项只冻结停止斜率。

### X05　只固定停止斜率


2026-12-29 15:51:40 UTC

只冻结停止动态斜率得到 +1.540 dB，较 M07 −0.160 [−0.361,+0.036]，29 胜 5 平 30 负。减去 485 个可训练参数仍能保留 18.91 次编辑，但不确定损失是否可接受。这里没有删除停止头本身。动作斜率的证据更强。接下来用累计 12800 步解决起始误差模型训练量不等的问题。

### X06　连续 Gain 12800 步


2026-12-29 16:01:38 UTC

从零训练 Gain，前 6,400 步的抽样校验、初始及第一步验证分数相同。连续训练到 12,800 步，检测区误差比 0.556 → 0.548，交付从 +1.278 变成 +1.215 dB，差 −0.063 [−0.402,+0.284]。比 G01 低 0.483 [0.169,0.817]。单纯延长没有明显收益，G01 仍混有预训练目标和选轮差异。下一步只比较同预算单段与两段 Gain，隔离中途重置优化器及学习率的影响。

### X07　Gain 接 Gain


2026-12-29 16:08:16 UTC

同为 12,800 次更新、同一裁块顺序，切成两段训练 Gain 并重置优化器和学习率，交付 +1.294 dB。较连续训练 X06 +0.078 [−0.127,+0.304]，27 胜 11 平 26 负。相较 6,400 步 G05 也只高 0.016 [−0.394,+0.391]。目前不支持为此增加训练阶段。下一项只把首段换成同预算同损失的 Latent，继承权重后仍按相同后半段训练 Gain。

### X08　Latent 接 Gain


2026-12-29 16:14:58 UTC

相同总步数、裁块流、损失和调度，仅把第一段换成 Latent，再按原继承规则训练 Gain，末轮交付 +1.427。较两段 Gain 高 0.133 [−0.190,+0.458]，较连续 Gain 高 0.211 [−0.163,+0.586]。误差比降到 0.4835，和 G01 的 0.4742 接近，文件仍低 0.271 [−0.549,+0.044]。旧 Latent 值得复用，新建时是否必需尚不明确，原预训练含不同损失和选轮。停止这组三项。按计划用 M07 自己生成 Delta 训练轨迹，检验旧 R4 动作权重是否还需要。

### X09　直接学生自己产生轨迹


2026-12-29 16:22:17 UTC

只换采集策略，训练 4,443 个块后状态，开发 237 个，按原规则选 4,000 步。M07 配自己采集的 Delta 得 +1.428，对照原 Delta +1.700，差 −0.272 [−0.660,+0.062]，33 胜 6 平 25 负。对比无 Delta 的 X01 差 −0.060 [−0.508,+0.341]。能去掉旧动作权重的依赖，但没有保真证据。训练状态随策略变化，旧 Delta 本身重训也有数值差异，暂不归因于标签来源。下一项只更换为预先指定的 X06 单段 Gain，不根据分数选预测器。

### X10　自采 Delta


2026-12-29 16:23:17 UTC

固定 M07 和自采 Delta，把原本带标定系数的起点网络替换为从头训练的 X06，交付 +1.432。较 X09 +0.004 [−0.293,+0.246]，只有 1 个文件相同。与同一学生配原预测器和原 Delta 的 M07 差 −0.268 [−0.660,+0.090]。不能把此处的近似持平解释成单独取消旧预训练无损。最后按计划仅删除自采 Delta，同时对照使用原 Gain、无 Delta 的 X01。

### X11　无 Delta


2026-12-29 16:24:29 UTC

M07 加 X06 单段 Gain、无 Delta，交付 +1.047，较 X10 −0.385 [−0.642,−0.118]，较同样无 Delta 但是用原 Gain 的 X01 −0.441 [−0.777,−0.148]。平均保留 24.69 次修改，比 X10 多 3.86 次。最短整套方案未保住质量。八项同时区间下 X11 仍在零以下，未完全低于 −0.10 门槛。只有 X04 符合预先设定的明显代价标准。结束这组诊断，不追加训练或测试集筛选。回到周六 A 支线，按原序测 Feed。

### SA06　alternative Aone_Feed


2026-12-29 16:28:55 UTC

Feed 的 664 份新文件全部匹配历史。相对原 A 不限长 +0.482，456 张更长。仅按字节回退后 +0.1285 [0.0534,0.2105]，较 Sharp 高 0.333 [0.226,0.447]。真实合成后再分析只保住有限增益。下一项直接按梯度修改单系数，量化这次反向传播是否值得。

### SA07　alternative Aone_Unit


2026-12-29 16:33:54 UTC

Unit 的 664 个候选重新编码后全部与旧文件相同。只改一个系数，不限长 +0.803，101 张更长。按字节回退 +0.687 [0.619,0.760]，比 Feed 高 0.559 [0.452,0.661]，443 胜 75 平 146 负。说明针对预测区域的局部定向修改比简单回灌更有效。Unit 仍要实际合成和反向求导，不能计入零重建主线。下一项按原来五步的 Gao 方法，分别算码长与交付结果。

### SA08　alternative A5_gao


2026-12-29 16:51:15 UTC

五步 Gao 新生成的 664 个 CEL1 码流全部重现。均时优化 0.625 秒、试写验证 0.229 秒。原始目标差 −0.093，257 张超长。单按字节回退后 −0.087 [−0.179,+0.009]，比 Unit 低 0.774 [0.661,0.886]。不能把旧 cap 的 +0.121 归给五步修改。停止该类实验，接下来按原 663 张输入缓存复训 100 轮后滤波器，区分网络解码和侧信息的贡献。

### SA09　cnn


2026-12-29 16:52:29 UTC

用原 663 张训练图、预测区域和原训练缓存重训后滤波器。36,460 个参数，100 轮的非耗时字段 100/100 一致。输入清单、训练设置、模型信息和最后权重逐字节相同。先固定这一网络，不做额外拟合。下一项按旧方法重拟合残差块的幅度阈值。

### SA10　block


2026-12-29 16:52:50 UTC

663 张原训练图重新拟合，从 11 个候选再选出幅度阈值 20，整份 fit.json 与历史逐字节一致。阈值保持冻结，转到同一训练集的折叠重建参数拟合。

### SA11　fold


2026-12-29 16:53:14 UTC

从原训练输入重算 500 张拟合和 163 张验证的折叠恢复，重新选择 2 比特、步长 4、开启纹理，拟合系数及全部候选记录与旧文件完全相同。接下来在固定训练子集确定背景量化死区，不使用评测数据选参数。

### SA12　rate


2026-12-29 16:54:36 UTC

96 张训练子集上逐张实码计算 11 个量化死区，重新得到 0.008，含预估附加数据后合计比参考多 87 字节。1,056 个候选长度、摘要、选择及整个参数文件与历史完全相同。训练侧四项已核对。下一组从原图重建 A 的 664 份基准码流，供全部 A 对照按图限长。

### SA13　run A


2026-12-29 16:57:34 UTC

664 张原始 FTIC-A 共 570,583 字节，每份文件的字节数、哈希、解码亮度、目标与背景误差都和历史一致。以实际重做的 A 替换由 PSNR 反推的基线，四个单次或五步方法的文件与比较结果仍一致。接下来固定这些传输字节，只在接收端加不带侧信息的后滤波器。

### SA14　run Blind


2026-12-29 17:00:31 UTC

SA14 的 664 个传输文件均与重新生成的 A 相同，预测区盲后滤波后的亮度和误差与历史逐项相同。全体目标 −0.747 [−0.858,−0.635]，背景 −0.072 dB，215 胜 449 负。这个后滤波器单独使用会退化。下一项用一个真实残差采样给接收端，统计增加的字节及其收益。

### SA15　run One


2026-12-29 17:04:05 UTC

每个预测连通域传一个采样，重做的 664 个文件、解码亮度及误差与旧值相同。主流均为对应 A，另多 3,634 字节，原始 +0.591 [0.553,0.633]。664 张都更长，按图回退全部归零。接下来改为三个采样，保持主流和恢复方式。

### SA16　run Three


2026-12-29 17:07:34 UTC

每个预测连通域由一个增至三个采样，实际多传 1,980 字节，比 SA15 多 +0.805 [0.754,0.862]。相对 A 原始 +1.396，总计多 5,614 字节，逐图均超长，字节回退后为零。主流与附加信息边界逐一复核。接下来固定 Three 的每张文件，接收端改用重训的引导后滤波器。

### SA17　run Guided


2026-12-29 17:11:20 UTC

SA17 与 SA16 的 664 份文件逐字节一样，只在接收端切换为训练好的后滤波器。目标 +1.396 → +0.685，差 −0.712 [−0.863,−0.552]，背景 −0.072 dB。盲滤波和带三个采样的后滤波在这套模型上都不保留。接下来不增加附加字节，改用残差块表示。

### SA18　run Block


2026-12-29 17:15:03 UTC

同为 576,197 字节，逐图与 SA16 的长度 664/664 相同。Block 相对 A 原始 +1.931，比三个采样再高 0.534 [0.454,0.622]，说明这套残差表示选择有用。但每张都比原 A 长，按图回退没有保留下来。下一项用同长度的折叠信息，只用中心值恢复。

### SA19　run Center


2026-12-29 17:18:10 UTC

以折叠侧信息的中心值恢复得到 +0.555，和 SA16 逐图字节相同，低 0.841 [0.704,0.980]。664 张相对 A 均超长。下一项保持 FM24 每个文件不变，在解码端使用原训练集拟合的折叠展开参数，分离接收端的增量。

### SA20　run Fold


2026-12-29 17:21:25 UTC

与 SA19 的 664 个 FM24 文件逐字节相同，折叠展开把原始增益由 +0.555 改到 +0.708，增加 0.153 [0.107,0.202]。有独立解码收益，幅度仍不及相同长度的 Three 和 Block。旧 A 主流不变时，全部叠加方案在逐图限制下仍然需要回退。接下来仅改变背景量化，检查能省多少字节及单图长度分布。

### SA21　run Slim


2026-12-29 17:24:46 UTC

背景死区 0.008 将总字节 570,583 降到 565,190，节省 5,393。477 张变短、127 张不变、60 张更长。目标 −0.009 [−0.019,−0.002]、背景 −0.057 dB。可省出合计侧信息接近的预算，但分布不均。下一项加回同样的三个采样，比较每幅图真正能否容纳。

### SA22　run Aligned


2026-12-29 17:28:28 UTC

Slim 加三个采样，原始 +1.386，570,804 字节。合计仅多 221，但 415 张合计缺 3,113，229 张合计富余 2,892，20 张恰好相等。在同图限长下保留 249 张，+0.677 [0.590,0.766]。下一项保持同一传输文件，只改用学习的后滤波器，复核背景量化会不会改变后滤波的结论。

### SA23　run AlignedNet


2026-12-29 17:32:05 UTC

传输文件与 SA22 逐字节相同，附加学习后滤波后从 +1.386 到 +0.673，下降 0.713 [0.553,0.864]。逐图回退后 +0.091 [−0.038,+0.225]、背景 −0.103 dB，均逊于直接恢复。背景量化没有改变这个后滤波器的方向。下一项换残差块，保持同一主流和附加数据长度。

### SA24　run BudgetBlock


2026-12-29 17:35:46 UTC

新编码的 BudgetBlock 和 SA22 逐张等长，原始 +1.910，比 SA22 高 0.525 [0.447,0.611]。415 张回退后 +0.860 [0.752,0.972]，246 胜 415 平 3 负。回退后相对 SA22 高 0.183 [0.126,0.243]。不足以改变原格式零重建的主线选择。下一项同样的背景预算改为折叠中心恢复。

### SA25　run BudgetCenter


2026-12-29 17:38:49 UTC

使用同样的背景量化与附加长度，中心值恢复 +0.552，比 Aligned 低 0.834 [0.696,0.971]。415 张回退后 +0.164。最后一项沿用相同传输信息并用已核验的拟合参数展开，核对是否复现未调背景时的解码收益。

### SA26　run BudgetFold


2026-12-29 17:42:01 UTC

与 SA25 的 664 个文件完全相同。展开后 +0.697，原始比中心恢复高 0.146 [0.100,0.193]，限长后 +0.234 [0.182,0.289]，比限长中心恢复多 0.070 [0.036,0.107]。A 共 18 种条件 11,952 个文件，5 组相同传输内容的配对和字节边界全部核对。连同四组 L 搜索总计 12,080 个文件。A 的原始增益依赖附加码流，按图回退会损失收益。完整结束原计划，不追加试验。

