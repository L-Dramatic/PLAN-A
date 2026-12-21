# PLAN-A 第 040 轮 · 不让评测和参考共用训练子集，反转还在吗？

给本地 Codex。只执行 040，完成后停止。原仓库、原授权、仅本地 CPU。复用 039 同一批候选分数和同一组查询，新增训练、重算归因、实验数据下载、付费均为零。不得读取 MNIST、201 个留出目标、GPT-2 或别的实验库。旧轮的锁、数据和结论保留。本文件是任务设计，未执行。

## 1. 本轮要消除的疑点

[039 报告](https://github.com/L-Dramatic/PLAN-A/blob/23e5971f19c7446bc78f1da978d45941d22c7778/reports/039/REPORT.md)表明，CIFAR-10 / ResNet-9 / TRAK-10，固定 64 个训练子集，副本数从 2 变 3，原论文完整 Spearman LDS 的 RMSE 对随机 64 个目标的组内参考下降 7.6112%，对全部 2,000 个目标的参考上升 49.9597%。两档各用 128、192 份训练读出，均复用前两份。原参考 H0 与候选用不同物理训练读出，但同一个训练子集的不同训练副本可能同时出现在两边。比较的是给定经验库下对有限参考的均方误差。不能表述成普遍训练规律、独立模型训练次数或已知真值。

**唯一主判**　只换参考为 Hout，删除参考中候选使用的全部 64 个训练子集，不改候选。原式在 64 个目标上仍受益、在 2,000 个目标上仍受损吗？

这是一项同库、预先规定的参考敏感性检验。训练子集编号互斥仍可能共享底层样本、任务、查询和归因源。Hout 与候选由互补抽样形成，并非独立抽样。Hout 也是带噪声的参考。单独设同尺寸随机参考 Hrand 观察减少行数的影响，禁止看完后换主判。

以下均为次要问题，分别作答。

1. 同一组候选对 H0、Hrand、Hout 的风险差移动，能否用参考均值和相关性的改变解释？
2. 从完整评分的非线性表达式，能否在不拟合小组结果的条件下，更准确地预测第三份读出减少了多少查询抽样方差？只对 Orig 做这一项。先封存全量预测，再算新参考的小组误差。
3. Ratio 和更简单的 Plug 带来的效果能否保留？须分开报告同一种规则增加副本的效果和同一预算更换规则的效果。任何次要结果不影响主判。

## 2. 为什么选这个实验

以下是 **看完 039 后的探索**。不改 039 判定，不算 040 的未见证据。先运行附录 A 复算。

- 按 039 每次模拟 b 的两单元、各自查询组的平均平方损失差，512 对中有 415 对在 64 个目标受益、全量受损，反向 0 对，两端都受益 55 对，两端都受损 42 对。它们是模拟配对，非独立训练库。
- 对同一 b、归因单元 u、目标数 k，记误差 e=S−H。在 k<Q 时有 J=64 个独立生成的随机排列，排列之间允许抽到相同查询。令 Vq=J/(J−1)·[mean_j(e²)−mean_j(e)²]，C=mean_j(e²)−Vq。k=Q 时 Vq=0，C=e²。这样 Vq 无偏估计给定 b,u 的查询组方差，C 无偏估计条件均值的平方。C 可因抽样为负，不能截零，也不能把它直接叫作总体偏差平方。逐项三减二，再对单元、b 平均。
- 在 039 主线上，八档 ΔC 在 +33.344 到 +34.584，ΔVq 从 −132.963 变为 0，单位 10⁻⁶。Ratio 的 ΔC 在 −6.287 到 −5.017。Orig 的 ΔVq/(1/k−1/Q) 在七个非全量点约为 −0.008932 至 −0.008694，038 的旧近似为 −0.00765449。旧预报低估小组方差收益。逐点看，Δ(k)−Δ(Q) 与旧斜率预测的差在七档都为负且各自的 ±3 MCSE 区间不含零，七个点高度相关。
- 旧预报在原 16 条曲线的 112 个非全量点与点估计同号，普通秩近似 111 个。两者在 108 个方向明确的点都同号。七档等权 MAE 再对曲线等权为 5.6543 与 6.9910（×10⁻⁶）。主预报 14/16 条 MAE 更小。应研究量级误差，不能把 112 格当作 112 个独立试验。
- 对左减右的风险差 Δ，所有组参考统一平移 δ 后，Δ′=Δ−2δ·mean(S左−S右)。主线 64 与 2,000 的点估计变号所需 δ 约 −0.0122294、+0.0042523，192、256 仅需 −0.0009820、+0.0004970。这个压力测试不说明参考实际存在偏移。点估计原先在 192 至 256 间变号，256 的区间含零，不能宣称精确定位到 214。
- 039 两种校准各自的三减二在 64/64 格明确改善。128 个同档 Ratio 对 Plug 的比较中，Ratio 明确胜 11、负 61、未分清 56。11 次胜利都来自 CIFAR P，其中 32 行 2 次，64 行 9 次。不可只拿最好的主点当通用收益，也不可由此推导 Plug 在每个条件都更好。

## 3. 先核对旧任务和输入

查 git status、分支、远端与断点，读 AGENTS.md、HANDOFF.md、根任务、039 报告。实验提交 `23e5971f19c7446bc78f1da978d45941d22c7778`。其后 `12aaeffdfb31f5de92860883c0db71bac7062347`、`89dfd95fc040561de6bbce0f011e89e0f1f13d74` 是脱敏对话同步。保留后续用户修改。按实验提交中 CODEX_NEXT.md 的 Git 原字节归档 `reports/039/TASK.md`，已有则核对。以本文原文为根 CODEX_NEXT.md，维护旧链接。039 的 REPORT.md 需改归档链接时先核原字节，在 040 清单记录链接修改。若 040 已完成，核验收据不重跑。只复用读出，不向旧 runs 追加或修复。

| 039 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `77d3769e687d9c7ffaa66ce50cdf1e8863b6bc6fd660e3d5a1fa3d96343742ef` |
| `reports/039/REPORT.md` | `68378d89bb80134d872b8817f4fd3082882c7d4dd8760470eaf064303c4f4aa8` |
| `reports/039/checks.json` | `67a17f2e9345472acc43f0be3c9d938bcf72fb4f2f66feb2561ac0ab25d69fcb` |
| `reports/039/summary.csv` | `5167d019716cf7f4e97f8e63f7a6a3c249835ae2a645e3662eec5901963d8b3f` |
| `reports/039/forecast.csv` | `bb4b37e2e0bb63ef7819c28ec8c54a82d85bc2311559a6b3475088d1fbb18374` |
| `reports/039/components.csv` | `1132a793a17f629a09910cf5b44be8a84c291cab1f27272de3acd83811e7145f` |
| `reports/039/reference.csv` | `6dfc43389f18d46e4b8102dc90c8bbb2907bc475b8912e1fb36b726ca2435e56` |
| `reports/039/repeat_cifar10_E.csv` | `e5f0e0a809f37de7140f4b88bea38fd4b0c8677a9319b1cb0b0c68e0172020ce` |
| `reports/039/repeat_cifar10_P.csv` | `334fdbc82587b3810d97c223080b6e19ffea7aee9dd36065a6bfb887a684e220` |
| `reports/039/repeat_qnli_P.csv` | `ac6f65b10e8a63411c88557e2f248c996ed0d5efbddfd4b4bd733592bc08f28d` |
| `reports/039/repeat_qnli_Tn.csv` | `b96cfd846a76f7cb2d177a90622bc7536027acd75027054fb5215e1db024a3fd` |
| `tools/audit039.py` | `c0f58d26ef0966c13d091b50b0cd10f79bdd099ac376360e6dfb525ba6be9f53` |
| `tools/evaluate039.py` | `de9af868c67545219e597cb9ad51836164e2ed23c694f48055ce910ad5366502` |
| `tools/freeze039.py` | `1ee86b5e4449ea322cd588837d08d9f9d54ecc29674d538767d3fa686a5b9959` |
| `tools/history039.py` | `493f249daabe051e410b45bdb071d8164e0fcdcb5bf0c373de79ffacaea78f6c` |
| `tools/metrics039.py` | `cad4c703c22689fa94fc1e070812709c66780f7e972960d138a2bf46241bbb81` |
| `tools/predict039.py` | `e474a22b80e7a79dc52acbacf675dc43970cee5afa97b5925ee3ce4dd384b02e` |
| `tools/rank039.py` | `145beb9941ef244df152db7233d5e904cfbc1eb887b100429c90c25e174cd782` |
| `tools/reference039.py` | `4efc98d9999f521c8123ffc03c7aca218003ddeae7b560b4e625af795024d18b` |
| `tools/score039.py` | `8d2d249d44962bfd3b198fb293918ca7061d611c29b642aa7b6fb0d6157005ba` |
| `tools/summarize039.py` | `67530e4b0b8369f4095769ed0dab7c288fae507de2abae93a444428f9b17d382` |
| `tools/test_shared039.py` | `1507595fdad08a53b4a3ca5bee8116b6645b334fd0d15199122b2d948b9e7c44` |
| `tools/rank038.cpp` | `b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585` |

| 已有只读缓存 | SHA-256 |
|---|---|
| `runs/report015/cifar10/pool.npz` | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| `runs/report015/cifar10/pool_tda_ekfac.npz` | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| `runs/report016/pool_tda_trak10.npz` | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| `runs/report023/qnli/pool.npz` | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| `runs/report023/qnli/pool_tda_trak5.npz` | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |
| `runs/report030/qnli/pool_tda_tracin.npz` | `adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3` |

- 先运行 `python -I -S -B tools/summarize039.py`、`python -B tools/history039.py`、`python -B -m unittest discover -s tools -p "test_*039.py"`。历史回放在不同平台可能有末位浮点差，核对数值和判定。不得为通过而覆盖原收据。固定上游代码 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`，数据 `8aabc7644540c272f5c10d88df608de6774a0657`。沿用 039 已验收环境及单线程 BLAS，秩核最多 6 线程。独立新构建仅写入 runs/report040。
- `reports/039/checks.json` 的 lock、candidate、reference 三个 sha256 依次为
~~~text
075602cf351e51f09a352e1bc2c0e88f6f606527ba2ef930a6a86bced91550bd
c451a33341672e702d07ab996e044917f283f442a135b16c454aae637169aa23
4e73aa91808d3cd2ec9d60cc9e5e6186126a05e5c247ecc1298e86c23c6e4f19
~~~
- 读取并核验原候选和 H0 的 `runs/report039` 本地块，检查 JSON、块哈希、列序、单元、dtype、计划和内容追溯到上面三项。可复用 `predict039.chunks` 的只读路径和 `evaluate039.aggregate`，不可重写旧块。逐 b、单元、m、r、k 对比公开的 score、H、误差、平方误差和有效组数，核准全部 131,072 键。若仅缺旧中间块，可用摘要匹配的六个缓存、旧代码和附录 B 原方案在 040 新目录重建同一评分，和公开表核对再用，注明路径，绝不重训。对已有哈希或数据不符先定位，保留坏块，不默默替换。无法核验的受影响格记未完成，独立可做部分继续。
- 核对 Y、预测库、X=predictions_tda(...,[u])、各库单位和查询顺序，仍用 039 的归因单元，不能重新选。顺序不按字典猜，读取 receipt.attrs、units。跑历史回放和合成检查后，用新文件固定 040 任务原文、工具和依赖、上游、本地缓存、旧块、抽样摘要、规则、预算、软件版本与失败处理，回读通过再算真实新参考。旧数据已经可见，040 的新增结果只在锁定后查看。

## 4. 锁定配对与参考

### 4.1 计划与预算

| 库 | R × M × Q | 归因单元 | 方法 | H0 行×副本 | Hout 和 Hrand 各自行×副本 |
|---|---|---|---|---|---|
| CIFAR-10 / ResNet-9 | 40×300×2000 | 24、25 | P=TRAK-10，E=EK-FAC | 300×35 | 236×35 |
| QNLI / BERT-base | 20×400×2000 | 18、19 | P=TRAK-5，Tn=TracIn | 400×15 | 336×15 |

- 复用两库每库 b=0…511，每 b 的 mask、ix、ids 与 039 完全一致，附录 B 复现。seed 数组以十进制整数传入 NumPy default_rng。m∈{32,64}，r∈{2,3}，k∈{64,128,192,256,384,512,1024,2000}。k<Q 用 ids 各行前 k 个，k=Q 用原顺序一次。所有待比较项在同一 (b,u,k,j) 上配对，H 的 k 和目标组也必须相同。
- 每个物理训练子集 i，H 的训练副本始终是 ix[i,5:] 按副本号升序。候选只来自 ix[i,:r]。所有参考都复用这份互斥读出。与 039 相同，先按物理行选出 r 份，再在行内取均值。H0 沿用全部 M 行。**Hout** 取 `np.sort(mask[64:])`。**Hrand** 用独立的 `np.random.default_rng([40,R,b,0]).permutation(M)`，去掉最前 64 行后对剩余行排序。Hrand 允许和候选重叠物理行，不允许训练读出重叠。不按重叠率筛选、重抽或改变 b。
- m=32 和 64 公用同一对新参考。前者额外排除第 33–64 行，使两档参考大小、查询和配对保持相同。每 b 验证候选和 Hout 训练子集编号交集为零。若有现成成员矩阵，按既有子集清单核对有无内容完全相同的重复子集，若无则该项写未核验。若发现不同编号却内容相同，记录具体影响数量和判定范围，不改抽样。部分底层训练样本交叠允许。Hrand 分别统计 m=32、64 的行交集，汇总对附录 B。H0 与 Hrand 不是第二次和第三次独立试验。
- 新参考每库每 b 只做两个行选择，合计 2,048 个参考面板，各面板共用两种归因方法、两个单元、两档 m、全部 k。不多抽任何候选、单元、目标或重复。附录 C 的逐查询分量可从已有数组重算，仅用于计算统计量，不重新生成归因。
- 一次选出参考行后，重新计算相应子矩阵上的所有均值、方差、相关、并列和秩。不能从 H0 的全行秩或已算好的逐查询相关中裁切。可用 `reference039.remaining(y,first)[:,rows,:]` 和 `x[:,rows,:]`，保证顺序对齐。Hout 和 Hrand 的行集合随 b 变化，禁止跨 b 误用固定 X 秩。

### 4.2 固定评分

候选四个规则 Orig、Ratio、Plug、P99 逐组从 039 复用。三种 H 始终只用上游的 Orig，不随着候选改变公式。对 H 采用自身行数 n 和副本数 l。对每个目标，y 是每行副本均值，V=Var_rows(y)，S=mean_rows Var_replica(Y)，样本方差 ddof=1，W=S/(lV)。p 为 X、y 在行上的 Pearson，θ=clip(p/√max(1−W,1/4),−1,1)。s=[(n+1)·Spearman(X,y)−3·Kendall_τa(X,y)]/(n−2)，平均秩，并列对贡献 0，保留全部行对分母。

每一查询组取 s,p,θ 的组平均，再用 F=θ/p，|p|≤10⁻¹² 时 F=1。最后得分为

~~~text
L(s,p,θ) = 6/π · asin( clip[ F · 2 sin(π · clip[s]/6) ] / 2 )
~~~

clip 未标上下限时用 [−1,1]。不得先算逐查询最终分再平均。新参考用 039 的 reference=True 分支，勿调用只支持候选 m、r 的 scale39。留存裁剪、并列、小分母、触底、回退和极值。遇到非有限、常数列或退化按旧规则定位记录，不用删点后结果判定。

### 4.3 顺序

1. 读回旧候选、H0 和计划，验收配对。以 16 个 b 为一块，后续分块分别封存。旧任务可用 `freeze039.get_plan`，不可通过新任务覆盖 `runs/report039` 下任何锁或旧历史回放。
2. 完成所有合法候选和参考的全量 Q 分量、全量分数及附录 C 预测阶段。使用单独预测函数，只读每个 b,u 的全量逐查询三元组、固定旧系数，不读新小组损失。先写计划、各级预测和摘要并回读，再计算新参考 k<Q 误差。可以暂存逐查询分量于 040 私有目录，或按相同输入重算。节省空间时可先保存未评价的参考查询组分数，隔离至读回预测锁之后。不能称作未见训练库的盲预测。
3. 读回 Hout、Hrand，各自按原查询组与原候选逐组配对，求平方损失和下述矩。封存评测收据后离线生成公开结果。缺次要导数预测不应吞掉完整有效的主判。缺主端点则主判未完成。只补缺失的原计划块，不增预算。

## 5. 统计与判断

### 5.1 唯一主判

固定 CIFAR P、m=64、Orig、Hout。对每个 b 计算

~~~text
d_b(k,H) = mean_u mean_j [ (S₃−H)² − (S₂−H)² ]
Δ(k,H) = mean_b d_b(k,H)
I(k,H) = Δ ± 3 · sd_b(d_b,ddof=1)/√512
~~~

负数表示第三份读出改善。先在组内相减，再平均。RMSE 按先平方、平均 j,u,b、最后开方。所有判定用未舍入值，计算按原尺度，报告 Δ、三项分解和误差量级时统一 ×10⁶，RMSE 用原尺度。只以 512 个 b 估计固定库的模拟标准误。不要将 k、j、单元或多种参考当作额外独立试验。

- **确认**　I(64,Hout) 上端 < 0 且 I(2000,Hout) 下端 > 0。
- **反驳指定方向**　I(64,Hout) 下端 > 0 或 I(2000,Hout) 上端 < 0。
- 其他完整情况含触零为证据不足。若主数据或关键配对、输入、秩和计分核验缺失为未完成。分别保留每个端点结论，不以 Hrand 或 m=32 的结果顶替。
- 主线逐单元和同步去掉每块连续 16 个 b 重算范围，报告各自判定变化。两端 d_b 符号交叉表含平局，记录最大反例 b 和分母。列全部 k 的点估计变号网格、最后一个明确负值及之后首个明确正值，区间含零和多次交叉原样列出。不加新 k，不声称整数阈值。另列 100·(RMSE₃/RMSE₂−1)，分母为零记 NA。

### 5.2 参考变化的精确分解

在完全相同的每个 (b,u,k,j) 定义左方案 A、右方案 B、g=A−B、t=Hnew−Hold。先核对逐项恒等式，再汇总。

~~~text
d(Hnew) − d(Hold) = −2 g t
mean[d(Hnew)−d(Hold)] = −2 mean(g)mean(t) − 2 Cov(g,t)
~~~

协方差分母为总体大小，权重同主判。整体分解时用 b,u,j 全体矩或等价全协方差公式，避免漏掉单元间、b 间的均值配对。对参考变化也逐 b 成对求区间，不能用两条独立标准误。对 Orig 三减二做 Hout−H0、Hrand−H0、Hout−Hrand，核对三者加法。再做 r=3 时 Ratio−Orig、Ratio−Plug。Hrand−H0 是改变参考尺寸与构成的对照，Hout−Hrand 是固定尺寸改变行选择的对照。禁止把后者完全归因于共享行，互补抽样的相关性也可能改变。

对每个对比报告参考变化 RMS、mean(g)、RMS(g)、mean(t)、mean(gt)，并核验 |Δ移动|≤2·RMS(g)·RMS(t)。报告以 Hold 为起点、任意扰动令点估计到达零所需的最小 RMS 为 |Δ|/(2 RMS(g))，统一平移临界值为 Δ/(2 mean(g))，分母退化标 NA。前者允许任意实值扰动且不加得分范围限制，不能解释为参考的实际偏差。以风险差移动及其区间作为主解释，避免仅据 RMSE 百分比会随参考噪声变化而下结论。

### 5.3 机制与方法

- 每种参考、两库、两种方法、两个 m、四条规则和八个 k，复算第 2 节的 ΔVq、ΔC 和总 Δ。将 ΔC(k)−ΔC(Q) 及 ΔVq(k)/(1/k−1/Q) 逐 b 配对，不在 k=Q 除零。对主线观察参考变化主要移动哪一项。ΔC 和 ΔVq 各自可以正负，恒等式不是因果证明。
- 各参考同档比较 Ratio−Orig、Plug−Orig、Ratio−Plug、Ratio−P99，逐 m,r,k 给 Δ、区间、RMSE 变化、负正平和胜负未分清计数。另列同规则加副本结果。检查 039 的方法赢家变化，保留所有反例。不事后选择最优规则来替代冻结规则。主文候选图同时展示 Orig、Ratio 和 Plug。
- 若 Hout 确认，说结论经受了同库行互斥参考检验。若 Hrand 保留而 Hout 改变，重点讨论互补选择与协方差。若两者都改变，重点检查参考尺寸、偏移及相关项。若区间跨零，区分移动幅度与精度变差。结果不论正负均保留 039 原结论的条件范围。

## 6. 复核、输出与停止

### 6.1 必做核验

- 先跑附录 A、B、C 及合成单测。含互斥与有交叠、已知均值平移和协方差、互补选行、参考变化恒等式、J 校正、两种符号顺序和零差、恒等参考、并列、常数、裁剪、负值、p 接近零、异常不漏计、断点损坏和判定所有分支。计算预测时验证附录 C 的导数和恒等式，核对线性情形采样方差，核对曲率项。
- 抽样端点 b=0、511，在两库各方法和单元对 Hout、Hrand 的全量和 j=0 的 k=64、256 由上游 `_estimate` 或相同固定原始实现直接重算。其余 k 用独立直接切片复核，含 39 的 H0 与历史端点。校验逐列矩、保护计数、秩、符号、整组最终分、物理交集及分母。取 b=0、511 时各组另用标量函数与独立向量化路径核对导数和采样因子。普通得分、参考变化恒等式、公表还原误差绝对容差 10⁻¹¹。原始大尺度矩沿用 039 的 10⁻¹¹+10⁻¹²·max(|x|,|y|)，整数计数精确一致。导数数值测试另见附录 C。临界符号用未舍入值，不用容差挪动门槛。
- 每 16 次一块，绑定任务、锁、依赖版本、计划、内容、哈希与前序收据。两次离线重建公开数值文件，核对字节一致。记录异常、首轮失败和修复，不修改历史文件，不观察结果调门槛、改 k 或换公式。若历史 DLL 等环境不一致，独立新目录核验并记录原因，不能伪造旧凭据。

### 6.2 让下一次审阅可独立复算

- 在 `reports/040` 提交 REPORT.md、summary.csv、checks.json、计划和预测摘要、误差分解、边界和交叉表、去块结果、跨方法同档比较、代码和测试。记录命令、耗时、软件、样本量、所有缺失与超界。更新 HANDOFF 和索引。保留参考评分工作量与候选评测预算的区别。
- 推荐公开精简矩表，以 `bank,attr,unit,b,m,k` 为唯一键，完整 2×2×2×512×2×8=65,536 行，按库与方法拆开。每键为同一组 j 的均值，k=Q 仅一组。A 遍历 4 规则×2 档共 8 项。H0 下 A 的均值、原误差、原平方损失从 039 原表按键读取。不要重复上传。对每个 t∈{Hout−H0,Hrand−H0} 至少给 E_j(t)、E_j(t²)、各 A 的 E_j[(A−H0)t]。新误差均值为旧误差均值减 E_j(t)，新损失为旧损失减二倍交叉矩再加 E_j(t²)。额外给 E_j(t_out·t_rand) 以及用于 5.2 的三对 E_j(g²)。即可重建所有参考、三种切换及 RMS。若改用等价表，须验证同样的可复算性。保留 17 位有效数字。每组关键比较直接求损失后再与矩重建比对。
- Orig 的预测组件另存一张精简表，按 `bank,attr,u,b,m,H类型` 公开 D、四项系数和异常，完整 49,152 行。提供独立 `python -I -S -B tools/summarize040.py` 从公开表、锁和 039 重建主判、配对方向、参考分解、方法对比及附录 C 的系数汇总和预测对比。核对行键完整、唯一、单位、列方向、样本量和哈希，标注本地输入才能复核的步骤。
- 引用 Vary、Mousavi-Hosseini、Grosse 的 [corrected-lds](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，原代码 MIT 和上游第三方说明，派生统计表沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。注明本轮重抽、评估变更与局限。只按 AGENTS.md 和已有用户授权提交、推送原仓库并核对远端。逐文件检查，不传本地中间块、逐查询值、模型、原始缓存、具体索引、私有路径、令牌、原始对话或未发布草稿。不强推。完成或如实记录阻塞后停止，不启动 041。

## 附录 A · 复核 039 事后发现

从仓库根运行。输出依次为两种反转计数。每个 k 的 Orig Δ、ΔVq、ΔC 与 Ratio ΔC（以上四个量均 ×10⁶）、Orig 统一平移临界点（原尺度）。最后是同预算 Ratio 对 Plug 的改善、变差、未分清格数。

~~~python
import csv
from pathlib import Path
import numpy as np

def replay():
    p=Path('reports/039')
    ks=[64,128,192,256,384,512,1024,2000]
    tab=np.full((4,8,2,2,512,2),np.nan)
    with (p/'repeat_cifar10_P.csv').open(encoding='utf8',newline='') as f:
        for x in csv.DictReader(f):
            if x['m']!='64': continue
            key=(ks.index(int(x['k'])),int(x['r'])-2,int(x['unit'])-24,int(x['b']))
            assert np.isnan(tab[(0,)+key]).all()
            for i,s in enumerate(('Orig','Ratio','Plug','P99')):
                tab[(i,)+key]=float(x['err_'+s]),float(x['loss_'+s])
    assert np.isfinite(tab).all()
    avg,loss=tab[...,0],tab[...,1]
    def d(x):
        return (x[:,:,1]-x[:,:,0]).mean(2)
    m=d(loss)
    v=d(loss-avg**2)*64/63
    v[:,-1]=0
    z=m-v
    t=m[0]
    print('flip',sum((t[0]<0)&(t[-1]>0)),sum((t[0]>0)&(t[-1]<0)))
    for i,k in enumerate(ks):
        shift=t[i].mean()/(2*d(avg)[0,i].mean())
        print(k, *(f'{x*1e6:.4f}' for x in (t[i].mean(),v[0,i].mean(),
            z[0,i].mean(),z[1,i].mean())),f'{shift:.7f}')
    with (p/'comparison.csv').open(encoding='utf8',newline='') as f:
        rows=[x for x in csv.DictReader(f) if x['right']=='Plug' and
              x['left_r']==x['right_r'] and x['unit']=='all' and x['score']=='Ratio']
    print('vs Plug',*[sum(x['verdict']==s for x in rows)
                        for s in ('improve','harm','uncertain')])
if __name__=='__main__':
    replay()
~~~

~~~text
flip 415 0
64 -98.9627 -132.9633 34.0006 -6.1475 -0.0122294
128 -31.9713 -65.3153 33.3440 -6.2866 -0.0038778
192 -8.0601 -41.7116 33.6515 -6.1008 -0.0009820
256 4.0676 -29.6144 33.6820 -5.8933 0.0004970
384 15.0785 -18.6838 33.7623 -5.6044 0.0018473
512 21.2489 -12.7252 33.9741 -5.4292 0.0026137
1024 30.0630 -4.2529 34.3158 -5.1104 0.0036980
2000 34.5842 0.0000 34.5842 -5.0172 0.0042523
vs Plug 11 61 56
~~~

## 附录 B · 物理行选取和查询计划的独立摘要

每个库第一行给 R、M、Hrand 同 32、64 行的交集数在 512 次上的总和。之后三行依次是原物理计划、原查询排列、新的两组参考行。仅可公开摘要与重叠统计，不公开索引。

~~~python
from hashlib import sha256
import numpy as np

def plan40(R,M):
    dig=[sha256() for _ in range(3)]
    totals=np.zeros(2,dtype=np.int64)
    for b in range(512):
        mask=np.random.default_rng([39,R,b,0]).permutation(M)
        src=np.tile(np.arange(R,dtype=np.int64),(M,1))
        ix=np.random.default_rng([39,R,b,1]).permuted(src,axis=1)
        q=np.tile(np.arange(2000,dtype=np.int64),(64,1))
        ids=np.random.default_rng([39,R,b,2]).permuted(q,axis=1)
        out=np.sort(mask[64:])
        rnd=np.sort(np.random.default_rng([40,R,b,0]).permutation(M)[64:])
        assert len(out)==len(rnd)==M-64 and not np.isin(mask[:64],out).any()
        totals+=[np.isin(mask[:m],rnd).sum() for m in (32,64)]
        dig[0].update(np.r_[b,mask,ix[:,:5].ravel()].astype('<i8').tobytes())
        dig[1].update(ids.astype('<i4').tobytes())
        dig[2].update(np.r_[b,out,rnd].astype('<i8').tobytes())
    return [h.hexdigest() for h in dig],totals.tolist()

if __name__=='__main__':
    for R,M in [(40,300),(20,400)]:
        hashes,totals=plan40(R,M)
        print(R,M,*totals)
        print(*hashes,sep='\n')
~~~

~~~text
40 300 12851 25808
01e6957e734f62fd988409ffd4216d52cce3f965e32a760576c92fafc67b7f25
78f72794451b663badee10efc26e5a8b0b3b855f07f33ce199ea14dec105a262
c4c7561934e5510ba2f6b30a9da514c5719e06cebd1196770143383fb21f0d79
20 400 13817 27544
fbc16c7f76a52ee822e86809c80fccab51dec9a51574659a405b8986855c2227
80c7f5ca34eeb6f4bf7ea7a1f92564ff62823cb3e38614a816910a08b1abd547
364559e0184d1440cf7d19f1a0d79f6637115f6cddd8097707725d240c8e054e
~~~

## 附录 C · 只用全量分量的条件预测

**定位**　这是次要机制检验，使用本库和每种 H 的全量信息。已知 H0 的小组观测。Hout、Hrand 是两项新条件。它能检验从全量分量到小组风险的解释力，并不提供实际部署中无需参考的决策算法。与 039 跨单元历史预报不是同一难度。

给定 b,u,m,r，对齐同一个查询 q 的三元组 z=(s,p,θ)，参考同样处理。只在每个查询的秩和扣噪都完成以后，展开组均到最终分 L 的函数。对 Q 个向量作均值中心化。在全量均值处，记 g_q 是沿第 q 个中心化向量的一阶方向导数，h_q 是同方向二阶导数。e_r=L_r−L_H 为该次全量误差。T(k)=1/k−1/Q，取样为组内无放回。固定 b,u 后，组均的协方差恰为 T 乘全量样本协方差（分母 Q−1）。因此线性展开的组内方差公式是精确的，对原非线性评分为近似。对齐候选、参考查询，不可独立打乱两边。

~~~text
D_bu  = e₃² − e₂²
A_s   = Σ(g₃² − g₂²)/(Q−1)
A_x   = −2Σ[(g₃−g₂)g_H]/(Q−1)
A_H   = Σ(g_H² − g_H²)/(Q−1) = 0
A_v   = A_s + A_x + A_H
A_c   = Σ[e₃(h₃−h_H) − e₂(h₂−h_H)]/(Q−1)
预测查询组方差差              T A_v
预测条件均值平方差            D + T A_c
预测总差                     D + T(A_v + A_c)
~~~

主对照为每个 b,u 使用同样 D，只改变斜率。比较零斜率、039 冻结的秩近似 `forecast.csv` 同 bank/attr/m 的 Orig.A、仅候选项 A_s、加协方差 A_v、再加曲率 A_v+A_c 五条总差预报。旧 039 跨单元预报另列原值，不覆盖。Vq 比较 0、旧 A、A_s、A_v，C 比较 D 与 D+T A_c。先平均单元和 b 再比较每个 k 的预报与观测，报七档非全量点等权 MAE 及逐点差，不用相对误差除近零值。每个 b 先求观测减预测再算配对 MCSE，不能把本轮的 D 当常数忽略配对。逐库、方法、m、H 单列。检查 A_s 在三种 H 下相同、A_H=0，Vq 斜率差应只来自 A_x。若梯度法不改善，保留失败并查看小分母、裁剪及大偏离。任何全量均值在裁剪边界、超出边界或 |p|≤10⁻¹² 均标该曲线导数预报不可完整比较，不悄悄删掉相关 b。小组中实际裁剪仍按原评分计入观测。二阶只是局部展开，不保证小组准确。

下例独立验证方向导数、有限总体线性方差及二阶系数。真实计算传入 [2000,3] 数组，行顺序为相同查询，单位为原尺度。断言补充真实组平均与历史组件一致。代码不需要新依赖。

~~~python
import itertools
import numpy as np

def curve(z):                          # Q x 3, columns s,p,theta
    n=len(z)
    s,p,t=z.mean(axis=0)
    if n<2 or not np.isfinite(z).all() or abs(s)>=1 or abs(p)<=1e-12:
        raise ValueError("boundary")
    ds,dp,dt=(z-z.mean(axis=0)).T
    c=np.pi/6
    a=np.sin(c*s)
    a1=c*np.cos(c*s)*ds
    a2=-c*c*a*ds**2
    w=t/p
    w1=(dt-w*dp)/p
    w2=-2*dp*w1/p
    x=a*w
    if abs(x)>=.5:
        raise ValueError("clip")
    x1=a1*w+a*w1
    x2=a2*w+2*a1*w1+a*w2
    v=1-x*x
    g=x1/(c*np.sqrt(v))
    h=(x2+x*x1**2/v)/(c*np.sqrt(v))
    return np.arcsin(x)/c,g,h

def predict(z2,z3,zh):
    h,gh,hh=curve(zh)
    def single(z):
        f,g,w=curve(z)
        return np.array([(f-h)**2, g@g, -2*(g@gh), gh@gh, (f-h)*(w-hh).sum()])
    out=single(z3)-single(z2)
    out[1:]/=(len(zh)-1)
    return out    # D, score variance, cross covariance, H variance (0), curvature

def test():
    rng=np.random.default_rng(40)
    z2,z3,zh=rng.normal([.18,.19,.25],[.05,.03,.05],(3,9,3))
    s,p,t=z2.mean(0)
    f,g,h=curve(z2)
    def score(z):
        s,p,t=z
        return 6/np.pi*np.arcsin(np.sin(np.pi*s/6)*t/p)
    x=z2.mean(0)
    eps=.001
    for i,d in enumerate(z2-x):
        l,r=score(x-eps*d),score(x+eps*d)
        assert abs((r-l)/(2*eps)-g[i])<1e-7
        assert abs((l+r-2*f)/eps**2-h[i])<1e-7
    y=predict(z2,z3,zh)
    assert y[3]==0
    h0,gh,hh=curve(zh)
    ids=list(itertools.combinations(range(9),3))
    def linear(z):
        f,g,_=curve(z)
        return np.mean((f-h0+(g-gh)[np.asarray(ids)].mean(1))**2)
    assert abs(linear(z3)-linear(z2)-y[0]-(1/3-1/9)*sum(y[1:4]))<1e-13
    def exact(z,scale):
        x=z.mean(0)
        return np.array([score(x+scale*(z[list(j)].mean(0)-x)) for j in ids])
    def diff(t):
        base=exact(zh,t)
        return np.mean((exact(z3,t)-base)**2-(exact(z2,t)-base)**2)
    assert abs((diff(eps)+diff(-eps)-2*y[0])/(2*eps**2)-(1/3-1/9)*sum(y[1:]))<1e-7
    print("directional derivatives, linear sampling and curvature OK")

if __name__=='__main__':
    test()
~~~
