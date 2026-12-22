# PLAN-A 第 042 轮 · 原作者 EK-FAC 集成下，第三份读出的收益会反转吗？

**给本地 Codex。只执行 042。这是最后一轮计划内实证检验。** 当前证据截止 [041 实验提交](https://github.com/L-Dramatic/PLAN-A/commit/c9d268cd346a12e53a26d60be90cf63a9296c5ac)。先读本文全文和附录。单机 CPU，用已有两份 CIFAR-10 缓存。不训练、不重算归因、不下载实验材料、不付费、不投稿。不要启动 043。

## 1　只回答一个主要问题

原作者默认的 CIFAR-10 / ResNet-9 / EK-FAC 全 30 模型集成中，固定 50 个训练子集，训练读出由两份增至三份，完整校正 Spearman LDS 的均方误差是否在随机 64 查询时降低、在全部 2,000 查询时上升？

- 唯一主判是新配对流、m=50、Orig、原作者式种子分半参考。方向固定为三份减两份。两个端点共同判定。
- m=200 是预先选定的对照，预期两端都改善。它永远不参与主判。二者都是从已公开全量结果选出的设置。
- 已知结果是原作者全量两档的分别汇总。新增证据是小查询组、同流配对、两个端点的联合方向和固定 Plug 干预。不得称全量方向为盲预测。新流改变了配对和抽样，切勿要求它复制旧表数字。
- 041 的预算问题已完成。同预算 48×2 对 32×3 的结论保留在 041。本轮比较固定 m 的边际效益，副本增加会多用 50% 读出。没有同预算新对比。只测 m∈{50,200}、r∈{2,3}、k∈{64,2000}，只计算 Orig、Plug，参考始终用 Orig。
- 不增加 m=75，不测 195 附近网格，不按结果换种子、增次数、调权重或替换参考。停用 Ratio、Half、P99 以及自适应规则。不得接触其他训练库、201 个留出目标、MNIST 或 GPT-2。本文已含全部常数和参考代码，无需私人评估报告或证明稿。

## 2　复用与冻结

### 2.1　现状和文件

先查 git status、分支、远端、已有 042 报告及断点，读 AGENTS.md、HANDOFF.md、当前根任务和 041 报告。仅处理 L-Dramatic/PLAN-A。后续对话同步提交不需要回退。已有验收通过的结果优先复核。保留用户修改及旧轮锁，遇到同时改动的同一路径先避开冲突。

1. 若根任务仍为 041，先用 `python -I -S -B tools/summarize041.py` 复核一次。若已换入 042，先保证 041 的归档任务就位，再复核。041 公开复算预期为 2,286,308 项。归档时从上述 041 提交取 CODEX_NEXT.md 的 Git blob 原字节，存 `reports/041/TASK.md`。已存在就核对。将本文件原文存为根 `CODEX_NEXT.md`，不覆盖异版任务。维护交接与索引，旧报告必要时只改任务链接，保留原始提交入口。不得更改旧结果、旧实验代码和旧收据。
2. 042 的新脚本用 tools 下带 042 的独立文件。新断点和临时文件放 `runs/report042/`，公表放 `reports/042/`。已有缓存只读。Git 换行差异先比较 blob，校验用原字节，不重写历史。
3. 仅用上游代码版本 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7` 和数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。检查本地 `vendor/corrected-lds015`。旧稀疏目录可能只有 fig2.json，没带 _rmse_heldout.py 或 rmse_heldout.json。本文第 3 节已提供复现证据及常数，缺这两个文件可继续，避免对缺失 Git 对象触发自动下载。上游并行脚本依赖 fork，Windows 可本地分块实现等价的评分、抽样与统计。

| 路径 | SHA-256 |
|---|---|
| 041 的 CODEX_NEXT.md | `873ab8b70d830a05067afa7e26e725a36ed2b96e909c71cc07a9892827973c9f` |
| reports/041/summary.csv | `7b31f716f872856a95d44f2157ea57f0d9e8b12fb9c0b377cab245195b0b6d63` |
| reports/041/checks.json | `d6ebebba64da5f321e323368e2bff5f7fc9b29fe92b4781ed7143656d5807f7a` |
| runs/report015/cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| runs/report015/cifar10/pool_tda_ekfac.npz | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| tools/rank038.cpp | `b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585` |

### 2.2　执行顺序

先检查上述文件摘要和版本，复核旧表。用附录 A 验抽样，用附录 B 在仓库根目录无参数生成四个预测，做合成测试。保存任务、代码、环境、版本、输入指纹、抽样指纹、预测、对照、预算与第 6 节判据。写入冻结清单和摘要并回读验证，再开始本轮真实数组计算。文件存在性与摘要可在冻结前核查。

冻结后先复现已知数据，再计算新配对结果。每 16 次新重复设断点，绑定输入、索引计划、脚本与锁摘要。记录首次错误、影响与修复。允许恢复中断、修复可确定的错误并用原抽样重算受影响块。保留失败记录和新旧锁的关系，不改判据。缺缓存就完成公开表复核和设计交付，明确未测，不另找库。

## 3　原作者协议与已知结果复现

依据 [原论文式 (19)](https://arxiv.org/abs/2611.19451)、[原作者绘图数据](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/plotdata/rmse_heldout.json)、[抽样脚本](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_heldout.py)、[评分函数](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py)和[种子分半](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_heldout.py)。

### 输入与评分对象

- 通过固定版本的 load_pool、load_pool_tda、predictions_tda 载入。核对数据集 cifar10、M=300、R=40、Q=2000、n=50000、alpha=0.5、train_hash=0c79d6744e51f344、query_hash=72eeeba5111be6e3、code_version=corrected-lds-0.1.0。核查子集绑定、训练与查询顺序、nested 和 X/Y 一致性。
- 用 `predictions_tda(pool, tda)` 不传 replicas。确认 E=30，得到全体 30 个归因预测矩阵的均值 g，形状 (300,2000)，核对与 tda.g.mean(axis=0) 一致。一次集成只有一个分数。不能用 041 的两个单独单元，也不能先评分再平均。
- margins 形状 (40,300,2000)。**同一个 b 内，各行使用同一组副本列编号。** 物理训练仍是 nested，噪声估计沿用 stacked。不要逐行另抽列，也不要使用 shared-per-replica 的中心化噪声估计。
- Hseed 用分半 A 的 20 列和全部 300 行，顺序如附录 A。候选使用另一半的列和选中行。两者训练行重叠 m，物理 (行,列) 交集应为零。此处命名 Hseed，区别于 041 的互斥行 Hout。两者均为有限库的经验参考。

### 已知数据回放

按附录 A 的 replay42 独立重建 4 格，每格 200 次，只做全量 Orig。每个 (m,r) 的 RNG 连续推进 200 次。每次先抽行再抽副本，均不放回且保留原抽取顺序。不同 r 的候选随机流不同，共用同一 b 的参考。候选矩阵为 `g[rows]` 和 `margins[np.ix_(seeds,rows)]`，参考为 g 与 `margins[ref]`。每个 b 的参考可共用。不能把全 40 列评分当此处参考。

| m | r | 作者 RMSE | 平均有符号误差 | 样本标准差 |
|---:|---:|---:|---:|---:|
| 50 | 2 | 0.008730830597520348 | 0.0008984874540897325 | 0.008706268937466746 |
| 50 | 3 | 0.010137257340883958 | 0.006530551645994091 | 0.007772899809695699 |
| 200 | 2 | 0.004504425414982989 | 0.002394039957472462 | 0.003825124690209218 |
| 200 | 3 | 0.003950084727667165 | 0.002042404945666231 | 0.0033895718580036547 |

参考 200 次均值 0.23526336835289655，样本标准差 0.0005698544600154315。先对每个 b 计算候选减参考，RMSE 先平均平方再开方，标准差 ddof=1。以上 14 个指标绝对误差均不超过 1e−8 为回放通过。复核 RMSE² = bias² + (199/200) sd²。记录实际差和最大误差。原作者汇总未给逐对协方差，不得从其边际标准差制造配对区间。

回放若失败，定位切片、随机流、dtype、秩与集成顺序。若确实无法还原，保留已完成公开核验并列出差异，主判记未完成。不得调阈值或将其他协议的结果当成成功复现。已通过的回放不要反复执行。

## 4　新配对实验与预报

### 4.1　唯一一组新抽样

执行附录 A 的 paired42，b=0…511。新分半编号 420000+b 避开原 200 次。每次对以下所有条件复用同一分半、读出前缀和查询组。

- 选择 200 行随机顺序，m=50 取前 50，m=200 用整段。候选半的 20 个副本列重新随机排列，取前三列。r=2 取前两列，r=3 保留它们并加第三列。全程不放回。
- 四个候选的物理读出数依次为 100、150、400、600，并集 600。参考单独为 300×20。检查前缀嵌套、无重复、物理读出互斥。对每个 b 分别封存候选和参考的结果，配对前验证计划指纹与对应关系。评分只接收该配置允许的信息。
- 每 b 取 J=64 个随机查询组，每组 64 个查询，组内无放回、组间可重叠。全量 2,000 只用原序一次。每次先在 2,000 查询上算逐查询中间量，再切片求对应组的最终分数，避免重复求秩。参考也在同一组上重新合成。严禁用全量参考评定小组自己的均分。
- 新流共 512×4×65=133,120 个候选组，每组两种评分。唯一参考组共 512×65=33,280 个。样本量以 b 为单位。跨 m、跨 r、跨 k、跨评分共享同一 b，不作独立样本。

### 4.2　固定的量级预报，仅次要

使用原作者全量汇总给出的 D_m = RMSE₃² − RMSE₂²。取第 041 轮 CIFAR E 单元平均、Orig、48 行的 C−A 风险差，定义 T = Δ₄₁(64) − Δ₄₁(2000)。预报新设置 Δ(2000)=D_m，Δ(64)=D_m+(48/m)T。T 约为 −158.667×10⁻⁶。附录 B 给出全精度算法。

| m | 预报 Δ(64) | 预报 Δ(2000) | 预期方向 |
|---:|---:|---:|---|
| 50 | −125.783344 | +26.536583 | 小组受益、全量受损 |
| 200 | −42.766661 | −4.686679 | 两端均受益 |

表内数值单位 10⁻⁶。仅在 k=64 比较这个预报与直接使用 D_m 的常数预测，各自列绝对误差。另报实测 Δ(64)−Δ(2000) 与 (48/m)T 的偏差，按同 b 配对。历史值视为固定输入。跨集成规模、参考和抽样方式迁移及 1/m 缩放均为经验假设，尤其 200 为远距离外推。此项没有额外实验，不做调参或胜率测试，不把新流全量数值代入预报，不拟合精确根。若预报失败原样报告。

## 5　评分与干预

在 m 行上逐查询计算，均用 float64。每行对 r 个读出取均值，令 V 为这些均值的跨行样本方差，S 为各行内部样本方差的平均，两处 ddof=1。g 与行均值的 Pearson 为 p，平均秩 Spearman 为 N，Kendall τ-a 为 K，K 分母为全部行对，并列贡献零。

~~~text
s_q = ((m+1) N_q − 3 K_q)/(m−2)
W_q = S_q/(r V_q)
theta_q = clip(p_q / sqrt(max(1−W_q,1/4)))
~~~

在每个查询组内先分别平均 s_q、p_q、theta_q、未经裁剪的 W_q，以下 s、p、theta、W 均指这些均值。clip 为 [−1,1]。

~~~text
L(f) = (6/π) asin(clip(f · 2 sin(π clip(s)/6)) / 2)
f0 = theta/p  若 |p| > 1e−12，否则取 1
Orig = L(f0)
c = ((m−3)/(m−1)) W
Plug = L(1/sqrt(1−c))  若 |p| > 1e−12 且 0 ≤ c < 1，否则回退 Orig
~~~

参考使用自身 m=300、r=20 的 Orig。各候选均对同一参考。切勿使用有限总体秩修正替换原作者 unbiased_spearman。复用 tools/rank038.cpp 时在 042 独立目录编译。041 的 scale41 写死 m∈{32,48,64}，prefix 和参考抽样也与本轮不符。写 042 专用合成函数，不修改旧轮实现。普通数值与独立实现绝对差容限 1e−11，尺度大的原始矩允许 1e−11+1e−12·max(|x|,|y|)。计数应精确。按原规则计入所有触底、裁剪、并列与回退，不删异常结果、不缩尾。遇到真实非有限值或未规定的零方差，记录并诊断，无法修复则受影响项记未完成。

## 6　判据、反例与解释

对每个 m、k、b 和规则，误差 e = S_score − Hseed。先在每组求 e²，再对组平均得 L_r(b)。d_b = L₃(b)−L₂(b)，Δ=mean_b(d_b)，I=Δ ± 3·sd_b(d_b,ddof=1)/√512。负为三份改善。RMSE_r = √mean_b(L_r)，百分比为 100·(RMSE₃/RMSE₂−1)，分母零报 NA。CSV 存原尺度，报告中 MSE 类量统一乘 10⁶。判定用未舍入值，区间只量化固定库内模拟精度。

### 唯一主判

先检查输入、回放、新流完整性与必要数值核验。关键项缺失优先记 incomplete。仅凭 m=50、Orig 新流判定。

1. 若 I(64) 上端 < 0 且 I(2000) 下端 > 0，记 confirm。
2. 若 I(64) 下端 > 0 或 I(2000) 上端 < 0，记 refute，逐端写明是哪一端。
3. 其他完整情形含触零均记 insufficient。次要条件的缺失单列，不替代主判。

列两端正负平计数、同 b 联合符号、最强反例及 b，以及 Δ(2000)−Δ(64) 的逐 b 区间。主判同步去掉每个连续 16 次块，余下 n=496，报区间范围及改判数。去块仅评估敏感性。对照 m=200 两端区间上端均负才称两端明确改善，分别保留其余结果。尤其完整区间包含零不能表述为相等。

### 预设次要诊断，均复用上面的分数

1. **机制。** 对 k=64，按每 b 每配置计算 Vq = 64/63 · [mean_j(e²)−mean_j(e)²]，C = L_r−Vq。全量 Vq=0。分别配对报告 ΔVq 和 ΔC，检查和为 Δ，C 不截断。全量进一步报告各档 mean_b(e)、mean_b(e)²、var_b(e,ddof=0) 与差值。验证三减二的偏移平方差加方差差等于 Δ。偏移均以经验参考定义。041 的全量偏移分解属事后线索，在 042 事前规定，重点看第三份是否降低波动同时扩大偏移。
2. **校准价值。** 对两档 m、k 都报告 Orig 与 Plug 完整 RMSE₂、RMSE₃。对同 b 分别计算 J = d_Orig − d_Plug、P₃ = L₃,Plug − L₃,Orig、P₂ = L₂,Plug − L₂,Orig，各自给区间。重点是 m=50、k=2000。J 下端 >0 支持副本效益向好，P₃ 上端 <0 支持三份读出自身更准。二者都过线才说同时改善。若原分明确反升且 Plug 的 Δ 上端 <0，才称副本效应从受损转为获益。若仅 P₂ 变差导致差距缩小，明确指出。既定 m=200 对照可揭示校准代价。次要结果不升级为主判。
3. **解释限制。** 这是同一 CIFAR 经验库的协议迁移，集成、抽样和参考一起改变。不能把差异单独归因于某一变化。未测独立训练库、最优分配、训练时间节省或方法排名。不同 k 的参考随组而变，比较的是每档内增加副本的边际效益。

## 7　验收、交付与停止

- 冻结前合成测试覆盖两档 m、参考 300×20、并列、负相关、零噪声、裁剪、小分母、Plug 回退、同组前缀、联合判定含边界和断点。核对附录 A 抽样摘要与独立物理索引检查。新流 b=0、511，4 个候选和唯一参考的第 1 个 64 组及全量均用固定上游 `_rmse_corrected._estimate("corrected",g_sub,margins_sub)` 直算核对，至少 20 项。另用独立标量公式核验 Plug。已知回放核对 14 项，禁止把预存值当实测。
- 在 `reports/042/` 提交中文 REPORT.md、summary.csv、repeat.csv、replay.csv、checks.json 和一张比较两档 m、两个 k 的配对区间图。报告先写唯一主判、两个端点与反例，再写回放、预报、校准和机制。可将次要统计合并进 summary 或另表。注明每列方向、分母、未测项、预算、时间、版本、命令、修复和局限。
- replay.csv 每个 b、m、r 一行，共 800 行，保存 H、Orig、误差与必要汇总键。**已知回放与新流分表**。新流 repeat.csv 主键 (b,m,r,k)，4,096 行，最少有 b,m,r,k,groups,H,Orig,err_Orig,loss_Orig,Plug,err_Plug,loss_Plug。H 和分数存组均值，err 是组平均误差，loss 是组平均平方误差。保留足够精度。每 (b,k) 的 H 跨条件一致，共 1,024 个键。另存分组异常计数和两端极值。全量保留 s、p、theta、W 及参考对应统计，便于重算。不得按 m 或 r 重复计算独立样本数。
- checks.json 记录回放实测、脚本与数据版本、输入及相关结果摘要、冻结顺序、预算、抽样摘要、数值误差、测试、重建、失败和缺失。提供可由标准库运行的 `python -I -S -B tools/summarize042.py`。由公开表复算主次差、回放、预报、去块、符号及对应判定，并与报告主表比对。附录 B 只是独立核查核心数据的最小实现。由同一冻结缓存重建两次数值 CSV 并核对字节，不重复评分或训练。时间戳等运行日志不参与数值比较。
- 保留可复现代码、必要测试、README 索引与 HANDOFF。注明 Vary、Mousavi-Hosseini、Grosse 的上游版本、原实现与本轮差异。尊重原 MIT 和第三方说明，[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)规定的派生数据与图沿用 CC BY-SA 4.0。按 AGENTS.md 与已有授权逐文件审查、提交、推送并核对远端。不要发布原始数组、成员排列、样本 ID、逐查询分数、模型、私有路径、令牌、聊天原文或内部论文计划。无关变更留给用户，不强推。
- **任何结果都停止。** 只报告 042，不开新实验。返回提交、文件链接、主判、两端 Δ 和区间、对照、P₃ 与 J、预测误差、异常、验证范围和未测项。缺权限或推送失败说明本地位置。不要把无效或缺失写成反例。下一阶段是整理证据与写作。

## 附录 A　抽样的可执行定义

NumPy 2.3.5，可在不读取任何实验数组的情况下复核。下方三个 SHA-256 依次对应已知回放、新配对选择、查询组。只公开摘要。Windows 注意指纹使用小端 int64。

~~~text
d380c645b149eab2ab17224cba73ad9c3d71d8d4c9f545a67445ec56c6780665
8fc6943874041edf1ceff6bc15b9ae177bfc93f60cce7489bc2f7708725b4b6e
2061101529b9f055210f4192ab142a40b19a494e4df8f48fae4722ebeccc71fa
~~~

~~~python
"""Create row and replica choices only. Do not serialize identities to public tables."""
from hashlib import sha256
import numpy as np

def halves42(t):
    p=np.random.default_rng([0,7,t]).permutation(40)
    return np.sort(p[:20]),np.sort(p[20:])

def replay42(m,r):
    rng=np.random.default_rng([0,r,m,1,1])
    for b in range(200):
        ref,held=halves42(b)
        rows=rng.choice(300,size=m,replace=False)
        seeds=rng.choice(held,size=r,replace=False)
        yield b,ref,rows,seeds

def paired42(b):
    ref,held=halves42(420000+b)
    rows=np.random.default_rng([42,0,b]).permutation(300)[:200]
    seeds=np.random.default_rng([42,1,b]).permutation(held)[:3]
    rng=np.random.default_rng([42,2,b])
    groups=np.stack([rng.choice(2000,size=64,replace=False) for _ in range(64)])
    return ref,rows,seeds,groups

def signatures42():
    hr,hp,hq=sha256(),sha256(),sha256()
    def add(h,*xs):
        for x in xs:
            h.update(np.asarray(x,dtype='<i8').tobytes(order='C'))
    for m in (50,200):
        for r in (2,3):
            for b,ref,rows,seeds in replay42(m,r):
                assert not np.intersect1d(ref,seeds).size
                assert len(set(rows))==m and len(set(seeds))==r
                add(hr,m,r,b,ref,rows,seeds)
    for b in range(512):
        ref,rows,seeds,groups=paired42(b)
        assert len(set(ref))==20 and not np.intersect1d(ref,seeds).size
        assert len(set(rows))==200 and len(set(seeds))==3
        assert groups.shape==(64,64) and all(len(set(x))==64 for x in groups)
        add(hp,b,ref,rows,seeds)
        add(hq,b,groups)
    return (hr.hexdigest(),hp.hexdigest(),hq.hexdigest())

if __name__=='__main__':
    print(*signatures42(),sep='\n')
~~~

## 附录 B　已知锚点、预报与独立复算核心

以下脚本只用标准库。在仓库根目录无参数执行只打印预报，传入 reports/042/repeat.csv 时也检查新流。打印的风险差和预测保持原量纲。原始判据仍需通过协议与完整性核验。不要用 042 的实测值重估任何历史系数。

~~~python
"""Public secondary check. Run from repository root with python -I -S -B."""
import csv,math,sys
from pathlib import Path
from statistics import fmean as avg,stdev,pvariance

# (m,r) -> (rmse, signed bias, sd with ddof=1)
OLD={
 (50,2):(.008730830597520348,.0008984874540897325,.008706268937466746),
 (50,3):(.010137257340883958,.006530551645994091,.007772899809695699),
 (200,2):(.004504425414982989,.002394039957472462,.003825124690209218),
 (200,3):(.003950084727667165,.002042404945666231,.0033895718580036547)}
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def sub(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]
def ci(d):
    v=avg(d)
    t=3*stdev(d)/math.sqrt(len(d))
    return v,v-t,v+t
def direction(s,t):
    if s[2]<0 and t[1]>0:return 'confirm'
    if s[1]>0 or t[2]<0:return 'refute'
    return 'insufficient'
def forecast():
    h={}
    for z in read('reports/041/summary.csv'):
        if (z['bank'],z['attr'],z['left'],z['right'])==('cifar10','E','COrig','AOrig'):
            k=int(z['k'])
            assert k not in h
            h[k]=float(z['delta'])
    out={}
    for m in (50,200):
        for r in (2,3):
            v,a,s=OLD[m,r]
            assert abs(v*v-a*a-s*s*199/200)<1e-15
        d=OLD[m,3][0]**2-OLD[m,2][0]**2
        out[m,2000]=d
        out[m,64]=d+(48/m)*(h[64]-h[2000])
    return out
def audit(path):
    l,e,ref,seen={},{},{},set()
    for row in read(path):
        b,m,r,k,j=[int(row[t]) for t in ('b','m','r','k','groups')]
        assert 0<=b<512 and m in (50,200) and r in (2,3) and k in (64,2000)
        assert j==(64 if k==64 else 1)
        key=b,m,r,k
        assert key not in seen
        seen.add(key)
        h=float(row['H'])
        assert math.isfinite(h) and abs(h)<=1+1e-12
        assert ref.setdefault((b,k),h)==h
        for a in ('Orig','Plug'):
            ix=(m,r,k,a)
            v,w,s=map(float,(row['loss_'+a],row['err_'+a],row[a]))
            assert all(map(math.isfinite,(v,w,s))) and abs(w-s+h)<1e-11
            assert 0<=v<=4+1e-11 and v+1e-11>=w*w
            if j==1:assert abs(v-w*w)<1e-11
            l.setdefault(ix,[None]*512)[b]=v
            e.setdefault(ix,[None]*512)[b]=w
    assert len(seen)==4096 and len(ref)==1024
    primary={}
    for m in (50,200):
        for k in (64,2000):
            gaps={}
            for a in ('Orig','Plug'):
                x,y=[l[m,r,k,a] for r in (2,3)]
                gaps[a]=d=sub(y,x)
                print(m,k,a,'RMSE2/3',math.sqrt(avg(x)),math.sqrt(avg(y)),'delta,lo,hi',ci(d))
                if k==2000:
                    u,v=[e[m,r,k,a] for r in (2,3)]
                    v1=avg(v)**2-avg(u)**2
                    v2=pvariance(v)-pvariance(u)
                    assert abs(v1+v2-avg(d))<1e-11
                    print('mean_error_squared,variance',v1,v2)
                if m==50 and a=='Orig':primary[k]=ci(d)
            print('Orig gap minus Plug gap',ci(sub(gaps['Orig'],gaps['Plug'])))
            for r in (2,3):
                print('Plug minus Orig',r,ci(sub(l[m,r,k,'Plug'],l[m,r,k,'Orig'])))
    print('numeric verdict subject to protocol checks',direction(primary[64],primary[2000]))
if __name__=='__main__':
    for key,v in forecast().items():print('prediction',key,v)
    if len(sys.argv)>1:audit(sys.argv[1])
~~~
