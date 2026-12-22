# PLAN-A 第 041 轮 · 同样追加 32 份训练读出，扩展子集还是增加副本？

给本地 Codex。只执行 041，完成或记录阻塞后停止。复用已有 CIFAR-10 和 QNLI 训练输出及归因缓存。单机 CPU，新增训练、归因重算、下载、付费均为零。不得触碰 MNIST、201 个留出目标、GPT-2 或其他库。此文件是事前计划。

## 1. 要解决的研究问题

[040 实验提交](https://github.com/L-Dramatic/PLAN-A/commit/2010b23090cab5adbb77c6f5233255c72a1db0a8)中，参考剔除候选训练子集后，CIFAR-10 / ResNet-9 / TRAK-10 的完整 Spearman LDS 仍存在反转。固定 64 个子集，将两份增至三份，64 个目标的 RMSE 下降 6.4654%，2,000 个目标的 RMSE 上升 45.3902%。这回答了多一次训练是否有帮助。实践中研究者还需要知道，同样一笔追加预算花在哪里。

### 唯一主判

固定 CIFAR-10 / ResNet-9 / TRAK-10，原论文完整评分 Orig，互斥参考 Hout。起点为 32 个子集各两份。我们预测，在 64 个和全部 2,000 个评价目标这两个端点，策略 A 的风险均低于同预算策略 B。

| 代号 | 配置 | 已用读出 | 相对起点的行动 |
|---|---|---:|---|
| O | 32×2 | 64 | 沿用原有两份 |
| A | 48×2 | 96 | 新增 16 个子集，每个取两份 |
| B | 32×3 | 96 | 在已有 32 个子集各增加一份 |
| C | 48×3 | 144 | 只做新行数的理论检验 |
| F | 64×3 | 192 | 只做固定组合与历史的对照 |

A、B 追加的都是 32 份，且与起点完全复用同一批 64 份。比较的预算是训练读出数，尚未计入新子集构建开销、归因计算及不等单次训练成本。任何关于实际耗时与金钱节省的结论均不在本轮内。不能把 O、C、F 放进 96 份的同预算比较。

**先把三件事分开。** A 能否胜 B 是主判。B 是否比不追加更差，以及 A 能否改善起点，是预设次要对比。新行数 m=48 的曲线预测是独立次要检验。即使 A 在两端都获胜，也不能声称应该按目标数切换 A、B。若完整指标和校准规则给出不同选择，必须分别报告。

### 预设的更强次要预测

- k=64 预计风险 A < B < O。小组上加副本有帮助，扩展子集的收益更高。
- k=2000 预计 A < O < B。全量时增加副本可能得不偿失，扩展子集仍有帮助。
- 与新 m=48 关联的 C−A（三减二），在 64 个目标为负，在 2,000 个目标为正。来自 040 的事前预测根为 195.48，点估计预期在 192 至 224 之间变号。192 的预报很接近零，慎言精确位置。
- 无论主次，遇到反例和区间跨零都保留。不要根据任何实际新结果重新挑选比较对象、分档、单位、种子或阈值。

## 2. 040 的事后复核与选题取舍

以下是研究设计所用的历史观察，已看过数据，不得归入新验证。先运行附录 A。

1. 在 040 的 512 次主配置配对中，H0、Hrand、Hout 各有 415、412、402 次出现 64 受益而全量受损，三参考的交集有 389 次。H0 的 415 次里 395 次换 Hout 后仍成立。三参考共享候选、查询、库，不能拼成 1,536 次试验。
2. Hout 主线预测查询组方差差的七档 MAE，旧斜率 5.4072、候选梯度 1.3789、加候选与参考协方差 0.3517，单位 10⁻⁶。三参考全部 24 条曲线中新方差公式都优于旧斜率。但总风险差 MAE 用候选项 0.7701、加协方差 1.1625、加曲率 1.1819，最复杂的公式未必最准。040 使用当轮全量信息。041 的预报只允许用历史信息。
3. 040 三参考下均出现同一描述性结构。在两个库的 TRAK 上，两档 m 与两档 r 共 8 条 Ratio−Plug 风险差曲线点估计都从 k=64 的正值到全量的负值。EK-FAC 与 TracIn 的另 8 条曲线八档都为正。Hout 的 TRAK 仅 3 条曲线两端都方向明确。与数据集、归因分数尺度、方法等因素可能混杂，不能声称 TRAK 必有此效应。
4. 040 CIFAR P 64×3 的 Hout 同组评分令 R=Ratio，P=Plug，G=E[(R−P)²]。权重 w 表示两个规则的最终分数作凸组合。精确恒等式为
~~~text
MSE(w) = MSE(P) + w [MSE(R)−MSE(P)] − w(1−w) G
~~~
   对八个 k 的 MSE 等权，在同批数据上逐 k 偷看哪条纯规则更优再选择，得到 184.15383，而简单半半平均为 183.30119，单位 10⁻⁶。每个 k 可单独选最优连续权重时，相对最佳固定权重的合并 RMSE 也只低约 0.158%。因此只补固定半半平均作为强基线，不投入搜权重。那一结果为事后诊断，不保证新数据同向。

## 3. 版本、权限和旧实验

先查 git status、分支、远端、断点，读 AGENTS.md、HANDOFF.md、根任务与 040 报告。实验提交 `2010b23090cab5adbb77c6f5233255c72a1db0a8`。后续 `8fe4894`、`a69c977`、`d9a6880` 为对话同步。保留用户及后续改动。只操作本项目。若已完成先验收，不重跑。使用旧提交中 CODEX_NEXT.md 的 Git 原字节归档 `reports/040/TASK.md`，已有则比较。将本文原文作为根任务 CODEX_NEXT.md，维护链接。旧报告如需改归档链接，先验原摘要并留原始提交验证入口，不能修改历史结果和锁。

| 040 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `7ca002fc00322048a3d65bba74eb531349967549e6722b9e3c65a0af5bb80561` |
| `reports/040/REPORT.md` | `94403ff7517ebdf2d6ecc67b6d452d18a76507b9b8f510d11521f839ef0ef3a0` |
| `reports/040/checks.json` | `5d5a46dbe98ec63d978a109bd51dce0400a801cad10543cb0a63d21cfd5ad2d2` |
| `reports/040/summary.csv` | `4ff160621c3f4be78ba9fa145b57385f9d7ee830e574ca373a9e1b5491ae4c38` |
| `reports/040/forecast.csv` | `d37667b12dcd66ca21dc1d47acc60cf29d4dc5ed57a577adb5bd8cdd47dabdbf` |
| `reports/040/mae.csv` | `23b179586f4dff217c21d57f48957cf95549a151e7ec0da0d768c44cf13b6d86` |
| `reports/040/comparison.csv` | `c246770ca7c6716f2754d00e5ba119c4f383f8b839856b1bf8374cf4468aa29e` |
| `reports/040/coefficients.csv` | `ad55e0d12535b95f09047cfe9befacee5153b0e084a1ef0f53712d5bb68a2c14` |
| `reports/040/moment_cifar10_P.csv` | `a33724ae1f78711739e99d4679cbdc6f9ed33c7b28827f5e22f5793cfd195a33` |
| `reports/039/repeat_cifar10_P.csv` | `334fdbc82587b3810d97c223080b6e19ffea7aee9dd36065a6bfb887a684e220` |
| `reports/039/forecast.csv` | `bb4b37e2e0bb63ef7819c28ec8c54a82d85bc2311559a6b3475088d1fbb18374` |
| `tools/source040.py` | `77915fe7fda448670bf195327cd78fe23f45269a089788eb3571f8e480fee518` |
| `tools/panel040.py` | `aea7e07f118f402ebd9720376d9be01f90400240fbcda61e2bf7de8f02314101` |
| `tools/metrics040.py` | `73289ad54dcf2a0074c3eb0f6fa149f549af683c3bb2b7d60bea9f1ed52fc152` |
| `tools/appendix040.py` | `6ff4f3d1e2289d9e3049d5329795921ae652ae13bedd624b2bfa7d5e70b888fe` |
| `tools/score039.py` | `8d2d249d44962bfd3b198fb293918ca7061d611c29b642aa7b6fb0d6157005ba` |
| `tools/rank040.py` | `f493a7eb6dffcfe1dac487b5a041add77add3215fa9b0050ea5dea1c7eeca3b9` |
| `tools/freeze039.py` | `1ee86b5e4449ea322cd588837d08d9f9d54ecc29674d538767d3fa686a5b9959` |
| `tools/audit039.py` | `c0f58d26ef0966c13d091b50b0cd10f79bdd099ac376360e6dfb525ba6be9f53` |
| `tools/model037.py` | `91a18a8d5dd8663895a884a83522d50b0943e1e066479a5ece69302581e2e3e5` |
| `tools/model038.py` | `c3124a345f0719515c971cab3b613a7f49fc9f64b1bf5c6a88c3cc8790f58cc0` |
| `tools/audit038.py` | `bbcfd8ce7505fe244d7fb4dc1885f69bf930e51b91cbd6b1701c380a79b87928` |
| `tools/freeze028.py` | `d40641690b0477e04f50a3f216119bdb7843782420702acc0429225aa3fdf5b5` |
| `tools/freeze030.py` | `877005a6f83ae9090677aa0b89c3e3c7e400dd0eb19c569b6c5d17d048a51d7b` |
| `tools/rank038.cpp` | `b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585` |

| 已有本地只读输入 | SHA-256 |
|---|---|
| `runs/report015/cifar10/pool.npz` | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| `runs/report015/cifar10/pool_tda_ekfac.npz` | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| `runs/report016/pool_tda_trak10.npz` | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| `runs/report023/qnli/pool.npz` | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| `runs/report023/qnli/pool_tda_trak5.npz` | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |
| `runs/report030/qnli/pool_tda_tracin.npz` | `adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3` |

- 040 锁摘要 `7974d614c2d12db361e211d758425fc7e2c94f3bdd371aba87913b87108c34ef`。切换根任务前重放 `python -I -S -B tools/summarize040.py`、`python -B tools/appendix040.py` 和 `python -B -m unittest discover -s tools -p "test_*040.py"`。旧工具如需新编译，独立目录操作，不覆盖原收据。公开复算应有 757,374 项。040 的 coefficients.csv 正确唯一键数为 24,576，r 已作差，不可以 49,152 为准。
- 上游 corrected-lds 代码 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`，数据 `8aabc7644540c272f5c10d88df608de6774a0657`。保留上游版本、子集与查询顺序、X 与 Y 对齐、nested、bank_stamp、训练与查询摘要及逐单元 `predictions_tda` 与 g[u] 相等的检查。来自 040 的缓存仅只读，041 的工具、代码、结果及断点写入各自新位置。
- 依次完成旧轮回放、附录、合成测试、预测封存和回读，才准读入 041 真实评测数组。文件存在性与 SHA-256 可先核对。将新任务原文、脚本、环境、依赖、编译选项、输入摘要、抽样摘要、预算、完整预报、门槛与判据封存。不能使用 041 结果再更新预报。预报不作为任何候选计算的输入。

## 4. 只改变计划中的维度

| 数据库 | Y 形状 R×M×Q | 方法与单元（零基） | Hout 行数×副本数 |
|---|---|---|---|
| CIFAR-10 / ResNet-9 | 40×300×2000 | P=TRAK-10、E=EK-FAC，各取 26、27 | 236×35 |
| QNLI / BERT-base | 20×400×2000 | P=TRAK-5、Tn=TracIn，各取 18、19 | 336×15 |

- CIFAR 换 26、27 单元并换模拟流，核对其历史使用情况，若旧分析曾涉及则如实列出，不重选。QNLI 复用归因单元，仅换模拟流。归因单元、训练副本和查询的编号互相独立。全程先对每个单元单独算分，再合并误差。不要把 TRAK 内部 10/5 成员维当预算。
- 每库 B=512，b=0…511。每次的训练行排列 mask、物理行内副本排列 ix 和 J=64 组查询排列 ids 按附录 B。所有配置共用。训练子集取 mask[:m]，每个物理行 i 取 ix[i,:r] 排升序。不放回、前缀嵌套。严格核验 O=A∩B、A∪B 的大小为 128、A∪B⊂C⊂F。按 (物理行,物理副本) 核验。各库每 b 五候选并集 192 份，额外的 C、F 绝不用于 A、B 的评分。
- 全部配置共用 Hout。行取 sort(mask[64:])，每行用 sort(ix[i,5:])，与全部候选训练行及物理读出互斥。复用 040 成员矩阵相等检查，保留交集数和摘要。部分底层训练样本、任务、查询与归因源可以共享。Hout 与候选互补，仍是同库的有限参考，不能称真值或外部独立复现。
- k∈{64,128,160,192,224,256,384,512,1024,2000}。非全量用各自 ids[j,:k]，组间可重叠。全量用原序一次。每项 9×64+1=577 个组分。160、224 是未在 040 直接评测的两个网格位置。每个 k 对应该组自身的参考，不用小组去估全体均分。
- 先封存候选并回读，再按同计划封存参考，最后配对。每个阶段分库、每 16 个 b 一个块，共 32 块/库，checkpoint 绑定代码、配置、输入和计划切片、编译环境、内容与上阶段收据，逐块可续跑。出错不增补 b，不改变流。若某库缺失只标相关任务未测，继续独立部分。先报告首个错误、影响和修正，不动已验收锁。

### 4.1 评分与审计

保留 039 完整 Spearman LDS 原公式。按物理行对 X 和该行副本均值 y 计算每个查询的平均秩 Spearman N、Kendall τ-a K（并列对贡献 0，保留全部行对分母）和 Pearson p。s=[(m+1)N−3K]/(m−2)。V 为行均值跨行样本方差，S 为各行副本样本方差的均值，均 ddof=1。W=S/(rV)，θ=clip[p/√max(1−W,1/4)]。对每组先分别平均 s、p、θ、未经剪裁的 W。以下符号表示这些均值，clip 为 [−1,1]。

~~~text
L(f) = (6/π) asin( clip[ f·2sin(π·clip[s]/6) ] / 2 )
f = θ/p   (|p|≤1e−12 时 f=1)
c = (m−3) W / (m−1)
Orig = L(f)
Ratio = L(f · G(0)/G(c))
Plug = L(1/√(1−c))
P99 = 0.99 Orig
Half = (Ratio + Plug)/2
~~~

- G 是 `tools/model037.py::coefficients(m,r,c,cap=2.)[0]`。Ratio、Plug 遇小分母或 c 不在 [0,1) 则回退 Orig，与 039 一致。Half 在最终分数上平均，不能平均倍率或损失。Hout 只用自身 m、r 的 Orig。Hout 对选取后 X、Y 重新求秩，不跨 b 套用全库排序缓存。
- **实现注意**　`tools/score039.py` 的 scale39 将 m 写死为 32 和 64，prefix 与 audit039 还绑定旧 Ks。新建 041 文件，允许 32、48、64，保留原 G 公式，按新 K 顺序重建前缀与独立端点检查。不能原样导入旧前缀后假定 160、224 已计算。`tools/freeze039.py` 中的 CONFIG、UNITS、交集公式也不能直接套用。不要改旧工具。相同输入下旧两档的数值与 039 保持一致。
- 在 m=32,48,64 和 r=2,3 上，合成 c∈{0,.01,.15,.4,.65,.75,.9,.99} 核对快速积分相对独立标量 G(0)/G(c)。旧历史合成、零噪声、负相关、常数、并列、保护裁剪、异常分母、回退、半半恒等式、无效输入、端点判定与断点损坏都要覆盖。
- 端点 b=0,511 对所有配置含 Hout，以固定上游实现独立核对 k=64,256,2000 的 j=0 原评分，另外直接切片核对其他 k 的至少一组及标量权重。按实际子集行数校验物理配对、组重复、rank、方差、方向、保护与并列计数。普通数值容差 10⁻¹¹，积分 10⁻⁹，原始大尺度矩沿用 10⁻¹¹+10⁻¹²·max(|x|,|y|)，计数精确。导出异常和所有反例，不删点、不截尾。

## 5. 推断与停止规则

### 5.1 只用两个主端点

令 L_z(b,u,j,k)=(S_z−Hout)²。先逐单元、逐组平方再求均值。对有向比较 X−Y 定义

~~~text
d_b(k) = mean_u mean_j [L_X − L_Y]
Δ(k) = mean_b d_b(k)
I = Δ ± 3 · sd_b(d_b,ddof=1)/√512
~~~

负值表示左方案误差更小。报告按原尺度计算再将 MSE 差、MCSE、区间和 MAE 乘 10⁶。RMSE 最后开方，百分比为 100·(RMSE左/RMSE右−1)，分母 0 标 NA。只以 b 作为固定经验库中的模拟重复。网格、单元和查询组不计作新独立试验。

主判固定 CIFAR P，Orig，**B−A**，正值支持扩展训练子集。

- 若 I(64) 与 I(2000) 的下端都严格为正，确认预报。
- 任一个上端严格为负，反驳预报的两端共同优势，并保留各端结果。
- 其余完整情形含触零为证据不足。缺关键数据或核验未通过则主判未完成。
- 用未舍入数值判定。分别给单元、同步去掉每个连续 16 次块、去单元的范围和是否改判。报告正、负、平、两端同 b 的符号交叉、极值与 b，以及同步配对的端点差。主表同时列 A 相对 B 的直观 RMSE 百分比，列名区分方向。

### 5.2 预设次要比较

1. 对各库、方法、规则给 A−O、B−O、B−A、C−A 四组配对和全部 k。第 1 节完整排序逐端按相邻两项区间分别判定，在小组 A−B、B−O 上端都 <0 才支持，在全量 A−O 上端 <0 且 B−O 下端 >0 才支持。另逐 b 验证 B−A=(B−O)−(A−O)。不得把增副本和更换评分叠在同一个主对比里。
2. C−A 是固定 m=48 的副本效应，按 040 相同端点反转规则判读。复核 ΔVq 和 ΔC，其中 k<Q 时 Vq=64/63·[mean_j(e²)−mean_j(e)²]，e=S−Hout，k=Q 时 Vq=0，C项=mean_j(e²)−Vq。两项三减二合计为总差。C项为条件均值平方的估计，与配置代号 C 不同。另给 B−A 同样分解，检查查询抽样方差和剩余误差相互抵消或同向。每条曲线列所有点估计变号区间、最后明确负值和之后首个明确正值。不要把预报根写成实测值。
3. 同档逐一比较 Ratio、Plug、P99、Half 对 Orig，以及 Ratio−Plug、Half−Ratio、Half−Plug。额外记录 A 用 Orig 对 B 用 Plug、A 用 Plug 对 B 用 Orig，以区分预算效应与评分效应，均不得替代同规则比较。观察 TRAK 端点是否再度出现 Ratio−Plug 从正到负，逐条标出明确方向与未分清。不要以高度相关的格数当作独立胜率证据。
4. F=64×3 是历史固定平均的直接诊断。固定 CIFAR P 的原八档 k，先对每个 b 的各档 MSE 等权平均，再按 b 计算 Half 对 Ratio、Plug 及硬切换（k≤192 用 Plug，k≥256 用 Ratio）的配对区间。该历史硬切换在原八档均有定义。另列原八档每项结果。不得把新数据上的事后逐档赢家称为可用算法。若半半只在特定条件有效，按范围报告。

## 6. 040 → 041 的事前量级预报

先从 040 的公开表执行附录 C。只用 Hout，正式评分前保存 40 行全精度数值和摘要，完整记录假设。本轮要验证的是历史到新流、新 m 及部分新 k 的迁移。不同于 040 用同批全量分量预测小组的任务，不用 041 的 H、候选或全量误差调预报。

- 令 T=1/k−1/2000。对 040 每个 m 的全量 D、候选梯度方差项 As、候选与 H 的交叉项 Ax、曲率 Ac 在单元和 b 等权平均。在 1/m 上从 32、64 插值到 48，得权重 1/3、2/3。核心 C−A 预报为插值后的 D+T(As+Ax)。把 1/m 插值作为待检验经验假设，非已证明的尺度律。
- 同步比较常数 D、D+TAs、用 m 线性等权插值的 D+T(As+Ax)、加入曲率、直接插值旧轮 C−A 对应实际两档风险差。直接插值也按 1/m，160、224 只在相邻旧 k 的 1/k 上插值。若直接插值与理论预测接近，诚实报告，不能因方向命中而宣称理论优于邻近网格。
- A−O、B−O、B−A 的历史预报由各规则的旧 RMSE 平方得到，分别比较实际方向和误差。附录中 Orig_BA 一律为 B 减 A。新增两档 160、224 和其余八档分开汇总，C−A 另报 k<2000 九点等权 MAE 及全量 D 误差，逐条件分列，不事后挑最好模型。所有曲线报告实际值、预报值、配对实际值减固定预报的区间、方向匹配数与有效分母。这里只量化新流模拟误差，历史系数当已给定，未计入其抽样不确定性。
- 在同一套新输入的条件下，若要展示实际全量 D 与预报 D 的差对曲线的贡献，可另列 [实际(k)−实际(Q)]−[预报(k)−预报(Q)] 的逐 b 配对结果。不能回填全量锚点后声称事前预报。

## 7. 公开交付与验收

- `reports/041/REPORT.md` 先写主判、端点、反例和计算预算，再写完整排序、新行数预测、跨任务边界、校准和组合基线。列命令、环境、时间、版本、第一次失败与修复、未测项和复算范围。`summary.csv` 以配置、规则、k 和明确的左右侧命名。提供预报、实际曲线、历史回放、误差分解、去块、单元、配对符号、规则比较、校准异常和检查清单。画同预算问题和新 m 预报对照，勿将历史预报画成实测。
- 每个 (bank,attr,unit,b,配置,k) 在公开重复表中一行，按库与方法拆分。完整行数 2×2×2×512×5×10=204,800。每文件 51,200 行。每行含组数、mean_j(Hout)，每种评分的 mean_j(score)、mean_j(e)、mean_j(e²)，以及 mean_j[(Ratio−Plug)²]、异常和回退计数。保留必要精度以复核所有比较和方差分解。Hout 每 (bank,attr,unit,b,k) 唯一，完整 40,960 键。可从前述表核对，避免发布重复表。k=Q 保留必要的聚合分量以核算评分。不要公开逐目标数组、实际排列或私有索引。
- 另写 `python -I -S -B tools/summarize041.py`，只用公开表和标准库从逐 b 数据独立重建所有主次判定、历史预报和误差，验证唯一键、配对、样本数、半半平均恒等式、去块和预报锁。附录 C 已是标准库版本。核对预测锁先于新数组评分，两次离线构建公开数值结果字节相同。若有差异报告定位和处理，不以重跑挑结果。
- 明确区分同库模拟、归因单元迁移与独立新训练库，说明物理行互斥仍可能共享底层样本。引用 Simon Vary、Alireza Mousavi-Hosseini、Roger Grosse 的 [corrected-lds](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7) 和固定数据版本，标明本轮变更。原代码 MIT，保留上游第三方说明，派生数据和图表沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
- 更新 HANDOFF.md 与索引，逐个检查暂存文件。按 AGENTS.md 和已有授权提交、推送至原仓库并核对远端。不要动无关文件，不强推，不上传模型、原始缓存、样本编号、逐查询分数、聊天原文、私有路径和令牌。完成后停止，不启动 042。

## 附录 A · 复算 040 的事后发现

从仓库根目录运行。flip 行依次为 H0、Hrand、Hout、三者交集、H0 与 Hout 交集。MSE 行依次是 Plug、Ratio、事后逐档纯规则最优、Half、最佳固定权重、逐档最佳权重。最后三行给各参考下 TRAK 的曲线数、端点点估计变号数、其余方法曲线数和全档为正的条数。

~~~python
import csv
from pathlib import Path
import numpy as np
F=Path("reports")
def rows(name):
    with (F/name).open(encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)

def replay():
    klist=[64,128,192,256,384,512,1024,2000]
    orig=np.full((3,8,2,512),np.nan)
    rp=np.full((3,8,2,512),np.nan)
    key=lambda x:(x['unit'],x['b'],x['k'],x['r'])
    old={key(x):x for x in rows('039/repeat_cifar10_P.csv') if x['m']=='64'}
    assert len(old)==16384
    for x in rows('040/moment_cifar10_P.csv'):
        if x['m']!='64': continue
        b,u,k=int(x['b']),int(x['unit'])-24,klist.index(int(x['k']))
        def loss(s,r,h):
            y=old[x['unit'],x['b'],x['k'],str(r)]
            l=float(y['loss_'+s])
            if h:
                l+=float(x[h+'2'])-2*float(x[h+'_'+s+str(r)])
            return l
        for i,h in enumerate(('', 'rand','out')):
            orig[i,k,u,b]=loss('Orig',3,h)-loss('Orig',2,h)
        rp[:,k,u,b]=loss('Ratio',3,'out'),loss('Plug',3,'out'),float(x['g2_ratio_plug'])
    assert np.isfinite(orig).all() and np.isfinite(rp).all()
    flip=(orig[:,0].mean(1)<0)&(orig[:,-1].mean(1)>0)
    print("flip",*flip.sum(1),flip.all(0).sum(),(flip[0]&flip[2]).sum())
    R,P,G=rp.mean((2,3))*1e6
    d=R-P
    def L(w): return (P+w*d-w*(1-w)*G).mean()
    w0=np.clip(.5-d.mean()/(2*G.mean()),0,1)
    w=np.clip(.5-d/(2*G),0,1)
    hard=L((d<0).astype(float))
    print("MSE",*[f"{v:.5f}" for v in [P.mean(),R.mean(),hard,L(.5),L(w0),L(w)]])
    print("weight",f"{w0:.6f}","gain_pct",f"{100*(1-np.sqrt(L(w)/L(w0))):.5f}")
    z={}
    for x in rows('040/comparison.csv'):
        if not x['right'].startswith('Plug'):continue
        key0=x['H'],x['bank'],x['attr'],x['m'],x['left']
        z.setdefault(key0,{})[int(x['k'])]=float(x['delta'])
    assert len(z)==48
    for h in ('H0','Hrand','Hout'):
        t=[v for x,v in z.items() if x[0]==h and x[2]=='P']
        a=[v for x,v in z.items() if x[0]==h and x[2]!='P']
        print(h,len(t),sum(v[64]>0>v[2000] for v in t),len(a),sum(min(v.values())>0 for v in a))
if __name__=='__main__':
    replay()
~~~

~~~text
flip 415 412 402 389 395
MSE 186.28534 186.54856 184.15383 183.30119 183.29980 182.72198
weight 0.489440 gain_pct 0.15774
H0 8 8 8 8
Hrand 8 8 8 8
Hout 8 8 8 8
~~~

## 附录 B · 生成新流与核对物理预算

NumPy 2.3.5。每个库三行 SHA-256 依次是物理抽样、查询排列、参考行。仅上传摘要和汇总计数。

~~~python
from hashlib import sha256
import numpy as np

K=(64,128,160,192,224,256,384,512,1024,2000)
CFG=((32,2),(48,2),(32,3),(48,3),(64,3))
B,J,Q=512,64,2000

def plan41(R,M):
    src=np.tile(np.arange(R,dtype=np.int64),(M,1))
    qs=np.tile(np.arange(Q,dtype=np.int64),(J,1))
    h=[sha256() for _ in range(3)]
    for b in range(B):
        mask=np.random.default_rng([41,R,b,0]).permutation(M)
        ix=np.random.default_rng([41,R,b,1]).permuted(src,axis=1)
        ids=np.random.default_rng([41,R,b,2]).permuted(qs,axis=1)
        rows=np.sort(mask[64:])
        h[0].update(np.r_[b,mask,ix[:,:5].ravel()].astype('<i8').tobytes())
        h[1].update(ids.astype('<i4').tobytes())
        h[2].update(np.r_[b,rows].astype('<i8').tobytes())
        ids_of=lambda j,r: (R*j[:,None]+ix[j,:r]).ravel()
        sets=[set(ids_of(mask[:m],r)) for m,r in CFG]
        ref=(R*rows[:,None]+ix[rows,5:]).ravel()
        assert [len(s) for s in sets]==[64,96,96,144,192]
        assert sets[1]&sets[2]==sets[0]
        assert sets[1]|sets[2] <= sets[3] <= sets[4]
        assert len(sets[1]|sets[2])==128 and sets[4].isdisjoint(ref)
        assert np.unique(ref).size==(M-64)*(R-5)
        assert not np.isin(rows,mask[:64]).any()
    return [x.hexdigest() for x in h]

if __name__=='__main__':
    for R,M in [(40,300),(20,400)]:
        print(R,M)
        print(*plan41(R,M),sep='\n')
~~~

~~~text
40 300
bd5cd3bb54b5b63209c115fb75de087d17e425f6f9e7321c3851f01daac3ad86
c618d79f3d68c12492377ef987788b045745851b52b94b82eb050cd45aee6a10
39f19731995c0fdbbc2066114b6fb14d7227eef2f098f819174f93ac90476e95
20 400
be83bc81c9238037c750e619a900aa44f0a3822dd7231b83ecf0a4374d102316
0d5f4c493a556c5e4c4e7367804ccfba5dfbfb25d9f922ecb2b890dab4de6e71
f1e2699f85e1e291b4fe6764f1c3cde5cf1e53cd5271cb7e342420cba318995e
~~~

## 附录 C · 生成完整的事前预报

从仓库根目录运行。正式实现必须以 forecast() 返回的全精度结果为准。打印的主线依次为 k、A−O、B−O、B−A、C−A（主插值），单位为 10⁻⁶。根只报告观测范围内的预测位置。

~~~python
import csv
from collections import defaultdict
from statistics import fmean
from pathlib import Path

F=Path('reports/040')
K=(64,128,160,192,224,256,384,512,1024,2000)
HIST=(64,128,192,256,384,512,1024,2000)
def read(name):
    with (F/(name+'.csv')).open(encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)

def forecast():
    c=defaultdict(list)
    l={}
    for row in read('coefficients'):
        if row['H']!='Hout': continue
        assert not int(row['invalid'])
        a=(row['bank'],row['attr'])
        for var in ['D','As','Ax','Ac']:
            c[a,int(row['m']),var].append(float(row[var]))
    assert len(c)==32 and all(len(v)==1024 for v in c.values())
    for row in read('summary'):
        if row['H']!='Hout': continue
        a=(row['bank'],row['attr'])
        key=a,int(row['m']),int(row['k'])
        for pos in ('left','right'):
            ij=(*key,row[pos])
            assert ij not in l
            l[ij]=float(row['rmse_'+pos])**2
    assert len(l)==512
    for a in sorted({t[0] for t in c}):
        def estimate(w,terms):
            d,s=[sum(wt*sum(fmean(c[a,m,v]) for v in vars_) for wt,m in
                    [(w,32),(1-w,64)]) for vars_ in [('D',),terms]]
            return d,s
        def risk(m,k,label):
            def r(t): return l[a,m,t,label]
            if k in HIST: return r(k)
            i=max(t for t in HIST if t<k)
            j=min(t for t in HIST if t>k)
            return r(j)+(r(i)-r(j))*(1/k-1/j)/(1/i-1/j)
        dm,am=estimate(1/3,('As','Ax'))
        inv=1/2000-dm/am if am!=0 else -1
        root=1/inv if 1/2000<inv<1/64 else None
        for k in K:
            t=1/k-1/2000
            scores={}
            for name,w,terms in [('main',1/3,('As','Ax')),('constant',1/3,()),
                           ('simple',1/3,('As',)),('linear_m',.5,('As','Ax')),
                           ('curve',1/3,('As','Ax','Ac'))]:
                d,s=estimate(w,terms)
                scores[name]=d+t*s
            for rule in ['Orig','Ratio','Plug','P99']:
                l0=risk(32,k,rule+'2')
                la=(l0+2*risk(64,k,rule+'2'))/3
                lb=risk(32,k,rule+'3')
                scores[rule+'_A0']=la-l0
                scores[rule+'_B0']=lb-l0
                scores[rule+'_BA']=lb-la
                scores[rule+'_direct']=(lb-l0+2*(risk(64,k,rule+'3')-risk(64,k,rule+'2')))/3
            yield dict(bank=a[0],attr=a[1],k=k,D=dm,A=am,root=root,**scores)

if __name__=='__main__':
    rows=list(forecast())
    assert len(rows)==40
    for r in rows:
        if r['k']==64:
            print(r['bank'],r['attr'],'root',None if r['root'] is None else round(r['root'],2))
        if r['bank']=='cifar10' and r['attr']=='P':
            print(r['k'],*(f'{1e6*r[s]:+.3f}' for s in ('Orig_A0','Orig_B0','Orig_BA','main')))
~~~

~~~text
cifar10 E root 1256.36
cifar10 P root 195.48
64 -493.255 -133.072 +360.183 -110.079
128 -242.228 -29.371 +212.857 -28.248
160 -193.552 -7.028 +186.524 -11.882
192 -161.102 +7.867 +168.969 -0.971
224 -137.617 +18.830 +156.447 +6.823
256 -120.004 +27.052 +147.056 +12.668
384 -78.130 +43.377 +121.508 +26.306
512 -58.131 +53.146 +111.277 +33.126
1024 -27.063 +67.814 +94.876 +43.354
2000 -12.087 +75.609 +87.696 +48.346
qnli P root None
qnli Tn root None
~~~
