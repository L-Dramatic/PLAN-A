# PLAN-A 第 006 轮 · 同一张测试图，换一批参考模型，为什么前十会换掉三四张？

请在 [L-Dramatic/PLAN-A](https://github.com/L-Dramatic/PLAN-A) 原本地工作区完成实验、核验和交接。第 005 轮按原判据结束选参。固定 λ = 0.0821124447191488，停止 Split、DF 和 SI 的比较。这次复核另一篇论文的前向 Dropout 方法，研究参考模型变化对名单的影响。只使用原权重和 299 个探索目标，不训练、不付费、不计算另外 201 个目标的梯度、归因或指标，不做删除实验。

## 1 · 这次要回答的两个问题

[005 跨组表](https://github.com/L-Dramatic/PLAN-A/blob/4d7cc2dcb21f7a8adbd9da208fd4da5ec4dafaca/reports/005/cross_group.csv) 中，Fixed-A 的 A、B 组平均 LDS 约 0.40996、0.40986。只换投影时，前十平均换 1.304、1.346 张。更换模型组时，同种子换 3.647 张，异种子换 3.639 张。首名双向掉出对方前十共 207 / 2392 次。

1. 同一测试图的前十变化，对哪一项更敏感？一项是每张训练图上的权重 Q，等于模型分给正确类别的概率用 1 去减。另一项是随测试目标变化的梯度核 K。
2. 固定 K，按论文仅用多次 Dropout 前向传播更新 Q，能否让不同模型组选出的名单更一致，同时保住预测能力和区分同类目标的能力？

先读 [Deng 等，TMLR 2026，§3.3、图 5、附录 G](https://openreview.net/pdf/4e8bc94a3149ad0f4bf31870ea50a67ecdf6dc1b.pdf)，[论文页面](https://openreview.net/forum?id=4sSSs0fAp3)和 [TRAK 附录 G.4 表 5](https://proceedings.mlr.press/v202/park23c/park23c.pdf)。前者提出通过降低 Q 的随机性来解释仅前向版本的表现，后者已有去掉 Q 和改变聚合方式的消融。本轮迁移前向方法，额外评价跨参考组名单。两组使用不同的训练半集和拟合权重，不能单独归因于初始化。正则化、半集权重、目标和评价设置沿用本项目，不宣称复现论文整张图或已经证明新颖性。

## 2 · 先做 CPU 复核，给出准确计数

检查 Git 状态、分支和远端，阅读 AGENTS、HANDOFF、README、005 任务、报告与代码，保护已有修改和同步设置。先跑 `python -B -m unittest discover -s tools -v`，基线 75 项。若根任务仍为 005 且 SHA256 为 `1ad5ea2560500b7ae76bdc992b3124cbb2cd2effecf33ef83e800aba83c47402`，原字节归档至 `reports/005/TASK.md`，修正 005 报告的任务链接，再将本文设为根任务。已有归档先核验。若用户另有修改，保留原件，将本文放在 `reports/006/TASK.md`。旧代码、缓存只读。输出放 `runs/` 新目录。

用 `reports/005/checks.json` 锁定 `runs/capture005/{A101,…,B104}/cache.npz`、诊断与运行记录，校验 ID、组别、Q、标签、半集索引和权重顺序。复用 `tools/replay003.evaluate`、`history005.cross_group` 等口径，还原两组 Fixed-A 的原名单、LDS、区分度与跨组表。先把输入、比较方式、阈值、随机数规则及任务书摘要写到本地冻结记录。禁止根据结果再改。

**新增频数表。** 对每个测试目标和每张同类训练图，记 a、b 为它在 A、B 各四个种子的前十出现次数。统计完整 5×5 表，包含 (0,0)，分列 4↔0、4↔1、3↔0 两个方向。报告 |a−b|≥3 的组合数、涉及目标数、每目标均值及 P90。不要将同一张训练图对不同目标的贡献算成不同训练图。另报不同训练图数、出现最多的前十张训练图占这些组合的比例，防止少数反复入选的图支配均值。不公开逐例 ID。

**有一个可以在拿到缓存前验证的下界。** 对所有目标与同类训练图求和，Σ(a+b)=299×8×10=23920。每组有 6 个种子对，因此 ΣC(a,2)=15600，ΣC(b,2)=15525。从跨组 4 个同种子交集与 12 个异种子交集相加得 Σab=30423。这里 C 表示组合数。对 a,b 各取 0 至 4 的 25 种情况，逐一验证

```text
2 C(a,2) + 2 C(b,2) − a − b − ab ≤ 8 × 1{|a−b|≥3}
```

左侧总和 7907，因而至少有 989 个组合相差三次或以上。这个数是两方向合计的下界，实际计数须从名单计算。若不符先查交集、方向、ID 和分母，禁止凑数。可直接运行文末参考函数。

## 3 · 将 Q 和 K 分开互换

沿用 005 的训练 5000 行、模型 A 0–9、B 10–19、局部编号 0–9、SS 梯度、2048 维、种子 101–104、批次顺序、float32 和 TF32 关闭。对每个检查点计算 K = Z @ solve(X.T @ X + λI, X.T)。每组按 005 顺序分别平均 K 和 Q。K 形状 299×5000，Q 长 5000。最后沿训练列乘 Q 并转置，得到 5000×299 分数。任何比较都先算分再排名。

**取回完整 K。** 005 只保存了乘完 Q 的分数。两组 Q 均值有 60、52 个零，直接除法无法恢复这些列。复用 `tools/capture005.py` 的 projected、solve_k 和 `basis004.py` 的校验，用原权重重新生成投影，仅求固定 λ 的 K，无需求谱或重复 SI。按检查点核对 004 诊断的 X、Z 哈希，逐组核对 005 的 Q、原分数、名单和 LDS。A101、B101 先回放，随后完成另六组，保留八份平均 K 供下节复用。发生差异先定位。若 GPU 不可用，完成第 2 节和两组 Q 均正行的受限互换，报告移除行数和原名单受影响比例。受限互换仅供排查，不替代全行结果，不用补零模拟缺失的 K。

| 名单 | 梯度核 | 训练图权重 |
|---|---|---|
| AA | A | A |
| AB | A | B |
| BA | B | A |
| BB | B | B |

同一目标两份名单换图数 d = 10 − 交集大小。主分析固定相同投影编号 s，逐目标逐种子计算下列三项，再等权平均。另列每个种子、去掉每个种子后的均值、首名双向掉出率和第 2 节频数表涉及的目标。不要按结果筛选目标。

- 原始跨组距离 T = d(AA,BB)。
- 只换训练图权重的距离 DQ = [d(AA,AB) + d(BA,BB)] / 2。
- 只换梯度核的距离 DK = [d(AA,BA) + d(AB,BB)] / 2。

分列四条边、两条对角线及 DQ−DK。检查 |DQ−DK| ≤ T ≤ DQ+DK。前十排序有非线性，不能把 DQ/T 和 DK/T 称为解释比例。此处交叉使用 A、B 的量只用于诊断，不作为可部署方法。

预设判断为 DQ−DK ≥ 0.5 张且四次留一均为正，记作更敏感于 Q。反向达到相同幅度且四次均为负则更敏感于 K。其余为未分清。无论结果如何都完成下节固定对照。若 Q 占优，附带用已核验的 `models_half/*/indices.txt` 汇总两组训练图入样次数差与 Q 差的关系，并与全部同类候选比较，勿只看已选图。此关联不能分离数据选择和训练随机性的效应。

## 4 · 迁移论文的仅前向 Dropout

参考锁定版 [MNIST MLP](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/benchmark/models/mlp/mlp.py) 及 [activate_dropout](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/model_util/dropout.py)。只在训练图前向计算 Q 时开启两个隐藏层的 Dropout，p=0.1。核 K 始终复用第 3 节 eval 结果，不对 K、目标或梯度开启 Dropout。作者示例中启用整个归因过程的 Dropout 与本节不同。

1. 无 Dropout 的前向 Q 先对齐 005 缓存。用原来的 `1 − exp(−CE)`，每个样本单独算 CE，禁止批平均。每模型对 5000 张训练图做 10 次独立掩码前向，样本间独立。固定两次重复 r=0、1。每个模型每次前向只在第一批前设置一次随机种子 `600000 + 10000*r + 100*global_model_id + d`，d=0…9，global_model_id=0…19。隔离 RNG，不能每批重置。记录配置和输出哈希。每个重复、每组生成的 Q 对四个投影种子完全共用，A、B 不共享掩码或 Q。
2. **原始**使用本组 005 的 Q。**单次 D1** 在每个 d 内先平均十个模型的 Q，分别生成十套名单及指标，最后只平均指标。**十次 D10** 先平均每个模型十次的 Q 再平均模型，仅生成一套名单。二者共用同样十次前向。D1 的跨组对照按同一 d 配对，A、B 的掩码仍然独立。勿先选名单再投票。区分引入 Dropout 的影响和多次平均的影响。
3. 记录两组 Q 零值数、Q 归一到单位二范数后的组间距离、重放耗时及前向增量成本。对原始平均 Q 为零的行，单列 D10 新入选次数。若名单改变主要集中于这些行，先报告数值或置信度饱和的可能性。不得把 Q 的原始尺度缩小本身当作更稳定。
4. 主量为同种子跨组换图 T，另报 12 个异种子组合、首名掉出和 |a−b|≥3 数。以目标为单位保留差值分布。每组另报组内六对换图、原 111 对同类目标区分度及 50 半集 LDS。另算同种子跨组区分度，即每对 i、j 的 A_i 对 B_i、A_j 对 B_j 平均交集，减 A_i 对 B_j、A_j 对 B_i 平均交集。前十只限同标签，同分取较小训练 ID。LDS 对全部训练行按原顺序 float64 求和，使用平均秩。名单、LDS 分开取各比较共同有效交集，预期 299、298、111。分母异常先查明，不能恢复则标待定。

**只据冻结规则决定是否继续。** 两次重复均满足以下各项才把 Dropout 带到独立复核候选。相对原始，D10 的 T 至少少 0.5 张，异种子跨组换图也减少。两组 LDS 各下降不超过 0.01，组内及跨组区分度各下降不超过 0.25 张。若 D10 只胜过 D1、没有胜过原始，记为平均缓解了引入的掩码波动。若 D10 胜过原始但未胜过 D1，不将收益归给多次平均。若不通过则停止该干预，不追加 p、D、种子或权重。以上均为研究预算判断。若仅诊断显示 Q 或 K 占优，保留机制观察，不自动开发新算法。

## 5 · 交付及核验

交付必要代码、测试与 `reports/006/` 下的 REPORT.md、summary.csv、frequency.csv、swap.csv、checks.json。报告开头写实际频数与覆盖目标数、DQ 和 DK 哪个更大、D10 有无净改善、是否值得再投入。保留方向不一致和最差反例、版本、分母、时间、可复算 Windows 命令。检验 25 格计数、分母及同分、交集方向、Q 零值、四格对角回放、Q 与 K 的广播、两组掩码隔离、D1/D10 的运算次序、K 未受 Dropout 影响和目标隔离。另起目录从缓存重建公开文件。共享目标、模型、投影与面板，不作独立显著性或普适性声明，实际删除影响 H 未测。

更新 README 和 HANDOFF。原始权重、逐例结果、掩码、个人路径及聊天原文留本地。只按本次用户授权逐项核查提交和推送，远端仅 L-Dramatic/PLAN-A，不强推，不改聊天同步。失败时说明已完成的独立步骤与阻塞点。

## 附录 · 用公开汇总表核验下界

从仓库根目录执行。输入必须用 CSV 原精度。4 个同编号组合与 12 个异编号组合按各自数量还原交集总数，只在计数恒等式里合并。

```python
from csv import DictReader
from math import comb
from pathlib import Path


def exact_count(x):
    if abs(x - round(x)) > 1e-7:
        raise ValueError("use full precision and verify denominators")
    return round(x)


def freq_bound(row):
    n = int(row["n_lists"])
    assert tuple(int(row[k]) for k in
                 ("within_pairs_each", "same_pairs", "different_pairs")) == (6, 4, 12)
    def hits(col, pairs):
        return exact_count((10 - float(row[col])) * pairs * n)
    wa, wb = hits("within_A", 6), hits("within_B", 6)
    cross = hits("cross_same", 4) + hits("cross_different", 12)
    for a in range(5):
        for b in range(5):
            val = 2 * (comb(a, 2) + comb(b, 2)) - a - b - a*b
            assert val <= 8 * int(abs(a-b) >= 3)
    numerator = 2 * (wa + wb) - 80*n - cross
    return wa, wb, cross, max(0, (numerator + 7) // 8)


with Path("reports/005/cross_group.csv").open(encoding="utf-8-sig") as f:
    fixed = next(row for row in DictReader(f) if row["method"] == "Fixed-A")
assert freq_bound(fixed) == (15600, 15525, 30423, 989)
print(freq_bound(fixed))
```
