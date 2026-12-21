# PLAN-A 第 034 轮 · 能否用评分时已知的触底比例，校准共享读出的 Pearson 均分？

给本地 Codex。只执行本轮，完成后停止。沿用原有仓库和交接流程。仅用现有 CIFAR-10、QNLI 缓存，单机 CPU，新增训练、归因重算、付费与实验下载均为零。不要读取 MNIST、201 个留出目标、GPT-2 或其他库。

## 1. 做一次有明确对照的方法实验

[033](https://github.com/L-Dramatic/PLAN-A/blob/052b910ab102db34dcc87953201e18aacf5b1852/reports/033/REPORT.md) 的预设主判成立。CIFAR-10 上用 500 份不同读出评价 500 个查询，A（250×2）相对 B（100×5）降低 RMSE 9.5079%。评价 2,000 个查询时 A 的 RMSE 反而高 11.7078%。QNLI 三个 k 都支持 A。更换成不扣噪的全库目标会改变问题，保留上述结论。

**033 后的新分析。** 设 z 为当次所有 Q 个查询的误差均值，s 为误差平方的均值，D=Q(s−z²)/(Q−1)。均匀无放回抽 k 个查询，评价其自身均分，条件风险恰为 z²+(1/k−1/Q)D。先分单元计算，再等权。全查询时平均 z² 等于偏差平方加方差（分母 n）。以下是 A 减 B，单位 10⁻⁶。

| 库 | 均分偏差平方差 | 均分方差差 | k=500 的查询抽样项差 | k=500 总差 | k=2000 总差 |
|---|---:|---:|---:|---:|---:|
| CIFAR | +5.094202 | −2.871705 | −7.433772 | −5.211276 | +2.222496 |
| QNLI | −1.634116 | −3.859733 | −5.711543 | −11.205392 | −5.493849 |

CIFAR 的 A 波动较小，却存在 +0.00262747 的均分偏差。原论文的分母保护在 A 中触发 10.4453%，B 中仅 0.0670%，QNLI 中为 0。尝试用这个可观测比例调节分数。触底可能仅是噪声的指示量，先检验可用性。

**唯一主问题**为换用预先固定的 TRAK-10 单元 6、7、8、9 和新随机流后，CIFAR-10 / ResNet-9、A、k=2000、互斥参考 H 下，按触底比例校准的 C 能否降低原评分 U 的均方误差？四单元先平方再等权，比较 C-A 与 U-A。比原本更优的 U-B 能否更准是额外的预算问题。两种结论分开给。

### 为什么系数是 0.10

取当次查询组原均分 t、同组参考均分 h、触底比例 f、误差 e=t−h，g=ft。候选均分为 t−ηg。给定实验分布，其相对 U 的风险差精确等于 η² E[g²]−2η E[eg]。E[g²]>0 时，描述性最优系数为 E[eg]/E[g²]。此式需要参考，不能拿新结果拟合候选。

在看过 033 后，试过固定缩小 0.5%、1%，以及 η=0.05、0.10。033 CIFAR A 的事后最优 η 约 0.09528。选简单的 0.10 并永久固定在本轮评分中。0.05 亦有收益。033 原单元的事后回放如下。

| 全查询 A 的 RMSE | 原 U | 固定缩小 1% | 按比例 C |
|---|---:|---:|---:|
| CIFAR | 0.003345017 | 0.002050500 | 0.002040372 |
| QNLI | 0.001428778 | 0.004984761 | 0.001428778 |

CIFAR 上 C 比 U 低 39.00%，比 U-B 低 31.86%。固定缩小 1% 在 CIFAR 也很接近，但伤害 QNLI。回放 028、029、031、032 的 CIFAR 全查询 A，TRAK、SOURCE、EK-FAC 在可用条件下亦有改善，旧轮 B 的影响小且有轻微反例。各轮目标和抽样不同，不能合并为独立复现。上述数值均为旧表探索。检验新单元时不得回调系数、换主库或筛选单元。

## 2. 先归档、核验和冻结

先读 AGENTS.md、HANDOFF.md、根任务，检查 Git 分支、状态、远端、已有运行和断点。033 实验锚点 `052b910ab102db34dcc87953201e18aacf5b1852`，其后的 `4e7b10e88e2662434794fd4579af66942a622220` 是脱敏对话同步。按锚点原字节归档 033 根任务为 `reports/033/TASK.md`，已存在则比对。再将本文件置为 `CODEX_NEXT.md`，只改必要链接。保留旧锁、旧数据、判断和已有工作。若 034 已完成只核验，不重跑。

| 033 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `af1eae93ee56513e7b5b7abd26c2a3e18531f3435adbad117fd68a139d05e396` |
| `reports/033/checks.json` | `20f7e0c327a638b3a65850781d148d7e2e22145c267c08ad188d930d2f533d7e` |
| `reports/033/repeat.csv` | `cec9371932b0f576509a84540e7430331a209186c73e1143059cac35b9a773ed` |
| `reports/033/summary.csv` | `8087de2832a81410c809f547a86446933ff2fc299fa32f534242f82cb6b5c9b4` |
| `tools/freeze033.py` | `e8707dd609139267b10bab05bc367cb40179a9ad8ff482a2aacd367caa2f4ae8` |
| `tools/predict033.py` | `2c1c53a5973c177ece6ef6fab48892a25f13ed6295493c23263fb93ea3975592` |
| `tools/score033.py` | `8ba853f82008ea7f06915c8cb9a763e8e5b8ffa3a3e9e932a271feaff95e9ab8` |
| `tools/reference033.py` | `b6ca1f15316b8b3ef3e47684257fd8f00d991397092b2dc51ae6c9460baf6a23` |

先执行 `python -I -S -B tools/summarize033.py`、`python -B -m unittest discover -s tools -p "test_*033.py"` 与文末 033 复核。沿用 .venv015、NumPy 2.3.5、float64、单线程 BLAS。核验[作者源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)及[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)。数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。

| 现有只读缓存 | SHA-256 |
|---|---|
| `runs/report015/cifar10/pool.npz` | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| `runs/report017/pool_tda_source_L3.npz` | `eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2` |
| `runs/report015/cifar10/pool_tda_ekfac.npz` | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| `runs/report016/pool_tda_trak10.npz` | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| `runs/report023/qnli/pool.npz` | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| `runs/report023/qnli/pool_tda_trak5.npz` | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |
| `runs/report030/qnli/pool_tda_ekfac.npz` | `b071423edf9c06bf62099d69126af1e75092c9a19511b2341c18497a0b8f3161` |
| `runs/report030/qnli/pool_tda_tracin.npz` | `adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3` |

- 两库均用 6、7、8、9 四个相继单元，与 033 的 2–5 分离。CIFAR 的 P=TRAK-10、S=SOURCE L3、E=EK-FAC，各有 50、30、30 单元。QNLI 的 P=TRAK-5、E=EK-FAC、Tn=TracIn，各 20 单元。按 tools/freeze028.py 与 freeze030.py 的 UNITS、033 的 nested、bank_stamp、维度、顺序、子集摘要和有限性核验。每个方法逐单元调用 `predictions_tda(pool,tda,[u])`，比对对应 g[u]。不集成。检查历史是否用过这些单元，如实记录。新流仍来自同一经验库。
- 新建 tools/*034.py 和 runs/report034。先完成小矩阵、计划和摘要核验，载入正式数值前封存并回读任务、判据、代码和依赖、计划、旧轮观察、输入和版本。每库各方法独立核验，缺次要文件只记该项未测，保留可用的主实验。禁调会下载或写入旧目录的入口。先按固定计划运行，不做新参数搜索。
- 每 32 个 b 一块，绑定输入、代码、事前锁、单元、计划切片、维度和摘要。候选计算和封存后再单独构造、封存 H，回读后评测。候选函数只接收当次 X 和 500 份读出及固定常数。只复用完全匹配断点，异常不补抽、不删单元、不替换失败结果。可共享同库 Y 的统计量、触底向量，按方法流式取 X 降内存。

## 3. 同样预算，换随机流与归因单元

沿用 033 的 plans33，仅把随机种子前缀 33 换成 34。每库 n=2,048 次，所有方法、单元和查询共用同一计划。A、B 固定配对。以下索引程序已验算。

~~~python
from hashlib import sha256
import numpy as np

def plans34(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([34,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([34,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()

for R,M in ((40,300),(20,400)):
    for b,mask,ix,digest in plans34(R,M):
        assert np.array_equal(np.sort(mask),np.arange(M))
        assert (np.sort(ix,axis=1)==np.arange(R)).all()
    print(R,M,digest)
~~~

预期的计划 SHA-256 为

~~~text
40 300 8dbb251a2c83a90acce5f56541c8bf4e194c44031f275810148e6b2973f3ae3b
20 400 21ef7db15992ecea18d4fa387c5022ece3d8e1090b2250c0e3b4cd28cdb9cd3e
~~~

Y[R,M,Q] 在 CIFAR 为 [40,300,2000]，在 QNLI 为 [20,400,2000]。ix 按物理子集 j 索引。A 取 mask 前 250 行各 ix[j,:2]，B 取前 100 行各 ix[j,:5]。两者各 500 份不同读出，交集 200，并集 800。H 取全部 M 个物理子集的 ix[j,5:]，即 35 或 15 份，连未选子集也保留前五份不进参考。H 与两候选当次零物理读出重叠。H 是同库互斥代理参考，有噪声且和候选有互补依赖。首尾 b 用显式补集和独立直接法核验，快路径沿用 033 的中心化补集。

## 4. 只改候选的均分，不改变 H

逐查询从 m 个子集各 r 份观测计算 Z（每行副本均值），S（各行样本方差的均值，行内分母 r−1）。Aₓ=Var(X)、V=Var(Z)、Bxy=Cov(X,Z) 分母均为 m−1。沿用 033 的 U/H。

~~~text
D_q = V_q − S_q/r
F_q = 1{D_q < V_q/4}
U_q = clip(Bxy_q / sqrt(Aₓ_q max(D_q,V_q/4)), −1, 1)
~~~

H 同公式，用留出的 r=R−5 份、全部 M 行，始终保留原倍率上限 2。保护分母与最终相关系数裁剪是两步。F 是最终裁剪前的触底事件，恰等于边界不计。逐次保存触底、非正及最终裁剪数。V 或 Aₓ 非正、非有限、方差异常要报错。D_q 非正时按原定义触底，不丢弃。

对同一个查询组 I，t、h、f 分别为组内 U、H、F 的均值。k=2000 用全部查询，k=500 用均匀无放回选出的组自身。F 为比例 0 到 1。每项对 h 计算平方误差。

| 简记 | 评分 | 问题 |
|---|---|---|
| U | t | 原始分数 |
| C | (1−0.10 f)t | 本轮唯一候选。f=0 时精确回到 U |
| P99 | 0.99 t | 固定缩小 1% 能否同样奏效 |
| K19 | 原公式将 V/4 改为 V/1.9²，逐列重新求分再取均值 | 直接收紧作者已有的 clip 参数会怎样 |
| Step | f≥0.05 时用 P99，否则用 U | 只在 k=2000 比较。检验仅区分高低触底环境是否够用 |

Step 的 5% 来自 033 环境差异，是强简单对照。K19 单独从原观测计算，不能再加 C。所有分数共用同一抽样和 H。全查询时 f 由候选的 Y 唯一决定，同一 b 和配置内所有归因方法共用正比例因子，因此 C 不改变同组方法的排序。贡献范围是相关均分的校准和预算使用，不主张排名改变。

## 5. 统计、判据和结论分层

每次重复先逐单元算损失，再在该方法的四个单元间等权。不要把不同方法或单元当独立重复。风险为跨 b 损失均值，RMSE 为风险平方根。比较左减右的逐 b 损失差 d，负值有利左，给 Δ=mean(d)、MCSE=sd(d,ddof=1)/√2048、Δ±3MCSE、100×(1−RMSE左/RMSE右)、负正平计数和极值编号。该区间衡量条件模拟精度。分母为零报 NA。

**主判为 CIFAR 的 P、A、2,000 查询，C 减 U。** 数据完整且上端 <0，确认校准在新单元降低原 A 风险。下端 >0，确认在本条件造成损失。区间含零，证据不足。若两种分数逐项相同，直述无变化。缺主数据或关键核验失败记未完成。用未舍入量。去掉每个连续 32 次块和每个单元，分别重算 64 次和 4 次，给范围、变号和变判，不另增通过条件。

**次诊断逐条下结论，不作为一串必须全过的门槛。**

1. **预算。** 新单元上报告原 U-A 对 U-B、C-A 对 U-B、C-A 对 C-B 的配对差。只有原 U-A 明确输 U-B 且 C-A 明确赢 U-B 时，称“校准后的 A 反超原 B”。若两端都由 A 胜，报告优势大小，不要求重现旧符号才能判主问题。
2. **简单方案。** 同档报 C 对 P99、K19、Step，及各自对 U。固定缩放若相当，承认它也有效。若 C 只胜 U，结论就限定为比 U 更准。区间跨零时不写成两者等价。QNLI 若 f 恒为零，C 与 U 精确相同是预期行为。
3. **迁移。** 两库各方法，A/B、k=500 与 2,000 分开报告，突出各方法 A 档 C 对 U。保留反例与逐单元结果。不要跨库或跨方法汇成一个胜率。只对主判做去块。缺次诊断不改主判。
4. **为什么有效。** 在 k=2000，按单元把 MSE 变化分为均分偏差平方变化与方差变化（分母 n），再等权。报 f 均值、标准差、分位数、e 与 ft 的均值、E[eg]、E[g²]，核验二次恒等式。报告 η=0.10 的线性和二次项。可给事后最优 η 及正收益区间作为诊断，E[g²]=0 报 NA，不据此改评分。
5. **是否用到了当次信息。** 对全查询，用该库该配置其他 b′ 的 f 乘本次 t，保持 h 不变。每行所有 b′≠b 的平均损失为 e²−0.2et·mean_−b(f)+0.01t²·mean_−b(f²)。按单元再合并，对照真实 C 和固定该库全体平均 f 的结果。错配只需一二阶和，只报点差。若差异很小，说明主要是针对不同噪声环境调整校准强度。不能把组合数当新样本。

### 随机 500 个查询时，组内比例要和组内分数一起计算

主判不依赖此项。这里给出精确的低成本算法，避免先用全部 2,000 个查询算 f 再代入子组。令 e_q=U_q−H_q。定义 M(x₁,…,xᵣ) 为同一个均匀无放回 k 元查询组内各向量均值之积的期望。则

~~~text
L_U = M(e,e)
L_C = M(e,e) − 0.2 M(e,F,U) + 0.01 M(F,U,F,U)
L_P99 = M(0.99U−H, 0.99U−H)
L_K19 = M(K19−H, K19−H)
~~~

任意乘积中，按各索引相等关系分块。含 m 个不同查询的项入组概率为 (k)ₘ/(Q)ₘ，括号是下降阶乘。下面的代码是可独立复核的参考实现。正式使用可按批向量化、缓存乘积和，浮点数组 F 取 0 或 1。候选评分阶段只封存 U、F 与 K19 所需量，含 H 的矩一律在参考封存后计算。

~~~python
import math
import numpy as np

def partitions(ids):
    if not ids:
        yield ()
        return
    i = ids[0]
    for p in partitions(ids[1:]):
        yield ((i,),) + p
        for j in range(len(p)):
            yield p[:j] + ((i,) + p[j],) + p[j+1:]

def moment(k, *cols):
    # 向量最后一维为查询，允许前面有相同的批维
    Q, r = cols[0].shape[-1], len(cols)
    assert 1 <= k <= Q and 1 <= r <= 4
    sums = {}
    def joint(block):
        if block not in sums:
            v = cols[block[0]]
            for j in block[1:]:
                v = v * cols[j]
            sums[block] = v.sum(axis=-1, dtype=np.float64)
        return sums[block]
    def distinct(blocks):
        if len(blocks) == 1:
            return joint(blocks[0])
        first, rest = blocks[0], blocks[1:]
        ans = joint(first) * distinct(rest)
        for j, other in enumerate(rest):
            merged = tuple(sorted(first+other))
            ans = ans - distinct(rest[:j] + (merged,) + rest[j+1:])
        return ans
    result = 0.
    for blocks in partitions(tuple(range(r))):
        m = len(blocks)
        if m <= k:
            result = result + (math.perm(k,m)/math.perm(Q,m)) * distinct(blocks)
    return result / (k**r)
~~~

还可对 k=2000 直接算四种分数与平方，核对上式。k=500 无需枚举正式查询组。若次诊断计算出错，先保留已完成的主实验，不追加读出。

## 6. 验收与交付

- 小矩阵覆盖 033 原验收的物理行、补集、交集计数、候选隔离、输入错误、触底等号、非正、裁剪、失败断点。另测 f 为 0、1 和 0.05，正负 t，各单元误差抵消，只更换 H 不影响候选，显式枚举小 n 错配和小 Q 所有非空查询组验证二到四阶矩。首尾 b 全列独立双算 U、F、K19 和 H，计数逐项相同，分数最大绝对误差 ≤10⁻¹¹。
- 建议公开 `reports/034/repeat.csv` 每库、方法、配置、b、单元一行。齐全时 2×3×2×2048×4=98,304 行。含 bank、attr、config、unit、b、t、h、floor_count、非正与截断数、K19 均分。另给 k=500 的 M(e,e)、M(e,F,U)、M(F,U,F,U)、P99 与 K19 风险。由此可离线重建主判、系数分解、所有基线和配对统计。建议按库拆分大文件并保留统一读取入口。使用可往返精度，保留失败标记，不上传逐查询数组和具体索引。
- 保存报告、summary.csv、比较与去块去单元表、机制诊断、checks.json、历史复核、测试及标准库只读复算 `python -I -S -B tools/summarize034.py`。两次离线导出数据逐字节比对。报告写明分母、异常、算力、时间、版本、命令、冻结与复算误差。首段先答主问题改善多少，再答能否超过原 B、简单对照能解释多少、跨方法表现。明确旧表回放和新流结论的区别。
- 更新 HANDOFF.md。旧判不动。沿用数据卡 CC BY-SA 4.0 和代码来源说明。遵循 AGENTS.md 和现有推送授权，逐项审查公开内容，脱敏、核验远端，不强推，不覆盖其他工作。原始模型、读出、逐查询或逐样本数据、私有路径和原始聊天留在本地。完成或记录阻塞后停止，不自行启动 035。

## 附录 · 033 公开表事后回放

在项目根目录运行。输出每库每档的触底率、偏差、原 RMSE、C 与 P99 的 RMSE、描述性最优系数。下行是相对 U 的 RMSE 降幅百分数、配对 MSE 差与 3MCSE。仅供核对旧数据，禁止借 034 结果重新选择参数。

~~~python
import csv
import numpy as np
from pathlib import Path
with Path("reports/033/repeat.csv").open(encoding="utf8",newline="") as f:
    rows=list(csv.DictReader(f))
assert len(rows)==16384
for bank in ("cifar10","qnli"):
    a=sorted((x for x in rows if x["bank"]==bank),key=lambda x:(int(x["unit"]),int(x["b"])))
    assert [(int(x["unit"]),int(x["b"])) for x in a]==[(u,b) for u in range(2,6) for b in range(2048)]
    def col(name):
        return np.array([float(x[name]) for x in a]).reshape(4,2048)
    for arm in "AB":
        t,h=col("U"+arm),col("H")
        e=t-h
        f=col("U"+arm+"_floor")/2000
        g=f*t
        E=lambda v: float(v.mean())
        rms=lambda v: E(v**2)**.5
        print(bank,arm,E(f),E(e),rms(e),rms(e-.1*g),rms(e-.01*t),
              E(e*g)/E(g*g) if E(g*g)>0 else "NA")
        for tag,d in [("C",.1*g),("half",.05*g),("fixed",.01*t)]:
            x=((e-d)**2-e**2).mean(0)
            print(tag,100*(1-rms(e-d)/rms(e)),E(x),3*x.std(ddof=1)/2048**.5)
        np.testing.assert_allclose(e,col("UH_"+arm+"_z"),atol=1e-14,rtol=0)
~~~
