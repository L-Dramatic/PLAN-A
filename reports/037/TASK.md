# PLAN-A 第 037 轮 · 多一次读出会让校正 Pearson 更不准吗？

给本地 Codex。按原工作方式只执行第 037 轮。沿用现有 CPU 缓存，新增训练、归因重算、实验下载与付费均为零。只分析 CIFAR-10 和 QNLI 的全 2,000 查询均分。保留 MNIST、201 个留出目标、GPT-2 和其他库的隔离。

## 1. 要回答的一个主问题

**固定 CIFAR-10 / ResNet-9 / TRAK-10 的 64 个子集，给每个子集增加第 3 份独立训练读出，原校正 Pearson 均分 U 对共同参考 H 的均方误差是否反而增大？** 锁定正向预报。每次从 128 份增加到 192 份，前两份完全复用。只用下文这一项决定主判。增量的来源、校准后的趋势、另一数据库和其他方法单独报告。

如果成立，研究问题可以直接落在评测设计上。用户多买了 50% 的读出，分数的波动可能已经下降，系统偏差仍可能让总误差上升。需要区分哪些归因方法有这个问题，以及怎样恢复多读一份的价值。这里衡量不同读出数，实验本身只重抽缓存。

### 1.1 来自 036 的证据层级

[036 正式实验](https://github.com/L-Dramatic/PLAN-A/blob/a00287f7b9ec22c45dcb16249f7f1011ae6df7a1/reports/036/REPORT.md)确认了偏差变号。在 CIFAR P 的 40 个子集上，预报方向与实测相符。2 份时 −0.7067%，3 份时 +2.1278%。保留 2 份、只将候选倍率上限从 2 调至 2.25 时为 +2.2727%。036 主判、历史锁和报告保持不变。

**以下是 036 完成后从公开表重新配对的探索结果。** 这里 x 为单元有符号误差，先按单元平方再平均。表中所有变化都是同一规则的 3 份减 2 份。RMSE 一列为百分比变化，其余以 10 的负 6 次方为单位。区间是 ±3MCSE。

| 规则 | 子集数 | RMSE 变化 | ΔMSE | 区间 | Δ偏差平方 | Δ误差方差 |
|---|---:|---:|---:|---:|---:|---:|
| U | 40 | +26.42% | +22.963 | [19.687, 26.239] | +29.580 | −6.617 |
| U | 100 | +25.37% | +9.784 | [9.036, 10.531] | +12.669 | −2.885 |
| U | 160 | −0.97% | −0.281 | [−0.741, 0.179] | +1.723 | −2.004 |
| GCal | 40 | −14.07% | −9.634 | [−10.968, −8.301] | +0.013 | −9.647 |
| GCal | 100 | −13.72% | −3.303 | [−3.758, −2.849] | +0.091 | −3.394 |
| GCal | 160 | −15.28% | −2.111 | [−2.388, −1.834] | +0.054 | −2.165 |

- 40 行时四单元平均有符号误差在 2,048 次中全部上移，1,387 次跨过零。选择 64 行是验证 40 到 100 行之间的现象。32、128 用于观察边界。不要看到结果后重选主点。
- 原 U 在 EK-FAC 三档均因第 3 份受益。GCal 和固定乘 0.99 的 P99 在 CIFAR 三种方法乘三档的 9 格均因第 3 份受益。要同时报告每档绝对精度。起点差的规则也可能有较大降幅。
- QNLI 全部零触底，GCal 返回 U。只用可公开的均分 t 做一次 `t·[1+(1−t²)/(2(m−1))]`，TRAK-5 在 40×2、40×3 相对 U 的 RMSE 分别下降 17.8060%、24.0771%。这给了简单而强的对照。逐查询后再平均有不同含义。
- 附录 C 回放以上关键数值。新配置与新随机流用于在同一经验库内检验，不能当成重训独立数据库。已经看到 036 后才提出的三阶预测、跨配置风险与均分修正均属探索。

## 2. 实验输入与事前锁

检查 Git 状态、分支、远端、已有结果和断点，阅读 AGENTS.md、HANDOFF.md、根任务及 036 报告。实验锚点 `a00287f7b9ec22c45dcb16249f7f1011ae6df7a1`。随后 `944b8d7`、`2c81e67` 为脱敏对话同步，保留用户更新。以实验锚点的 Git 原字节归档原根任务至 `reports/036/TASK.md`，已有则核对。将本任务原文放在根 `CODEX_NEXT.md`，按需维护链接。已完成 037 则仅核验。使用新脚本与 `runs/report037`，不得以旧入口覆盖原锁或原数据。

| 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `565759d5d120ce01e62efcf0b8242f1fff31b2ebc92ff2df8f2c2cc696d1dd2e` |
| `reports/036/checks.json` | `417230a4030e440f5d389f6578e15a83961dbae853ba427c21e0b2c2b58197c9` |
| `reports/036/forecast.json` | `5899d46f8e8108243476b7453cd82b324a4a7dac69f6caeb42fcacf8c8cbe8f8` |
| `reports/036/summary.csv` | `7ddfc78a18954c5d38ec7cbb8a31411271592827a56a50a4d32fbb281e340415` |
| `reports/036/comparison.csv` | `4b43740bbb4b7f2a00f834df470db12a2e439e283d373edc61c096789a0b26e3` |
| `reports/036/direction.csv` | `28fa1a72bb22eb64cb714f5806937599ed93b9d7c2fbf7a76145aad22e5fa7ae` |
| `tools/freeze036.py` | `cb7be909230c90d4d8cd6dc66bc6d0ca7e8cf78638b57c57a7ed6c47655a63d2` |
| `tools/score036.py` | `915e3d6cb872417703428a791fd384bd6d4b64a6259372e0cec154da6e3c9b56` |
| `tools/model036.py` | `e4dd7c6c38f88f05d16ccb64c90f7a31d91737007fe17e69028076b8c9046021` |
| `tools/predict036.py` | `02f7db5de687c0ec01a613a56776b565c967c254fbe715003a9b06943600a82d` |
| `tools/reference036.py` | `ffd103cb46c190a245ca25baff70df70eb6d1f949f0c7cb4db96fe78fffca7c8` |
| `tools/metrics036.py` | `f014c49eabd4d464a06a7a1408242f24e173afe187361c73f24cf495297ffef1` |
| `tools/score025.py` | `6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685` |

| 只读缓存 | SHA-256 |
|---|---|
| `runs/report015/cifar10/pool.npz` | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| `runs/report017/pool_tda_source_L3.npz` | `eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2` |
| `runs/report015/cifar10/pool_tda_ekfac.npz` | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| `runs/report016/pool_tda_trak10.npz` | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| `runs/report023/qnli/pool.npz` | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| `runs/report023/qnli/pool_tda_trak5.npz` | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |
| `runs/report030/qnli/pool_tda_ekfac.npz` | `b071423edf9c06bf62099d69126af1e75092c9a19511b2341c18497a0b8f3161` |
| `runs/report030/qnli/pool_tda_tracin.npz` | `adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3` |

- 沿用 .venv015、NumPy 2.3.5、已有 SciPy、float64 和单线程 BLAS。按 036 核对[源代码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)、[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)和数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。
- 在根任务切换前做一次 036 公开复算。运行 `python -I -S -B tools/summarize036.py`、`python -B tools/audit036.py` 与 `python -B -m unittest discover -s tools -p "test_*036.py"`，核对 checks、12 表摘要和附录 C。新建工具不改历史脚本。
- 先完成附录预报、合成测试和计划验证。读取正式实验数组前，封存并回读任务、代码依赖、输入摘要、环境、理论参数和预报、抽样计划、单元、主判与次结果。保存失败与实现修正，不因实测结果改规则。缺少次项只标未测并继续其余项目。缺主项先尝试原哈希的本地缓存和断点，不能替换主方法或单元。
- CIFAR 的 Y 形状为 [40,300,2000]，行维为第二维。P=TRAK-10，S=SOURCE L3，E=EK-FAC。各方法分别使用同一编号集合 18、19、20、21。QNLI 的 Y 形状为 [20,400,2000]。P=TRAK-5，E=EK-FAC，Tn=TracIn，使用 18、19。查历史使用情况并披露。相对 036 换了单元，未必是历史上从未被聚合使用的单元。编号从零开始，读出副本和归因单元是两套索引。
- 沿用 036 的 nested、bank_stamp、子集摘要、顺序、方法、单元边界、有限性和形状核验。逐单元 `predictions_tda(pool,tda,[u])` 比对 g[u]。不先集成。候选阶段只收到当档的 X 和 Y。先完成全部候选封存和回读，再由独立阶段生成 H，H 封存回读后才配对。禁止利用 H、预报参数、其他档位或额外读出来校准。预报与打分模块隔离。
- 每库 2,048 次，块长 32。断点绑定锁、代码、输入、计划切片、库、方法、单元、配置、形状及内容摘要。相同计划可续，异常不删行、不补抽。保留无关文件。

## 3. 每次抽样与参考

使用 m∈{32,64,128} 与 r∈{2,3} 的六个组合。每次所有方法、配置及单元使用同一计划。取 mask 前 m 个物理行 j 及各自 ix[j,:r]，共 64、96、128、192、256、384 个不同读出。检查任意两档物理交集等于 min(m₁,m₂)·min(r₁,r₂)，总并集 384。H 在全部 M 行各取 ix[j,5:]，包含候选未选行，倍率上限 2。CIFAR 用 300×35，QNLI 用 400×15。保留每行前五份的排除设置以便与历史可比。同一 b 的 H 与候选的物理读出交集须为零，方法和单元一一对应。共享行身份与有限库的依赖仍存在。

~~~python
from hashlib import sha256
import numpy as np

def plans37(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([37,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([37,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()

for R,M in ((40,300),(20,400)):
    for b,mask,ix,digest in plans37(R,M):
        assert np.array_equal(np.sort(mask),np.arange(M))
        assert (np.sort(ix,axis=1)==np.arange(R)).all()
    print(R,M,digest)
~~~

计划末尾摘要应为

~~~text
40 300 626896bb4294da14d3fea552bac43333a68a770de4bda2283a10ecb12443ddf4
20 400 be1e13947fdb1fd8028ffa0e189d8e53a651790eac00b06d56128ef6eff67a37
~~~

## 4. 唯一主判及必要分解

定义 x_{r,b,u}=U_{r,b,u}−H_{b,u}，每次 b 都有各自的 H。主点只取 CIFAR P、m=64、2,000 个查询、四个单元，B=2,048。

~~~text
d_b = mean_u( x_{3,b,u}² − x_{2,b,u}² )
Δ   = mean_b d_b
I   = Δ ± 3 · sd_b(d_b, ddof=1) / sqrt(B)
~~~

- 未舍入区间下端 >0，确认额外读出使相对 H 的 MSE 增加。上端 <0，额外读出改善精度，反驳预报。其余完整情形含触零为证据不足。缺主数据或关键核验失败为未完成。
- 各档 RMSE 为 sqrt(mean_b mean_u x²)。报告 100·(RMSE₃/RMSE₂−1)、Δ、MCSE、区间、负正平、极值 b 和逐单元值。分母为零的百分比记 NA。同步去掉每个连续 32 次块，另逐一去掉一个单元，复算主判与范围。2,048 次是同库模拟重复，区间只描述该条件下的计算精度。
- 逐单元先算各自的均值平方和方差，方差分母 B，再对单元等权。核验 Δ=Δ偏差平方+ΔVar(x)。若 Δ>0 且 ΔVar(x)<0，可说偏差平方增量压过了方差下降。若 Δ>0 但 ΔVar(x)≥0，只确认风险增加，照实解释来源。若 Δ<0 同样分解。该解释不用来改动主判。
- 进一步分解 ΔVar(x)=ΔVar(U)−2Cov(U₃−U₂,H)，协方差分母 B，先逐单元再平均。036 的 40、100 行中后一项分别约 +0.0104、+0.0061（百万分之一），远小于 Δ。顺带报告把每个 H 统一加偏移 δ 后的解析敏感性 Δ(δ)=Δ−2δ·mean(U₃−U₂) 及令式子为零的 δ，零分母记 NA。这是参考误差诊断，不修改实际 H。

### 4.1 对照和单独的决策

1. **校准能否恢复额外读出的收益。** 对 GCal、P99 和第 5 节各候选同样计算 d_b。某规则的上端 <0 即增加读出后改善。若同时 U 的下端 >0，可说出现相反趋势。并列给出各规则在 64×3 相对 U(64×2)、U(64×3)、P99(64×3) 的配对风险差，直接区分起点变差与真正达到更高精度。保留相同规则自己的两档数值。GCal 对 U 的差中差按 b 直接相减，不拿两条区间相减。
2. **结果边界。** 在同一表中填满两库各方法三个 m 的 3 减 2 对比，含有符号误差、平均触底率、方差分解与交叉方向计数。记录 U 两档误差按单元等权后从负至正、从正至负、同号和触零次数。方法共享抽样，不累加成独立重复。不再选择别的 m。
3. **零触底下能否校准。** 指定 QNLI P 32×2 为次检验，预期下面的 Cal3 相对 U 改善。另报 Cal3 对 GCal、Cal1、Fmean、T_F、T_J 的配对风险差。有效性与复杂项增量分开写，简单规则最强时直说。CIFAR 各档也如实列出同规则表现。
4. **同一套公式能否跨两个噪声水平预报。** 只用第 6 节冻结的参数，计算 P 六档的预报偏差与实测偏差的距离。每库分别报 MAE 和两库等权 MAE，单位百分点。和三种近似及零预报比较。各档列误差和排名，宣布哪一种数值较低即可。S、E、Tn 仅作实测迁移，不套用 P 的相关强度作主判。

所有同档差按左减右平方损失并按 b 配对。上端 <0 改善，下端 >0 变差，逐项全同记无变化，其余证据不足。保留有价值的分项，不设置额外的联合否决门槛。

## 5. 候选评分

设 n=m−1，d=m(r−1)。对每个查询 q，X 是归因预测，Z 是每个子集 r 份 Y 的均值。A、V、Bxy 是 X、Z 的跨行样本方差与协方差，分母为 n。S 是各行 r 份读出的无偏样本方差的行均值。所有 clip 均截至 [−1,1]。用 036 的两遍中心化精度。检查 A,V>0，S≥0 和所有量有限。输入异常记录失败，不能当作统计回退。

~~~text
D_q = max(V_q−S_q/r, V_q/4)
U_q = clip(Bxy_q / sqrt(A_q D_q))
t   = mean_q U_q
f   = mean_q 1{V_q−S_q/r < V_q/4}
W_q = S_q / (r V_q)
ĉ   = (n−2)/n · mean_q W_q
~~~

保留触底等号、D 截前非正和相关裁剪的独立计数。f 和 ĉ 只取决于当档的 Y，每个 b、库、档位只统计一次。ĉ 先对原始 W 跨查询平均，不能截 W、改用中位数或按单元抽样。高斯模型下 W_q 服从 c_q 倍的 F(d,n)，期望 c_q n/(n−2)。这给了一个无需等触底事件出现即可估计平均噪声比例的方法。查询共享抽样会影响方差，跨查询异质性和非线性代入会留下偏差。

| 输出 | 计算 |
|---|---|
| U、C、Step、P99 | 分别为 t、(1−0.1f)t、f≥0.05 时为 0.99t 否则 t、0.99t |
| GCal | 沿用 036 的 `scale_score`。从当次 f 反推有效 c 并使用 G，零触底等沿用其回退逻辑 |
| Fmean | clip(t·[1+(1−t²)/(2n)])，只需公开均分 |
| T_F | 逐查询计算 clip(U_q·[1+(1−U_q²)/(2n)]) 再平均 |
| T_J | 沿用 025 公式外推至 r=2,3。z_q=S_q/(rD_q)，β_q=(0.5z_q+0.75z_q²)/n+0.75z_q²/d。逐查询计算 clip(U_q·[1+(1−U_q²)/(2n)]/(1+β_q)) 再平均 |
| Cal1 | 由 ĉ 求 G，令 u=t/G，输出 clip(u) |
| Cal3 | 用同一个 ĉ 求 G,J，输出 clip(u−(J/G)u³)。u 在代入三次项前不夹紧 |

Cal1 和 Cal3 都用附录 A 的 `coefficients`。有限的 ĉ 不在 [0,1) 时二者返回 U 并计数。ĉ=0 应使用无噪声的有限样本公式。积分失败应修复计算或报未测。候选不能读取附录预报中的 λ、ρ、H 的增益或其他档位的信息。每档每次的 G,J 在所有方法和单元间复用，避免重复积分。评分路径和预报路径拆成不同模块，参考实现放在一起只是为了可读性。H 始终是原校正均分，绝不随候选修改。

## 6. 模型推导与冻结预报

只在 036 的理想模型内做推导。独立行，(X,潜在读出) 为联合正态，总体相关 ρ，读出副本含独立、同方差、与潜在量及 X 独立的高斯噪声，λ 为噪声方差除以潜在读出方差。c=λ/(λ+r)。去均值并标准化后 X 和 Z 坐标的相关为 δ=ρ√(1−c)。

### 6.1 三阶项从何而来

两向量的长度记作 L₁,L₂，夹角余弦 z，记 A₀=L₁L₂z，B₀=L₁²+L₂²。相对于 δ=0 的联合密度比为

~~~text
(1−δ²)^(−n/2) · exp[(δ A₀−δ² B₀/2)/(1−δ²)].
~~~

关于 δ 展开，一次项系数 A₀，三次项系数 A₀(1+n/2−B₀/2)+A₀³/6。δ=0 时两长度独立服从 χ_n，且与 z 和组内残差独立，z² 服从 Beta(1/2,(n−1)/2)。观测评分对 z 是奇函数。保留分母保护和最终裁剪，定义

~~~text
K_k(v)  = n E_z[z^k clip(vz)]                       k=1,3
v_j     = max(1−c·n/(n+j)·F(d,n+j), 1/4)^(−1/2)   j=1,3
T(j,k)  = E_F K_k(v_j)
Aχ      = (E χ_n)²/n
G       = √(1−c) Aχ T(1,1)
J       = (1−c)^(3/2) Aχ [T(1,1)−(n+1)T(3,1)+(n+1)²T(3,3)/3]/2
E U_q   = Gρ + Jρ³ + O(ρ⁵)
~~~

权重 L₂^j 使 χ_n 的径向密度变为 χ_{n+j} 的常数倍，且 E[L₁³]=(n+1)E[L₁]。只有径向积分的自由度变化，夹角仍在 n 维。无噪声时 J/G=1/[2(n+2)]。Cal3 为局部级数逆，使用单个查询平均 t 是跨查询近似。它针对潜在相关的局部失真，真实实验用有限 H 评测。不能声称任意相关下精确或无偏。

### 6.2 新配置预报

使用 023 记录的作者噪声中位数和 025 网格里的相关强度，配对选择是看过 036 后做出的。CIFAR P 用 λ=3.4301459729446515、ρ=0.25，QNLI P 用 λ=0.18777943860856183、ρ=0.45。四个模型各自使用相同输入，避免更换噪声锚点造成不公平。036 原预报继续按原 λ₀=3.5496710017303186 归档，本轮的 L 是换锚点的同公式重算。

1. L 为 036 局部增益 G。
2. N 为 G+Jρ²，显式保留截断下的三阶项。
3. D 为 025 近似 1+β−(1−ρ²)/(2n)，其中 β 用 z=λ/r 代入第 5 节公式。
4. S 为简单相加 G+ρ²/(2n)，检验精确三阶系数的增量。S 在本节指预报模型，表中另以字段 model 区分归因方法 S。

用各自模型的增益 g 预报 `100·(1−g_H/g)`，g_H 用同一参数在 (M,R−5) 下求。对应观测为 `100·mean_{b,u}(U−H)/mean_{b,u}U`，分母零报 NA。预报和观察都以百分数表示，差值用百分点。观测比值按 b 同步删一计算 jackknife SE。主判仍只看原分数平方损失。预报只解释偏差，无法单独决定 MSE 变化。

下表列顺序为 bank、m、r、L、N、D、S。用附录 A 的未舍入结果冻结。

~~~text
cifar10 32 2 -1.776725 -1.807789 +13.362815 -1.682899
cifar10 32 3 +2.223658 +2.249328 +4.917658 +2.309855
cifar10 64 2 +0.288874 +0.314071 +7.161956 +0.327809
cifar10 64 3 +2.168442 +2.205221 +2.560012 +2.205730
cifar10 128 2 +1.157098 +1.167706 +3.762908 +1.170824
cifar10 128 3 +1.447643 +1.462252 +1.357229 +1.461259
qnli 32 2 -1.289159 -1.003213 -1.005519 -0.980414
qnli 32 3 -1.376981 -1.091551 -1.085642 -1.067678
qnli 64 2 -0.572894 -0.441450 -0.441633 -0.435906
qnli 64 3 -0.613687 -0.482365 -0.480733 -0.476578
qnli 128 2 -0.222107 -0.168700 -0.168754 -0.167436
qnli 128 3 -0.241823 -0.188448 -0.188072 -0.187126
~~~

历史 036 的 P 六格等权 MAE 在相同锚点下，L、N、D、S 依次为 CIFAR 0.192331、0.206996、3.284769、0.201287 和 QNLI 0.111539、0.007781、0.007411、0.006809 个百分点。三阶项在 QNLI 的旧结果上有解释力，简单相加甚至更好。不要按库事后挑选最优公式再平均。

## 7. 验收、交付和停止

- 校验附录 A 的 G 与 036 的 `gain`。用余弦密度直接积分复核两个 K，再用 F(d,n+j) 密度积分复核 T，在保护阈值处拆开并处理尾项。覆盖 12 个点和两个 H、c=0，G/J 最大绝对误差目标 10 的负 9 次方。独立检查局部展开或在少量已知真值的正态合成数据上报告实际期望与 Lρ、Nρ 的距离及 MCSE。区分积分精度与截去高阶项的理论误差。
- 测试物理索引、互斥参考、评分隔离、0 触底但 ĉ>0、ĉ=0 及越界、等号、裁剪、方差退化、正负抵消、平方顺序、判据分支、缺文件和断点损坏。每库首尾 b 全方法全单元用独立直接法交叉核对每档统计量、评分、H 和计数。统计量和非积分评分绝对差 ≤10 的负 11 次方，积分评分 ≤10 的负 9 次方，计数一致。核验风险分解恒等式和 036 历史回放。
- `reports/037/REPORT.md` 顶部先回答主判，给出两档 RMSE、配对差、方向、分解、反例及 GCal 和 P99 两个对照。随后讲方法和双库预报。公开 `summary.csv`、配对表、去块去单元、预报、回放、核验与代码。公开表可恢复上述判断、异常 b、每个方法和配置。控制小数的可往返精度。
- 每库每配置一个 repeat CSV。完整时 CIFAR 每档 3×4×2,048=24,576 行，QNLI 每档 3×2×2,048=12,288 行，共 221,184 行。字段含 bank、attr、unit、config、m、r、reads、b、U、H、各规则、触底、非正、裁剪和回退。共享的 W 均值、ĉ、G、J、触底数与 GCal 增益可另存按 bank、config、b 唯一的 24,576 行表。不要公开逐查询量、具体样本 ID 或排列。
- 提供 `python -I -S -B tools/summarize037.py`，用标准库从公开表复算主判、预算、配对与敏感性。另用 SciPy 复核增益表和预报。两次离线导出数据须逐字节一致。记录运行命令、时间、版本、未测、来源、CC BY-SA 4.0，更新 HANDOFF。区分本轮原定与追加探索，区分均分精度和完整 Spearman LDS、排名或实际训练成本。
- 遵守 AGENTS.md 和现有授权。逐项核验脱敏与暂存，不上传缓存、原始读出、模型、私有路径、密钥或原始聊天。仅按已有授权向原仓库提交推送允许公开的文件并核验远端，不强推。完成或记录确实无法解决的阻塞后停止，不启动 038。

## 附录 A · 可运行的理论参考实现

可先保存为 `tools/model037.py` 作核验。正式运行须使候选仅依赖数学函数和本档可观测量。

~~~python
import math
from scipy import special as sp
from scipy.integrate import quad

def kernel37(v,n,k):
    b=(n-1)/2
    x=v**-2
    # k=1,3. n E[z^k clip(vz)] for z the cosine.
    if x>=1: return v if k==1 else 3*v/(n+2)
    tail=n*math.exp(b*math.log1p(-x)-math.log(b)-sp.betaln(.5,b))
    if k==1: return v*sp.betainc(1.5,b,x)+tail
    if k==3: return 3*v*sp.betainc(2.5,b,x)/(n+2)+tail*(1+b*x)/(b+1)
    raise ValueError(k)

def coefficients(m,r,c,cap=2.):
    assert m>3 and r>1 and 0<=c<1 and cap>1
    n=m-1
    d=m*(r-1)
    A=2*math.exp(2*(sp.gammaln((n+1)/2)-sp.gammaln(n/2)))/n
    if c==0: return A,A/(2*(n+2))
    cut=(1-cap**-2)*d/((1-cap**-2)*d+c*n)
    def T(j,k):
        a,b=d/2,(n+j)/2
        z=sp.betaln(a,b)
        def integrand(x):
            if not 0<x<1: return 0.
            w=math.exp((a-1)*math.log(x)+(b-1)*math.log1p(-x)-z)
            v=max(1-c*(n/d)*x/(1-x),cap**-2)**(-.5)
            return w*kernel37(v,n,k)
        I,e=quad(integrand,0,cut,points=[min(cut,a/(a+b))],
                 epsabs=2e-12,epsrel=2e-12,limit=180)
        if e>1e-9: raise ArithmeticError('quadrature')
        return I+sp.betaincc(a,b,cut)*kernel37(cap,n,k)
    a1=T(1,1)
    G=math.sqrt(1-c)*A*a1
    J=(1-c)**1.5*A/2*(a1-(n+1)*T(3,1)+(n+1)**2*T(3,3)/3)
    return G,J

anchors={'cifar10':(3.4301459729446515,.25,300,35),
         'qnli':(.18777943860856183,.45,400,15)}

def models(m,r,lam,rho):
    n=m-1
    z=lam/r
    beta=(.5*z+.75*z*z)/n+.75*z*z/(m*(r-1))
    G,J=coefficients(m,r,lam/(lam+r))
    return dict(L=G,N=G+J*rho**2,D=1+beta-(1-rho**2)/(2*n),
                S=G+rho**2/(2*n))

def forecast(bank,m,r):
    lam,rho,M,Rh=anchors[bank]
    model=models(m,r,lam,rho)
    ref=models(M,Rh,lam,rho)
    return {k:100*(1-ref[k]/g) for k,g in model.items()}

def score37(t,m,r,c):
    if not (math.isfinite(t) and math.isfinite(c)):
        raise ValueError('nonfinite')
    if not 0<=c<1: return t,t
    G,J=coefficients(m,r,c)
    if not math.isfinite(G+J) or G<=0: raise ArithmeticError('gain')
    clip=lambda x:max(-1.,min(1.,x))
    u=t/G
    return clip(u),clip(u-(J/G)*u**3)

if __name__=='__main__':
    for bank in anchors:
        for m in (32,64,128):
            for r in (2,3):
                p=forecast(bank,m,r)
                print(bank,m,r,*(f"{x:+.6f}" for x in p.values()))
~~~

## 附录 B · 统计核对示例

对两个形状为 [单元数,B] 的同规则候选矩阵和共享 h，按下式独立检查差和分解。

~~~python
import numpy as np

def split_risk(t2,t3,h):
    assert t2.shape==t3.shape==h.shape and t2.ndim==2
    x=t2-h
    y=t3-h
    d=(y*y-x*x).mean(axis=0)
    gap=d.mean()
    bias2=(y.mean(axis=1)**2-x.mean(axis=1)**2).mean()
    var=(y.var(axis=1)-x.var(axis=1)).mean()
    vs=(t3.var(axis=1)-t2.var(axis=1)).mean()
    dt=t3-t2
    cov=((dt-dt.mean(1,keepdims=True))*(h-h.mean(1,keepdims=True))).mean()
    assert abs(gap-bias2-var)<1e-13 and abs(var-vs+2*cov)<1e-13
    shift=None if dt.mean()==0 else gap/(2*dt.mean())
    return gap,d.std(ddof=1)/np.sqrt(d.size),bias2,var,vs,-2*cov,shift
~~~

## 附录 C · 从 036 逐次公开表回放

在仓库根运行，附录 A 与本脚本放同一个脚本目录。输出先后为 RMSE 百分比变化、ΔMSE、上下端点、Δ偏差平方、Δ方差。后五项均乘 10 的 6 次方。最后的 MAE 表仅为事后比较。

~~~python
from pathlib import Path
import numpy as np, csv
from model037 import forecast

root=Path("reports/036")
def old(bank,attr,m,r):
    with (root/f"repeat_{bank}_{m}x{r}.csv").open() as f:
        rows=[x for x in csv.DictReader(f) if x["attr"]==attr]
    rows.sort(key=lambda x:(int(x["unit"]),int(x["b"])))
    assert [(int(x["unit"]),int(x["b"])) for x in rows]==[
        (u,b) for u in range(14,18) for b in range(2048)]
    result={k:np.array([float(t[k]) for t in rows]).reshape(4,2048)
            for k in ("U","P99","GCal","h","floor_count")}
    return result

def pair(x,y):
    d=(y*y-x*x).mean(axis=0)
    l=d.mean()
    e=3*d.std(ddof=1)/np.sqrt(d.size)
    B=(y.mean(1)**2-x.mean(1)**2).mean()
    V=(y.var(1)-x.var(1)).mean()
    assert abs(l-(B+V))<1e-15
    return (100*(np.sqrt((y*y).mean()/(x*x).mean())-1),
            *list(1e6*np.array([l,l-e,l+e,B,V])))

for bank in ("cifar10","qnli"):
    errs=[]
    for m in (40,100,160):
        a,b=[old(bank,"P",m,r) for r in (2,3)]
        assert np.array_equal(a["h"],b["h"])
        for r,w in [(2,a),(3,b)]:
            obs=100*(w["U"]-w["h"]).mean()/w["U"].mean()
            errs.append([abs(x-obs) for x in forecast(bank,m,r).values()])
            if bank=="qnli" and m==40:
                assert not w["floor_count"].any()
                t=w["U"]
                y=t*(1+(1-t*t)/(2*(m-1)))
                print("mean adjustment",r,pair(t-w["h"],y-w["h"]))
        if bank=="cifar10":
            for s in ("U","GCal","P99"):
                x,y=[w[s]-w["h"] for w in (a,b)]
                print(bank,m,s,np.round(pair(x,y),5))
                if m==40 and s=="U":
                    x,y=x.mean(0),y.mean(0)
                    assert np.all(y>x) and ((x<0)&(y>0)).sum()==1387
    print("MAE",bank,np.mean(errs,axis=0))
~~~
