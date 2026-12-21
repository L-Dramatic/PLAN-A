# PLAN-A 第 036 轮 · 预测校正 Pearson 何时从低估变成高估

给本地 Codex。只执行 036。沿用原仓库与既有交接方式，单机 CPU，仅使用已有 CIFAR-10 和 QNLI 缓存。新增训练、归因重算、实验数据下载与付费均为零。不读 MNIST、201 个留出目标、GPT-2 或其他库。

## 1. 唯一主问题

[035 正式结果](https://github.com/L-Dramatic/PLAN-A/blob/bbf2906e3b7b5fd8df97101d779cbb283d7928f7/reports/035/REPORT.md)保留。CIFAR-10 / ResNet-9 / TRAK-10 全查询下，C(A400) 以 400 份不同读出超过四档 498–500 份原评分。相对 U(B500) 的 RMSE 降低 18.3143%。Step(A400) 降低 20.4650%，也优于 C(A400)。若双方都校准，C(A500) 比 C(A400) 更准。

本轮专门检验从 035 异常现象推出的一条新预测。**在 CIFAR-10 / TRAK-10 上，固定 40 个子集、2,000 个查询，原校正 Pearson 均分相对同一留出参考，是否会在每个子集用 2 份读出时偏低、用 3 份时偏高？** 两档在每个 b 共用同一批 40 行，前两份读出嵌套。分别用了 80、120 份，研究的是偏差机制。不要把它写成相同预算比较。

这是事前的双向预测。若成立，始终将分数向下缩的规则在新环境中会遇到方向问题。另测用新模型作校准能否降低 RMSE。机制预测、精度收益、跨方法和跨库结果分别下结论，主判不要求次诊断同时成功。本轮只做 k=2,000，免去子组估计噪声与非线性积分问题。

### 035 后的发现，必须标为事后探索

- 从 A500 到 M3，触底率从 10.4691% 降至 1.3916%，但原均分相对高估从 0.9880% 升至 1.0868%。SOURCE、EK-FAC 也上升。相对偏差定义为 E[t−h]/E[t]，不是各次相对误差的均值。同步按 b 删一估计，三种方法的增量依次为 +0.09874、+0.17053、+0.15649 个百分点，均超过各自 3 个模拟标准误。
- 根据候选自身触底比例反推有效噪声比，用第 3 节的增益修正回放 035，CIFAR P 的 A400、A500、M3、M4、B500 相对 U 的 RMSE 分别下降约 33.51%、38.08%、38.59%、22.20%、7.71%。旧 C 为 32.44%、38.96%、7.78%、1.34%、0.27%。A400 和 A500 上 Step 仍略好，M3 上 P99 已经相当强。该回放是在看过五档后设计，不能当作独立验证。
- 第 025 轮的局部展开没有显式处理分母触底。此处推导直接包含方差下限与相关系数裁剪。035 的简单线性缩放、阈值和固定缩放仍为正式对照。原论文和 035 均已使用分母保护。本轮检验的是保护、子集数和副本数共同影响偏差的可预测性。

## 2. 不看新数据的预报

只用 035 的 CIFAR A500 平均触底率 p₀=0.104691162109375。所有方法和所有 b 共享相同的触底标记时，每 b 只计一次。代入下面模型反推 λ₀=3.5496710017303186。这是一个从旧表确定的有效噪声比，没有用本轮得分拟合。预报只用于 CIFAR，不能直接套用到 QNLI。以固定 H 参考校正计算 G_H=G(300,35,λ₀)≈0.9985261346。

| m | r | 读出数 | 预报触底率 | 相对潜在均值 1−1/G | 相对 H 的预报 1−G_H/G |
|---:|---:|---:|---:|---:|---:|
| 40 | 2 | 80 | 31.0190% | −1.5558% | **−1.4062%** |
| 40 | 3 | 120 | 13.2265% | +2.1394% | **+2.2836%** |
| 100 | 2 | 200 | 21.4427% | +0.5119% | +0.6585% |
| 100 | 3 | 300 | 3.5175% | +1.6348% | +1.7798% |
| 160 | 2 | 320 | 15.7943% | +0.9298% | +1.0758% |
| 160 | 3 | 480 | 1.0637% | +1.1312% | +1.2769% |

另做一次控制变量干预。在 40×2 上保持候选 X、Y 和参考 H 完全相同，只把候选倍率上限从 2.00 放宽到 2.25。预报其相对 H 的偏差从 −1.4062% 转为 +2.1168%。这是固定干预，不扫更多上限。要单独报告这项预测是否成功。

正式读取新实验数组前，用附录代码生成包含 λ₀、G_H、六个点和干预点、精确未舍入数值的 forecast.json，封存、回读并校验。预报量级供评估偏离程度，主判只看预设的两个符号。不得用实测的 036 触底率重写此表。

## 3. 理论假设与推导

以下为本项目待验证的模型。对单个查询假设 m 行独立同分布，归因预测 X 和潜在均值 μ 联合高斯，相关 ρ，Var(μ)>0。观测 Yᵢⱼ=μᵢ+εᵢⱼ，噪声独立同方差高斯且独立于 X、μ。令 λ=Var(ε)/Var(μ)，c=λ/(λ+r) 为读出均值中的噪声方差比例，ν=m−1，d=m(r−1)。大写 C 专指旧校准规则。跨查询共用训练读出不会使查询成为独立重复。

每列取行均值 Z 及行内样本方差的均值 S，行内分母 r−1。Aₓ、V、Bxy 分别为 X、Z 样本方差和协方差，分母 m−1。对倍率上限 a>1，

~~~text
D = V − S/r
U_a = clip(Bxy / sqrt(Aₓ max(D, V/a²)), −1, 1)
F_a = 1{D < V/a²}
~~~

**触底概率。** 由正态样本均值与行内残差独立，(S/r)/V 服从 c 倍的 F(d,ν) 分布。故 p_a=P[c F(d,ν)>1−a⁻²]。使用 a=2 时可反解 c=0.75/F.isf(p₂,d,ν)。此式按每个查询的总体触底概率成立。用一次实验的跨查询比例替代 p₂ 是有效参数近似，异质查询和共享抽样下并不保证它是某个真实 c 的一致估计。

**原评分对潜在相关的局部增益。** 将 X 和 Z 分别按总体标准差归一并投影到 ν 维去均值空间。ρ=0 时得到独立标准正态向量，长度 L₁,L₂ 独立且服从 χ_ν，夹角余弦 z 独立于长度，z² 服从 Beta(1/2,(ν−1)/2)。行内残差缩放后 W 服从 χ²_d，且独立。对 ρ 的对数密度导数在 0 为 √(1−c)L₁L₂z。设

~~~text
v = [max(1−c (W/d)/(L₂²/ν), a⁻²)]^(−1/2)
b = (ν−1)/2
Kν(v) = ν E[z clip(vz,−1,1)]
      = v I_(1/v²)(3/2,b) + ν (1−1/v²)^b / [b Beta(1/2,b)]
~~~

I 为正则化不完全 Beta 函数。沿 L₂ 加权使其平方的分布从 χ²_ν 变到 χ²_(ν+1)，并产生 E[χ_ν] 因子。于是

~~~text
G = d E[U_a]/dρ |_(ρ=0)
  = √(1−c) · (E[χ_ν])²/ν · E[Kν(v′)]
v′ = [max(1−c ν/(ν+1) · F(d,ν+1), a⁻²)]^(−1/2)
E[U_a] = Gρ + O(ρ³)
~~~

最后一步来自奇对称与局部可微展开。G 的公式在模型中是零点处的精确导数，有限 ρ 用它近似。H 同样有有限样本效应，预报 E[t−h]/E[t] 使用 1−G_H/G，假设各查询可共用相应增益。真实实验的无放回经验库、噪声异质性、有限相关、参考依赖均允许模型有误差。不要宣称得到了普遍无偏估计或将真实数据当作满足全部假设。

## 4. 归档与冻结

先读 AGENTS.md、HANDOFF.md、原任务，查 Git 状态、远端、分支、已有改动和断点。035 实验锚点 `bbf2906e3b7b5fd8df97101d779cbb283d7928f7`，随后的 `9766079bc406c4fffe3f8b09ae92656b8cfc71cb` 同步脱敏对话。将原根任务按实验锚点的 Git 原字节归档为 `reports/035/TASK.md`，已有则比对。以本文替换根 `CODEX_NEXT.md`，维护必要链接，保留旧代码、锁、数据、判断与无关修改。若 036 已完成只核验不重跑。

| 035 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `bce4fb629381e66fe87c57699112022f93c083cd363a996deada41d260490b5c` |
| `reports/035/checks.json` | `3614b6a07f5808af6d1b18ed412151e8eae87ef7c015709c2cbbf306bd5784e3` |
| `reports/035/summary.csv` | `5df7c535285bf38b745cda63ddc11b55d6213386ef91c68864a29bca969acbc8` |
| `reports/035/mechanism.csv` | `00d3bdf890e3d65958ee70fb44ecfbfad2b7bbadcdf99f9d71a10275f4d9ecae` |
| `reports/035/comparison.csv` | `84e703c3873489a902fcdc83e2ec76acd06f726b23e40d90718a6ed209ba82d4` |
| `reports/035/repeat_cifar10_A500.csv` | `5efc720d5eff789bcbd1e000c98f93e30c577ef0e80b88c731c3bd08e0174b51` |
| `tools/freeze035.py` | `4d21b00046744324df1d6f61a39e3566115e4758f42b737144d2b9f667c2a55e` |
| `tools/predict035.py` | `a2b7492fc6f88c72b1f409775460387e869f729335f374e5d582729f1f6bcc9b` |
| `tools/score035.py` | `f39ea65617a12b5f0a02f9fb635e068293b70395e6d15b189fc9a699941863e6` |
| `tools/reference035.py` | `0a7d2d4db08278e1b5bad1669c0e5a8577480cc1b242fe8ba95a2d6c30e77156` |
| `tools/metrics035.py` | `250a34d462b690071950d9b6dbd855f3640647cd15c50d15c5e8958ab128c176` |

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

先执行 `python -I -S -B tools/summarize035.py`、`python -B -m unittest discover -s tools -p "test_*035.py"`，核对 035 的 checks.json、十张逐重复表摘要及附录回放。沿用 .venv015、NumPy 2.3.5、已装 SciPy、float64、单线程 BLAS。核对[上游源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[数据清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)、[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)和版本 `8aabc7644540c272f5c10d88df608de6774a0657`。

- 本轮在 tools 新增独立脚本与测试，运行数据放 runs/report036。正式读取新数组前，封存并回读任务、旧观察、输入文件哈希、代码依赖、环境、预报、计划及判据。禁止调用旧轮会下载或写入旧路径的入口。先做理论测试和历史回放，发现实现性问题先在冻结前解决并记录，不以发现的结果重选假设。
- CIFAR Y[40,300,2000]，P=TRAK-10、S=SOURCE L3、E=EK-FAC，分别有 50、30、30 单元。QNLI Y[20,400,2000]，P=TRAK-5、E=EK-FAC、Tn=TracIn，各 20 单元。沿用 035 的 nested、bank_stamp、顺序、子集摘要、形状、方法和有限性核验。每个方法使用相继编号 14、15、16、17，查历史单独使用情况。逐单元调用 `predictions_tda(pool,tda,[u])` 并比对 g[u]。不得先集成。已知同一训练库被使用过。
- 每库 n=2,048 次，每 32 次为一块。所有单元、配置、查询与方法共享计划。候选先评分封存，再由独立阶段单独构造 H，回读封存后才进行评测。断点绑定代码、输入、事前锁、单元、形状和计划切片。异常不删行、不换单元、不补抽。缺次要缓存只记对应项未测，继续其余合格项目。保留用户工作。

## 5. 六种配置，两个阶段的独立性

配置为 m∈{40,100,160} 与 r∈{2,3} 的全组合。每次 b 使用 mask 前 m 行，在物理行 j 取 ix[j,:r]，预算恰为 mr，重复物理读出为零。两档交集固定为 min(m₁,m₂) min(r₁,r₂)，并集总共 480 份。H 仍在全部 M 行使用 ix[j,5:]，排除前五份以保持与 035 相同的参考精度，包含未选行。H 与任何候选均无物理读出重叠。CIFAR 为 10,500 份，QNLI 为 6,000 份。H 严格保持 a=2。同库互补划分仍有依赖。按 035 的直接法核验中心化补集。新脚本替换 035 的档位、预算、并集、单元编号和数组形状。

~~~python
from hashlib import sha256
import numpy as np

def plans36(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([36,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([36,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()

for R,M in ((40,300),(20,400)):
    for b,mask,ix,digest in plans36(R,M):
        assert np.array_equal(np.sort(mask),np.arange(M))
        assert (np.sort(ix,axis=1)==np.arange(R)).all()
    print(R,M,digest)
~~~

预期输出

~~~text
40 300 8c84f020ccaf4db52c3abd01737fa573f998e3c9f0844abf0c2351e6c65a7e16
20 400 317d0a4bea1b803dca2d51e7126dfd7b390ab3d6b56d2526971ac9a6829789e1
~~~

## 6. 候选和统计

**预报与评分是两条独立路径。** 预报只用旧表 λ₀，不能读新分数。下列各评分只见各自的 X 和 mr 份 Y 以及固定常数，不能见 λ₀、H、额外读出、其他配置的 f 或任何真实误差。k=Q=2,000。t=mean(U₂)，f=mean(F₂)，h 为同一方法、同一单元的 H 均分。

| 记号 | 候选 |
|---|---|
| U | 原 t |
| C | (1−0.1f)t |
| Step | f≥0.05 时 0.99t，否则 t |
| P99 | 始终 0.99t |
| K19 | 候选 a=1.9 重新逐列评分后取均值 |
| K225 | 候选 a=2.25 重新逐列评分后取均值，仅 40×2 做控制变量干预 |
| GCal | 当次 f 反推 c，算 G(m,r,c,2)，输出 clip(t/G,−1,1) |

GCal 是本轮候选。这里用 1/G 近似还原潜在相关，不使用 H 的增益调分。f=0、f=1 或 c 不在 (0,1) 时按附录回退到 t，逐类记录次数。回退是工程规则。数值积分不合格、非有限、Aₓ 或 V 非正应标记失败，不能悄悄代替为回退。D 非正仍按原公式触底。记录每个 b 的真实触底数、非正与最终裁剪数。角度核含最终裁剪，均分层再裁剪单列。按 (m,r,触底数) 缓存，不需要逐列做数值积分。

### 主判

对每个 b 和配置，用四单元的原 U 有符号误差平均，x_b=mean_u(t_bu−h_bu)。本项检验方向，不能先取绝对值或平方。均值配对模拟区间统一为 mean(x)±3 sd(x,ddof=1)/√n，n 按 b 计。主判仅使用 CIFAR P 的 40×2 和 40×3，均以未舍入数值判定。

- 40×2 的上端 <0 且 40×3 的下端 >0，确认预报的由低估到高估反转。
- 若 40×2 的下端 >0 或 40×3 的上端 <0，预报的指定方向被反驳。保留两个分量各自成立的结果。
- 其他完整情形含等号为证据不足。缺主数据或关键核验失败记未完成。报告 x₃−x₂ 同次配对差，但不能仅凭差显著得出反转。
- 另算逐单元、去掉每个连续 32 次块及去掉一个单元后的稳定性。报告负正平和极值 b。所有区间只代表给定库和单元的模拟精度。

### 次结果独立判断

1. **能否预测量级。** 每档报 E[t]、E[h]、平均有符号误差、平均 f、预报的 f 和两类偏差。用 E[t−h]/E[t] 对照预报 1−G_H/G，给出有符号和绝对误差（百分点），六档等权平均绝对误差。相对偏差按 b 同步删一，用 jackknife 标准误 sqrt((n−1)/n · Σ_i(θ_−i−mean θ_−i)²)。零分母记 NA。CIFAR P 的固定预报对照是“无偏差”、“恒定高估 1%”及“预测触底率乘 0.1”。不能把新 f 代回旧预测。额外报 r=2 下从 m=40 到 160 的偏差是否变号。QNLI 只报观察和校准，不套入 CIFAR λ₀。
2. **能否干预。** 对 40×2，按主判同样的方向标准，对照 U 与 K225 对同一 H 的偏差，记录是否从负到正，是否因放宽保护而改变。报告两档的触底率、最终裁剪率与 RMSE。不换 H、不调 cap。若符号未变，报告偏差实际变化。
3. **校准是否有用。** 这部分改用各单元先平方、再等权、再跨 b 平均，最后开根。每档 GCal 对 U、C、Step、P99、K19 及适用的 K225，另保留 C 对 U。报左减右 MSE 差、配对 ±3MCSE、100×(1−RMSE左/RMSE右)、胜负平、反例编号。上端 <0 改善，下端 >0 变差，其余证据不足，逐项相同记无变化。拆为单元偏差平方和方差（分母 n）的改变后再等权。机制成立和候选获益是两个问题。若某个基线最强直接报告。
4. **关系能否迁移。** 保留两库各方法的分项，报告同档相对偏差的跨方法范围。f 每个 b 仅计一次。缺次结果不阻塞主判。这里不做新的阈值搜索、名单排名或预算筛选。

## 7. 验收、交付与停止

- 在小数据中用不同实现交叉验证核函数与积分。建议角度余弦密度直接积分对比 Kν。另一种积分以 F(d,ν+1) 密度积分至 (1−a⁻²)(ν+1)/(cν)，余尾乘 Kν(a)。对附录预报各档和干预点相差应小于 10⁻⁹。小规模高斯模拟独立验证触底率、局部增益，例如直接抽 L₂² 和 W，用 √(1−c) E[χ_ν] L₂ Kν(v)/ν 的样本均值对照 G，记录种子、样本量与 MCSE。理想模型检验不能当作真实库的实证结果。
- 合成测试核对物理索引、候选隔离与 H 零交集、组内退化、f=0 与极端、触底等号、正负误差抵消、夹紧、配对符号与平方顺序、主判各分支、缺文件和断点损坏。首尾 b 每方法每单元全列直接双算，分数最大差 ≤10⁻¹¹、各计数一致。H 不缩放。只有计算机浮点积分用 10⁻⁹ 的独立容差。
- 交付报告、forecast.json、每个 (m,r,触底数) 的增益表、summary.csv、比较与去块去单元表、checks.json、历史回放、代码及测试。建议按库和配置拆为 12 个 repeat 文件，每个 24,576 行，完整为 294,912 行。保留 bank、attr、config、m、r、reads、unit、b、t、h、floor_count、各候选及 H 的非正和裁剪计数、K19、适用时 K225、c、G、回退原因、GCal。U、C、Step、P99 可由公开量恢复。公开精度可往返。不要上传索引、查询向量、模型、逐例训练输出、个人路径、令牌或原始对话。
- 标准库 `python -I -S -B tools/summarize036.py` 从公开表和增益表独立复算主判、敏感性、预算及统计量。另用 SciPy 复核增益表和预报。两次离线导出公开数据字节一致。写明公式、预报与观察区别、失效点、耗时、脚本命令、来源和 CC BY-SA 4.0。更新 HANDOFF，保留 035 原结论。遵守 AGENTS.md 与既有授权，逐项审查脱敏和暂存，依原授权提交推送并核验远端，不强推。完成或记录阻塞后停止，不自行启动 037。

## 附录 A · 模型参考实现

将下段保存为 `tools/model036.py`。gain 的第三个参数是 c，prior 的第三个参数是 λ。主程序输出百分数。保持模型和边界定义不变。G 积分的 Beta 变量是 W/(W+L₂′²)，L₂′² 服从 χ²_(ν+1)。下限保护对应切点之后的常数核，所以尾部直接乘概率。

~~~python
import math
from functools import lru_cache
from scipy import special as sp
from scipy.integrate import quad
from scipy.stats import f as Fdist

def kernel(a,nu):
    b=(nu-1)/2
    v=1/(a*a)
    if v>=1:
        return a
    return (a*sp.betainc(1.5,b,v)
            +nu*math.exp(b*math.log1p(-v)-math.log(b)-sp.betaln(0.5,b)))

@lru_cache(None)
def gain(m,r,c,cap=2.0):
    if not (m>2 and r>1 and 0<=c<1 and cap>1):
        raise ValueError('outside model')
    nu=m-1
    d=m*(r-1)
    chi2=2*math.exp(2*(sp.gammaln((nu+1)/2)-sp.gammaln(nu/2)))
    if c==0:
        return chi2/nu
    a,b=d/2,(nu+1)/2
    lognorm=sp.betaln(a,b)
    k=1-cap**(-2)
    cut=k*d/(k*d+c*nu)
    def integrand(x):
        if not 0<x<1: return 0.
        w=math.exp((a-1)*math.log(x)+(b-1)*math.log1p(-x)-lognorm)
        amp=max(1-c*(nu/d)*x/(1-x),cap**(-2))**(-0.5)
        return w*kernel(amp,nu)
    low,err=quad(integrand,0,cut,points=[min(cut,a/(a+b))],
                 epsabs=2e-12,epsrel=2e-12,limit=180)
    if err>1e-9: raise ArithmeticError('quadrature')
    total=low+sp.betaincc(a,b,cut)*kernel(cap,nu)
    return math.sqrt(1-c)*(chi2/nu)*total

@lru_cache(None)
def from_floor(m,r,p):
    if not 0<p<1: return None
    c=.75/Fdist.isf(p,m*(r-1),m-1)
    if not (0<c<1): return None
    return c,gain(m,r,c)

def prior(m,r,lam,cap=2.0):
    c=lam/(lam+r)
    p=Fdist.sf((1-cap**(-2))/c,m*(r-1),m-1)
    return p,gain(m,r,c,cap)

def scale_score(t,m,r,hits,Q=2000):
    if not 0<=hits<=Q: raise ValueError('floor count')
    raw=from_floor(m,r,hits/Q)
    if raw is None: return t
    return min(1.,max(-1.,t/raw[1]))

if __name__=="__main__":
    p0=0.104691162109375
    c0=from_floor(250,2,p0)[0]
    lam=2*c0/(1-c0)
    gh=prior(300,35,lam)[1]
    print("lambda, GH",lam,gh)
    for m in (40,100,160):
        for r in (2,3):
            p,G=prior(m,r,lam)
            print(m,r,100*p,100*(1-1/G),100*(1-gh/G))
    print("40x2, cap 2.25",100*(1-gh/prior(40,2,lam,2.25)[1]))
~~~

## 附录 B · 035 事后回放

作为 `tools/history036.py` 从仓库根运行。每行给出观察到的相对偏差、单一旧锚点预报相对 H 的偏差、旧 C 和 GCal 比 U 的 RMSE 降幅（前四个数值为百分数），最后为 GCal 的原量纲 RMSE。删一诊断给百分点及三倍标准误。此程序只读历史表，不作为 036 的选参器。

~~~python
import csv
from pathlib import Path
import numpy as np
from model036 import prior,from_floor,scale_score

root=Path("reports/035")
grids={"A400":(200,2),"A500":(250,2),"M3":(166,3),"M4":(125,4),"B500":(100,5)}
lam=3.5496710017303186
gh=prior(300,35,lam)[1]
rat={}
for cfg,(m,r) in grids.items():
    with (root/f"repeat_cifar10_{cfg}.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    for name in ("P","S","E"):
        rec=sorted((x for x in rows if x["attr"]==name),
                   key=lambda x:(int(x["unit"]),int(x["b"])))
        assert [(int(x["unit"]),int(x["b"])) for x in rec]==[(u,b) for u in range(10,14) for b in range(2048)]
        def key(col):
            return np.array([float(x[col]) for x in rec]).reshape(4,2048)
        t,h,j=map(key,("t","h","floor_count"))
        assert (j==j[0]).all()
        if cfg=="A500":
            assert abs(j.mean()/2000-.104691162109375)<1e-14
        new=np.array([scale_score(v,m,r,int(i)) for v,i in zip(t.flat,j.flat)]).reshape(t.shape)
        def rms(x):
            return np.sqrt(np.mean((x-h)**2))
        gain_old=100*(1-rms(t*(1-.1*j/2000))/rms(t))
        gain_new=100*(1-rms(new)/rms(t))
        err=t-h
        rel=err.mean()/t.mean()
        rat[cfg,name]=(rel,(err.sum()-err.sum(0))/(t.sum()-t.sum(0)))
        print(cfg,name,100*rel,100*(1-gh/prior(m,r,lam)[1]),gain_old,gain_new,rms(new))
for name in ("P","S","E"):
    a,x=rat["M3",name]
    b,y=rat["A500",name]
    print(name,"M3-A500 pp and 3SE",100*(a-b),300*np.sqrt(2047)*np.std(x-y))
~~~
