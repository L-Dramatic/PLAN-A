# PLAN-A 第 038 轮 · 校准能改善最终报告的 Spearman LDS 吗？

给本地 Codex。只执行 038。以现有 CPU 缓存完成，不新增训练、归因重算、实验下载或付费，不接触 MNIST、201 个留出目标、GPT-2 与其他库。保留原仓库及用户工作。候选不读取参考，所有正式结果均保留反例。

## 1. 一个主判

**CIFAR-10 / ResNet-9 / TRAK-10，固定 64 个子集、每个 3 份读出、全部 2,000 查询。用 037 的连续噪声估计校准原论文公式 (19) 中的 Pearson 比值，能否比原完整公式更接近用互斥读出计算的完整参考？**

预报 Ratio 的配对均方误差更低。只有这一点决定主判。原完整分 Orig 对比 Ratio，二者都使用相同 192 份读出，分母参考 H 是未经我们修改的完整公式。是否重现 037 的额外读出使总误差上升、是否优于简单方法、其他配置能否迁移，全部单独判断。任何一项不自动否决其余项。038 的终点是完整 Spearman LDS 均分，不用中间 Pearson 代替。

### 1.1 为何做这一轮

[037 实验](https://github.com/L-Dramatic/PLAN-A/blob/57c7693d9da844dfbb1f86c675e16680470a8247/reports/037/REPORT.md)已确认 CIFAR P 在 64 行时，第三份读出使原校正 Pearson 均分对互斥参考的 RMSE 增加 42.7627%。同时误差方差下降 4.431068，偏差平方增加 26.575929，单位为百万分之一。Cal3 三份的 RMSE 较同档 U 降低 40.2091%，较两份 U 降低 14.6410%。该点 Cal1 和 Cal3 精度接近。QNLI P 32×2 的 Cal3 相对 U 降低 22.7974%，未分清 Cal3 与 T_J。QNLI TracIn 六档均输给 U。

下面均为事后观察。回放见附录，不改历史判定。

- 036、037 两轮原 U 各 18 个库、方法与行数组合，第三份读出都降低误差方差并增加偏差平方的点估计。各格有依赖，不能写作 36 个独立显著结果。037 的 U 有 3 格变差、12 格改善、3 格证据不足。三格变差都是 CIFAR P。
- 037 P 六档等权。允许使用 H 事后求全六档共用的最优常数 k=Σ(UH)/Σ(U²)，Cal3 不看 H，合并 RMSE 相对 kU 仍降低 15.5182%（CIFAR）与 7.2155%（QNLI）。若允许每档各自看 H 调一个 k，Cal3 高 1.3423% 和 0.2832%。后者是固定比例这一类规则的样本内参照。不能宣称优于所有可适应配置的简单规则。
- 019/020 原完整指标的旧数据可回放。用旧表的逐次 λ 中位数折算 c，改为倍率乘 G₀/G。TRAK-10 在 100×5、200×5 对同一旧 R 的 RMSE 分别降 22.9922%、16.6501%，旧 β 近似为 22.9545%、16.6791%。100×20 的 Ratio 约降 0.10%，200×20 反升 0.83%。本轮把估计 c 的方式换成 037 的连续矩，并检验更少副本。历史结果不算新验证。

### 1.2 机制和预报

[原文](https://arxiv.org/abs/2611.19451)附录 C.3 的公式 (19) 以校正与普通 Pearson 的跨查询均分之比修正去偏秩相关。两项都有有限样本偏差。若没有训练噪声，两者相等，倍率应为 1。仅修分子会破坏这一关系，因此比较 Ratio 和 Num 有明确物理含义。

在 036 的同方差联合高斯局部模型里，θ 的主项为 G(c)ρ，普通 Pearson 均分 p 的主项为 G(0)√(1−c)ρ。为恢复理想的噪声倍率 1/√(1−c)，实测 θ/p 乘 G(0)/G(c)。这用到期望之比和跨查询有效参数近似，并不提供随机比值无偏性保证。秩相关、均分及非线性变换也会留下误差。

把 037 每档的平均 ĉ 代入公式得到如下量级，仅用于判断公式为何能分开。下面是乘到原倍率上的系数，不表示最终得分变化或 RMSE 降幅。正式候选不得读取旧均值。

| 诊断点 | Ratio | 只调分子 Num | 同输入简式 Beta |
|---|---:|---:|---:|
| CIFAR 64×3 | 0.9722974 | 0.9800444 | 0.9703300 |
| CIFAR 64×2 | 0.9869512 | 0.9948149 | 0.9279527 |
| QNLI 32×2 | 0.9977939 | 1.0140150 | 0.9979548 |

因此预设两项有区分力的次检验。CIFAR P 64×2 预期 Ratio 相对 Beta 更准，QNLI P 32×2 预期 Ratio 相对 Num 更准。主点 Beta 与 Ratio 可能接近，报告实际差值。不要按结果换主点或公式。

## 2. 输入、归档与执行顺序

先查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md、原任务和断点。037 实验锚点 `57c7693d9da844dfbb1f86c675e16680470a8247`，其后 `67316867acbe3552cd5a94fb5dca55e927e622f8` 为脱敏对话同步。保留更新。原根任务按实验锚点 Git 原字节归档为 `reports/037/TASK.md`，已有则比对。用本文替换根 `CODEX_NEXT.md` 并维护链接。若已有 038 先核验和续跑，完成的项目不重复计算。

| 输入或校验对象 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `c708b3e3440f97633376d3548c9a0c21fd166187e6c5eb6a7f1e03732d6ade42` |
| `reports/037/checks.json` | `3935e86b428a11686c381766b254e3409f65600a821e3e4fa823ec928f3a7114` |
| `reports/037/summary.csv` | `8984f6f1f999326f85b0991b561c999553d2b9d9f672b657ae72e295c8fb8da1` |
| `reports/037/gains.csv` | `4f16884e0e8223cd90082c4a953cfae8eeb73b5739c5f41b4b6569b30110736e` |
| `reports/037/replica.csv` | `880556c500a63c474b3276f64c35e8354ff4a31118befb7c411b01707fbab776` |
| `reports/037/comparison.csv` | `d047668f93f1439473608b57995fbb0aebbd34741acb5647a146bfc72c41aa1a` |
| `reports/019/repeat.csv` | `2244b2fa86fba80d7a2cd227abf351c4016255d4bd1f3fc69761161960956bfe` |
| `reports/020/repeat.csv` | `06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146` |
| `tools/freeze037.py` | `4e97edc9eeb6fa5ccce89ca7b3ce5dae20740e3830c74c94745f3fcebcbfb875` |
| `tools/model037.py` | `91a18a8d5dd8663895a884a83522d50b0943e1e066479a5ece69302581e2e3e5` |
| `tools/score037.py` | `5c5697be214bbcaa91828012cab229e7b6819360eb02123c1631a3127d0f2e2e` |
| `tools/reference037.py` | `6fc90505662ce052401ff6f44a723ca9afedaf7513b43a6d7ea8728a5b4cb9e5` |
| `tools/metrics037.py` | `04ab74c973a8d0898e8e3d91277f9368a811969659f0a21b896930fce011b0f6` |
| `tools/components019.py` | `6ae18372ebdb754300780d8f17fda4b80fa3c813f0a09e40b07d0940a3595dbf` |
| `tools/components020.py` | `1ed9c10657386f15cd2f3e03dcd2903516c9a08a81740ef48fc25a44f0883e0b` |
| `vendor/corrected-lds015/src/corrected_lds/rank_debias.py` | `958584127e5ec8edb608c22ec5abdf6a24f646729276fd5b76e641bb7477bc99` |
| `vendor/corrected-lds015/src/corrected_lds/estimator.py` | `0990c0e0a110f1295f73530d34f5725a102025cc49fd4d6f87337abbe4e4def3` |
| `vendor/corrected-lds015/src/corrected_lds/evaluate.py` | `1daa130792e84a1467857e9512eafb5bef7b13b7b567b8ecf4ded433697d653f` |
| `vendor/corrected-lds015/paper/_rmse_corrected.py` | `d231a8fc259a85af46fd82b9b7c79b41826368a73a41546aaecf51c64ccb506e` |

| 只读缓存 | SHA-256 |
|---|---|
| `runs/report015/cifar10/pool.npz` | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| `runs/report015/cifar10/pool_tda_ekfac.npz` | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| `runs/report016/pool_tda_trak10.npz` | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| `runs/report023/qnli/pool.npz` | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| `runs/report023/qnli/pool_tda_trak5.npz` | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |
| `runs/report030/qnli/pool_tda_tracin.npz` | `adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3` |

1. 沿用 .venv015、NumPy 2.3.5、现有 SciPy、float64、单线程 BLAS。核对[上游源代码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[固定清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)和[数据版本](https://huggingface.co/datasets/corrected-lds/data/tree/8aabc7644540c272f5c10d88df608de6774a0657)。不触发旧轮重跑入口。切换根任务前先运行 `python -I -S -B tools/summarize037.py`、`python -B tools/audit037.py`、`python -B -m unittest discover -s tools -p "test_*037.py"`。
2. 参考附录添加独立 038 工具、测试与 `runs/report038`。先验证计划、合成对照、历史回放。读取正式数组前封存和回读任务、历史输入摘要、代码及依赖、库、单元、计划、候选、判断规则与环境。对错误的修复保留原锁和失败记录，不改配置和假设。
3. 复用 037 输入验收的 nested、bank_stamp、顺序、子集摘要、方法、数据形状与有限性检查。按定义仅取所需输入，不在旧冻结模块中改全局变量。对每个单元单独用 `predictions_tda(pool,tda,[u])` 核对 g[u]，不先集成。确认所有归因单元号从零起。
4. 全部候选先封存、回读，再单独计算参考 H 并封存回读，最后评测。候选只见本档 X、Y 及数学常数。每块绑定锁、输入、计划切片、脚本、方法、单元、配置、形状、内容摘要。缺次项只记对应未测并继续能做的实验。主项确实无法完成就记未完成，不换单位或补抽。出现非有限统计量、常数列、错误索引或损坏断点须定位处理，禁止静默删除。

## 3. 固定设计

| 库 | Y 形状 [R,M,Q] | 方法 | 每方法单元 | m | r |
|---|---|---|---|---|---|
| CIFAR-10 / ResNet-9 | [40,300,2000] | P=TRAK-10，E=EK-FAC | 22、23 | 32、64 | 2、3 |
| QNLI / BERT-base | [20,400,2000] | P=TRAK-5，Tn=TracIn | 18、19 | 32、64 | 2、3 |

CIFAR 使用相对 037 的新单元。QNLI 单元总数 20，复用 037 的 18、19，明确标为新抽样与新指标验证。Tn 是 037 的失败案例，需要保留。两库 B=512，每块 16 次。全部 2,000 个查询。固定使用下列新流。所有方法和单元共享 b。完整参考需要在所有物理行上算秩，计算成本较高，故本轮预设 512 次。不能看到结果再增加次数。

- 每个 b 用 mask 前 m 个物理行 j，候选从各行取 ix[j,:r]，前两份完全复用。四档 64、96、128、192 个不同读出，并集 192。任意两档交集 min(m₁,m₂)·min(r₁,r₂)。各档先按定义选好物理副本，再在每行按副本编号升序排列后计算均值和样本方差。
- H 取所有 M 行，每行 ix[j,5:]，按物理副本号升序取值，CIFAR 有 10,500 份，QNLI 有 6,000 份。包含未选行，不用候选的读出。每个 b、库、方法、归因单元只有一个 H。H 和候选采用同一原始定义，H 仅走 Orig。H 是同库有限参考，与候选共享行身份。
- 核对交集、并集、无重复、物理行下标、计划顺序。注意数组 Y 取出后交给上游评分器的形状为 [r,m,Q]。H 也按 [R−5,M,Q] 直接构造。不要用近似均值替代原数据后直接算秩，微小舍入可能改变并列。

~~~python
from hashlib import sha256
import numpy as np

def plans38(R,M):
    h=sha256()
    for b in range(512):
        mask=np.random.default_rng([38,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([38,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()

for R,M in ((40,300),(20,400)):
    for b,mask,ix,digest in plans38(R,M):
        assert np.array_equal(np.sort(mask),np.arange(M))
        assert (np.sort(ix,axis=1)==np.arange(R)).all()
    print(R,M,digest)
~~~

末尾摘要

~~~text
40 300 6eb8b9cfb0de308599d45d144c670fce9435b3fe463876614c81753d7c46a69d
20 400 39f68c8fb6da61e3ab478733cdc68391ec403ea8cee240fc41f9c1c6fb5a22ae
~~~

## 4. 完整分数与对照

严格按固定版本 `paper/_rmse_corrected.py::_estimate("corrected", X, ma)` 的口径。采用其完整含保护版本，保持所有查询先算统计再平均。m 是子集数。以下 V、S、A、D、p_q、θ_q 均为逐查询量，相关和方差需非退化。clip 表示截至 [−1,1]。

~~~text
Z = 每行 r 个副本的均值
V = Var(Z)，A = Var(X)，跨行样本方差分母 m−1
S = 每行 r 份读出的无偏样本方差再做行平均
p_q = Corr(X,Z)
D = max(V−S/r, V/4)
θ_q = clip(p_q · sqrt(V/D))
p = mean_q p_q，θ = mean_q θ_q
N = mean_q Spearman(X,Z)
K = mean_q Kendall tau-a(X,Z)
s = [(m+1)N−3K]/(m−2)
F = θ/p，若 |p|≤10⁻¹² 则为 1
Bridge(s,f) = (6/π) asin{clip[2 f sin(π clip(s)/6)]/2}
Orig = Bridge(s,F)
ĉ = [(m−3)/(m−1)] mean_q[S/(rV)]
~~~

Spearman 取平均秩，Kendall 用 tau-a，并列对贡献 0，分母始终 m(m−1)/2。勿误用 tau-b 或为有限总体目标设计的秩公式。这里 θ 对应 037 的 U。记 G、J 为 `tools/model037.py` 的系数，G₀、J₀ 取 c=0。以下各方法仅改动所列一处。

| 名称 | 定义 |
|---|---|
| Orig | 原完整公式，作为主对照 |
| Ratio | 主候选，倍率 F·G₀/G(ĉ) |
| Num | 只调分子，倍率 F/G(ĉ) |
| Beta | 同一 ĉ 的简式，z=ĉ/(1−ĉ)，β=(0.5z+0.75z²)/(m−1)+0.75z²/[m(r−1)]，倍率 F/(1+β) |
| Med | 020 旧规则。用本档 λ=nanmedian_q[S/(V−S/r)]，仅将分母绝对值 <10⁻¹² 的项记 NaN，保留负商再求中位数。z=λ/r，倍率 F/(1+β) |
| Plug | 直接使用 1/√(1−ĉ) 作为倍率，检验保留样本倍率是否必要 |
| P99 | 原完整分最终乘 0.99 |
| Skip | 去掉秩去偏，Bridge(N,F) |
| Ratio3 | 次要消融。对 θ 与 p 分别做 037 的 Cal3，噪声输入依次为 ĉ 与 0，再以两者之比作为倍率 |

所有倍率都用同一个 Bridge(s,·)，Skip 除外。原始 |p|≤10⁻¹² 时所有倍率固定 1，P99 和 Skip 保持自己的定义。ĉ 有限但越界时，依赖它的规则返回 Orig。Med 的 λ 缺失、非有限或负时返回 Orig。Ratio3 的分母接近零时返回 Orig。输入非法和积分异常不能假装成正常回退。记录所有回退、严格触底、等号、非正、逐查询裁剪、秩并列和桥接裁剪。H 不调用任何新校准规则。

## 5. 判据与必须回答的问题

### 主判只看 CIFAR P 64×3

每个 b 和每个 u 先求本次误差 e=score−H。配对差 d_b=mean_u(e_Ratio²−e_Orig²)，绝不能把均分先跨归因单元平均再平方。Δ=mean_b d_b，MCSE=sd_b(d_b,ddof=1)/√B。用未舍入的区间 Δ±3MCSE 判断。

- 上端 <0，确认 Ratio 改善完整 LDS 精度。下端 >0，反驳该点预报。其余完整情形含零记证据不足，逐项完全相同注明无变化。缺主项或核心核验失败记未完成。
- 报两档绝对 RMSE=√mean_{b,u}(e²)，百分比变化 100·(RMSE左/RMSE右−1)，负为改善。零分母记 NA。给出 Δ、区间、变好变差平局数、最有利和最不利的 b、每个单元、同步去每个连续 16 次块和去一个单元范围。两单元每次删一个。区间只描述给定库和单元的抽样精度。
- 对每个单元分别计算 mean_b(e)² 与 Var_b(e,ddof=0)，再跨单元等权。验证 Δ=Δ偏差平方+Δ误差方差。另报对统一参考偏移 δ 的敏感性 Δ(δ)=Δ−2δ·mean(Ratio−Orig)，给出零点或 NA。不根据这个结果修改 H。

### 单列的次要证据

1. **中间结果是否传到最终分数。** 两库每格列原 θ 对参考 θ_H 的 RMSE、Orig 对 H 的 RMSE、Ratio 对 H 的 RMSE。m 固定，三份减两份，按 b 独立计算配对风险差和分解。主点另对 Ratio₃ 和 Orig₂ 做绝对精度比较，算 (Ratio₃−Ratio₂) 与 (Orig₃−Orig₂) 两个平方损失差的差。只有 Orig 的三减二区间全正才称完整分出现反升。只有对应的 Ratio 区间全负才称额外读出在校准后获益。
2. **是否有必要修正比值。** 报所有格 Ratio 与各对照的同配置配对损失差，按同一规则分改善、变差、不确定或相同。保留 `64×2 CIFAR P Ratio 对 Beta` 和 `32×2 QNLI P Ratio 对 Num` 两项冻结的方向检验。所有方法也相对 Orig 列绝对数值。把每个配置 F、倍率调整系数 G₀/G、s、p、θ 和最终分的平均移动量分开。关注 QNLI 的方向，若只调 θ 改善或保持原分最佳，照实报告。
3. **跨配置能否胜固定缩放。** 每个库和归因方法分别将四档等权。列每条规则的合并 RMSE。另在评价端允许参考值参与，k=Σ(Orig·H)/Σ(Orig²)，按四档共用一个 k、每个 r 一个、每个配置一个分别算 k·Orig 的合并 RMSE。使用不裁剪的线性常数作解析参照，报告越界数。分母为零记 NA。该参照是事后样本内最优，不可进入候选、预报或主判。合并 RMSE 先对全部平方误差等权再开根。无须对事后拟合参照做固定常数的区间推断。
4. **解释失败。** 若 Ratio 输或与 Orig 接近，报告 s、F 的变化和替代规则的误差分解。若 Beta 或 Med 同样有效，保留简式。即使 037 的风险反升未传到完整分，也保留其 Pearson 范围的结论。不要把均分精度自动推广为排名、真实成本或普遍无偏。

## 6. 实现、复核与交接

- 上游 `_estimate` 做独立校验，避免在循环中运行不必要的整套评测和 jackknife。可预计算 H 的 X 秩和排序，复用同一 b 和档位的 Y 秩，分块或用已具备的编译环境做逆序计数。快算法按 X 相等组一起处理，Y 同秩不计。不能为了加速减少查询或参考行。按本机实际资源控制并发，记录阶段耗时与断点。
- 附录 A 至 C 在正式评分前先过。合成测试覆盖无噪声、正负相关、并列、分母保护、回退、同一 H、隔离、计算顺序、损失方向、去块、缺文件及断点损坏。零噪声时 θ=p、F=1，Ratio 应与 Orig 一致。Num 只用作消融。用原作者 `_estimate` 对首尾 b、全方法和单元、全部候选输入档及 H 核验 Orig。另独立核对各组件、倍率和新分数。秩和裁剪计数一致，普通相关与分数绝对差 ≤10⁻¹¹，积分项 ≤10⁻⁹。对原始可任意缩放的方差与协方差使用 `|x−y|≤10⁻¹¹+10⁻¹²·max(|x|,|y|)`，同时公开原始及相对差异。不能用容差掩盖并列变化或阈值不一致。
- `reports/038/REPORT.md` 先答主判，再答副本变化、比值校准和简单对照。记录与原论文相同的评分定义、抽样差别和参考精度。公开任务、必要脚本、测试、历史回放、主表、比较、去块、常数参照、计时和 checks。逐次表以 bank、attr、unit、config、b 对齐。四档完整数据为 2 库 × 2 方法 × 2 单元 × 4 档 × 512 次 = 16,384 行。参考表可独立存 4,096 行。共享量用明确键去重。
- 公开每行 N、K、s、p、θ、F、ĉ、G、J、G₀、J₀、λ、候选、H 及 H 的基础组件和必要计数，公开精度可往返。`python -I -S -B tools/summarize038.py` 用标准库从公开表独立核对分数、权重、主判、去块、比较与合并 RMSE。另用 SciPy 或独立数值积分复核增益。两次离线重建公开数据核验字节一致。
- 更新 HANDOFF、来源与 CC BY-SA 4.0，保留旧任务和原判。只在已有授权内将审查脱敏的交付文件提交推送至原仓库并核验远端，不强推。不要上传原始聊天、私有路径、密钥、训练读出、模型、索引、排列或逐查询数据。结束后停止，不自行启动下一轮。

## 附录 A · 参考实现

可保存至 tools/model038.py。候选只用本档统计量。历史回放与正式数据路径分开。

~~~python
import math
from functools import lru_cache
from model037 import coefficients

def clip(a):
    return min(1.,max(-1.,a))

def bridge(s,f):
    p=2*math.sin(math.pi*clip(s)/6)
    return 6/math.pi*math.asin(clip(f*p)/2)

@lru_cache(None)
def gains(m,r,c):
    return coefficients(m,r,c)

def beta(m,r,z):
    return (.5*z+.75*z*z)/(m-1)+.75*z*z/(m*(r-1))

def factors(m,r,nrank,s,rho,theta,chat,lam):
    if not all(math.isfinite(t) for t in (nrank,s,rho,theta,chat)):
        raise ValueError("nonfinite")
    small=abs(rho)<=1e-12
    f=1. if small else theta/rho
    k=dict(Orig=f,Ratio=f,Num=f,Beta=f,Med=f,Plug=f,Ratio3=f)
    bad=not 0<=chat<1
    badlam=lam is None or not math.isfinite(lam) or lam<0
    small3=False
    if not small and not bad:
        g,j=gains(m,r,chat)
        g0,j0=gains(m,r,0.)
        if not g>0 or not g0>0:
            raise ArithmeticError("gain")
        k["Ratio"]=f*g0/g
        k["Num"]=f/g
        k["Beta"]=f/(1+beta(m,r,chat/(1-chat)))
        k["Plug"]=1/math.sqrt(1-chat)
        a=theta/g
        b=rho/g0
        a=clip(a-(j/g)*a**3)
        b=clip(b-(j0/g0)*b**3)
        small3=abs(b)<=1e-12
        if not small3:
            k["Ratio3"]=a/b
    if not small and not badlam:
        k["Med"]=f/(1+beta(m,r,lam/r))
    val={name:bridge(s,p) for name,p in k.items()}
    val["P99"]=.99*val["Orig"]
    val["Skip"]=bridge(nrank,f)
    if not all(math.isfinite(t) for t in (*k.values(),*val.values())):
        raise ArithmeticError("invalid score")
    return val,k,dict(small=small,bad=bad,badlam=badlam,small3=small3)
~~~

## 附录 B · 两个历史检查

在仓库根用同一环境运行，脚本放 tools。第一段用公开数据回放 019/020 与 037 的倍率。前六列依次是 Orig、Ratio、Num、Med、P99、Skip。历史输出以降幅为正。037 的输出为平均 ĉ、Ratio、Num、Beta 三个倍率系数。

~~~python
import csv,math
from pathlib import Path
import numpy as np
from model038 import factors,gains,beta
from collections import defaultdict

for i,m in [(19,100),(20,200)]:
    cells=defaultdict(list)
    with Path(f"reports/{i:03d}/repeat.csv").open() as f:
        for t in csv.DictReader(f):
            assert t["valid"]=="1"
            r=int(t["r"])
            n,s,rho,theta,lam,C,H=(float(t[k]) for k in
                ("N","U","rho","theta","lambda","C","R"))
            v,k,_=factors(m,r,n,s,rho,theta,lam/(lam+r),lam)
            assert abs(v["Orig"]-C)<1e-13
            cells[t["method"],r].append([v[name]-H for name in
                ("Orig","Ratio","Num","Med","P99","Skip")])
    for k,a in sorted(cells.items()):
        assert len(a)==400
        rm=np.sqrt((np.array(a)**2).mean(0))
        print(m,k,np.round(rm,8),np.round(100*(1-rm/rm[0]),4))

groups=defaultdict(list)
with open("reports/037/gains.csv") as f:
    for a in csv.DictReader(f):
        groups[a['bank'],int(a['m']),int(a['r'])].append(float(a['chat']))
for (bank,m,r),c in sorted(groups.items()):
    if m>64: continue
    assert len(c)==2048
    h=float(np.mean(c))
    g=gains(m,r,h)[0]
    print(bank,m,r,np.round([h,gains(m,r,0.)[0]/g,1/g,
          1/(1+beta(m,r,h/(1-h)))],7))
~~~

第二段复算 036–037 点估计的共同方向，以及 037 的最优固定比例对照。仅作事后分析。

~~~python
import numpy as np,csv
from pathlib import Path
for i in [36,37]:
    path=Path("reports")/f"{i:03d}"
    with (path/"summary.csv").open() as f:
        t={(x["bank"],x["attr"],x["config"]):x for x in csv.DictReader(f)
           if x["unit"]=="all" and x["score"]=="U"}
    a=[]
    for (bank,attr,c),y in t.items():
        if c.endswith("3"):
            x=t[bank,attr,c[:-1]+"2"]
            a.append([float(y[k])-float(x[k]) for k in ("bias2","var")])
    print(i,len(a),sum(u>0 and v<0 for u,v in a))
for bank in ("cifar10","qnli"):
    d=[]
    for p in sorted(path.glob(f"repeat_{bank}_*.csv")):
        with p.open() as f:
            d.append([[float(t[k]) for k in ("U","H","Cal3")]
                      for t in csv.DictReader(f) if t["attr"]=="P"])
    u,h,c=np.array(d).transpose(2,0,1)
    assert u.shape==(6,8192 if bank=="cifar10" else 4096)
    k=(u*h).sum()/(u*u).sum()
    ks=(u*h).sum(1)/(u*u).sum(1)
    rm=lambda z:np.sqrt(np.mean((z-h)**2))
    print(bank,k,rm(k*u),rm(c),rm(ks[:,None]*u),
          100*(1-rm(c)/rm(k*u)),100*(rm(c)/rm(ks[:,None]*u)-1))
~~~

## 附录 C · 最小合成对照

使用上游固定源码和 paper 目录的 Python 导入路径。仅小矩阵可用以下直接枚举。

~~~python
import numpy as np
from scipy.stats import rankdata
from model038 import factors
from _rmse_corrected import _estimate

def ref(x,ma):
    r,m,q=ma.shape
    z=ma.mean(0)
    def corr(x,y):
        a=x-x.mean(0)
        b=y-y.mean(0)
        return (a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))
    n=corr(rankdata(x,axis=0),rankdata(z,axis=0)).mean()
    # tau-a. Only for small test arrays.
    i,j=np.triu_indices(m,k=1)
    t=(np.sign(x[i]-x[j])*np.sign(z[i]-z[j])).mean()
    s=((m+1)*n-3*t)/(m-2)
    p=corr(x,z)
    v=z.var(0,ddof=1)
    w=ma.var(0,ddof=1).mean(0)/(r*v)
    theta=np.clip(p/np.sqrt(np.maximum(1-w,.25)),-1,1).mean()
    c=(m-3)/(m-1)*w.mean()
    val,_,_=factors(m,r,n,s,p.mean(),theta,c,None)
    return val

rng=np.random.default_rng(38073)
for m in [32,64]:
    for r in [2,3]:
        for case in range(4):
            x=rng.normal(size=(m,19))
            ma=rng.normal(size=(r,m,19))+.4*x
            if case==1: x,ma=np.round(x),np.round(ma)
            if case==2: ma[:]=ma[0]
            if case==3: x=-x
            v=ref(x,ma)
            assert abs(v['Orig']-_estimate('corrected',x,ma))<1e-11
            if case==2:
                assert abs(v['Ratio']-v['Orig'])<1e-11
                assert abs(v['Ratio3']-v['Orig'])<1e-11
print('16 synthetic comparisons passed')
~~~
