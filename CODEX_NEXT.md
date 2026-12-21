# PLAN-A 第 039 轮 · 评测多少个目标时，第三份训练读出开始得不偿失？

给本地 Codex。只执行第 039 轮。只读已有 CIFAR-10 和 QNLI 缓存，单机 CPU。新增训练、归因重算、实验下载与付费均为零。保持 MNIST、201 个留出目标、GPT-2 和其他库隔离。沿用原仓库和既有授权。

## 1. 唯一主判

**在 CIFAR-10 / ResNet-9 / TRAK-10 上固定 64 个训练子集，原完整 Spearman LDS 的评测误差是否随查询规模出现以下反转？对随机 64 个查询自身的均分，每行由两份增到三份读出能降低 MSE。对全部 2,000 个查询的均分，同样的增加会提高 MSE。**

m 是用于评测的训练子集数，r 是每个子集的独立训练读出数，k 是本次评价的目标或查询数量。固定 m=64，读出预算是 128 与 192，每份读出覆盖所有目标。两档前两份完全相同。改变 k 不增加训练费用。**每个 k 的评价对象是这个查询集合自身的完整分数**，H 同样在这 k 个查询上从头计算。不能拿小组分数对全体 H 评分。测量的是既有训练库内相对有限参考的风险。

沿用 038 原论文式 (19) 的 Orig，包括秩去偏、倍率保护、转换顺序，不调上限。唯一主判只用 Orig 的两个端点。Ratio 等候选、量级预报、转折位置、其他 m 和跨任务结果分别判断。先完成主检验，任何旁支的结果都不能反向修改它。

### 1.1 从 038 已知什么

[038 正式报告](https://github.com/L-Dramatic/PLAN-A/blob/0281ff9140fede47d58d2004a7580723af0c2a27/reports/038/REPORT.md)在完整 Spearman LDS 上确认了同预算改善。CIFAR P 64×3 的 Ratio 对同一个 H 将 RMSE 从 0.00762068 降至 0.00419086，降低 45.0068%。在 64 个训练子集上，第三份读出使 Orig 的 RMSE 增加 48.9797%，Ratio 的 RMSE 下降 14.4075%。三份 Ratio 还比两份 Orig 低 18.0713%。32×2 的 Ratio 却比 Orig 差 2.2645%。QNLI 的原完整分在所有四组副本对比中均受益。038 只看 2,000 个查询。

**下面是看完 038 后的探索，保留历史结论。**

- 32 行的 CIFAR P，第三份使中间 θ 的 ΔMSE 为 +8.9082，区间含零；完整 Orig 的 ΔMSE 为 +68.3226。把最终分经逆桥变回 Pearson 尺度后，定义 x=θ−θ_H，e=B⁻¹(Orig)−B⁻¹(H)，z=e−x，B⁻¹(y)=2sin(πy/6)。逐条有 (Orig−H)²=x²+2xz+z²+[(Orig−H)²−e²]。三减二的四项均值依次为 +8.9082、+64.4075、+0.1646、−5.1577，均以百万分之一为单位。两份时均值 x≈−0.003833、z≈+0.003402，三份时 x≈+0.005379、z≈+0.003531。两部分从抵消变成叠加。这是代数分解，z 含秩到 Pearson 的转换、倍率及 H 的对应差异，不能当成单独某一步的因果效应。
- 不使用 H，只计算相对分数移动 mean(score₃)/mean(score₂)−1。CIFAR 32 行的 TRAK、EK-FAC 原分各上移 3.565%、3.518%，64 行各上移 1.710%、1.729%。Ratio 将四格相对移动绝对值压到 0.211% 以下。跨预算稳定与更接近 H 要分别检验。
- 038 两库各方法四档等权的合并 RMSE，Ratio 相对 Orig 在 CIFAR P 降 26.94%、E 降 6.01%，QNLI P 降 1.82%、Tn 降 0.15%。不能将 45% 推广到所有场景。033、037 已提供 Pearson 任务下查询规模重要的线索，039 检验完整分的非线性组合。

## 2. 事前量级预报

### 2.1 为什么查询数可能改变选择

查询少时单个目标的随机波动影响较大，多一个副本有机会降低这部分误差。查询多时，均值更精确，系统性偏差的影响可能占上风。全部查询的差值由 038 提供。以下近似只用旧汇总表，不需要新分数。它是跨单元的预报，有历史经验库输入。

在连续、无并列、两列秩相互独立的零相关模型下，固定第一列顺序，另一列为均匀随机排列。样本 Spearman 记作 N，Kendall tau-a 记作 K。s=[(m+1)N−3K]/(m−2)。该零模型下

~~~text
Var(N)   = 1/(m−1)
Var(K)   = 2(2m+5)/[9m(m−1)]
Cov(N,K) = 2(m+1)/[3m(m−1)]
v_m      = Var(s) = (m²−3)/[m(m−1)(m−2)]
~~~

协方差可按 i<j 对求和。令 π 为从 1 起编号的随机排列，E[(π_j−(m+1)/2) sign(π_j−π_i)]=(m+1)/6，i 项为相反数，其余位置为零。附录 A 全枚举 m=3 到 8 作校验。

对固定的一列 Q 个数均匀无放回取 k 个，均值方差恰为 (1/k−1/Q) 乘以分母 Q−1 的总体列样本方差。完整指标是非线性函数，**此恒等式不能直接套在完整分上**。对预报，采用弱相关近似，固定旧平均倍率 F，把分数近似为 F·s。以 v_m 替代秩成分的查询间方差，忽略倍率波动、候选与参考协方差的变化、查询异质性和高阶转换。令 Q=2,000，Δ 正值表示加副本后变差。

~~~text
D = 038 的 ΔMSE(Q)，来自 replica.csv，取 unit=all
F₂,F₃ = 038 components.csv 中同一方法、m、r 的 F（Ratio 取 mult_Ratio）
A = v_m · (F₃² − F₂²)
Δ预测(k) = D + (1/k−1/Q) A
k* = 1 / (1/Q − D/A)，仅在 A≠0 且根位于 [1,Q] 时报告
~~~

以上函数每个系数都在新实验前由 038 决定。仅 v_m 在指定零模型下为精确方差。**214 是近似转折位置，绝非成功门槛。** 不根据新结果改锚点、拟合系数或改主点。特别是 CIFAR E 的 D 原区间过零，根不稳定。QNLI 的秩并列和小噪声环境是压力测试。

### 2.2 冻结数值

表中各项为预报的三份减两份 ΔMSE，单位 10 的负 6 次方。执行用全精度。其余格由附录 A 同步冻结。

| CIFAR P，m=64 | k=64 | 128 | 192 | 256 | 384 | 512 | 1024 | 2000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orig | −83.865 | −24.064 | −4.131 | +5.836 | +15.803 | +20.786 | +28.261 | +31.909 |
| Ratio | −134.755 | −68.461 | −46.363 | −35.314 | −24.265 | −18.741 | −10.454 | −6.410 |

Orig 的预测根为 214.19，32 行为 173.51。Ratio 在这两组预报里均没有域内转折。比较两种预先固定的简式，分别为所有 k 都用 D、把 v_m 换为普通秩相关的 1/(m−1)。另报只用方差项 (1/k−1/Q)A。近似之间可能打平。用 k<2,000 七格的等权 MAE、各格误差和方向判断量级表现，先列主线再按库、方法及 m 分开列，不逐格挑模型后汇总。k=2,000 单列旧 D 跨单元迁移误差。

## 3. 归档、输入与冻结

先查 Git 分支、远端、已有改动与断点。阅读 AGENTS.md、HANDOFF.md、根任务及 038 报告。实验锚点 `0281ff9140fede47d58d2004a7580723af0c2a27`，随后 `b8cae6c1b76f3312d8470c8e1eb2e95551bb0ced` 为脱敏对话同步。保留旧代码、数据、锁、判断和用户更新。按锚点 Git 原字节归档 `reports/038/TASK.md`，已有则核对。以本文原文作为根 `CODEX_NEXT.md`，维护链接。已有 039 先核验续跑，已完成不重跑。

| 文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `2dcc9ceea13396555a91883b85bb3a1a4157c03a96ab0442fc027321d1b38b29` |
| `reports/038/checks.json` | `6ff547e6eaeb7bd88f68e5b83750ad5d20d352d6cc2543b4f987aea40899f1ba` |
| `reports/038/components.csv` | `69deb78c1452c56a152e0ebc0024e855c5c7b382e3b6a3418409d9c6845b5828` |
| `reports/038/replica.csv` | `709d5d24eec8ea170149f47dc224ea980c0622f1604598b7be787dd8e350b876` |
| `reports/038/summary.csv` | `e49d43448381f130d131a7becb4ecb5d56a67d5f7485a1f13b46b1352992ae45` |
| `reports/038/repeat.csv` | `22ddcc0a9bd978eee9fcd716059919a95a6d2e2be7aad21095a0e939a79f30af` |
| `reports/038/reference.csv` | `e1f7dded64c5eaee8b0cb9b964b40f8bac5e64c2e103d238b049ed9e0f94286b` |
| `reports/037/gains.csv` | `4f16884e0e8223cd90082c4a953cfae8eeb73b5739c5f41b4b6569b30110736e` |
| `tools/freeze038.py` | `dad3af56d698e7223d9474f65b38ceafd4befaab9531f3cd91bace99fa5fdad8` |
| `tools/rank038.py` | `866509ca3cdba7c2ef77010968cd1eeae28aa95fb6a285103b9e3cdfd3286058` |
| `tools/model038.py` | `c3124a345f0719515c971cab3b613a7f49fc9f64b1bf5c6a88c3cc8790f58cc0` |
| `tools/score038.py` | `73ddc8a1f1459788401e770c7165501796ac1b43a6a138a5282d242d12097673` |
| `tools/reference038.py` | `57c54466c2761fd2cabab2b7f687514618b8d0809c314ef077541f4bfaf267b0` |
| `tools/predict038.py` | `50c5e65051647079f58359c1c57cd45d01885dcf55360a5969680b950032579c` |
| `tools/metrics038.py` | `a122606ea0551b4f7e169ae5190e5e3eb670ede79126e241b4555dd6f261844a` |
| `tools/model037.py` | `91a18a8d5dd8663895a884a83522d50b0943e1e066479a5ece69302581e2e3e5` |
| `tools/audit037.py` | `7757810f450ad046236ca9989308265b671854eb78614c8a6b8b9737f220c72b` |
| `tools/rank038.cpp` | `b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585` |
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

- 沿用 .venv015、NumPy 2.3.5、已装 SciPy、float64、单线程 BLAS。核对[上游](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)与[数据](https://huggingface.co/datasets/corrected-lds/data/tree/8aabc7644540c272f5c10d88df608de6774a0657)。Windows 换行按 038 先核对 Git 原字节，再只允许 CRLF 差别。旧 038 审计若已存在，勿重建或覆盖旧实验锁。
- 根任务切换前运行 `python -I -S -B tools/summarize038.py`、`python -B tools/audit038.py` 和 `python -B -m unittest discover -s tools -p "test_*038.py"`。若历史工具缺少本地编译产物，独立目录核验，无需重算真实实验。038 的 C++ 在 Windows 用 DLL，Linux 独立测试可用 -fPIC 与 `'-D__declspec(x)='`，只消除平台导出声明。新实验的编译产物和工具写到新轮路径。
- 创建独立工具和 `runs/report039`。先执行附录和合成测试，冻结任务、历史输入、代码和依赖、参数、公式、全部预报、环境、输入摘要、抽样与判据并回读。不能用新观测更新预报。输入核验按 038 的 nested、bank_stamp、顺序、子集摘要、维度、单元边界与有限性。逐单元 `predictions_tda(pool,tda,[u])` 比对 g[u]，不得先集成。
- 候选全部封存并回读后，再计算并封存 H，最后配对评价。候选看不到 H、历史误差、其他档和未选查询的评分统计。缺次项仅标该项未测，独立部分继续。按 16 个 b 一块做断点，绑定锁、编译参数与产物、输入、计划切片、配置和内容。修复实现问题保留旧锁、异常和修复说明，不改预算和判据。

## 4. 设计

| 库 | Y 形状 [R,M,Q] | 归因方法 | 单元 |
|---|---|---|---|
| CIFAR-10 / ResNet-9 | [40,300,2000] | P=TRAK-10，E=EK-FAC | 24、25 |
| QNLI / BERT-base | [20,400,2000] | P=TRAK-5，Tn=TracIn | 18、19 |

CIFAR 相对 038 换新单元，核查历史单独使用情况。QNLI 复用已用单元，明确为新随机流的扩展。每库 B=512。m=32、64，r=2、3 共四格，k 取 [64,128,192,256,384,512,1024,2000]。每个 b 取 64 个随机查询排列，各自的前 k 个查询组成一组。所有配置、单元、方法、候选和 H 在同一 b 使用相同排列及前缀。小组之间允许重叠，同一组内无放回。k=2000 只需按原顺序算一次，组内统计视为同一值。

- mask 前 m 个物理行 j，每行取 ix[j,:r]，选好后按物理副本号升序。四档读出数是 64、96、128、192，并集 192。每两档交集为 min(m₁,m₂)·min(r₁,r₂)。H 用全部物理行的 ix[j,5:] 升序，分别 10,500 和 6,000 份，候选与 H 物理读出互斥，仍共享行身份。检查覆盖、交集及排列。不能把 64 个查询组的次数当训练预算。
- 038 的公开均分不足以还原查询规模效应。本轮从既有原始缓存重取逐查询组件，无需新训练。查询数组、索引、排列、逐例训练输出仅本地保存。每个 b 的每个输入只需一次沿 m 维计算秩，之后对逐查询组件取子集均值，不能沿 Q 维排名。
- 下方代码计算物理计划和查询计划的独立摘要。第二项哈希只覆盖按 b 顺序的所有查询排列，生成时可临时取用，不必在内存同时存放全计划。

~~~python
from hashlib import sha256
import numpy as np

B,J,Q=512,64,2000
Ks=(64,128,192,256,384,512,1024,2000)

def plans39(R,M):
    h,z=sha256(),sha256()
    for b in range(B):
        mask=np.random.default_rng([39,R,b,0]).permutation(M)
        a=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([39,R,b,1]).permuted(a,axis=1)
        p=np.broadcast_to(np.arange(Q,dtype=np.int64),(J,Q)).copy()
        ids=np.random.default_rng([39,R,b,2]).permuted(p,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel())).astype("<i8")
        h.update(v.tobytes(order="C"))
        z.update(ids.astype("<i4").tobytes(order="C"))
        yield b,mask,ix,ids,h.hexdigest(),z.hexdigest()

if __name__=="__main__":
    for R,M in ((40,300),(20,400)):
        for b,mask,ix,ids,hd,zd in plans39(R,M):
            assert (np.sort(mask)==np.arange(M)).all()
            assert (np.sort(ix,axis=1)==np.arange(R)).all()
            assert (np.sort(ids,axis=1)==np.arange(Q)).all()
        print(R,M,hd,zd)
~~~

预期输出

~~~text
40 300 01e6957e734f62fd988409ffd4216d52cce3f965e32a760576c92fafc67b7f25 78f72794451b663badee10efc26e5a8b0b3b855f07f33ce199ea14dec105a262
20 400 fbc16c7f76a52ee822e86809c80fccab51dec9a51574659a405b8986855c2227 80c7f5ca34eeb6f4bf7ea7a1f92564ff62823cb3e38614a816910a08b1abd547
~~~

## 5. 评分与统计

### 5.1 每个查询集合都重算完整指标

按 038 的 `score038.py` 和上游 `paper/_rmse_corrected.py::_estimate("corrected",X,ma)`，ma 为 [r,m,Q]。各自按查询 q 计算：

~~~text
Z = 每行 r 份读出均值
V = Z 跨行的样本方差，分母 m−1
S = 各行内部 r 份的无偏样本方差，再跨行取均值
W_q = S/(rV)
p_q = Corr(X,Z)
θ_q = clip(p_q / sqrt(max(1−W_q,1/4)))
s_q = [(m+1) Spearman_q − 3 Kendall_tau_a_q]/(m−2)
~~~

clip 截到 [−1,1]。Spearman 取平均秩，tau-a 并列对贡献 0，分母一直是 m(m−1)/2。保留 W 的未裁剪值。输入退化或非有限时定位记录，不静默丢查询。H 用自己的 m=M 和 r=R−5 及相同公式。对当前 k 个查询分别重算 s、p、θ、W 四个均值。不能平均逐例最终分，不能先在 2,000 个查询上算好倍率再切组。

~~~text
F = θ/p，若 |p|≤10⁻¹² 则用 1
L(s,F) = (6/π) asin{ clip[2F sin(π clip(s)/6)] / 2 }
ĉ = (m−3)/(m−1) · W
Orig = L(s,F)
Ratio = L(s,F·G(m,r,0)/G(m,r,ĉ))
Plug = L(s,1/√(1−ĉ))
P99 = 0.99·Orig
H = L(s_H,F_H)
~~~

G 为 037 的局部增益，Ratio 为 038 的主候选。若 ĉ 有限但在 [0,1) 外或 |p|≤10⁻¹²，Ratio 和 Plug 都回退 Orig。H 只走原公式。记录每格小分母、回退、秩/桥接裁剪、触底和并列。小 k 不修改倍率阈值或删掉重尾。Tn 等可能显示小分母异常，单独报告极值和稳健性。Plug 是 038 在 CIFAR EK-FAC 表现突出的简单方法，P99 检查固定缩放。校准方法一律为次要结果。

### 5.2 统计单位与主判

对规则 a、子集数 m、查询数 k、副本 r 定义每个 b、查询组 j 和归因单元 u 的同组误差 e_r=score_r−H。各自先平方、再对 u 和 j 等权。k=2000 直接一次，不必重复 64 遍。

~~~text
d_b(k) = mean_{u,j} [ e₃² − e₂² ]
Δ(k)   = mean_b d_b(k)
I(k)   = Δ(k) ± 3·sd_b(d_b(k),ddof=1)/√512
RMSE_r = sqrt(mean_{b,u,j} e_r²)
~~~

- 仅用 CIFAR P、m=64、Orig。I(64) 上端 <0 且 I(2000) 下端 >0，确认端点反转。若 I(64) 下端 >0 或 I(2000) 上端 <0，反驳所预报的方向。其他完整情形含触零为证据不足。主数据或关键核验缺失记未完成。单列两个端点，各自成立的结果保留。
- 另算同一 b 下 d_b(2000)−d_b(64) 的区间，不能仅据此宣布反转。配对区间的统计单位只有外层 b。64 个组和两个单元均不能充当额外独立重复。区间表示固定经验库条件下的模拟精度。
- 给出每档 RMSE 及 100·(RMSE₃/RMSE₂−1)，负为改善，分母零记 NA。两端 Δ、MCSE、区间、逐 b 的负正平、极值 b、逐单元、同步去掉每个连续 16 次块及每个单元的范围。保留所有反例。其他 k 不需要通过方向门槛。

### 5.3 解释为什么出现或没有出现转折

1. **分开组内和组间变化。** 对每个归因单元，定义 ā_{bu}=mean_j e_{buj}。总 MSE 等于 (mean_b ā)² + Var_b(ā) + mean_b Var_j(e)，两处方差用分母 B 与 J。再对单元等权。逐 r 报三项及三减二差，验证恒等式。第三项衡量在同一次读出下换查询组的变化，k=2000 时为 0。前两项按实测样本描述，有限 J 会影响归属。该分解适用于实际完整评分，独立于近似预报。
2. **定量比较转折位置。** 报所有 k 的曲线与预报。列相邻点估计由负到正及反向的所有区间，若多次交叉则全部列明。列最晚明确为负的 k 与之后首个明确为正的 k，无则记 NA。是否落在含 214.19 的 [192,256] 网格只作诊断。不得插值后声称验证到某个精确整数。预报与观测的差按点和七个非全量点等权 MAE 报。
3. **小 k 的实际增量。** 另算 Δ(k)−Δ(Q) 及配对区间，对照 (1/k−1/Q)A，区分历史大组锚点误差与斜率误差。报告切换归因方法、数据库时方向是否变化。若完整分没有反转，查哪些项抵消，禁止回到只看 θ 代替主判。
4. **校准是否消除风险反升。** 同样报告 Ratio、P99、Plug 的三减二差。另在同 k、同 m 和 r 比较 Ratio 对 Orig、P99、Plug 的配对 MSE。与自身起点比较的收益和同档精度分别写。给出 Ratio₃ 对 Orig₂。用同样的 b 内平方再平均。上端 <0 改善，下端 >0 变差，逐项相同记无变化，其余不确定。
5. **038 事后发现的迁移。** k=2000 新单元复算附录 B 的四项分解和无参考的均分移动，保留 QNLI Tn 的反例。把主点 038 旧观测与本轮新结果并排，不混为一次试验。

## 6. 验收与交付

- 附录 C 为可选的向量化算法，按每档分批计算。G₀/G 的公共因子抵消后，只需一重积分。各方法和单元共享同一查询组的 Y 统计。可用 038 的快速秩核与缓存。使用 `k=Q` 直接一次原顺序，不因查询重排造成浮点阈值波动。若向量化与标量积分不一致，定位并回退标量，不因快路径改变原公式。
- 合成检查独立随机排列的理论、常数列、并列、保护和阈值、无噪声、小 p、负相关、符号、组内配对、非线性平均顺序、物理互斥、回退、全部判据分支及断点损坏。使用 038 的公开 ĉ 和基础分量回算附录 C 的四种规则，与 038 的 16,384 行核对。附录 C 的均值输入最后一项是 W=ĉ·(m−1)/(m−3)。
- 首尾 b 覆盖两库、每个方法和单元、四档与 H。用作者 `_estimate` 校验 k=2000 以及 j=0 的 k=64、256。另对若干内部前缀用独立切片重算四列均值和标量校准，核对前缀与直接选取的结果。普通评分绝对差 ≤10⁻¹¹，积分评分 ≤10⁻⁹，离散计数一致。原尺度方差协方差用 `10⁻¹¹+10⁻¹²·max(|x|,|y|)`。保存最大差与失败信息，不能放松容差让结果通过。
- 报告、预报表、前缀与物理计划哈希、完整主次结果、跨 k 分解、去块去单元、历史复核、检查日志、时间、软件版本、代码及测试放到本轮新位置。公开主表与按 b 聚合的重复表，足以独立重建主判、各格比较、误差分解与反例。建议一行 bank、attr、unit、b、m、k、r，列含各规则 mean_j(e)、mean_j(e²)、mean_j(score)、共同 mean_j(H)、有效组数、裁剪和回退计数。完整时 2 库 × 2 方法 × 2 单元 × 512 b × 2 个 m × 8 个 k × 2 个 r = 131,072 行。矩阵不展开为每组逐查询大表，保留足够精度，按库和方法分文件。另存 k=2000 的组件以便重算历史拆解。标明哪些检查仍需本地缓存。
- 提供 `python -I -S -B tools/summarize039.py` 仅依赖标准库按公开表复核全部主要结果和冻结预报。两次离线重建公开数据字节一致。报告注明上游、CC BY-SA 4.0、同库互斥参考、原方法与抽样差异，更新 HANDOFF。只按 AGENTS.md 与已有授权提交推送至原仓库并核验远端。逐项脱敏，不上传训练缓存、模型、逐查询信息、具体索引、原始聊天、令牌和私有路径，不强推。提交前排除无关改动。完成或记录阻塞后停止，不自行启动 040。

## 附录 A · 旧数据生成新预报

在仓库根运行，脚本放 tools。输出依次为库、方法、m、评分规则、斜率 A、转折点及各 k 的预报，最后八项单位百万分之一。

~~~python
import csv,math,itertools
from pathlib import Path
import numpy as np

def v(m):
    return (m*m-3)/(m*(m-1)*(m-2))

def check_null():
    for m in range(3,9):
        x=np.arange(m)-(m-1)/2
        a=np.array(list(itertools.permutations(range(m))),dtype=float)
        n=(a@x)/(x@x)
        i,j=np.triu_indices(m,k=1)
        k=np.sign(a[:,j]-a[:,i]).mean(1)
        s=((m+1)*n-3*k)/(m-2)
        assert abs(s.mean())<1e-12 and abs(s.var()-v(m))<1e-12
        assert abs((n*k).mean()-2*(m+1)/(3*m*(m-1)))<1e-12

def forecasts():
    root=Path("reports/038")
    with (root/"components.csv").open() as f:
        D={(t["bank"],t["attr"],t["config"]):t for t in csv.DictReader(f)}
    with (root/"replica.csv").open() as f:
        for a in csv.DictReader(f):
            bank,attr,m,s=a["bank"],a["attr"],int(a["m"]),a["score"]
            if a["unit"]!="all" or s not in ("Orig","Ratio"): continue
            col="F" if s=="Orig" else "mult_Ratio"
            f2,f3=[float(D[bank,attr,f"{m}x{r}"][col]) for r in (2,3)]
            d=float(a["delta"])
            slope=v(m)*(f3*f3-f2*f2)
            inv=1/2000-d/slope if slope!=0 else -1
            star=1/inv if 1/2000<=inv<=1 else None
            y=[d+(1/k-1/2000)*slope for k in (64,128,192,256,384,512,1024,2000)]
            yield bank,attr,m,s,d,slope,star,y

if __name__=="__main__":
    check_null()
    for b,a,m,s,d,h,k,y in forecasts():
        print(b,a,m,s,round(h,9),None if k is None else round(k,2),
              *[f"{z*1e6:+.3f}" for z in y])
~~~

## 附录 B · 历史探索回放

输出含四个 MSE 分解项及总变化，单位百万分之一。随后是 Orig、Ratio、逆桥后 Orig 的均分相对移动（%），最后一列是用 037 平均 ĉ 的 G₀/G 比值推算的逆桥尺度移动量。后者假设去除倍率失真后两预算的期望近似相同，仅作历史探索。脚本放在 tools 下。

~~~python
import numpy as np,csv
from pathlib import Path
from collections import defaultdict
from model037 import coefficients
q=Path("reports")
zs=defaultdict(list)
with (q/"037/gains.csv").open() as f:
    for v in csv.DictReader(f):
        zs[v["bank"],int(v["m"]),int(v["r"])].append(float(v["chat"]))
a=defaultdict(dict)
with (q/"038/repeat.csv").open() as f:
    for v in csv.DictReader(f):
        key=v["bank"],v["attr"],int(v["m"]),int(v["r"])
        j=int(v["b"]),int(v["unit"])
        assert j not in a[key]
        a[key][j]=[float(v[k]) for k in ("Orig","Ratio","H","theta","theta_H")]
inv=lambda x:2*np.sin(np.pi*x/6)
for bank,attr,m in sorted({key[:3] for key in a}):
    w=[];moves=[];sc=[]
    for r in (2,3):
        d=a[bank,attr,m,r]
        assert len(d)==1024
        o,t,h,u,g=np.array([d[j] for j in sorted(d)]).T
        x=u-g
        e=inv(o)-inv(h)
        z=e-x
        w.append(np.array([x*x,2*x*z,z*z,(o-h)**2-e*e,(o-h)**2]).mean(1))
        moves.append([o.mean(),t.mean(),inv(o).mean()])
        c=np.mean(zs[bank,m,r])
        sc.append(coefficients(m,r,0)[0]/coefficients(m,r,c)[0])
    diff=(w[1]-w[0])*1e6
    assert abs(sum(diff[:4])-diff[4])<1e-9
    print(bank,attr,m,np.round(diff,4),
          np.round(100*(np.array(moves[1])/moves[0]-1),4),
          round(100*(sc[0]/sc[1]-1),4))
~~~

## 附录 C · 批量倍率和查询组评分

对单个 m、r，means 的最后一个轴依次为组内 s、p、θ、W。建议按数百或数千个组分批。不向此函数传入参考 H。参考仅走原公式。仍需在外层核验统计量、记录计数与回退。

~~~python
import numpy as np
from scipy import special as sp

def scale39(m,r,chat,order=128):
    # Return G(0)/G(c). Values outside [0,1) use multiplier 1.
    c=np.asarray(chat,dtype=np.float64)
    assert m in (32,64) and r in (2,3) and np.isfinite(c).all()
    n=m-1
    d=m*(r-1)
    out=np.ones_like(c)
    sel=(c>0)&(c<1)
    z=c[sel]
    if not z.size: return out
    a,b=d/2,(n+1)/2
    k=(n-1)/2
    def K(v):
        x=np.minimum(1.,v**-2)
        return (v*sp.betainc(1.5,k,x)+
                n*(1-x)**k/(k*sp.beta(.5,k)))
    nodes,wt=sp.roots_legendre(order)
    cut=.75*d/(.75*d+n*z)
    x=cut[:,None]*((nodes+1)/2)
    den=np.exp((a-1)*np.log(x)+(b-1)*np.log1p(-x)-sp.betaln(a,b))
    amp=np.maximum(.25,1-z[:,None]*(n/d)*x/(1-x))**(-.5)
    tot=((den*K(amp))@wt)*cut/2+sp.betaincc(a,b,cut)*K(2.)
    out[sel]=1/(np.sqrt(1-z)*tot)
    return out

def panel39(m,r,means):
    # means = averaged columns [s_q, p_q, theta_q, W_q]. W_q=S_q/(r V_q).
    s,p,t,w=np.moveaxis(np.asarray(means,dtype=np.float64),-1,0)
    if not np.isfinite(means).all(): raise ValueError("bad input")
    c=(m-3)/(m-1)*w
    valid=(c>=0)&(c<1)
    ok=np.abs(p)>1e-12
    f=np.divide(t,p,out=np.ones_like(p),where=ok)
    scale=scale39(m,r,c)
    def br(a):
        x=2*np.sin(np.pi*np.clip(s,-1,1)/6)
        return (6/np.pi)*np.arcsin(.5*np.clip(a*x,-1,1))
    orig=br(f)
    ratio=br(np.where(ok&valid,f*scale,f))
    plug=br(np.where(ok&valid,1/np.sqrt(1-np.where(valid,c,0)),f))
    return dict(Orig=orig,Ratio=ratio,Plug=plug,P99=.99*orig)
~~~
