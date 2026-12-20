# PLAN-A 第 024 轮 · 用 400 个子集检验完整评分偏移的三种预测

本任务交给本地 Codex。仅做 QNLI / BERT-base / TRAK-5 单元 0 的一次同库外推，复用第 023 轮两个本地文件。预算为 0 次训练、0 次归因重算、0 次新增下载、0 付费。只用 CPU，不碰 MNIST、201 个留出目标或其他任务库，不自动开始 025。

## 1. 这一轮要解决的分歧

[023 报告](https://github.com/L-Dramatic/PLAN-A/blob/da97c6082abd337819d5ff20e06f67c222bc9a34/reports/023/REPORT.md) 的两个冻结检验都通过。每次评分所用的子集数 m 从 200 减到 100，完整校正分数 C 的分组偏移只变成 1.541391 / 1.519021 倍，接近 1.5 的下界。校正 Pearson 均值 theta 两档偏移之差为 0.00828021 / 0.00829042 个百分点，比预测高 6.40% / 6.53%。

**事后观察，不能改判 023。** 在同一面板、同一子集集合内，若让四个五副本块共用 20 副本的转换因子 W，完整分数的偏移倍数回到 2.107154 / 1.981600。W 自身的偏移倍数仅 1.082964 / 1.198989。可能有一部分随 m 增长而下降较慢。固定 W 借用了 20 个副本，仅用于诊断。还不能推断这种差异在无限样本下仍然存在。

**唯一主问题**为 m=400 时的完整 C 分组偏移，是否比“减半”和“保持不变”两个基准都更接近“常数项加反比项”的外推。旧的两个尺度恰好可以确定两个参数，只有第三个尺度才提供对这条外推的检验。全库共 400 个子集，此前都已进入过 023。这里使用同库未做过的新组合，不能称为新数据集、独立复现或留出真值。若已有相同组合读数，先登记实际已知信息和时间，不能补称事前预测。

## 2. 在计算任何新分数前固定全部口径

先检查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md、任务和已有断点。保护无关修改。实验锚点为 `da97c6082abd337819d5ff20e06f67c222bc9a34`，随后 `0522ec3` 是对话同步。从锚点原字节归档 023 的 CODEX_NEXT.md 至 reports/023/TASK.md，更新旧任务引用，把本文件作为新的根 CODEX_NEXT.md。只改必要的引用，保留旧代码、数据、判定、锁与断点。020 继续为 stop。

| 文件 | SHA-256 |
|---|---|
| 023 原 CODEX_NEXT.md | `275eb7a4b9fc1071725dc9c2b4742b20b481947a678d19a6b6d570e3a4209b52` |
| reports/023/checks.json | `c353cf0967af452dddbcea4a103dfadc0e5c00ff56a197af821e99b696168cf6` |
| reports/023/repeat.csv | `d3d15de4d7c9b65096cae1a21544d6f108037cd64e389122c1bcc99430930876` |
| runs/report023/qnli/pool.npz | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| runs/report023/qnli/pool_tda_trak5.npz | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |

先运行 `python -I -S -B tools/summarize023.py`、023 回归和文末公开表复算。使用 .venv015 和 [作者源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7) 的固定提交 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`，数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。如原路径无文件，可找本项目内同 SHA 的副本并只读使用。冲突文件保留。若无法恢复，报告未完成，不更换输入。

新增 tools/*024.py 和合成测试。新锁放 runs/report024，先记录并回读任务、脚本、版本、依赖、输入摘要、计划摘要、三个点预测、分界值、辅助预测、判据、预算和失败处理。新输出不得进入旧目录。锁定之后才运行真实评分。断点同时绑定锁、输入、有序切片、深度校验标记和实现版本，复用通过核验的结果。

## 3. 预先固定的主检验

在一个指定的子集集合内，B 为四个五副本组分别评分再平均，P 为 J 的 20 个副本一次评分。对子集分半时，在每个 b 内对左右半的 B、P 分别等权平均。始终先平均分数，再算相对偏移。

```text
g_m(X) = 100 × [mean_b B_m(X) / mean_b P_m(X) − 1]      单位为 %
```

从 023 的逐片表分别取出每个面板、每个 b 的 B 和 P。在 m=100、200 各档各自合并两面板的 400 行后求均值之比，得到 x 和 y。禁止平均面板比值、逐行比值或倍数。以下数字按百分数记，0.014 表示 0.014%。计算使用下列固定常数，文末代码应与其相符，允许浮点复算误差 1e−10 个百分点。

| 023 输入或 024 预测 | 计算 | 数值（%） |
|---|---|---:|
| x | 旧 g100(C) | 0.02910784099781072 |
| y | 旧 g200(C) | 0.01903624571428786 |
| v0，随 m 加倍而减半 | y/2 | 0.00951812285714393 |
| v1，常数项加反比项 | (3y−x)/2 | 0.014000448072526428 |
| v2，维持 200 档偏移 | y | 0.01903624571428786 |

v0、v2 都锚定最近的 200 档。v1 由 g(m)=a+d/m 穿过两个旧点求得。三者是预报对比，拟合自由度不同。**不得用 024 新算的 200 档重定预测或边界。**

令 z 为 024 的 g400(C)。主判只用 z。比较三个绝对误差，并报告带符号误差。只有以下两项未舍入余量同时严格为正才暂留 v1 外推。

- z − (v0+v1)/2，即 z − 0.011759285464835179。
- (v1+v2)/2 − z，即 0.016518346893407143 − z。

任一为零或负即停止 v1 优势主张。平局单列。落在三预测范围外时还要标明偏离范围及距离，不能仅因最近就宣布规律成立。若主数据不全、非有限或 |mean P|≤1e−12，标为未完成，保留失败记录，不删行、不重抽。无论结果如何，不推断真实准确性、方法排名、训练节省或极限偏移。

## 4. 评分方案和预算

M 使用全部 400 个子集。每行 b 生成两个互补的 200 子集半面板 L、Rhalf 和四组五副本 I、B1、B2、B3。相同 b 在 M、L、Rhalf 上必须共用副本组，J 为全 20 副本。组内升序，抽取顺序不变。m=400 在 M 上直接评分，m=200 先在两个半面板分别评分，再平均得到该行 B200 和 P200。核对每行四条路径各自恰好使用 J×M 的 8,000 个单元一次。

```python
import hashlib
import numpy as np
M = np.arange(400)
J = np.arange(20)
rows = []
keys = set()
for b in range(200):
    halves = np.sort(np.random.default_rng([24,200,b]).permutation(M).reshape(2,200),axis=1)
    groups = np.sort(np.random.default_rng([24,5,b]).permutation(J).reshape(4,5),axis=1)
    rows.append(np.r_[b,halves.ravel(),groups.ravel()])
    for m in (M,*halves):
        for v in (J,*groups):
            keys.add((tuple(m),tuple(v)))
plan = np.array(rows,dtype="<i8")
print(plan.shape,hashlib.sha256(plan.tobytes()).hexdigest(),len(keys))
```

计划形状为 (200,421)，SHA-256 为 `88d04283b2d457da516dc3ce945e06fd331f713dd49afdbb2d636513977e7822`。总计 200×3×5=3,000 个逻辑键，精确去重后 2,783 个有序切片，上限为 2,783 次新评分。M 的 J 只算一次。保留每次复用映射及重数。P400 在所有 b 上必须完全相同。

- 复用 023 的 load_pool、load_pool_tda、predictions_tda(pool,tda,[0]) 口径，不调用下载入口。核查 bank_stamp、nested、训练和查询顺序、子集摘要、50,000 训练样本、占比 0.5、输出 20×400×2,000、预测 400×2,000、TRAK-5 的 e_features=5、单元 0、float64 和有限性。五个归因成员与五个训练副本属于不同维度。
- 沿用 _heldout.seed_noise(pool)、作者 stacked 评分、CLIP=2、2,000 查询和原触底、截断、回退规则。m=200 用 components020.components。为 400 档新写适配，核对作者真实返回值和独立公式。旧 select、evaluate、components、candidate、beta 和 pair 的尺寸判断或分支含 100/200 假设，不能直接让 400 落入旧的半面板分支。勿改旧文件。
- 在两档首尾 b 的必需切片上做独立逐查询与秩校验，验证 U=((m+1)N−3K)/(m−2) 和 Kendall 配对分母 m(m−1)/2，400 档为 79,800，200 档为 19,900。深度核验附在去重键上，避免再次评分。先用合成数据覆盖两档。
- 保留 023 的逐片精度、原始 C、theta、rho、N、K、U、F、W、C_fixed、噪声诊断、触底及无效计数。可沿用其余辅助列，禁止为追求表格完整而改变作者计算。主判仅取作者的 C。辅助指标不可计算时标 NA 并写原因。

## 5. 机制诊断与不确定性，不改主判

**校正 Pearson 的两档差。** 使用新配对的 200 和 400 档，计算 Δtheta=g200(theta)−g400(theta)。仍取作者 [fig2.json](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/plotdata/fig2.json) 的 QNLI / TRAK-5 全库 lambda_median=0.18777943860856183。沿用 023 的工作近似，不重新拟合。令 t=λ/r。

```text
β(m,r) = (0.5t+0.75t²)/(m−1) + 0.75t²/[m(r−1)]
预报(m) = 100 × [(1+β(m,5))/(1+β(m,20))−1]
p = 预报(200)−预报(400) = 0.0038623320170350084 个百分点
```

仅在 0.5p < Δtheta < 1.5p 时记为命中。并列实测、预测、带符号和相对误差、距 0 和 2p 的差距。023 的两个面板均略高于预报，本次保留误差方向。该近似尚不能预测完整分数，机制诊断不得挽救失败的主判。

**固定 W 的定位对照。** 对每个无回退、分母有效的切片，按 023 复核 W=2sin(π clip(U,−1,1)/6)/rho，h(t)=6asin(clip(t,−1,1)/2)/π，C=h(theta×W)。C_fixed=h(theta_block×W_J)，其中 J 必须与当前块使用完全相同的子集，禁止把 M 的 W 借给 L 或 Rhalf。在两档报告 g(C)、g(theta)、g(W)、g(C_fixed) 和剩余差 D_m=g_m(C)−g_m(C_fixed)。给出 D400 相对 D200 和 D200/2 的距离，与固定 W 部分的对应距离。只用来检验“变化较慢的部分是否仍主要出现在转换时”的解释，不能把 D 当作 W 的独立因果效应。若 v1 最近但分解不支持，应明确写出两者分离。

**分组敏感性。** 用同一 b 同步去一共 200 次，按原顺序分十组、每组 20 行复算。另用 np.random.default_rng([24,25])，每次从 0 到 199 有放回抽 200 个 b，共 50,000 次，可按每 1,000 次分块。所有路径与指标同步使用相同索引，每次重算均值之比，固定旧预测。给出 z、两项余量、Δtheta 的 2.5%、50%、97.5% 分位数，三预测分别最近的占比、平局和无效数。重抽范围跨主判边界时，直说对分组敏感。该分析只反映同一缓存内的重分组波动，不含旧预测拟合不确定性，不当作跨库置信度或成功概率。

**配对价值。** 定义行量 q_m=100×(B_m/P_m−1)，只用于诊断，不能替代 g。对 C、theta、C_fixed 给出 q200−q400 正负平、两档相关和配对标准差。另列所有 b≠b′ 共 39,800 个错配差的总体标准差与配对总体标准差之比，均用 ddof=0。错配复用了相同行，不能当作独立样本。缺失或微小分母单列。新 g200 与 023 对应合并数值并列，说明分半与分组都变了。

## 6. 交付后停止

在 reports/024 交付 REPORT.md、summary.csv、repeat.csv、diagnostics.csv、leave_one.csv、batches.csv、checks.json 和复现命令。报告开头写 z、三预测的误差、两项余量、主判和 Δtheta 判定。保留每个 b、panel、group、m、r、slice_id、multiplicity、无效原因和反例。报告预算、真实耗时、版本、数据许可及未测项。重抽可只发布算法、种子及汇总。

测试包括尺寸误派、半面板混入、组重叠、输入配对、重复复用、旧预测锁定、均值之比、平局、阈值等号、微小分母、回退、无效值和断点。独立脚本仅凭公开表重算主判、机制诊断与同步去一，验证双导出一致。更新 HANDOFF.md，按仓库授权脱敏提交，获推送授权时核验远端。不要上传原始样本、具体排列、逐查询输出、模型、聊天、令牌或私有路径。不得重写旧判据、换库、换方法或加预算。任何结果到此结束。

## 附录 A · 023 的事后复核与 024 常数生成

在仓库根运行，仅用公开 CSV 和 NumPy。q 的逐行检查将原面板范围借作描述，不能视为新增 400 次预设检验。重抽只描述当前库内的敏感性。

```python
import csv
from pathlib import Path
import numpy as np

with Path("reports/023/repeat.csv").open(encoding="utf8") as f:
    data=list(csv.DictReader(f))
slots=["M","L","Rhalf"]
groups=["I","B1","B2","B3","J"]
def key(z):
    return (slots.index(z["panel"]),groups.index(z["group"]),int(z["a"]),int(z["b"]))
data.sort(key=key)
assert [key(z) for z in data]==list(np.ndindex((3,5,2,200)))
assert all(z["valid"]=="1" and z["fallback"]=="0" for z in data)
def pair(k,m):
    v=np.array([float(z[k]) for z in data]).reshape(3,5,2,200)
    u=v[0] if m==200 else v[1:].mean(0)
    return u[:4].mean(0),u[4]
def g(k,m,pool=False):
    a,b=pair(k,m)
    axis=None if pool else 1
    return 100*(a.mean(axis)/b.mean(axis)-1)
def q(k,m):
    a,b=pair(k,m)
    return 100*(a/b-1)
def forecast(m):
    def beta(r):
        t=0.18777943860856183/r
        return (.5*t+.75*t*t)/(m-1)+.75*t*t/(m*(r-1))
    return 100*((1+beta(5))/(1+beta(20))-1)
p=forecast(100)-forecast(200)
for k in ("C","theta","W","C_fixed"):
    u,v=q(k,100),q(k,200)
    d=u-v
    mis=(u[:,:,None]-v[:,None,:])[:,~np.eye(200,dtype=bool)]
    print(k,"factor",g(k,100)/g(k,200),"positive",(d>0).sum(1),
          "sd_ratio",mis.std(1)/d.std(1))
    if k=="theta":
        print("outside",np.argwhere(abs(d-p)>=p/2))
for a in (0,1):
    rng=np.random.default_rng([23,24,a])
    raw=np.array([x[a] for m in (100,200) for x in pair("C",m)])
    take=[]
    for _ in range(50):
        u,v,s,t=raw[:,rng.integers(200,size=(1000,200))].mean(2)
        take.append((100*(u/v-1),100*(s/t-1)))
    x,y=np.concatenate(take,axis=1)
    print(a,"pass",((y>0)&(x>1.5*y)&(x<2.5*y)).mean(),
          "quantiles",np.quantile(x/y,[.025,.5,.975]))
x,y=[g("C",m,True) for m in (100,200)]
v0,v1,v2=y/2,1.5*y-.5*x,y
print("x y",x,y,"points",v0,v1,v2,"bounds",(v0+v1)/2,(v1+v2)/2)
print("theta",forecast(200),forecast(400),forecast(200)-forecast(400))
```

预期 C 的两档逐行差共 323/400 为正，theta 为 400/400，仅面板 1 的 b=69 超出原面板幅度范围。C 两面板分别重抽，过原单面板门槛的比例为 75.806% / 65.782%。保留 023 原始全表判定。

## 附录 B · 为什么优先观察校正 Pearson 的两档差

这段是工作近似的推导，供解释结果，无需运行额外实验。只讨论每个查询的 [校正 Pearson 核心](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/src/corrected_lds/estimator.py)。不把后面的秩转换和完整 C 纳入该近似。

假定各子集独立，单个查询的归因预测 X 和无噪声输出 Y 联合高斯，均值为零、方差为 1、相关为 τ。每个子集有 r 次独立重复，噪声为与 X、Y 独立的同方差高斯，方差为 λ。令 Z 为该子集的重复均值，t=λ/r，n=m−1。取样本协方差 S，令 A=Sxx、B=Sxz、V=Szz−H/r，这里的 H 是各子集内无偏噪声方差的平均，和历史实验中的 H 分数无关。此时 (A,B,V) 的均值为 (1,τ,1)。高斯条件下，每个子集内的样本均值与样本方差独立。

在 |τ|<1、t<3 且远离截断和触底边界时，对 B/√(AV) 在均值处作二阶局部展开。由[高斯样本协方差的矩公式](https://jepusto.netlify.app/posts/distribution-of-sample-variances/index.html)和组内方差的抽样方差得到

```text
Var A = 2/n                       Cov(A,V) = 2τ²/n
Var V = 2(1+t)²/n + 2t²/[m(r−1)]
Cov(B,A) = 2τ/n                   Cov(B,V) = 2τ(1+t)/n
```

二阶项代入后的近似均值为

```text
τ + 3τ(Var A+Var V)/8 + τ Cov(A,V)/4 − [Cov(B,A)+Cov(B,V)]/2
= τ × [1 − (1−τ²)/(2n) + β(m,r)]
```

同一 m 下比较 r=5 与 r=20，共同的有限样本项在相减时消去。对多个异质查询，若平均 τ 远离零，相对偏移的一阶近似是 100×Σ_q τ_q[β_q(m,5)−β_q(m,20)]/Σ_q τ_q。用已发布的噪声中位数代替这些查询的实际分布是额外近似。保留 023 的比值预测有利于检验外推，但它不是精确期望。023 的小幅低估可能来自异质性、高阶项或模型假设偏离，暂不能区分。实际缓存的重复与分组共享同一训练库，也不能据此直接套用独立样本推断。
