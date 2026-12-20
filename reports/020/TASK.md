# PLAN-A 第 020 轮 · 子集数翻倍时，噪声校正的偏差会缩小多少？

交给本地 Codex 后执行。遵循 AGENTS.md，先查 Git 状态、HANDOFF.md、根任务及断点。只用现有 CIFAR-10 / ResNet-9 缓存和 CPU。新训练、重算归因、下载均为 0。不得用付费服务、MNIST 或 201 个留出目标。完成即停，不启动 021。

## 1. 决策与背景

**唯一主问题**　把每行评测子集数从 100 换到 200 后，一个按子集数和训练种子数变化的近似公式，能否比完全不修正、以及仍按 100 个子集修正，更准确地抵消 SOURCE 在 5 与 20 个种子之间的平均分数差？

[019 的预设反转](https://github.com/L-Dramatic/PLAN-A/blob/2bc69212902135721927a7b47a29871bbd885ebd/reports/019/REPORT.md)已保留。SOURCE 只跳过秩去偏后，5 种子误差降低 4.16% / 6.69%，20 种子反而升高 12.49% / 9.27%。固定训练读出时，对普通 Spearman 的有限库校正仍有益。保持这两项原判。

以下是看完 019 后的探索，**不能当作第 020 轮验证**。

- A/C 在 SOURCE 四格的均值都约为 0.9902。直接用 (98/99)C 也复现方向。跳过秩去偏使分数几乎固定地降低约 1%，没有消除两档间的相对差。
- 以下各值是 100 × [mean(X₅) / mean(X₂₀) − 1]，先在每档同一流的 200 行求均值，再求比。theta 在进入秩去偏和相关系数转换前已出现差异。此诊断不需参考 R。H 在下节定义。

| 对象 | 流 | 校正 Pearson theta | 完整分数 C | 跳过去偏 A | 候选 H |
|---|---:|---:|---:|---:|---:|
| SOURCE | 0 | 0.757% | 0.681% | 0.677% | 0.011% |
| SOURCE | 1 | 0.832% | 0.779% | 0.775% | 0.106% |
| TRAK-10 | 0 | 0.689% | 0.722% | 0.715% | 0.050% |
| TRAK-10 | 1 | 0.732% | 0.802% | 0.795% | 0.128% |

- 在 019 上，H 相对 C 的参考 RMSE 在 5 种子下，S 降 4.63% / 6.56%，T 降 21.52% / 24.40%。20 种子四格变化均不足 0.4%，方向不一。不能宣称 H 一致优于 C、A 或其他基线。
- 事后高斯模拟有已知真值。采用样本估计倍率时，跳过秩去偏在 5 / 20 种子的 RMSE 降幅为 +13.50% / −18.72%。换成已知真实倍率时，分别为 −20.59% / −25.48%。说明这种机制在简化条件下足以引起反转，尚未定位真实库中的全部原因。附录 B 提供复现代码。

## 2. 候选公式和可证伪预测

沿用 [原论文](https://arxiv.org/abs/2611.19451) 附录 D.3 的组合分数及[作者代码](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L65-L78)。m 为评测子集数，r 为种子数，λ 为单种子噪声方差与信号方差之比。令 t = λ/r。提出以下局部近似模型，系数全部固定。

```python
def beta(m, r, t):
    return (0.5*t + 0.75*t*t)/(m-1) + 0.75*t*t/(m*(r-1))
```

**推导线索**　在各查询同质、弱相关、信号与归因预测联合高斯、训练噪声独立同方差高斯、查询足够多的简化模型下，令 X 为种子平均读出跨子集样本方差除以其期望，Y 为种子内噪声方差估计除以其期望。这两者独立，均值为 1，方差分别为 2/(m−1) 和 2/[m(r−1)]。令 L=(1+t)X−tY。给定 X，普通样本 Pearson 的条件期望在弱相关的一阶项正比于 √X。远离方差触底及相关截断时，聚合倍率 F 与真实倍率 √(1+t) 之比可用 E[X/√L] / E[√X] 的局部展开描述。在 X=Y=1 周围展开到二阶，得到 1+beta。此处只指局部展开，不能在 L≤0 时直接计算这个无截断表达式。实际计算始终保留作者的触底和截断。

真实数据的查询相关、噪声异质、估计 λ 的误差、非线性转换等均可能破坏近似。用每行 λ 的中位数代入是待验证的工程假设。没有证明它对实际 LDS 无偏，也没有证明文献新颖性。

以论文报告的 CIFAR-10 λ≈3.43 仅作量级说明，100×[(1+beta(m,5,3.43/5))/(1+beta(m,20,3.43/20))−1] 在 m=100 时约 0.680%，在 m=200 时约 0.339%。这描述倍率的理论量级，不能把 3.43 写入真实预测或把 0.339% 当作观测值。下面的主检验只用各自估计端的数据。

## 3. 先核验、冻结，再打开新结果

- 基点为 019 实验提交 `2bc69212902135721927a7b47a29871bbd885ebd`，之后 `f469977` 同步对话。保留用户已有更改。将 019 原任务按 Git 字节归档至 reports/019/TASK.md，更新旧报告和交接链接，再安放 020 根任务。冲突时保留两份，记清路径。旧锁、旧结果和代码不得覆盖。
- 核验下表及 019 的 frozen、scripts、csv_sha256、历史摘要。运行 019 公开复核和 015–019 相关测试，复原附录 A。查看新结果前，将本任务、计算和统计脚本、版本、输入、预算、抽样、判据和失败处理写入 runs/report020 的新锁并回读。用新的 tools/*020.py、reports/020。断点绑定锁、方法、行键和抽样摘要，续算只补缺失。
- 沿用 .venv015 与作者版本 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`。仅使用 019 的 pool.npz、SOURCE L=3 第 0 条轨迹 S、TRAK-10 第 0 归因单元 T。按 019 的记录校验输入 SHA、种子模式、2,000 查询、子集、训练顺序、单位和数值。若 T 缓存缺失，仍做 S，辅助项记未测。

| 文件 | SHA-256 |
|---|---|
| 019 原 CODEX_NEXT.md | `87640b8ba4fe892d83cd6d78d52b0c4fd288e2fc12964812ee1fbc7b0d2635cc` |
| reports/019/checks.json | `5476e7747d6975e6aae1e5f5633f691ebe25e42bed843b4cca483d3a5b6feb26` |
| reports/019/repeat.csv | `2244b2fa86fba80d7a2cd227abf351c4016255d4bd1f3fc69761161960956bfe` |

### 新抽样只有一项变化

固定 019 的流 0、1，各 b=0…199。用 freeze019.split 取 ref、m_old、I、J。新子集为 `M = np.setdiff1d(np.arange(300), m_old)`，按升序取该行剩余 200 个。检查 M 与旧 100 个不交且合起来覆盖 300，I 有 5 个且为 20 个 J 的子集，ref 与 J 互斥且并集为全部 40 个种子。不要重新抽样。两方法两档使用同一行 M。

逐流按 b 升序堆叠 `np.r_[stream,b,ref,M,I,J]`，按 (200,247) 小端 int64 的 C 顺序字节取 SHA-256。

- 流 0　`9d50d6f5ae555492f8020e66abeaae0d1ec2fb6d3253b71e82b43a4f1de6a2e9`
- 流 1　`87c89273f4a747c88ad68e4d6d9c25ad75f0d5aa8cc0e2614eaa274385e5b532`

补集只在每行内与旧估计子集分开。跨行复用同一库，旧参考也已使用全部子集。这是同库新配置，不是未见数据或独立外部验证。

## 4. 预测与预算

每个 (S/T,r,stream,b) 至多提取一次作者估计的中间量，共最多 1,600 次。r=5 用 I×M，r=20 用 J×M。每行每档分别 1,000 和 4,000 份已有结果，所有候选共享。不要重算 019 的 m=100、任何历史参考或 P。沿用 seed_noise(pool)、nested / stacked、CLIP=2、float64、无查询筛除。

**避免照搬 019 的常数**　components019.py 的形状、101/98、Kendall 分母 4950 都针对 100 个子集。新模块改用 m=200、(m+1)/(m−2) 对应的完整公式、m(m−1)/2=19900。单元测试应同时能复算 m=100。保留每流首尾的独立秩与 Kendall 复核。

- N、K 依次为普通 Spearman 和 Kendall tau-a 的跨查询均值。U 按逐查询 [(m+1) Spearman − 3 tau-a]/(m−2) 后平均。rho、theta 分别为普通 Pearson 与作者校正后 Pearson 的均值。F=theta/rho，|rho|≤1e−12 沿用作者回退 1 并标记。
- 对 Y[r,m,2000]，h=Y.var(0,ddof=1).mean(0)，v=Y.mean(0).var(0,ddof=1)，d=v−h/r。沿用 019 的 lambda=nanmedian(h/d)，|d|<1e−12 标为 NaN，其他负值不删。两处 r 均取实际值。计数所有异常与触底。候选 β 的输入 t=lambda/r，禁止再除一次 r，禁止用跨行均值或参考。lambda 非有限、为负、分母失效或预测非有限时标无效并留行，不补值。
- B(x,f) 复用 components019.bridge。令 b_m=beta(m,r,t)，b_100=beta(100,r,t)。同一个 t 同时送入两项，区别只在公式传入的子集数。

| 记号 | 每行公式 | 含义 |
|---|---|---|
| C | B(U,F) | 作者完整校正 |
| A | B(N,F) | 只跳过秩去偏 |
| H | B(U,F/(1+b_m)) | 候选，第 020 轮统一取 m=200 |
| G | B(U,F/(1+b_100)) | 使用新输入但错误地沿用旧子集数的对照 |
| L | C × (m−2)/(m−1) | 简单等比例缩小，验证与 A 的近似 |
| D | B(N,√(1+t)) | 019 的简化倍率对照，保留相关系数转换 |

全部预测落盘、核验完毕并写入主判定后，再按键从 019 连接 R。设计时已见过这些参考，计算主量和系数一律不依赖 R。核对同一方法同 b 的 R 两流两档一致。任何字段异常保留原因。不要用新参考替换 R。

## 5. 预设判据和反例

**唯一主检验**　只判 SOURCE。每流在同一组匹配 b 上计算 g(X) = mean(X₅)/mean(X₂₀) − 1。使用未舍入值，先按档平均，禁止平均逐行比值。满 200 对、各分母有限且绝对值大于 1e−12，两流分别同时满足以下条件才保留子集数依赖的修正线索。

1. g(C)>0。
2. |g(H)| < |g(C)| 且 |g(H)| < |g(G)|。

若任一流不通过，停止声称当前公式解释了子集数变化。缺行或分母无效标未完成。不能用 T、删行或其他指标救回主判定。不新增配置、不试其他系数。G 有意检验是否必须把 100 改为 200。

**必要辅助项，分开解释**

- 对两法各流列 g(C)、g(A)、g(H)、g(G)、g(L)、g(D)、g(theta)，对每个 X 同时报 mean(X₅−X₂₀)、RMS(X₅−X₂₀)、逐行正负数、标准差。核验 g(L)=g(C)。按 b 同步去一重算主检验三个不等式与最小余量，保留变号项。多行共用训练库，去一不是独立重复。
- 对同一方法和流比较 m=100 与 m=200 的 g(C)，并列理论量级、观测与偏离，不追认“精确减半”。报告 H 对 C 的配对 MSE 差、RMSE 差和相对降幅、误差均值及样本标准差。A、G、L、D 也对同一 R 报告。逐档列绝对误差改善、持平、恶化数，平局容差 1e−12。给出所有反例的定位方式。尤其标明平均差缩小但 RMSE 变差的单元。
- **两档分数更接近不保证更准确**。若主检验通过但 H 对 C 的参考 RMSE 没有两流两档都下降，只讨论消减种子数带来的平均差异，不推广全面精度优势。即使全部通过也不称真实 LDS、实际训练节省、普遍阈值、排名改善或已证明创新性。R 自身有误差且与 C 共用公式。

## 6. 公开交付

交付 REPORT.md、summary.csv、repeat.csv、leave_one.csv、checks.json、新脚本与测试。旧表可按键引用。逐行公开 method、m、r、stream、b、N、K、U、rho、theta、F、lambda、t、两个 beta、C、A、H、G、L、D、R 和各异常、有效标记及原因。另保留跨查询的倍率放大均值、与普通 Pearson 的总体协方差、触底数及裁剪损失等标量，能复核 theta=mean(amplification)×rho+covariance+mean(clipped−unclipped)。不上传逐查询值和下标。

独立脚本仅凭公开表复算预测、按档统计、配对和去一。测试覆盖补集、种子交集、错误 m/r、错误哈希、R 扰动不影响主判定、g 的平均顺序、G 和 H 不可混用、无效与重复键、断点续跑。两次离线重建逐字节核对。报告来源与许可、失败记录、实测耗时和读出数，给出 Windows 离线命令。按 AGENTS 更新 README、HANDOFF，在已有授权范围内脱敏、提交、推送并核对远端。不要提交缓存、原始对话、个人路径和密钥。

## 附录 A · 019 事后分析复核

下列代码从仓库根目录运行，仅复核已知量。不能将 m=100 的新分析写成 019 预设检验。

```python
import csv
import numpy as np
from pathlib import Path
def B(x, f):
    return (6/np.pi)*np.arcsin(np.clip(2*f*np.sin(np.pi*np.clip(x,-1,1)/6),-1,1)/2)
def rmse(e):
    return np.sqrt(np.mean(e*e,axis=1))
with Path("reports/019/repeat.csv").open(encoding="utf8") as fp:
    rows=list(csv.DictReader(fp))
for method in ("S","T"):
    results=[]
    for r in (5,20):
        v=sorted((q for q in rows if q["method"]==method and int(q["r"])==r),
                 key=lambda q:(int(q["stream"]),int(q["b"])))
        assert [(int(q["stream"]),int(q["b"])) for q in v]==[(s,b) for s in range(2) for b in range(200)]
        C,A,U,F,lam,theta,R=[np.array([float(q[k]) for q in v]).reshape(2,200)
                            for k in ("C","A","U","F","lambda","theta","R")]
        t=lam/r
        bias=(.5*t+.75*t*t)/99+.75*t*t/(100*(r-1))
        H=B(U,F/(1+bias))
        results.append(np.stack([theta,C,A,H]).mean(axis=-1))
        for name,x in (("H",H),("L",C*98/99)):
            print(method,r,name,"relative RMSE reduction %",100*(1-rmse(x-R)/rmse(C-R)))
    print(method,"theta C A H gaps %",100*(results[0]/results[1]-1))
```

## 附录 B · 独立高斯模拟，供复查，不列入 020 的计算任务

这是 019 后所做的理想模型诊断。200 次配对，每次 2,000 个相互独立的查询、100 个子集。潜在干净信号和归因预测为标准联合高斯，Pearson 为 0.2，真实总体 Spearman 为 6 arcsin(0.2/2)/π。单种子独立高斯噪声的方差 3.43 取自原文 CIFAR-10 噪声量级。5 个种子包含在 20 个之内。代码利用正态样本均值与组内平方和独立的性质抽样，3.75 为 5×15/20。真实倍率只用于模拟对照。未读取项目缓存，未拟合参考，不能等同外部数据验证。下列代码可用 NumPy 2.3.5 独立复现。

```python
"""Replay the post-hoc Gaussian check. No training outputs or network used."""
import numpy as np

def bridge(x,f):
    return (6/np.pi)*np.arcsin(np.clip(2*f*np.sin(np.pi*np.clip(x,-1,1)/6),-1,1)/2)

def beta(m,r,t):
    return (.5*t+.75*t*t)/(m-1)+.75*t*t/(m*(r-1))

def ranks(x):
    # Exact permutation ranks, suitable only for this continuous toy model.
    order=x.argsort(axis=1)
    assert np.all(np.diff(np.take_along_axis(x,order,axis=1),axis=1)>0)
    out=np.empty_like(order,dtype=np.int16)
    np.put_along_axis(out,order,np.arange(x.shape[1])[None,:],axis=1)
    return order,out

def score(order,rx,g,y,h,r,signal_noise):
    q,m=y.shape
    cy=y-y.mean(axis=1,keepdims=True)
    v=np.sum(cy*cy,axis=1)/(m-1)
    p=np.sum(cy*g,axis=1)/np.sqrt(np.sum(cy*cy,axis=1)*np.sum(g*g,axis=1))
    floor=(v-h/r)<v/4
    theta=np.clip(p*np.sqrt(v/np.maximum(v-h/r,v/4)),-1,1).mean()
    F=theta/p.mean()
    ry=ranks(y)[1]
    N=1-6*np.square(rx-ry).sum(axis=1).mean()/(m*(m*m-1))
    perm=np.ascontiguousarray(np.take_along_axis(ry,order,axis=1).T)
    inversions=sum(int(np.count_nonzero(perm[j]>perm[j+1:])) for j in range(m-1))
    K=1-4*inversions/(q*m*(m-1))
    U=((m+1)*N-3*K)/(m-2)
    lam=np.nanmedian(h/np.where(abs(v-h/r)<1e-12,np.nan,v-h/r))
    oracle=np.sqrt(1+signal_noise/r)
    return np.array([bridge(U,F),bridge(N,F),bridge(U,F/(1+beta(m,r,lam/r))),
                     bridge(U,oracle),bridge(N,oracle),floor.mean()])

def simulate(n=200):
    rng=np.random.default_rng([19,100,2026])
    q,m,rho,lam=2000,100,0.2,3.43
    true=6/np.pi*np.arcsin(rho/2)
    results=[]
    for _ in range(n):
        y0=rng.normal(size=(q,m))
        x=rho*y0+np.sqrt(1-rho*rho)*rng.normal(size=(q,m))
        order,rx=ranks(x)
        g=x-x.mean(axis=1,keepdims=True)
        # Independent Gaussian group means and within-group residual sums of squares.
        a=rng.normal(size=(q,m))*np.sqrt(lam/5)
        b=rng.normal(size=(q,m))*np.sqrt(lam/15)
        ss1=lam*rng.chisquare(4*m,size=q)
        ss2=lam*rng.chisquare(14*m,size=q)
        h5=ss1/(4*m)
        h20=(ss1+ss2+3.75*np.square(a-b).sum(axis=1))/(19*m)
        results.append([score(order,rx,g,y0+a,h5,5,lam),score(order,rx,g,y0+.25*a+.75*b,h20,20,lam)])
    vals=np.array(results)
    print('population',true, 'order C A H oracle_U oracle_N')
    for r,V in zip([5,20],vals.transpose(1,0,2)):
        E=V[:,:5]-true
        rel=1-np.sqrt(np.mean(E**2,axis=0)/np.mean(E[:,0]**2))
        print(r,'bias',E.mean(axis=0),'RMSE',np.sqrt(np.mean(E**2,axis=0)),'reduction',rel,'floored',V[:,5].mean())
        gain=E[:,[0]]**2-E**2
        print('MSE gains, MCSE',gain.mean(axis=0),gain.std(axis=0,ddof=1)/np.sqrt(n))
        print('oracle skip reduction',1-np.sqrt(np.mean(E[:,4]**2)/np.mean(E[:,3]**2)))
    raw=vals[:,0,:5]-vals[:,1,:5]
    print('paired mean, MCSE',raw.mean(axis=0),raw.std(axis=0,ddof=1)/np.sqrt(n))
    print('relative shift',vals[:,0,:5].mean(0)/vals[:,1,:5].mean(0)-1)
    return vals
if __name__=='__main__':
    simulate()

```
