# PLAN-A 第 031 轮 · 有限训练库中，重复抽到同一副本会改变预算选择吗？

给本地 Codex。只执行本轮，到判定和交付为止。仅 CPU，使用已有 CIFAR-10 与 QNLI 缓存。新增训练、归因重算、下载和付费均为零。保留 201 个留出目标的隔离，不读 MNIST、GPT-2 或其他库。

## 1. 为什么先查抽样协议

[030 报告](https://github.com/L-Dramatic/PLAN-A/blob/46d4cf61bda869aff975fd9ca2cc9e0178284e5c/reports/030/REPORT.md)在 QNLI 的三对分差上测得 A 比 B 的 RMSE 低 35.67%。一阶预报方向正确，对忽略协方差的 h1 未过门槛，也未确认胜过简式。CIFAR 的两种反转没有迁移。保持原判。下面是 028–030 的事后发现，仅用于选题。

令 D 是一次重抽中，**同一子集位置内副本编号相同的无序槽位对总数**。不统计不同位置之间的相同编号。三份同号贡献 3 对。r=2 时 D 就是旧表 duplicate，r=5 时必须重建。若两份完全相同，该位置的样本方差为零，可能同时影响很多查询的扣噪幅度。

| 轮次 | A 的 D 与 TRAK 有符号均分误差 z 的相关 | 该线性拟合解释的方差 | A 三对分差的合并解释比例 | B 的 D 与 TRAK z 的相关 |
|---|---:|---:|---:|---:|
| 028，CIFAR 单元 0 | −0.83871 | 70.34% | 8.74% | −0.59067 |
| 029，CIFAR 单元 1 | −0.85074 | 72.38% | 9.51% | −0.59014 |
| 030，QNLI 单元 0 | −0.32882 | 10.81% | 0.42% | −0.12897 |

在 A、B 内各减去带截距回归的**中心化拟合项**，保留原均值。028、029 的 TRAK 方差差 A−B 由 +6.476、+7.368 变为 −2.371、−2.107，MSE 差却仍为 +4.072、+5.349，单位均为 10⁻⁶。回归不能确定干预效果。两轮共用同一训练输出库。030 的另一条线索是 TRAK 全查询的 A−B 实测 MSE 差 −6.483，预报 −3.511，其中偏差平方差 −2.578 约占两者差距的 86.72%。因此必须把方差与总误差分开。

**唯一主问题**为在 CIFAR-10 单元 0、TRAK-10、全 2,000 个查询下，保持每个位置内的抽样分布、评分器和预算相同，只减小每次重抽之间 D 的波动，A 与 B 的**方差**优劣是否翻转？同步锁定 MSE、分差、QNLI 和位置内无放回诊断，均不改主判。这里研究有限库中重抽的误差。如果要估计原独立有放回协议的风险，不能用改变依赖结构后的风险直接替代它。

## 2. 归档、输入与隔离

先查 Git、本地改动、远端、AGENTS.md、HANDOFF.md、旧锁及已有运行。实验锚点 `46d4cf61bda869aff975fd9ca2cc9e0178284e5c`，随后 `05c6d8e` 同步对话。按 Git 原字节把 030 根任务归档为 `reports/030/TASK.md`，已有先比对，仅维护必要链接。将本文件作为根 CODEX_NEXT.md。不得覆盖用户改动或修改历史代码、锁、数据、判断。020、024、029 仍为 stop，027、030 仍为证据不足。

| 旧文件 | SHA-256 |
|---|---|
| 030 原 CODEX_NEXT.md | `9ff47f4f640f7f18666b47519c823551a320e284b8adf92a462a5a1ec739b402` |
| reports/030/checks.json | `8e5071d4a41cc37ee08783dbff5cf4380ae48d873a1f2b2b0a6fa60b2103d952` |
| reports/030/forecast.json | `c2bbddc0d02908b4b2827a82f1ce3aee641f5c1bf7144566161e74afbb6ef424` |
| reports/030/repeat.csv | `21688de28a4522a1f59e90df72a79ce95001a7123d4ea81a77f3d7bc01e6ddd5` |
| reports/029/repeat.csv | `7e0f33f30d6d032a6591708f3bd515b8d61849a25b38d96e5f8c1d6d90e6fd5a` |
| reports/028/repeat.csv | `0c3d5987b151d63090ba120afed8cc7a68df001c7f020a205cdfef4a7c4993a4` |
| reports/028/forecast.json | `24d9d72ed48dc24315171dbfbb3eabd90f13e1acf92101523097a4150c84f5a9` |
| tools/freeze028.py | `d40641690b0477e04f50a3f216119bdb7843782420702acc0429225aa3fdf5b5` |
| tools/freeze030.py | `877005a6f83ae9090677aa0b89c3e3c7e400dd0eb19c569b6c5d17d048a51d7b` |
| tools/forecast030.py | `62775ed0d85bf224fae884b1decc0cebc14a1fc484654bda938d754beef7b2a8` |
| tools/predict030.py | `a387acf9bfa78e2ed506426220396d97ab8e11d8b51ab03d594c0f1918042975` |

运行 `python -I -S -B tools/summarize030.py` 和 `python -B -m unittest discover -s tools -p "test_*030.py"`。另写只读程序复核第 1 节。用三轮各自的 freeze 脚本中的 plan 算法，核对旧计划哈希及 duplicate、distinct，再由所有 j<k 的相等指示量重算 D。分差合并解释比例为三对各自的拟合方差之和除以原方差之和。旧统计不参与新评分和调参。

- 沿用 .venv015、NumPy 2.3.5、单线程、[固定源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，[数据版本](https://huggingface.co/datasets/corrected-lds/data/tree/8aabc7644540c272f5c10d88df608de6774a0657)。从已核验的两份 freeze 脚本的 FILES 取路径和哈希，各 4 份原料。只读，禁止调用会写旧目录的 load、fetch 或 run。逐份验证文件、上游清单和数据卡，沿用各轮的匹配检查。使用 load_pool、load_pool_tda、predictions_tda(pool,tda,[0])，核对 tda.g[0]、nested、bank_stamp、训练与查询顺序、子集摘要、float64 和有限性。
- CIFAR-10 / ResNet-9，Y[R,M,Q]=[40,300,2000]，S=SOURCE L3、E=EK-FAC、P=TRAK-10。QNLI / BERT-base，[20,400,2000]，E=EK-FAC、Tn=TracIn、P=TRAK-5。均用第 0 单元，X 各 [M,Q]。029 单元 1 仅用公开表。缺库或方法记录未完成，继续可做的部分，不替换方法，不改配额。
- 新增 tools/*031.py。通过小矩阵验收后，在加载正式数组前，于 runs/report031 封存并回读任务、源码、依赖、输入、环境、抽样计划摘要、判据及既有观察。明确记录已看过历史重抽和本任务的计划摘要，未看新流评分。先用全库计算真值和下文预报，回读封存后才开始新重抽。评分模块只用当前观测、r 和预先指定的扣噪系数，不读取真值、预报、D 或旧回归。预测分块封存并回读完整后再评测。每 32 个 b 一块，绑定两次封存、实现、文件、单元、维度与索引切片。仅复用完整匹配的断点。

## 3. 区分改变重复次数的波动与取消重复

每库 2,048 个新 b。A 为 m=250、r=2，B 为 m=100、r=5。每档每次 500 份带重数的读出，每份覆盖全部查询。子集位置始终独立有放回，A、B 共用前 100 个位置。不同位置即使抽中同一子集也重新取副本。方法和查询共用抽样。三个方案共用子集和每位置的有序不同编号列表。A、B 共用随机数配对，副本未强制保持旧轮的前缀嵌套，按新计划比较，不能按 b 与历史轮拼接。

| 方案 | 位置内如何选副本 | 扣噪系数 c |
|---|---|---:|
| W | 独立均匀有放回，与 028、030 的单配置分布相同 | 1/r |
| L | 平衡各位置的重复模式，单位置的有序 r 元组仍均匀有放回 | 1/r |
| N | 每个位置独立取 r 个不同编号，位置内无放回 | 1/r−1/R |
| N0 | 完全复用 N 的观测统计量，只换扣噪系数 | 1/r |

N 的修正来自有限库内简单随机无放回均值的方差，位置内样本方差分母 r−1，E[h]=(R/(R−1)) Var_t(Y)。给定子集，Var(均值)=(1/r−1/R) E[h]。N0 用来显示继续原样扣噪会怎样。W 对 L 是主比较。N 同时改变位置内分布与校正，不能靠 W 对 N 单独断定原因。N 无法保证不同位置不重复同一物理读出。上游[图 1 的预算脚本](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L101-L106)的子集也无放回、所有子集共用一组种子编号，且使用另一目标和评分。这里不声称复现该协议。

### 固定计划生成器

模式按编号首次出现的顺序编码。举例 `[8,3,8,1,3]` 对应 `[0,1,0,2,1]`。含 d 个不同编号的模式有 (R)₍d₎ 个有序赋值。按同号对数、模式字典序排序。W 采独立均匀整数。L 在等距网格上共用一个随机平移，再按独立于物理编号和子集的均匀随机秩分配到位置。每个位置的整数边际仍精确均匀。两档均实施平衡，不给 A 单独优待。只在内存或本地受限目录保留索引。

```python
import itertools, math, hashlib
import numpy as np

def table(R,r):
    items=[]
    for t in itertools.product(range(r),repeat=r):
        if t[0] or any(t[j]>max(t[:j])+1 for j in range(1,r)):
            continue
        d=sum(t[i]==t[j] for i in range(r) for j in range(i))
        items.append((d,t,math.perm(R,max(t)+1)))
    d,p,w=zip(*sorted(items))
    K=R**5
    edges=np.cumsum(np.array(w,dtype=np.int64)*(K//R**r))
    assert edges[-1]==K
    return np.array(d),np.array(p),edges

def plans(R,M):
    tables=[table(R,r) for r in (2,5)]
    K=R**5
    digest=hashlib.sha256()
    for b in range(2048):
        def rng(j): return np.random.default_rng([31,R,b,j])
        a=rng(0).integers(M,size=250,dtype=np.int64)
        labels=rng(1).permuted(np.tile(np.arange(R,dtype=np.int64),(250,1)),axis=1)[:,:5]
        u=rng(2).integers(K,size=250,dtype=np.int64)
        tie=rng(3).permutation(250)
        shift=rng(4).integers(K,size=2,dtype=np.int64)
        row=[np.array([b]),a]
        block=[]
        for c,(m,r) in enumerate([(250,2),(100,5)]):
            d,p,edges=tables[c]
            ix=np.lexsort((tie[:m],u[:m]))
            v=np.empty(m,dtype=np.int64)
            v[ix]=(np.arange(m,dtype=np.int64)*K+shift[c])//m
            L=labels[:m,:r]
            def indices(z):
                pattern=p[np.searchsorted(edges,z,side='right')]
                return np.take_along_axis(L,pattern,axis=1)
            arms=(indices(u[:m]),indices(v),L)
            row.extend(t.ravel(order='C') for t in arms)
            block.append(arms)
        record=np.concatenate(row).astype('<i8')
        assert record.size==3251
        digest.update(record.tobytes())
        yield a,block,digest.hexdigest()
```

每库完整走完 plans，核对最后一个摘要，禁止以本机新算值覆盖。Windows 也显式使用 64 位整数。遇不符先检查 NumPy 版本、字节序、permuted 与 permutation 的差异、搜索边界和模式排序，保留失败记录。

| R、M | 总计划 SHA-256 |
|---|---|
| 40、300 | `ea3492d3cea7a31e870bae5086655ee5a86769b0fc7ea397cc40687db370229f` |
| 20、400 | `8cd1a7da258e64fb844f456f1c9288b0b79b5f77864fee85d9c00b9ef373fad0` |

W 的 D 均值为 m·r(r−1)/(2R)，方差为均值乘 (1−1/R)，共享一槽的两对相等指示量也两两不相关。L 的 D 只由 shift 决定。取升序去重断点 {0,K}∪{m·edge mod K}。每段 [lo,hi) 以 lo 代入 shift，求所有网格点模式的同号对数总和，再按 (hi−lo)/K 加权求总体矩，不用实际重抽估计理论方差。

| 库 | 档 | W 与 L 的 E[D] | Var_W(D) | Var_L(D) |
|---|---|---:|---:|---:|
| CIFAR | A | 6.25 | 6.09375 | 0.1875 |
| CIFAR | B | 25 | 24.375 | 1.36171875 |
| QNLI | A | 12.5 | 11.875 | 0.25 |
| QNLI | B | 50 | 47.5 | 2.5 |

## 4. 先预报哪些方差会变

目标始终是经验库上的均分。μ=E_t Y，每个子集上用全部 R 个副本，τ_i(q)=Pearson_s(X_i,μ)，目标为 mean_q τ_i。不得对 μ 再扣噪。按 030 的总体分母计算每列标准化后的 x_i、d，以及 ε=(Y−μ)/sd_s μ、ν=E_t ε²。与 028、030 各自的均分真值、全查询 C0,C1,C2 和 W 的两档 L 值逐项比对，绝对差 ≤10⁻¹¹。028 的 G 在 forecast 字段。每个库单独计算，方法对必须在同一位置先取差。

对单方法取 x=x_i、τ=τ_i、a=a_i。对方法对取三者各自的差，其中 a_i=x_i d−τ_i(x_i²+d²)/2。先按 q 平均得到 A_s=mean_q a、l_st=mean_q[(x−τd) ε_t] 和 w_stu=−mean_q(τ ε_t ε_u)/2。C0=E A_s²，C1=E l_st²，C2=2E w_stu²。t,u 独立均匀含同号。按 t=u 和 t≠u 分开报告对 C2 的**带概率权重**贡献。下面只预报 k=Q 的方差，W、L 用下式，N 与 N0 只测量。

~~~text
η = mean_{s,q} τ_q ν_sq
β_r = −R η / [(R−1) m r(r−1)]
V_W^lin(r) = [r C0 + C1 + C2/(r−1)] / 500
V_L^lin(r) = V_W^lin(r) − β_r² [Var_W(D) − Var_L(D)]
C2_count = η² / [2(R−1)]
~~~

推导必须写入报告。线性误差 Z 是跨位置平均的 A_s 加槽位均值 l 加无序槽位对均值 w。给定重复模式后，对子集和不同物理编号积分，前两项期望均为零。w 在两槽同号时均值为 −η/2，异号时为 η/[2(R−1)]。故 E[Z|全部模式]=β_r(D−E D)。给定模式后各位置独立。W 与 L 的每个位置模式边际相同，故全方差公式中的期望条件方差相同，只有条件均值的方差变化。这对该线性误差成立。真实 T 的偏差、触底与高阶项可以破坏近似。C2_count 对应 W 下的 β_r² Var_W(D)·500(r−1)，它与对角线贡献是两个不同统计量，不能相加。验证 0≤C2_count≤C2。

每个方法、三对、合并 G 报上式与比例、W 和 L 的 A−B 方差差、二者差值。G 的各项由三对**分别求平方后平均**，不得对 β 的均值平方。额外对照为只看单个位置分布的预测，认为 W→L 的方差变化为零。预报在评分前固定。无需用任何新旧 z 拟合。理论输入需要全库，抽样器本身只用 R、M、m、r、随机数。

## 5. 实测与判定

逐位置取副本均值 Z 和样本方差 h，H=mean h。A_x、V、Bxy 为所取 X 与 Z 的样本方差和协方差，分母 m−1。逐列

~~~text
T = clip(Bxy / sqrt(A_x · max(V−cH,V/4)), −1, 1)
e = T_i−τ_i 或 (T_i−τ_i)−(T_j−τ_j)
z = mean_q e       s = mean_q e²
~~~

首尾 b 逐列独立核对，N 与 N0 必须复用观测。记录触底、扣噪后非正、截断、重复位置、副本重数、D 与不同子集数。任何非有限、核心方差为零、缺 b 或锁不匹配，受影响项记未完成，不重抽、不删行。分差三对先各自算 z、s。G 是三对风险平均，不给 G 虚构一个有符号 z。

**主判仅 CIFAR 单元 0、P、k=2,000。** 对每个配置取 2,048 个 z 的方差 V（分母 2,048）。记 Δ_W=V_W(A)−V_W(B)，Δ_L 同理。报告 Δ_W、Δ_L、J=Δ_W−Δ_L 及相应线性预报。同步删一 b 的 jackknife，SE=√(n−1)·std₀(所有删一估计)，n=2,048，std₀ 使用总体分母。每次重算均值与方差，不能把偏差当已知。区间用点估计 ±3SE，仅表征条件于本库的模拟精度。

1. Δ_W 下端 >0 且 Δ_L 上端 <0，保留“控制重复模式后，TRAK 方差优劣翻转”。
2. Δ_W 上端 <0 或 Δ_L 下端 >0，停止这项定向翻转主张。
3. 其他完整情形含等号记证据不足，缺主数据优先未完成。J 不再充当一份独立证据。同步删连续 32 个 b 做 64 次整套复核，每次 n=2,016。不得追加重复。
4. 对 J 的预报是否胜过零单列。报告 (Ĵ−J)²−J²，其中 Ĵ 为冻结预报，J 为实测，用同一删一法。上端 <0 才支持该定量优势，不用它挽救主判。实际 W 的 z 对 D 的回归斜率也与 β_r 比对，保留不符。

**最重要的次结果是实际 MSE。** 所有库和方案，分别报告各单方法、各方法对及 G 的全查询 MSE=mean_b z²、方差、偏差平方、RMSE。偏差与方差分母一致。对每种方案报 A−B MSE 和方差、两档 W−L、N−W、N0−N 及其同步删一 SE，G 一律按同 b 三对等权合并。MSE 差上端 <0 表示 A 更准，下端 >0 表示 B 更准，其他不确定。明确回答以下问题。

- 在两库内，W、L、N 的 TRAK 总误差分别偏向哪档？若只有方差翻转，标题里直接写“仅方差翻转”，说明剩余偏差平方有多大。不能声称推荐配置随之改变。若 W 的方向不复现，一并报告。
- 比较 G 与 P 时，重复模式的影响是否同样大？N 与 N0 有多大区别？如 QNLI 结果或分差与 CIFAR 不同，分开解释，不合并库。
- 另报两档 P、G 在 k=100 的条件期望 MSE，使用 (1−α)z²+αs，α=(Q−100)/[100(Q−1)]。评价所抽查询自身的均分。列 G(2000)、P(2000)、P(100) 三个方向，检验两种旧反转是否保留。仅对 W、L 的 P 全查询做主判所述完整去块，其他次项不改变原判。

## 6. 验收、公开交付和停止

- 小矩阵至少覆盖 r=2、5 的模式计数 2、52，所有整数权重和、排序边界、随机秩的同值处理、N 不重复、L 的 D 精确矩、W 的同号概率、位置边际相等、物理编号均匀。用可穷举的小 R、m、r=2，枚举随机平移、位置顺序及编号，独立验证条件均值与两套线性方差。另用 r=5 小库按模式枚举检验，不能只用生成器自证。核对 r=R 时 N 的 c=0、无放回均值方差的有限总体公式、异方差、同方法零分差、正负相关、截断与触底、缺项、等号、断点损坏、评分隔离、删一快算与暴力重算。
- 完整预算为 2 库 × 2 配置 × 3 套抽样 × 2,048 次，N0 不另抽。可按库、块流式处理。只需封存预测及必要元数据，不保存逐抽观测副本数据。记录 CPU 时间和内存口径。只用已存在缓存，未测、失败和反例全部保留。
- 交付 `reports/031/REPORT.md`、`forecast.json`、`summary.csv`、`repeat.csv`、`comparison.csv`、`leave_one.csv`、`checks.json`、旧数据诊断、代码测试、标准库只读复算入口、HANDOFF.md。完整 repeat 为 2 库 × 2 档 × 4 方案 × 6 对象 × 2,048 = 196,608 行。每行含 bank、config、arm、scope、b、m、r、R、c、score、target、z、s、D、duplicate、distinct、触底、非正、截断等。分差 s 必须来自同查询误差差值平方。可按库拆表。输出精度须可往返，保留极值和正负平。不得把三对、两档或各方案充作独立重抽。
- 公开数据应能复核主次差、预测、方差和偏差平方、重抽斜率和同步去块。双导出逐字节比对，绑定哈希。只发布脱敏汇总和必要代码，遵守上游许可和 AGENTS.md。具体抽样序列、逐查询数组、原始数据和聊天、私有路径、密钥留在本机。仅按既有授权提交推送，逐项审查并核验远端，不强推。
- 报告先回答方差、实际 MSE、无放回敏感性和预报误差。结论只适用于本轮条件经验库与平均 Pearson。未测真实新训练、无限种子总体、完整 Spearman LDS、排行榜、节省训练成本或大模型。平衡方案改变不同位置的依赖结构，即使方差降低，也不能声称它无偏估计了 W 协议的风险。完成或记录阻塞后停止，不启动 032。
