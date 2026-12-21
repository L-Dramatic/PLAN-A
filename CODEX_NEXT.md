# PLAN-A 第 033 轮 · 500 份不同读出，哪种预算分配更准？

给本地 Codex。只执行本轮，交付后停止。单机 CPU，只读原有两库和 TRAK 缓存。新增训练、归因重算、实验数据下载和付费均为零。禁读 MNIST、201 个留出目标、GPT-2 与其他库。保持原项目与交接方式，不新建仓库，不切换账号。

## 1. 为什么做这一步

[032 报告](https://github.com/L-Dramatic/PLAN-A/blob/e183396ef4ff7480f522fea3dcf6acfa3048b202/reports/032/REPORT.md)在 CIFAR-10 上得到两条相反的建议。预算固定为 500 份训练读出，评价随机抽取的 500 个查询自身的平均 Pearson 分数。独立有放回 W 选 B（100 个子集各 5 份），平衡重复 L 和位置内无放回加有限总体校正 N 都选 A（250 个子集各 2 份）。L-A 相对 W-B 的 RMSE 降幅 9.26% 同时包含换抽法和换配置。保持 N 不变时，A 相对 B 的降幅只有 2.70%。032 的抽样风险各有定义，不能拿一种替代另一种。

**唯一主问题**为 CIFAR-10 / ResNet-9 / TRAK-10 中，固定单元 2、3、4、5 和 k=500，A、B 都用不同的子集、每子集内不同的训练副本，对同一个高预算留出参考评分，哪一个的均方误差更低？两条建议事先固定。只检验其在这套共同评测下的表现，不再选择 k、单元、评分器或其他候选。

这里的“不同”指在单个方案的单次抽样内部不重复，两方案之间刻意配对。沿用单元以减少混杂，用全新抽样流。参考覆盖所有子集，和候选共享子集身份，使用互斥的物理读出。同一有限库的互补抽样有依赖，参考也有噪声。它是一项迁移诊断，不是无限种子的真值，也不是新训练。若 A 胜，只能说 L、N 给出了相同且在此有效的建议，不能区分 L、N，不能说 W 的风险算错了。若 B 胜，反过来同理。QNLI / BERT-base / TRAK-5 是预定对照，032 三方案都选 A，不参与主判。

## 2. 归档与事前锁

先查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md、现存运行与断点。032 实验锚点 `e183396ef4ff7480f522fea3dcf6acfa3048b202`，后续 `39fc0c23dbdacf81e5b26e7861858503dd04449a` 同步脱敏对话。核验旧版后，按锚点 Git 原字节归档旧根任务到 `reports/032/TASK.md`，已有则比对。根 `CODEX_NEXT.md` 放本文件，维护必要链接。保留用户改动、所有旧锁、历史数据和判断。020、024、029 仍为 stop，027、030 仍为证据不足，031、032 保留原判。若本轮已完整交付，只核验，不重跑。

| 032 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `6ee67a0b551ebd49177a347614a17e4dca248030e07d4dfc92fd772286461f4c` |
| `reports/032/repeat.csv` | `cc80e678dc0bf2fe8fbafc86c5c7c305c2291b578910c1c22e27ee8acd1012dc` |
| `reports/032/panels.csv` | `3f6b7a3c162b4cbb0c9f7f21d5b7e8e37ce57aa9cf9ef73ab1f1bb00bee058eb` |
| `reports/032/summary.csv` | `266fcbb8ee4b828fcc4f700d1b705d7b71d8c60a42f1057af179408d6f0c9653` |
| `reports/032/comparison.csv` | `475f013902717d467c8d25d04dae84082f80377695ea5bcc990c3ab0def10765` |
| `reports/032/forecast.json` | `33952e96805a66ad5c1b406e8e7c669096e3eeb154255346f1e50f2769a192a7` |
| `reports/032/checks.json` | `74f32c0233d71a48582a24d9765bd449c99a38be2854a367d09cb8b1d65f4fc7` |
| `tools/predict032.py` | `8647ac261467a8d74027ee5227e62c99c812c46226f4bbb99c9bfec5b459eed1` |
| `tools/freeze032.py` | `ff1c7bedf18843691220f8ed596a5f1b00264bb3273330d14fe761b7035f28f5` |

先在仓库根跑 `python -I -S -B tools/summarize032.py` 和 `python -B -m unittest discover -s tools -p "test_*032.py"`，并复算文末附录。沿用 .venv015、NumPy 2.3.5、float64、BLAS 单线程。依据[上游固定源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)、[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)核验。数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。借鉴上游留出副本的原则，本文采用逐子集独立划分和固定五份预留，区别于作者的整行种子切分。

| 只读缓存 | SHA-256 |
|---|---|
| runs/report015/cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| runs/report016/pool_tda_trak10.npz | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| runs/report023/qnli/pool.npz | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| runs/report023/qnli/pool_tda_trak5.npz | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |

1. 在 tools 下新增本轮独立脚本与测试。先验证旧表、历史锁、文件摘要、索引计划与合成测试。在读取正式数值前写入并回读 `runs/report033` 的事前锁，绑定任务、输入、依赖与执行代码哈希、环境、历史观察、全部分组和比较、计划及判据。报告哪些结果在 032 已知。禁用旧轮会写盘或重新生成历史结果的入口。
2. 逐库核验 nested、bank_stamp、模型、单元、特征数、训练顺序、子集与查询顺序、形状、有限性。Y 的维度依次为 R 个副本、M 个子集、Q 个查询。CIFAR 为 (40,300,2000)，TRAK-10 有 50 单元。QNLI 为 (20,400,2000)，TRAK-5 有 20 单元。只读取指定的四个单元做评分。用 load_pool、load_pool_tda、`predictions_tda(pool,tda,[u])` 逐单元取 X[M,Q] 并比对 tda.g[u]，不得传多个单元集成。
3. 逐库分开执行，缺库或某库验收失败不得阻塞另一合格库。共享代码或计划验收失败则停止相关实测。只复用完全匹配的断点，缺失、冲突、非有限、零核心方差均明确标记，不补抽、不换编号、不缩分母。缺完整 CIFAR 主数据记未完成。仅缺次诊断明确记未测，并限制结论。

## 3. 固定的重抽计划

每库 n=2,048 个 b。mask 为所有物理子集编号的排列，ix 的**行按物理编号**索引。每行独立打乱 R 个副本。所有查询和四个单元共用计划。只生成下列两张计划，摘要已按 NumPy 2.3.5 验证。

~~~python
from hashlib import sha256
import numpy as np

def plans33(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([33,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([33,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()

for R,M in ((40,300),(20,400)):
    for b,mask,ix,digest in plans33(R,M):
        assert np.array_equal(np.sort(mask),np.arange(M))
        assert (np.sort(ix,axis=1)==np.arange(R)).all()
    print(R,M,digest)
~~~

预期输出为

~~~text
40 300 d72e696483af9a3f6f2e0980e8fe6fb5e4d6947e1674389cf2ace16ca794a203
20 400 84124dc3026fb5a162c79b983df219fddee5302a967a677c81ccdae29bcf6d26
~~~

摘要按每个 b、完整子集排列、按物理行排列的前五列依次拼接。剩余副本取集合补集，列内顺序不影响定义。核对每行双射和第一、末次的直接索引。若不符查种子、物理行、permuted、轴和字节序，不改摘要。

| 对象 | 物理子集 j | 取自 ix[j] 的列（从 0 起） | 每次读出数 |
|---|---|---|---|
| A | mask 前 250 个 | 0、1 | 500 |
| B | mask 前 100 个 | 0 到 4 | 500 |
| 留出参考 H | 所有 M 个 | 5 到 R−1 | 10,500 或 6,000 |

单个方案内 500 个 (j,t) 都不同。A 与 B 交集固定 200 个，并集 800 个。参考同 A、B 均零交集。即使某子集未选、或只供 A 使用，也一律留出前五列不进 H。预算为每个候选所用的 500 份。高预算参考、其他对照和整套模拟的读出另记，不计入候选可用信息。每份读出覆盖 Q 个查询，查询个数 k 与读出预算是两个独立概念。

## 4. 候选评分和参考必须分离

对一组 m 个子集，每子集 r 个副本，逐查询沿用 032 的截断 Pearson 公式。令 Z 为各子集 r 个读出的均值，h 为各子集内样本方差（分母 r−1），S=mean(h)。V=Var(Z)、A_x=Var(X)、Bxy=Cov(X,Z) 均按所取的 m 行、分母 m−1 计算。

~~~text
T(c) = clip( Bxy / sqrt( A_x · max(V−cS, V/4) ), −1, 1 )
~~~

若 V 或 A_x 非正、h 异常、输入非有限，记失败。扣噪后 V−cS 非正时仍按公式保留触底结果。计数按 032 定义分别记录触底、非正和截断，不能挑列删除。评分先于参考，候选函数只接收所取 X、所取的 500 份 Y 和必要常数。用同一份观测产生以下两套分数，互不择优。

- 主候选 U 使用 c=1/r，对应把不同训练副本视作对潜在均值的观测，与留出参考的扣噪约定一致。这是被评估的协议，不预设非线性分数无偏。
- 对照候选 F 使用 c=1/r−1/R，沿用 032 N 针对有限库均值的校正。子集抽法已经变化，不等于重跑 N。

所有候选先写入本地并封存，按库每 32 个 b 一块，共 64 块。绑定输入、评分脚本、计划切片、单元、形状、摘要。校验所有候选后，单独构造三个参考。切勿让候选读到任何参考、额外副本、真实误差或旧预报。

| 定名 | 参考计算 | 用途 |
|---|---|---|
| H_b | 每个子集 ix[j,5:] 的 R−5 份，全部 M 行，T(1/(R−5)) | 唯一主参考。随 b 变，与当次候选物理读出互斥 |
| G | 全部 R 份、全部 M 行，T(1/R) | 高预算但含候选，检测参考选择敏感性 |
| τ | 全部 R 份求每行均值，全部 M 行与 X 直接 Pearson，不扣噪 | 032 有限库目标。逐单元均分对照旧表 |

H 可预先对每个子集和查询取固定中心后求和与平方和，减去前五份的相应和，再恢复余下副本均值及样本方差，避免每次读取整个库。该优化只在参考阶段使用。核对数值稳定性，异常改用显式补集中心化直接法并记录。首尾 b 所有单元、全部查询用独立直接索引和两遍中心化双算候选、H、G、τ，最大绝对差限 10⁻¹¹。封存并回读参考后再评测。无需保留所有原始抽取张量或构造 Q×Q 矩阵。

## 5. 唯一主判及次诊断

对于任一候选向量 T 和相应参考 C，令 e=T−C。风险是从 Q 个查询中等概率无放回抽 k 个，对**所抽组自身均分**的期望平方误差。用条件解析式精确求值，不抽查询面板。

~~~text
α = (Q−k)/(k(Q−1))
⟨x,y⟩_k = (1−α) mean(x) mean(y) + α mean(x·y)
z = mean(e)          s = mean(e²)
L(T,C;k) = ⟨e,e⟩_k = (1−α) z² + α s
d_b(C) = mean_u [ L(T_A,C;k) − L(T_B,C;k) ]
Δ(C) = mean_b d_b(C)
MCSE = sd_b(d_b,ddof=1) / sqrt(2048)
~~~

各单元使用对应 X 和参考，分别算损失后等权，禁止先平均有符号误差再平方。风险先在单元与 b 间平均再开根得到 RMSE。各条件的分母只有 2,048 个 b。3MCSE 仅描述固定经验库上的模拟精度。

**主判只看 CIFAR，U 对 H，k=500**。记 I=Δ±3MCSE，点估计、两端和下述决策均用未舍入值。

- 完整合格且 I 上端 < 0，支持 A 在该留出协议下更准，与 L、N 的建议一致。
- 完整合格且 I 下端 > 0，支持 B，与 W 的建议一致，停止“换用 L/N 建议能改善该协议”的主张。
- 区间跨零或触零，证据不足，不选赢家。主数据或关键校验缺失记未完成，优先于任何符号判断。

同时报告 A、B 的 MSE、RMSE、100×(1−RMSE_A/RMSE_B)、d_b 的负正平计数、极值与 b。若分母为零报 NA。同步去掉每个连续 32 次块后以 2,016 重复重算判据，共 64 次。再逐次去一个单元保留全部 b，共 4 次。报告变号、变判次数和范围。以下结果均不能挽救主判，也不能改写 032。

### 三项固定诊断

1. **查询数与任务边界。** 两库均给 U 对 H 在 k=100、500、2,000 的结果，分单元和等权合并。032 中 CIFAR 两端分别支持 A、B。核验留出后是否仍有此差异，以及 QNLI 是否仍支持 A。不要搜索新阈值或扩展其他归因方法。
2. **将参考和扣噪分开。** 两库 k=500 沿用同一计划，按 U/H → U/G → U/τ → F/τ 的顺序报告 Δ 及相邻两项的逐 b 配对变化、3MCSE 区间。第一步换参考副本并改变参考精度，第二步只换全库参考的扣噪，第三步只换候选扣噪。固定候选换 C→C′ 时，逐 b 另算 −2 mean_u ⟨T_A−T_B,C′−C⟩_k，与 d_b(C′)−d_b(C) 核对。参考平方项消失不代表参考噪声与候选独立。F/τ 与 032 的 N/τ 只报方向、量级和设计差别，不跨轮配对。若方向变动，明确标出在哪一步发生，不单独归因于 W 或某一种碰撞。
3. **互补抽样的影响。** 只对 k=500 的 U/H 做错配负对照。对每个 b 令 H_−b=(Σ_j H_j−H_b)/(n−1)，按单元逐查询求均值。用 H_−b 替代 H_b 算 d_b，取均值得 Δ_off。平方参考项抵消，故它等于所有 b≠j 配对的损失差均值。这个等式仅适用于 A−B 差，不能用 H_−b 的单臂 MSE 代表所有错配损失。用下式独立核验，K_b=T_A,b−T_B,b，横线表示按 b 求均值。

~~~text
Δ(H) − Δ_off = −2 mean_u [ Σ_b ⟨K_b−K̄, H_b−H̄⟩_k / (n−1) ]
~~~

错配参考可能与当次读出重叠，不能当作新真值。只报点估计、差值、方向，不把 n(n−1) 或重用均值的 n 行当独立样本求普通标准误。若 Δ_off 或 U/G 与主方向相反或为零，或去块、去单元会改判，首段标明局限，保留主判但暂停更一般的预算建议。即使全部一致也不能声称独立新训练验证成功。

## 6. 验收、公开表与停止

- 小矩阵测试要覆盖物理行与排列行混淆、不同子集抽取、A/B 的交并、H 零交集、修改候选以外的 Y 不影响候选、补集快慢算法、扣噪系数、无噪声、触底与截断、零方差、单元误差互相抵消、配对标准误、等号、缺数据及损坏断点。小 Q 枚举所有非空查询组，验证解析损失与换参考恒等式。小 n 显式枚举不同 b 的错配，复核均值及协方差式。对照共享随机数，确认每项只抽一套候选。
- 保留 `reports/033/REPORT.md`、`summary.csv`、`repeat.csv`、`comparison.csv`、`leave_one.csv`、`checks.json`、旧轮复核输出、必要代码及测试。更新 HANDOFF.md。建议 repeat 每库、每 b、每单元一行，完整共 16,384 行。按 U/H、U/G、U/τ、F/τ 保存每档的 z、s，另存同一单元的 d_off、两项参考切换的内积及中心化配对内积（明确符号、分母），候选与参考均分、触底/非正/截断数。保存结构核验计数，不上传实际编号。明确所有字段、分组、有效分母、失败和 NA。用可往返精度。主表和结论在无缓存时也应可复算。
- 合并与分单元统计、主判、方向诊断、去块和去单元须可用 `python -I -S -B tools/summarize033.py` 从公开表只读复核。无依赖生产评分模块。两次离线导出数据逐字节一致。记录冻结和候选封存、实际时间、算力、文件摘要、命令、上游来源及许可、复算项数和误差。严禁上传原始向量、索引、权重、模型、个人路径、令牌或原始聊天。遵守 AGENTS.md 及既有授权，逐项检查脱敏与暂存，按既有推送授权核验远端，不强推，不覆盖其他工作。
- 报告开头用通俗中文回答共同协议选 A、选 B、证据不足或未完成，差多少，换参考会否变号。区分本轮代理目标和 032 有限库目标。未测实际新训练、完整 Spearman LDS、方法排名、成本节省或可部署自适应算法。只执行 033，不另开任务或增加预算。完成或记录阻塞后停止。

## 附录 · 031 和 032 的事后复核

下列现象在看到旧表后发现。它们用于说明为什么需要共同评测，不能重写既有判据。仅依赖已公开的 CSV，在项目根目录运行。

- 032 两库、两配置、各 128 个固定查询组，N 的 MSE 点估计在 512 项对照中均低于 L。六选一时 CIFAR 的 N-A 赢 124 组，N-B 赢 4 组，QNLI 的 N-A 赢 128 组。组间重叠且共享重抽，不对应 512 个独立验证。
- CIFAR 的 J=Δ_W−Δ_L 为 9.233830×10⁻⁶。用 032 分母 n 的恒等式拆开，单查询项 0.031230、跨查询协方差项 8.623379、跨查询系统偏差乘积项 0.579221，单位 10⁻⁶。协方差占净变化约 93.39%，不能单独认定重复次数为因果机制。
- W-A 中 D 为 250 个位置里两个槽拿到相同副本的位置数，理论均值 6.25。事后看 D≤3 这组。031 单元 0 有 226 次，组内对其余的 MSE 为 94.50 对 34.47。032 四单元有 233 次，96.00 对 33.84，单位 10⁻⁶。032 该组占 11.38%，贡献 A 自身总损失 26.69%。按 D 分组不能用来删样、调整阈值或鼓励故意重复。N 改变了抽法和扣噪系数。033 不再按 D 选样。

~~~python
import csv
import numpy as np
from pathlib import Path

def rows(f):
    with Path(f).open(encoding="utf8",newline="") as fp:
        yield from csv.DictReader(fp)

def risk(x):
    z,s=float(x["z"]),float(x["s"])
    return 1e6*((1-3/1999)*z**2+(3/1999)*s)

for n in (31,32):
    v=np.full((2,1 if n==31 else 4,2048),np.nan)
    D=np.full_like(v,np.nan)
    for x in rows(f"reports/{n:03d}/repeat.csv"):
        if (x["bank"],x["arm"])!=("cifar10","W"): continue
        if n==31 and x["scope"]!="P": continue
        t=("AB".index(x["config"]),0 if n==31 else int(x["unit"])-2,int(x["b"]))
        assert np.isnan(v[t])
        v[t],D[t]=risk(x),int(x["D"])
    assert np.isfinite(v).all() and (D==D[:,:1]).all()
    a,b=v.mean(1)
    rare=D[0,0]<=3
    print(n,rare.sum(),a[rare].mean(),a[~rare].mean(),
          a[rare].sum()/a.sum(),(a<b).sum(),(a-b).mean())

for bank in ("cifar10","qnli"):
    v=np.full((128,3,2),np.nan)
    for x in rows("reports/032/panels.csv"):
        if x["bank"]!=bank: continue
        t=(int(x["h"]),"WLN".index(x["arm"]))
        assert np.isnan(v[t]).all()
        v[t]=float(x["left"]),float(x["right"])
    assert np.isfinite(v).all()
    z=v.reshape(128,6)
    assert ((z==z.min(1)[:,None]).sum(1)==1).all()
    win=z.argmin(1)
    print(bank,(v[:,2]<v[:,1]).sum(0),np.bincount(win,minlength=6),
          np.flatnonzero(win!=4))
    w={}
    for x in rows("reports/032/summary.csv"):
        if (x["bank"],x["unit"],x["k"])!=(bank,"all","500"): continue
        w[x["arm"]+x["config"]]=np.array([float(x[f]) for f in
            ("mean_s","cov","systematic")])*1e6*np.array([1,499,499])/500
    parts=w["WA"]-w["WB"]-w["LA"]+w["LB"]
    print(bank,parts,parts.sum(),parts[1]/parts.sum())
~~~
