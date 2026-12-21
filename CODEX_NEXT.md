# PLAN-A 第 035 轮 · 校准后的 400 份读出，能否超过原来的 500 份？

给本地 Codex。只执行 035。沿用原仓库与交接流程，使用现有 CIFAR-10、QNLI 缓存和 CPU，新增训练、归因重算、数据下载、付费均为零。不读取 MNIST、201 个留出目标、GPT-2 或其他库。

## 1. 研究问题

[034 正式报告](https://github.com/L-Dramatic/PLAN-A/blob/87264598a520a11b1e50f6b2865bd0ebcc839752/reports/034/REPORT.md) 已确认，在 CIFAR-10 / ResNet-9 / TRAK-10、全部 2,000 个查询的均分上，250×2 的校准 C 相对原 U 降低 RMSE 39.9469%，相对 100×5 的原 U 降低 31.1728%。SOURCE 和 EK-FAC 同档分别改善 12.7777%、8.9649%。QNLI 触底比例为 0，C 保持 U。原判成立。

**本轮唯一主问题**是 CIFAR-10 / ResNet-9 / TRAK-10，k=2,000，固定新单元 10、11、12、13 和新流，同一互斥参考 H 下，200×2 的 C（400 份不同读出）是否比 100×5 的 U（500 份）更准？

B500 是 033、034 预先比较的两个原始配置中全查询胜出的那个。400 是本次事前选择的整数预算，相对 500 减少 20%。新流不以观察结果筛选基线。补齐 3、4 副本的中间分配，检验更强的预算结论。区分三个问题，分别判定。

1. 400 份 C 相对 500 份原 B 如何？这是主判。
2. 它能否超过此次预设的全部四种约 500 份原评分方案？这决定能否把结论推广到整个所测网格。
3. 收益来自换配置还是校准？连续使用触底比例和简单阈值规则相比有多少增量？这是方法解释。

模型、任务或其他基线上的次结果不改写主判。比较的是既有训练输出中每个候选实际可用的不同读出数。不要把这种预算差直接换算成实际训练墙钟、GPU 小时或真实费用降幅。

## 2. 已知结果与预期

034 后的独立回放发现，CIFAR 的 250×2 上，P、S、E 的相对偏差 E[t−h]/E[t] 分别为 +0.993%、+0.918%、+0.937%，校准后为 −0.054%、−0.129%、−0.109%。同一档三种归因方法的事后最优 η 为 0.09553、0.09035、0.09390。系数 0.10 已获得这类线性校准在该档最大可降 MSE 的 98.86%–99.78%。100×5 的 η* 则约 4.32–4.71，分母 E[(ft)²] 极小，不把它用作候选系数。

034 的 CIFAR A 每次 f 都高于 5%，B 每次均低于 5%，QNLI 为零。Step 与固定缩小 1% 在 A 上完全相同，已解释主条件 99.46% 的 MSE 改善。平均 f 在 A 与 B 之间相差约 154 倍，相对偏差只相差约两倍。**同一配置下的共同偏差值得研究，f 跨配置能否决定最佳缩放强度仍未解决。** 所以本轮既要保留简单对照，也要观察中间副本数。不要调 η、调阈值或补跑新预算。

另按三种方法间的三对差值事后复算，A 的合并分差 RMSE 由 0.003715128 降至 0.003560994，降低 4.14884%。同档共享正缩放系数，所以方法排序不变。这里研究的是差了多少。文末程序用于复核，不在 035 上重新选择方法配对。

## 3. 历史、输入与冻结

先查 Git、分支、远端、AGENTS.md、HANDOFF.md、现有任务、断点和用户修改。034 实验锚点 `87264598a520a11b1e50f6b2865bd0ebcc839752`，随后 `f7da105246a468d5269ecb0d760db021eadd7332` 同步脱敏对话。按锚点原字节归档原根任务至 `reports/034/TASK.md`，已有则比对。本文件作为新的 `CODEX_NEXT.md`，仅维护必要链接。不覆盖旧锁、数据、结论和无关工作。若 035 已完整交付，只核验不重复计算。

| 034 锚点文件 | SHA-256 |
|---|---|
| `CODEX_NEXT.md` | `47b5c6a6fec5bfc35156f0aae62417fd6b0767b2fbd7ef8740dad6522c407ce1` |
| `reports/034/checks.json` | `41be9ff3caad86aaac4ef62dfc05692747274f095eaec6b8c9b384b8e8793f7c` |
| `reports/034/repeat.csv` | `25f51682c3083103fbad4133a0104afc8ab5cd232e80e1bfb20d9073d3aba8b0` |
| `reports/034/summary.csv` | `89573c2d86cc116901f709e30372be5151cc3943503517f35279df9da2e57377` |
| `reports/034/mechanism.csv` | `94786954acedd8fe1f2a27d571f77e54dfd1f337820936d3d6751d7b2d33b140` |
| `tools/freeze034.py` | `a035fbae800da793f76d978f10135214b04b1368a148dc0751c55d3b2bca9a7c` |
| `tools/predict034.py` | `f9f14cc3fd91f0b6623dd6e92c13abc18ae878f0c8e6fca2c24b78316539569b` |
| `tools/score034.py` | `48d74b8c4e2ce36606da0c3dc66ed4c9ccb986b1012917c9dc7df916f6b2e6ef` |
| `tools/reference034.py` | `91e38977b1f0eb4fb68e9b98e40628cd42fba914e28f0feb9e6bb186b3c91092` |
| `tools/metrics034.py` | `512d9b3d990f59f414c8911ed31cd7e08b95113376c4d7e7435c909d31534406` |

先执行 `python -I -S -B tools/summarize034.py`、`python -B -m unittest discover -s tools -p "test_*034.py"`，再跑文末历史诊断。沿用 .venv015、NumPy 2.3.5、float64、单线程 BLAS，核对[作者源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)、[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)。数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。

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

- 依 034 校验 nested、bank_stamp、方法、成员、维度、训练和查询顺序、子集摘要、有限性。CIFAR 为 Y[40,300,2000] 与 P=TRAK-10、S=SOURCE L3、E=EK-FAC，分别有 50、30、30 单元。QNLI 为 Y[20,400,2000] 与 P=TRAK-5、E=EK-FAC、Tn=TracIn，均有 20 单元。每个方法分别用 `predictions_tda(pool,tda,[u])` 取 u=10,11,12,13，核对等于 g[u]。绝不把四单元集成。查历史单独使用情况，已知同一训练库曾被使用。
- 新建 tools/*035.py 和 runs/report035。小矩阵与计划检查完成后、正式数值载入前写入并回读事前锁。绑定任务、明确主判与次诊断、旧观察、执行代码及依赖、输入、环境和计划。仅复用完全匹配断点。缺某库某方法则记录原因，独立处理其他合格方法，保留有效主实验。不要启动下载或写旧目录的入口。
- 沿用 034 的候选与参考分离。候选函数只接收该配置抽出的 X、Y 与固定常数，先按块封存全部候选，核验摘要后另行构造 H，再封存并回读后评测。每 32 个 b 为一块，每库 64 块。按配置分块流式计算，可共享同库的抽样索引。bind 包含库、配置、方法、单元、输入、代码、计划切片、形状、封存与数据摘要。不得用 H、额外读出或其他配置的信息改候选。若存储有限，按库完成各阶段再处理另一库，保留可复核记录。

## 4. 五个配置，一套配对设计

每库 2,048 次，所有方法、查询、单元、配置共用同一计划。序列由 034 更换前缀得到，以下已用 NumPy 2.3.5 验算。

~~~python
from hashlib import sha256
import numpy as np

def plans35(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([35,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([35,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()

for R,M in ((40,300),(20,400)):
    for b,mask,ix,digest in plans35(R,M):
        assert np.array_equal(np.sort(mask),np.arange(M))
        assert (np.sort(ix,axis=1)==np.arange(R)).all()
    print(R,M,digest)
~~~

预期输出

~~~text
40 300 b96ed58cd792a90971dd50d1013ceb8690e3f2f52b9ad2ac12dbb1982b08227f
20 400 a006ed04171339303c9949a5c5f7b786df1fe7a625aaa517f9b9257b512e2d56
~~~

| 配置 | m 个物理子集 | r 个不同副本 | 单次预算 | 目的 |
|---|---:|---:|---:|---|
| A400 | 200 | 2 | 400 | 预设低预算候选 |
| A500 | 250 | 2 | 500 | 同一 r 的预算对照 |
| M3 | 166 | 3 | 498 | 接近 500 且不超预算 |
| M4 | 125 | 4 | 500 | 中间副本数 |
| B500 | 100 | 5 | 500 | 预设主基线 |

取 mask 前 m 行，对每个物理行 j 使用 ix[j,:r]。每档内部的 (j,t) 不能重复。两档交集应为 min(m₁,m₂)×min(r₁,r₂)。A400 是 A500 的真子集。五档并集恰好 891 份，即 500+166+125+100。每个候选只用本档规定的份数。034 的 CONFIG、shape、两档硬编码检查需在本轮新脚本中统一替换，不能直接调用旧写入入口。

H 仍使用全部 M 行的 ix[j,5:]，未选的行也排除前五份。CIFAR 用 10,500 份，QNLI 用 6,000 份。与当次全部候选零物理读出交集。参考与候选仍共享子集身份，同库互补抽样存在依赖。H 是统一的高预算代理参考。首尾 b 显式补集与中心化快路径独立比对。

## 5. 固定评分与精确损失

沿用 034。每列 Z 为各物理行的副本均值，S 为各行样本方差的平均（行内分母 r−1），V=Var(Z)、Aₓ=Var(X)、Bxy=Cov(X,Z) 用分母 m−1。计算

~~~text
D = V − S/r
F = 1{D < V/4}
U = clip(Bxy / sqrt(Aₓ max(D,V/4)), −1, 1)
~~~

V 与 Aₓ 必须为正，数据有限。D 非正时保留触底值，不删列。H 的评分公式与 U 相同，用全部子集和 r=R−5 份参考副本。K19 仅把候选的 V/4 换成 V/1.9²。触底按严格小于，最终裁剪另计。分母保护、相关裁剪与均分缩放分别记录。

对所评查询组，t、h、f 分别为组内 U、H、F 的平均，f 为 0 到 1 的比例。全部配置均执行下列规则，不能给不同配置单独调系数。

| 规则 | 均分 |
|---|---|
| U | t |
| C | (1−0.10 f)t |
| P99 | 0.99 t |
| Step | f≥0.05 时取 P99，否则取 U。只做 k=2,000 |
| K19 | 收紧倍率上限后的组均分 |

每次按同组 h 评估。主尺度为全部 2,000 个查询。次尺度为均匀无放回取 500 个查询自身的均分，用 034 的二至四阶矩精确积分。k=500 时，e=U−H 为逐查询误差，M 表示同组若干均值之积的期望，C 的损失为 M(e,e)−0.2M(e,F,U)+0.01M(F,U,F,U)。f 必须来自所取查询。不要使用全部查询的触底比例替代。组内乘积必须保留相关性。其余三个规则照 034。主判不依赖次尺度。

## 6. 如何判定结果

所有比较都在相同 b、方法、单元和参考上配对。各单元先平方求损失，同方法内四个单元等权平均，再跨 b 平均。最后开根得 RMSE。左减右的逐 b 损失差 d，负数有利左。Δ=mean(d)，MCSE=sd(d,ddof=1)/√n。报告 Δ±3MCSE、100×(1−RMSE左/RMSE右)、负正平计数、极值与 b，分母为零记 NA。n 为 2,048，区间衡量给定经验库下的模拟精度。

**唯一主判，CIFAR-10 / TRAK-10 / k=2,000，C(A400) 减 U(B500)。** 关键验收不成立或主数据缺失记未完成。其余用未舍入值判断。

- 上端 <0，确认相对原 B，在少用 100 份训练读出的情况下均分更准。
- 下端 >0，确认本次减到 400 份后误差更大。034 在 500 份的成果仍成立。
- 跨零或触零，比较尚不能区分。不能凭“差异不显著”声称持平或节约成功。

同步去掉每个连续 32 次块和每个单元，分别按 2,016 次或其余三个单元重算，给出变号、变判次数和范围。作为稳定性描述。以下问题依次报告，不追加主判门槛。

### 6.1 预算优势能说到哪一步

1. 同时列出 C(A400) 对 U(A500)、U(M3)、U(M4)、U(B500) 四个各自的配对区间。四个上端均小于零才说“优于本次比较的全部四种 498 到 500 份原评分配置”。否则逐一说明赢、输或未分清的对象。M3 是 498 份，比它少用 98 份，不能把这项说成恰好 20%。不能按每个 b 分别挑选当次最优基线。
2. 同时报 C(A400) 对 C(A500) 以及各个高预算档的 C，说明校准双方后差距。若主判通过而高预算 C 更强，结论为对原评分更省读出，保留继续投入预算带来的改善。报告高预算各档简单规则的绝对 RMSE，避免只挑弱对照。
3. 对每个 b 精确拆开主差，记 L 为本次四单元平均平方损失。核验下列恒等式，分别给三项的配对均值和区间。

~~~text
L[C(A400)] − L[U(B500)]
  = (L[C(A400)] − L[U(A400)])    校准作用
  + (L[U(A400)] − L[U(A500)])    减少子集数
  + (L[U(A500)] − L[U(B500)])    相同读出数下改配置
~~~

若原 A400 已经胜 B500，如实说明原配置也可取胜。若原 A400 明确落后、校准后反超，单列这个现象。这里只对 MSE 加减，不能拆 RMSE 百分比。

### 6.2 校准什么时候奏效

- 各档 C 对 U、P99、K19 和可用的 Step，分别报配对比较。给 C(A400) 与 Step(A400) 各自对 U(B500) 的差。若便宜的简单方案也通过，则是有用的同类发现。区分“适当缩分有效”和“按当次触底比例缩分有额外价值”。
- 全查询逐档给每个 b 唯一的 f，再算平均、标准差、5/50/95 分位数和 Step 触发率。不要把方法或单元重复计入 f 的分位数。按单元算偏差平方和方差后等权，按方法给平均误差、相对偏差 E[t−h]/E[t] 及校准后的 E[C−h]/E[t]。分母为零记 NA。
- 设 e=t−h、g=ft。复核 Δ(C−U)=−0.20E[eg]+0.01E[g²]。先固定全表再给描述性 η*=E[eg]/E[g²]。E[g²]=0 记 NA。η*>0 时给 1−(0.10/η*−1)²，表示已取得的改善占该线性族最大 MSE 改善的比例。可为负，不截断。描述处于同一配置时三种方法的相对偏差是否接近，换 r、m 时触底比例与相对偏差如何变化。不要以该比率代替绝对误差。
- 分方法报告所有配置。QNLI 若 f 全为零则 C 与 U 应逐项相同，属于正常行为。若 C 对 P99 在 QNLI 表现好但等于 U，写明避免了无条件缩分的损失。在全查询各档继续给当次、其余 b 错配、固定平均 f 的点估计，按 034 公式，不增加统计分母。

### 6.3 方法间分差的迁移

仅用已保存的全查询均分。在同一库和配置中，任取两种方法 i、j，四个单元对四个单元全组合，共 16 对。每个 b 内计算

~~~text
mean_{u,v} ( [ (score_i,u − score_j,v) − (h_i,u − h_j,v) ]² )
~~~

上式表示逐对平方后取平均。对三种方法的三对再等权合并，最后按 b 比较。不得把 16 个组合、三对或四个单元当成额外重复。报每对和合并的 C 对 U、C 对 P99。优先看 CIFAR A500 的旧发现是否复现，A400 能否延续。核验同档同一 b 的 C 与 U 乘同一个正因子，分差的符号不变。不能把分差 RMSE 的改善写成方法排名收益。某方法缺失时保留可算的单对，完整合并记缺。

## 7. 工程验收、导出和停止

- 合成验收覆盖 034 的评分、边界、组内触底、枚举小 Q、候选和参考隔离、断点损坏和缺失判断。添加五档各自预算、两两交集、并集、物理行索引、r=3 和 r=4 行内方差、M3=498、三项拆解、16 对先平方及最终统计分母。构造原分数为负、恒等和触底为零的案例。首尾 b 所有列显式直接法验算 U、K19、F 和 H，分数最大差 ≤10⁻¹¹，触底等计数完全一致。H 不进入候选，修改候选以外的读出不影响该档评分。
- `reports/035` 下交付 REPORT.md、summary.csv、comparison.csv、leave_one.csv、mechanism.csv、gaps.csv、checks.json、旧轮复核、逐重复表、必要脚本与测试。逐重复表建议按库和配置拆为 10 个文件，每个 24,576 行，完整合计 245,760 行。统一 bank、attr、config、m、r、reads、unit、b、t、h、floor_count、nonpos、clip、k19、k_floor、k_clip、h_floor、h_nonpos、h_clip、m2、m3、m4、P99、K19，沿用 034 列口径。H 在配置间一致。文件可按键还原任务，给出清单和哈希。不要发布查询向量或实际索引。
- 公开量保留可往返精度。独立标准库入口 `python -I -S -B tools/summarize035.py` 从逐重复表重建主判、去块去单元、预算拆解、强对照、机制与分差。两次离线重建公开数据逐字节一致。记录冻结、封存、最大误差、有效分母、缺失、失败及各阶段时间和资源。缺次诊断如实标明，不因其缺失重训、补抽或推翻有效主结果。
- 报告首段先回答 400 对原 B、对其余三档、校准本身贡献以及 Step 的结论，给出数值和适用条件。原论文相关范围为 corrected Pearson 均分，不扩展到完整 Spearman LDS。遵守 AGENTS.md、既有授权和数据卡 CC BY-SA 4.0，更新 HANDOFF.md。逐项审查公开材料，私有路径、原始聊天、令牌、索引、权重、原始训练读出与逐例缓存留在本机。依已有授权提交推送并核验远端，不强推或覆盖其他工作。只执行 035，交付或记录阻塞后停止。

## 附录 · 034 的事后回放

从仓库根目录运行。输出各档相对偏差、校准后相对偏差、描述性 η*、改善比例。各分差行最后两个数为配对 Δ 和 3MCSE，单位 10⁻⁶。合并行的三个 RMSE 依次为 U、C、P99。只复核历史，不能用来更改 035 的参数或判据。

~~~python
import csv
from pathlib import Path
import numpy as np
rows={}
with Path("reports/034/repeat.csv").open(encoding="utf8",newline="") as fp:
    for x in csv.DictReader(fp):
        if x["bank"]!="cifar10": continue
        key=x["config"],x["attr"]
        buf=rows.setdefault(key,{})
        cell=int(x["unit"]),int(x["b"])
        assert cell not in buf
        buf[cell]=[float(x[k]) for k in ("t","h","floor_count")]
def ci(x):
    return 1e6*np.array([x.mean(),3*x.std(ddof=1)/np.sqrt(x.size)])
for c in ("A","B"):
    terms={}
    for a in ("P","S","E"):
        buf=rows[c,a]
        assert len(buf)==8192
        t,h,count=np.array([[buf[u,b] for b in range(2048)] for u in range(6,10)]).transpose(2,0,1)
        f=count/2000
        e=t-h
        g=f*t
        best=np.mean(e*g)/np.mean(g*g)
        assert (f==f[:1]).all()
        terms[a]=t,e,f[0]
        print(c,a,"relative %, before / after, eta*, gain fraction",
              100*e.mean()/t.mean(),100*(e-.1*g).mean()/t.mean(),
              best,1-(.1/best-1)**2)
    allpairs=[]
    for a,b in [("P","S"),("P","E"),("S","E")]:
        t1,e1,f=terms[a]
        t2,e2,f2=terms[b]
        assert np.array_equal(f,f2)
        t=t1[:,None,:]-t2[None,:,:]
        e=e1[:,None,:]-e2[None,:,:]
        L=np.array([np.mean((e-r*t)**2,axis=(0,1)) for r in (0,.1*f,.01)])
        allpairs.append(L)
        print(c,a,b,100*(1-np.sqrt(L[1].mean()/L[0].mean())),ci(L[1]-L[0]))
    u,cal,fixed=np.mean(allpairs,axis=0)
    print(c,"pooled",np.sqrt([v.mean() for v in (u,cal,fixed)]),
          100*(1-np.sqrt(cal.mean()/u.mean())),ci(cal-u))
~~~
