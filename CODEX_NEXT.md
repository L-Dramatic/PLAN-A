# PLAN-A 第 021 轮 · 固定评测子集，交换两流的 5 个训练种子

交给本地 Codex 后执行。遵循 AGENTS.md，先查分支、工作区、远端、HANDOFF.md、旧任务和断点。只读当前 CIFAR-10 / ResNet-9 库与 SOURCE L=3 的第 0 条轨迹，使用 CPU。新增训练、重算归因、下载、付费均为 0。不得读取 MNIST 或 201 个留出目标。做完即停，不启动 022。

## 1. 只回答一个问题

020 中，SOURCE 的 5 种子均分相对 20 种子均分的差距，流 1 比流 0 大约 0.297 个百分点。两流既用了不同评测子集，也抽到了不同的 5 个种子。**固定各行的子集和 20 种子分母，只互换选中的 5 个种子，这个差距的方向会不会跟着互换？**

[020 报告](https://github.com/L-Dramatic/PLAN-A/blob/88df08fee2be175215426f2a3991ae9ad32009a7/reports/020/REPORT.md) 的 stop 与 019 的判定均保留。020 已否决当前近似式在两流都优于错误子集数对照的预测。021 是在同一训练库内追查差异来源的事后研究，冻结只约束尚未计算的交换组和分块组。无论如何不改判、不拟合 β、不追加流或抽样、不宣称独立复现。

### 已见数据与动机

下列观察来自 019、020 公开表，均属事后诊断。用文末代码复现，不能作为 021 的新证据。

- 两流按 200 个子集代入公式 H 后，作者完整分数 C 的两档相对差分别下移 0.334536、0.334948 个百分点。修正幅度非常接近，最初的差距很不相同。
- 用两档均分之比的对数比较两流，普通 Spearman 分数 N 的流间差为 0.285507，完整 C 为 0.295529，均放大 100 倍。前者约为后者的 96.6%。这是量级对比，不能解释成因果贡献率。019 的 P 在相同的全部 300 个子集上算同一组 5 种子的普通 Spearman，流 0、1 分别为 0.14573386、0.14604549。
- 用种子入选频率给整行配权，使两档的种子占比一致。C 的流间差从 0.296691 降至 0.095041 个百分点。流 1 的 H、G 分别变成 +0.056442%、−0.278350%。行权重也改变子集分布，故需这次互换。
- 分档拿另一流的 mean(H)/mean(C) 当常数乘本流的 C。5 种子对旧参考 R 的 RMSE 降幅为 2.763% / 7.083%，与逐行公式的 2.755% / 7.108% 接近。常数来自 H 且共享训练库，不能当独立算法。R 有误差，021 主分析不使用 R。

## 2. 开始计算前冻结

1. 以实验提交 `88df08fee2be175215426f2a3991ae9ad32009a7` 为历史锚点，后续对话同步不覆盖。核对下方 Git 字节与 020 检查记录中的脚本、锁、表及输入摘要。将旧任务按 Git 原始字节归档到 reports/020/TASK.md，修复旧报告与交接里的链接，再将本任务写入根 CODEX_NEXT.md。若根任务已被替换，从历史提交取旧任务，保留用户改动与冲突版本。禁止改写旧结果与旧锁。
2. 运行 `python -I -S -B tools/summarize020.py`、相关历史测试和附录复算。仅用现有 .venv015、作者版本 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`、runs/report015/cifar10/pool.npz 与 runs/report017/pool_tda_source_L3.npz。核验 020 对应的 SHA、bank、子集与查询顺序、成员、预测及 dtype。只载入 S，可按 run020.load 的 S 分支另写载入函数，不要求 T。
3. 先写新 tools/*021.py。把任务、代码及依赖摘要、环境、输入、抽样、判据、预算、失败处理写入 runs/report021 的独立锁，回读通过后才算新结果。断点绑定锁、整行计划、阶段和行键。只补缺失，同键内容冲突或哈希不符即停并记录。不得通过重算历史轮次绕过输入缺失。

| 历史文件 | SHA-256 |
|---|---|
| 020 原 CODEX_NEXT.md | `872aaaba3f21b6cb02972d7cfcdf6ba67bba51eef8e1cf9b797a9c1806d4ddb1` |
| reports/020/checks.json | `c2127ca92b3dc858759c9b33d8844f8d2436c86b5a593d8215011ba4d7785d5f` |
| reports/020/repeat.csv | `06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146` |
| reports/019/repeat.csv | `2244b2fa86fba80d7a2cd227abf351c4016255d4bd1f3fc69761161960956bfe` |

## 3. 计划与计算

沿用 `freeze017.plans017(setup()[1])`。每流 a=0,1，按 b=0…199。由 `freeze017.parts(row)` 取得 ref、旧 100 子集、I、G17、旧顺序。G17 是已排列的 15 种子，与评分 G 无关。子集 M、种子 J 沿用 020。

```python
M = np.setdiff1d(np.arange(300), old100)
J = np.sort(np.r_[I, G17])
blocks = np.vstack([I, G17.reshape(3,5)])
planrow = np.r_[a, b, ref, M, I, G17, J, I_other]
```

I_other 必须来自另一流同一 b。逐行验证两流的 ref、J 分别完全相同，ref 与 J 各 20 个且互补。两个 I 均为 J 的五元子集，允许重合。四块各 5 个，互不相交且覆盖 J。M 与旧 100 个互补、升序。先核对原 020 的 247 列计划摘要，再对每流 200×267 计划按小端 int64、C 连续字节做 SHA-256。

| 流 | 计划摘要 |
|---|---|
| 0 | `247cc83d51fd3a9281c76fee3c37e1f5d78de06c1c194f1d3c7cb1ee2817c4d4` |
| 1 | `1a573c29ee1fe217c59c6bb4b3426fc6cc12e1b73ed6a0a96cb514c2fe63662a` |

- 直接复用 020 逐重复表中 S 的本流 I 与 J 两档，每档 400 行。按 method、m、r、stream、b 验证唯一，估计数据白名单排除 R。保持 I、I_other 和分块内既有顺序。J 用原升序。不要交换分母、查询或子集。
- 先算互换 I_other 的 400 行并保存主判定。再算每行余下三块，共 1,200 行。最多新增 1,600 次缓存评分，复用完全相同的切片时记录来源。四块合计使用 20×200 份已有训练读出，不能宣称只需 5 个种子的成本。
- 逐组沿用 `tools/components020.py` 的 `components(base, g_S[M], pool.margins[np.ix_(group, M)], deep=...)`。复用 `_heldout.seed_noise(pool)`、作者 nested / stacked、CLIP=2、float64 和全部 2,000 查询。沿用 020 诊断与回退，b 为 0、199 时做 deep 核验。各组分别算分数，禁止先平均四块读出或共用另一组的噪声估计。无需另算参考。

## 4. 唯一主判据与停止规则

只用 SOURCE 的 C。a 表示 M 的来源，k 表示 I 的来源，两个下标均取 0 或 1。每格严格按 b 配对后，先分别求 200 行均值，再做比值。下式放大 100 倍，g 为百分数，差为百分点。

```text
g[a,k] = 100 × (mean_b C(M[a,b], I[k,b]) / mean_b C(M[a,b], J[b]) − 1)
original = g[1,1] − g[0,0]
swapped  = g[1,0] − g[0,1]
e0 = g[0,1] − g[0,0]
e1 = g[1,1] − g[1,0]
seed   = (original − swapped) / 2
subset = (original + swapped) / 2
interaction = e1 − e0
```

核对原对角线约为 +0.245040%、+0.541731%，与 020 未舍入值逐项一致。核对 seed=(e0+e1)/2 和 seed+subset=original。这是所选两套抽样的对比，不能当作总体方差分解。

- **保留线索**仅当 e0>0、e1>0、swapped<0 三者同时成立。表示两套子集固定时，换成流 1 的 5 种子都使相对差变大，而且交换足以逆转两流顺序。可称本次对比对 5 种子的选择敏感。不得据此区分种子频率、种子间组合或其他训练机制。
- **停止该强解释**。若数据完整而任一条件不成立，包括等号，保留混合结果与反例。即使四块平均更好也不改判。不换分数、不挑子集或种子、不增加重复。报告最小余量 min(e0,e1,−swapped)。
- **未完成**。四格有缺失、主分数无效、非有限、分母绝对值不大于 1e−12 或原对角线无法复原，记录原因，不删行补抽。辅助缺失单独记录。用未舍入值判定。对 200 个 b 分别同步去掉一个，所有格子同时去掉相同 b，重算均值和比值，报告范围与变号数。去一只标示敏感性，不改变全样本判决。

## 5. 次要诊断

1. 同样报告 N、H、G 的四格、seed、subset、interaction。对每个固定 M，保留换 I 后逐行 C 增减平次数、均值、样本标准差和反向尾部。汇报两流 I 交集大小的计数分布，不公布种子编号。只有 C 判定主问题。
2. 对 X 属于 N、C、H、G，每个 (a,b) 先求四块 5 种子分数算术平均，再按第 4 节比上对应 20 种子均分。列两流带符号的差、流间差及 C 的绝对流间差相对原值。平均可自然减少波动，不能单凭减少就断言配平有效。对每流令 z[b,j]=C(块 j)−C(J)，并报四块样本协方差矩阵、16 Var_b(mean_j z)/sum_j Var_b(z)。比值小于 1 对应非对角协方差之和为负，分母无效则 NA。
3. 两流共享训练库且行间重叠。不把 400 行、去一或四块当独立训练样本，不给跨库显著性或泛化结论，不宣称排行榜改善。若互换成立，后续才考虑换独立库复查。若互换失败，停止沿用该解释。两种情况本轮都到此为止。

## 6. 可复核交付

- 公开到 reports/021 的 REPORT.md、summary.csv、repeat.csv、leave_one.csv、checks.json 和必要脚本、测试，更新 HANDOFF.md。报告开头写主判定、四格与三项余量，分开标记本轮预设、新观察、未测和历史事后结果。记录环境、命令、耗时、缓存复用、有效数、失败和停止位置。
- 逐重复保留流、b、组别、N/K/U/rho/theta/F/lambda/C/H/G、有效性、原因及 020 同口径异常计数，旧行可通过 020 文件键关联。保留反例。独立脚本只读公开表，复原公式、四格、分块、去一和核验摘要。双导出逐字节一致。测试覆盖错位 b、异 J、错 M、交换分母、组重合、均值之比、方向、等号和缺失，跑 020 回归。不得为通过测试改变锁或原判。
- 只按已有授权范围脱敏提交与推送，逐项审查暂存区，不强推。原始样本、查询、模型、行级权重、排列及实际种子清单、原始聊天和私有路径不上传。完成时给出提交、远端核验或阻塞说明。不要启动下一轮。

## 附录 · 复现 020 后的探索

在仓库根用 NumPy、SciPy 运行。只使用公开表。w 通过指数加权使每个种子在两档中的加权占比相等，权重由入选矩阵确定。约束冗余一列，求解后核验全部 40 列。权重不进入 021 主检验。

```python
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import root

def read(tag, r):
    with Path("reports",tag,"repeat.csv").open(encoding="utf8") as f:
        rows = [z for z in csv.DictReader(f) if z["method"]=="S" and int(z["r"])==r]
    rows.sort(key=lambda z:(int(z["stream"]),int(z["b"])))
    assert [(int(z["stream"]),int(z["b"])) for z in rows] == [
        (s,b) for s in range(2) for b in range(200)]
    assert all(z["valid"]=="1" for z in rows)
    fields = ["P"] if tag=="019" else ["N","C","H","G","R"]
    return {k:np.array([float(z[k]) for z in rows]).reshape(2,200) for k in fields}

def balance(s):
    rng = np.random.default_rng([0,5,100,s,2,7])
    z = []
    for b in range(200):
        j = np.sort(np.random.default_rng([0,7,b]).permutation(40)[20:])
        rng.choice(300,100,replace=False)
        i = rng.choice(j,5,replace=False)
        z.append(np.eye(40)[i].mean(0)-np.eye(40)[j].mean(0))
    z = np.stack(z)
    x = z[:,:-1]
    def weights(v):
        u = x @ v
        q = np.exp(u-u.max())
        return q/q.sum()
    fit = root(lambda v:weights(v) @ x, np.zeros(39), tol=1e-11)
    w = weights(fit.x)
    assert fit.success and abs(w @ z).max()<1e-10
    return w

x, y = read("020",5), read("020",20)
W = np.stack([balance(s) for s in (0,1)])
print("P",read("019",5)["P"].mean(1),"ESS",1/(W*W).sum(1))
for k in ("N","C","H","G"):
    q = x[k].mean(1)/y[k].mean(1)
    weighted = (W*x[k]).sum(1)/(W*y[k]).sum(1)
    print(k,100*(q-1),100*(weighted-1),100*np.log(q[1]/q[0]))
for data in (x,y):
    c,h,r = [data[k] for k in ("C","H","R")]
    alpha = h.mean(1)/c.mean(1)
    def rmse(v):
        return np.sqrt(((v-r)**2).mean(1))
    print("H vs C",100*(1-rmse(h)/rmse(c)))
    print("other stream scale vs C",100*(1-rmse(c*alpha[::-1,None])/rmse(c)))
```
