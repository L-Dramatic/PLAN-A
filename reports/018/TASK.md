# PLAN-A 第 018 轮 · 只给 500 份训练结果，噪声校准还能改善 SOURCE 评分吗？

本任务交给本地 Codex 后执行。遵守仓库 AGENTS.md。只用已有缓存和 CPU。新增训练、归因重算、新下载均为 0。不启用付费服务，不动旧 MNIST 分支或 201 个留出目标。完成后停在 018。

## 1. 本轮要做的决定

[017 报告](https://github.com/L-Dramatic/PLAN-A/blob/fec15f61c8d9108ae61bcde210db2f9e52bde517/reports/017/REPORT.md) 中，借助 EK-FAC 的 Q 优于 SOURCE 完整校正 C_S，但没有胜过仅用训练读出估噪声的 W。Q、W 每次各需 5,000 份已有训练结果，C_S 只需 500 份。一份指一个随机种子与一个训练子集对应的模型对全部查询的输出。

**唯一主问题**　在与 C_S 完全相同的 5 × 100 份读出上，直接估计一个共用的噪声倍率，能否使 SOURCE 的普通 Spearman LDS 更接近其高预算参考分数？

**预算对照**　如果已经能用 5,000 份读出，把预算直接用于 SOURCE 完整校正效果如何？

全程沿用已看过的 CIFAR-10 / ResNet-9 库。这是同库探索。高预算参考也有误差，且与完整校正共享公式。下文比较的是估计分数的误差，不宣称恢复真值、改变归因排序、节省真实训练或获得外部验证。

## 2. 历史核验和冻结

1. 查分支、远端、工作区、HANDOFF、现有任务和断点。基点为 017 实验提交 `fec15f61c8d9108ae61bcde210db2f9e52bde517`，其后 `5b9e44e` 同步对话。允许正常后续提交。保留用户修改。核对下表中的 Git 原始字节，将原任务归档至 reports/017/TASK.md，修正 017 报告与交接中的任务链接，再安放本轮根任务。冲突时保留两份，单独记录路径。禁止改历史结果和冻结记录。
2. 用 checks.json 核验 015–017 任务、脚本、CSV 和抽样。运行三轮公开复核及相关单测，按附录核对事后观察。记录失败和处理。017 的计划可从 tools/freeze017.py 的 plans017 与 parts 重建，逐行对回原计划，不能只核对行数。
3. 复用 015 环境和 [作者代码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，固定数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。核对本地 pool.npz 和 SOURCE L=3 第 0 条轨迹。训练读出形状 (40, 300, 2000)，SOURCE 预测形状 (300, 2000)。核实查询、子集顺序和摘要。S、E、T 分别指 SOURCE、EK-FAC、TRAK-10，均与旧轮同一配置。不得另选单元。
4. 计算任何新结果前，在 runs/report018 冻结任务、代码、环境、输入、行键、抽样哈希、预算、主判据和失败规则。回读复核。使用新的 tools/*018.py 和 reports/018。断点绑定锁和每行抽样，已完成的不重算。缺缓存时完成仍可做的部分，明确列出未测项，不能根据结果临时修改配置。

| 输入 | SHA-256 |
|---|---|
| 017 原 CODEX_NEXT.md | `2c292ed376a0085ce927f8bcbd03930931cbbe151cbe9353688a2fdaba36fdc5` |
| reports/017/checks.json | `74d7a07860e1287d76039238d310c2ce2d233850e85b5f67675c256c49a8a360` |
| reports/017/repeat.csv | `e4b737e16d9f2c69dcb9782547424aecd04828d919c091e5acab1c1c1dc093a9` |
| runs/report015/cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| runs/report017/pool_tda_source_L3.npz | `eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2` |

## 3. 主实验只用原来的 500 份读出

固定 stream 0、1，各 b = 0…199。每行沿用 017 的参考种子 ref（20 个）、估计种子 I（5 个）、校准种子 G（15 个）、估计子集 m（100 个）及子集排列 H。逐行验证三组种子互斥且覆盖 40 个种子。主预测只接收 I × m 的读出 Y 和同一行的普通分数 N。G、参考端、其他行、旧倍率一律不用于估计新系数。

沿用 017 的噪声对照构造方式，把估噪声使用的种子数由 15 改为 5。不要原样调用分母硬编码为 15 的 metrics017.noise。只算 400 次，三种方法共用当行倍率。float64，无查询筛选。以下代码定义运算次序。

```python
import numpy as np
def small_scale(Y):
    assert Y.shape == (5, 100, 2000) and Y.dtype == np.float64
    assert np.isfinite(Y).all()
    h = Y.var(axis=0, ddof=1).mean(axis=0)
    v = Y.mean(axis=0).var(axis=0, ddof=1)
    d = v - h/5
    tiny = np.abs(d) < 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        z = h / np.where(tiny, np.nan, d)
    lam = np.nan if np.isnan(z).all() else np.nanmedian(z)
    u = np.sqrt(1 + lam/5) if np.isfinite(lam) and 1 + lam/5 >= 0 else np.nan
    counts = [int(t.sum()) for t in (tiny, d <= 0, np.isnan(z), np.isinf(z))]
    return lam, u, counts
```

保留非近零的负分母。记录全部异常计数与无效原因，不截断、不替换、不删行。倍率非有限或乘积非有限则该预测无效。每行 W500_X = u × N_X。这是把 Pearson 衰减近似用于 Spearman 分数的项目对照，区别于作者完整校正。把 017 的 Q、W 在本轮标作 Q5000、W5000，避免混用。

| 对象 | 来源 | N、C、R 对应列 |
|---|---|---|
| S，唯一主对象 | reports/017/repeat.csv | N_S、C_S、R_S |
| E，描述性对照 | reports/015/repeat.csv | naive、corrected、reference |
| T，描述性对照 | reports/016/repeat.csv | T_N、T_C、R_T |

按 (stream,b) 一对一连接，三表各 400 个唯一键。复用 N、C、R 的原精度标量。预测函数只读指定的 N 和 Y。先落盘并核验预测，再连接各自 C 和 R 评分。相同 b 的两流参考一致。参考的 20 × 300 份另计。各行共享查询和训练库，400 行不能当作独立训练试验。

## 4. 额外预算直接用于 SOURCE

每行先定义 A 为 I 与 G 合并后升序排列的 20 个种子，B 为保留原顺序的 m，后接 H 中不属于 m 的前 150 个子集。长度 250，全部唯一。逐行核验 A 与 ref 无交集，I × m 完整包含在 A × B 中。按 b 升序，将每行 `np.r_[s,b,ref,A,B]` 堆成 (200,292) 的小端 int64 数组，按 C 顺序取字节后求 SHA-256。

- 流 0　`f3881e08304a35917b10afda7dab81095aa285f3092b41bfd0fab6564138c86c`
- 流 1　`7717046684076b1f112ec45b0adee819047d054c3ba6148d7c1dc659db745a6a`

用作者的 [单点完整校正](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L65-L78)，沿用 017 的 seed_noise(pool)、nested / stacked、CLIP=2、float64。只新增以下两项 SOURCE 完整校正，每项最多 400 个标量。

- **D5000** 用 `base._estimate("corrected", g_S[B], pool.margins[np.ix_(A, B)])`。与 Q5000、W5000 的结果数相等，具体种子和子集组合不同。报告三者相对 R_S 的 RMSE 和 D5000 分别减去另外两者的 RMSE 差。
- **D4500** 用 `base._estimate("corrected", g_S, pool.margins[G])`。只使用 Q5000、W5000 校准端已有的那 4,500 份，连估计端的 500 份也不用。这项辅助对照可检查结论是否依赖换用另一批子集组合。报告同样两组差值。禁止从 D4500 和 D5000 中事后挑优。

上述对照按已有模型输出数计量。另报实际耗时、累计读出份次、去重数。D4500 与参考共享全部子集，D5000 只使用其中 250 个，均无参考种子。不要将这些差值解释为纯粹的算法效应。

## 5. 判定、反例和交付

- **主判据**　每流分别算 Δ = RMSE(W500_S − R_S) − RMSE(C_S − R_S)，其中 RMSE(e) 指先对本流误差平方求均值，再开方。每流均满 200 对且两项 Δ 严格为负，才保留低预算噪声校准线索。齐全但任一流不改善则停止推广这个版本。不足 200 对标未完成。E、T 和大预算结果均不能改判。不调倍率、不换流、不扩预算。
- 分流列出有效数、平均误差、误差样本标准差、RMSE、相对降幅，绝对误差更小、相同、更大次数（差的绝对值 ≤ 1e−12 算相同）。对主对比同步去掉任一 b 重算 Δ，列范围、符号与反例。用 MSE = 平均误差² + 误差总体方差拆解改善。注明样本标准差与该分解的分母不同。若仅一行就能翻转结论，明确写出脆弱性。
- 单列 E、T 的 W500_X 对各自 C_X、R_X。补充三对方法的分差误差，即用预测分差减同一行的参考分差，再按流求 RMSE。共享正倍率保持普通分数顺序，分差的变化不能表述为排名进步。分差和方法对照不参与主判定。
- 交付 REPORT.md、summary.csv、repeat.csv、checks.json、必要脚本与测试。逐行公开 stream、b、lambda5、u、四项计数、三法 W500、D5000、D4500、有效标记与失败原因。旧表可按键引用，写清映射。报告来源、许可、冻结、实际开销和 Windows 离线复算命令。分开写 017 事后观察与 018 预设判断。
- 独立脚本仅凭公开数据复原预测乘法、统计和判定。另从本机缓存独立核对倍率与完整校正的切片和实现。测试覆盖种子泄漏、打乱行序、重复键、缺行、近零及负分母、无效倍率、错误哈希、断点复用。修改 G 与参考端的数据不能改变 W500，修改参考端不能改变任何预测。两次离线导出需逐字节一致。
- 只公开脱敏汇总。下标、逐查询值、原始缓存、个人信息、令牌与原始对话留本地。按 AGENTS 更新 README 与 HANDOFF，依用户已有授权提交推送及核对远端。完成即停，不启动 019。

## 附录 · 017 后的观察，仅用旧公开表复核

以下数字在设计本轮前已知，不能当作新验证。在 E 上，直接用 G 的 4,500 份做完整校正 L，对 R_E 的 RMSE 约 0.001002 和 0.000999。用这批结果估噪声再校准 N_E，共 5,000 份，RMSE 约 0.004003 和 0.004005。前者分别有 179 和 169 次绝对误差较小。旧三法的普通分数、完整校正与参考在全部 400 行中都满足 T > S > E。以下代码从仓库根目录运行。

```python
import csv
from pathlib import Path
import numpy as np
def read(r):
    with (Path("reports") / r / "repeat.csv").open(encoding="utf-8") as f:
        a = sorted(csv.DictReader(f), key=lambda x: (int(x["stream"]),int(x["b"])))
    assert [(int(x["stream"]),int(x["b"])) for x in a] == [(s,b) for s in range(2) for b in range(200)]
    return lambda k: np.array([float(x[k]) for x in a]).reshape(2,200)
e,t,s = map(read, ("015","016","017"))
U = np.sqrt(1+s("lambda")/5)
K = s("K")
def rms(x):
    return np.sqrt((x*x).mean(axis=1))
for i in range(2):
    print(i, K[i].mean(), U[i].mean(), np.corrcoef(K[i],U[i])[0,1])
for a,b,c in (("naive","N_S","T_N"),("corrected","C_S","T_C"),("reference","R_S","R_T")):
    print(a, ((t(c)>s(b)) & (s(b)>e(a))).sum(axis=1))
for N,C,R in ((e("naive"),e("corrected"),e("reference")),
              (t("T_N"),t("T_C"),t("R_T")), (s("N_S"),s("C_S"),s("R_S"))):
    print(rms(C-R), rms(U*N-R), 1-rms(U*N-R)/rms(C-R))
d = s("L")-e("reference")
w = U*e("naive")-e("reference")
print(rms(d), rms(w), 1-rms(d)/rms(w), (abs(d)<abs(w)).sum(axis=1))
```
