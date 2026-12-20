# PLAN-A 第 019 轮 · 训练噪声减小时，跳过秩去偏还占优吗？

用户交给本地 Codex 后执行。先读仓库 AGENTS.md、HANDOFF.md 与当前任务。只用既有 CIFAR-10 / ResNet-9 缓存和 CPU。新增训练、重算归因、新下载均为 0。不使用付费服务，不动 MNIST 分支或 201 个留出目标。完成即停，不启动 020。

## 1. 为什么值得单独拆开这两步

[018 预设检验](https://github.com/L-Dramatic/PLAN-A/blob/2699fd9f5a4939ff0496c44a29c9fcdc564a4ec9/reports/018/REPORT.md)通过。与作者完整校正 C 使用完全相同的 5×100 份结果，简化评分 W 对 SOURCE 的参考 RMSE 降低 5.53% 和 8.37%。W 同时更换噪声倍率、跳过有限子集秩去偏、略去 Pearson 与 Spearman 转换，原比较无法区分三项作用。

以下是看过 018 后做的同库探索，不能充当新验证。对齐 015–018 的 (stream,b)，三种方法共 1,200 对 W 全部低于 C。SOURCE 有 150 行 C 本已低于参考，全部变差。在 016 有中间量的两个方法上，可直接拆解。

| 方法与操作 | 流 0 RMSE 降幅 | 流 1 RMSE 降幅 |
|---|---:|---:|
| TRAK-10 只跳过秩去偏 | +20.27% | +23.78% |
| TRAK-10 只换噪声倍率 | −5.41% | −8.66% |
| TRAK-10 两者都换，保留转换 | +23.30% | +23.83% |
| TRAK-10 的 018 简化评分 | +22.48% | +23.68% |
| EK-FAC 只跳过秩去偏 | +2.89% | +2.10% |
| EK-FAC 只换噪声倍率 | +1.35% | +1.14% |

**研究假设**　当每个子集的训练种子较少时，两项校正合用可能让分数偏高。跳过秩去偏保留的向下偏差恰好抵消了一部分上偏。若这种解释成立，增加种子、减轻噪声后，这项优势应减弱，甚至反转。只有同方向的实测结果才可称与此解释相容，无法直接证明因果。

**论文范围**　[原文](https://arxiv.org/abs/2611.19451) §3.2、附录 D 与公式 (12)、(18)、(19) 区分了固定有限库上的普通 Spearman 和使用独立种子参考的组合校正。本轮主问题针对后者。前者只做单独的对照。不得把组合估计的 RMSE 变化写成对秩去偏无偏性定理的反证。

## 2. 先留档、核验、冻结

- 先查 Git 状态、分支、远端和已有产物。基点为 018 实验提交 `2699fd9f5a4939ff0496c44a29c9fcdc564a4ec9`，随后 `57abe55` 同步对话。保留后续正常改动。按 Git 原始字节归档 018 根任务至 reports/018/TASK.md，修复 018 报告及交接的任务链接，再换根任务。已有冲突则保留两份并记录路径。历史结果、锁和旧代码不得覆盖。
- 核验以下 SHA-256，再沿 checks.json 追溯 015–018 的任务、脚本、公开表、输入与抽样摘要。运行 015–018 公开复算、相关测试和附录复核。用新的 tools/*019.py、runs/report019 和 reports/019。冻结前仅做上述历史核验、代码检查与合成测试。
- 固定 [作者版本](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，沿用 .venv015、数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`、float64、nested / stacked、CLIP=2、2,000 个查询。复用 runs/report015/cifar10/pool.npz、runs/report017/pool_tda_source_L3.npz 和 runs/report016/pool_tda_trak10.npz。依 015、017 和 016 的记录验文件哈希、训练/查询/子集摘要、成员及顺序。均只取原先的 [0]。如果只缺 TRAK-10 原始缓存，完成 SOURCE 并将缺项标未测，不得改主对象。
- 读取任何新增实测结果前，锁定本任务、历史输入、版本与脚本、环境、抽样、预算、主判据及无效处理，回读复核。断点绑定输入与行键。若中断只补缺项。变更应留痕，不得事后调阈值、挑流、改参考或补配置。

| 文件 | SHA-256 |
|---|---|
| 018 原 CODEX_NEXT.md | `0bf9404af47800ab20d153b527beb17c94cf89c1e011defbf3e8949f4bd8e355` |
| reports/018/checks.json | `666aa23444e27e3233cba0480e8dba5e0fc66d014b1d58c2f764734c515c2741` |
| reports/018/repeat.csv | `c641be516fa1e748cc73b6ae5aac51727477b206dccd33e62380342f2ada2edd` |
| reports/016/repeat.csv | `c18105190a569663cd99bdbb590a83a4d7ab8ca77460763bac007da2e04146fc` |

## 3. 一个主对象，两档种子数

主对象 S 为 SOURCE L=3 第 0 条轨迹。T 为 TRAK-10 第 0 个归因单元，只作辅助。EK-FAC 仅用历史公开表，禁止扩展新配置。

沿用 017 的两流，各 b=0…199，复用 tools/freeze017.py 中的 plans017 和 parts。每行取 ref、m、I、G、H，保持原顺序，m 始终是原先 100 个子集。令 J 为 I 与 G 的并集升序排列。核验 I 为 5 个、J 为 20 个、I 包含于 J，ref 是与 J 互斥的另外 20 个种子。禁止从 D5000 的 250 个子集重新抽样。

逐流按 b 升序堆叠 `np.r_[stream,b,ref,m,I,J]`，用 (200,147) 小端 int64 的 C 顺序字节计算 SHA-256。

- 流 0　`8e9fb1af184c5e60d4088728fd3d825064a681ff39c48087958587bbb55b05b4`
- 流 1　`9c400a405f24421324c8cb932ba03ad5ce09ea9ae47b885e56d53fe2b1cbf13e`

估计端分别只用 I×m 和 J×m，即 r=5 的 500 份、r=20 的 2,000 份。每一档内所有方法使用完全相同的输入。两档之间预算不同，只检验秩去偏的作用是否随种子数变化。参考始终复用 017 的 R_S 和 016 的 R_T，均为 ref×全部 300 子集上的完整校正。逐方法核对两流同 b 参考一致。每行先算预测并落盘校验，后按键连接参考。参考不进入任何倍率和预测。禁止把 400 行当作独立训练重复。

## 4. 把三个操作分清楚

对每一个 (方法, r, stream, b)，用 [作者单点函数](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L65-L78) 的相同组件。沿用 016 details、018 audit 和作者 seed_noise(pool) 的核对方法。下文所有均值按同样顺序计算，不能交换非线性运算顺序。

- N 为每查询普通 Spearman 的平均。K 为每查询 Kendall tau-a 的平均。U 为每查询先算 [(m+1) Spearman − 3 tau-a] / (m−2)，再平均，此处公式里的 m 是子集数 100。验证 U 与 (101N−3K)/98 一致。
- F 为作者原噪声因子。theta 为逐查询 corrected_pearson 的平均，rho 为普通 Pearson 的平均。F = theta / rho，若 |rho| ≤ 1e−12 按作者规则用 1 并标记。记录触底和裁剪计数。
- u 为 018 简化倍率。在本行 r×100 读出 Y 上，h = Y.var(axis=0,ddof=1).mean(axis=0)，v = Y.mean(axis=0).var(axis=0,ddof=1)，d = v−h/r。把 |d| < 1e−12 的位置设为 NaN，其余负分母保留。lambda = nanmedian(h/d)，u = sqrt(1+lambda/r)。两处除数都使用实际 r。保留异常计数。非有限、无定义时留行标无效，不换组。
- B(x,f) = (6/π) arcsin(clip(2f sin(π clip(x,−1,1)/6),−1,1)/2)。沿用作者转换，单独核验裁剪边界。

| 记号 | 公式 | 所隔离的问题 |
|---|---|---|
| C | B(U,F) | 作者完整校正 |
| A | B(N,F) | 只跳过有限子集秩去偏 |
| V | B(U,u) | 只换噪声倍率 |
| D | B(N,u) | 同时换两项，保留转换 |
| W | uN | 与 018 一致，另略去转换 |

**预算上限**　S 在 r=5、20 各 400 次组件提取，T 在 r=20 最多 400 次。T 的 r=5 直接用 016 的 T_N、T_Tauk、T_U、T_F、T_theta、T_rho、T_C 和 018 的 u，不重复计算。S 的 r=5 要重取缺失中间量，复核 N、C、u、W 与 017、018 原值至绝对误差 1e−12。每次组件提取尽量在同一遍计算中复核作者输出，不再跑一份完整网格。若同档两方法使用相同 Y，倍率可共用。T 的 r=5 属于已知探索。核对不符先停该项排查，不覆盖旧数据。

## 5. 主判据与辅助对照

### 唯一主判据

按流、按 r，对 S 计算 Δ_r = RMSE(A,R_S) − RMSE(C,R_S)。先逐行减同一参考，再平方、平均、开方。每个比较满 200 对才判定。事先固定下面的方向。

- 两流都满足 Δ_5 < 0 且 Δ_20 > 0，才保留“训练种子数变化伴随秩去偏收益反转”的线索。
- 若两流 Δ_5 都小于 0，但未满足两流反转，只报告低预算下跳过去偏有利。若 Δ_20−Δ_5 同为正，可描述优势减弱，不称反转。
- 若 Δ_5 未在两流改善，停止把跳过去偏作为 SOURCE 改善的统一解释。缺对则标主检验未完成。不得拿 TRAK、其他估计或去一结果改判。

分别报告 Δ_5、Δ_20、Δ_20−Δ_5。同步去掉同一 b 后重算三项，报范围和变号次数。另报误差均值、样本标准差、RMSE、相对降幅、绝对误差更小/持平/更大次数（平局容差 1e−12），保留反例。用均方误差 = 偏差平方 + 总体方差分解。报告各流，不混池。

### 必做辅助对照，不参与主判定

1. 对 S、T 分别列 A−C、V−C、D−A、D−V、W−D、W−A 的 RMSE 差。用 MSE 验证 (C−A) + (A−D) + (D−W) = C−W，此处字母代表对应 MSE。另列 (C−V) + (V−D) + (D−W) 以显示两种拆解顺序。若 V−C 与 D−A 方向不同，明确注明倍率效果依赖是否秩去偏。不要把一个拆解顺序当作唯一归因。
2. 每流、每法、每档报告相对参考的 C 高估/低估/平局数，各组中 A 和 W 改善的次数与分母。此分组使用参考，只能解释过去的反例，不能据此发明可部署的选择器。
3. **固定读出对照只在 S、r=5 上做**。每行沿用 I，计算同一批种子在全部 300 子集的普通 Spearman 分数 P，最多新增 400 次普通估计。作为独立的问题，比较 N 与作者 [有限库校正](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/src/corrected_lds/rank_debias.py) Z = (298U+3K)/301 到 P 的 RMSE。两者均不做噪声校正。P 与估计有意共享种子和子集，只在预测落盘后计算。本项检验固定读出上的有限库偏差，禁止用 P 给 C、A、W 评分，禁止拿 Z 替换主实验的 U。若 Z 改善而 A 也优于 C，说明这两种结果可以在不同评分目标下并存。本项不是原文 Fig. 1c 全配置复现。

## 6. 交付和边界

- reports/019 下提供 REPORT.md、summary.csv、repeat.csv、leave_one.csv、checks.json。逐行键为 (method,r,stream,b)，两方法两档共 1,600 行，缺失留行并标原因。保留 N、K、U、rho、theta、F、lambda、u、C、A、V、D、W、参考或明确的旧表键、各异常计数和有效性。P、Z 仅在适用单元填值。公开只含跨查询标量。
- 独立复算脚本只用公开数据验公式、历史键、参考配对、统计、分解与主判据。测试覆盖参考泄漏、改变 G 不影响 r=5、种子交集、同 b 不同流、错序和缺行、r=20 仍误用 5、负分母、退化倍率、有限库公式、反转条件、断点和二次导出。原始下标、单查询结果、缓存、个人路径、凭证及原始聊天不提交。
- 报告分段写 018 后已知观察、019 预设结果和未测内容。附环境、来源及许可、Windows 离线复算命令、实际缓存份次、去重、耗时、异常与失败记录。即使反转成立，也只支持本库两档下的经验现象。参考自身有误差，不能宣称发现普适阈值、节省训练、改进方法排名或推翻原论文。
- 遵循 AGENTS 更新 README 和 HANDOFF。按用户已有授权审查、脱敏、提交推送和核对远端。停止，不追加训练或自选最优参数。

## 附录 · 事后拆解复核

在仓库根目录运行。全为既有公开数据，不使用 019 新结果。正百分数表示 RMSE 下降。

```python
import csv
from pathlib import Path
import numpy as np

def read(tag):
    with (Path("reports") / tag / "repeat.csv").open(encoding="utf8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (int(r["stream"]), int(r["b"])))
    assert [(int(r["stream"]), int(r["b"])) for r in rows] == [(s,b) for s in (0,1) for b in range(200)]
    return lambda k: np.array([float(r[k]) for r in rows]).reshape(2,200)

def B(x, f):
    h = 2*np.sin(np.pi*np.clip(x,-1,1)/6)
    return 6/np.pi*np.arcsin(np.clip(f*h,-1,1)/2)

def rmse(x, ref):
    return np.sqrt(np.mean((x-ref)**2, axis=1))

e,t,s,w = map(read, ("015","016","017","018"))
u = np.sqrt(1+w("lambda5")/5)
assert np.allclose(u,w("u"),atol=1e-12,rtol=0)
for x, ref in (("E", e("reference")), ("T", t("R_T"))):
    n,k,v,f,c = [t(x+"_"+a) for a in ("N","Tauk","U","F","C")]
    assert np.max(abs(v-(101*n-3*k)/98)) < 1e-12
    assert np.max(abs(B(v,f)-c)) < 1e-12
    assert np.max(abs(w("W500_"+x)-u*n)) < 1e-12
    print(x, "W<C", (u*n<c).sum(axis=1))
    for name,y in (("A",B(n,f)),("V",B(v,u)),("D",B(n,u)),("W",u*n)):
        print(x,name,rmse(y,ref),100*(1-rmse(y,ref)/rmse(c,ref)))
c,z,r = s("C_S"),w("W500_S"),s("R_S")
print("SOURCE", (z<c).sum(axis=1), (c<r).sum(axis=1), ((c<r)&(abs(z-r)>abs(c-r))).sum(axis=1))
```
