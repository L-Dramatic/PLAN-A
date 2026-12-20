# PLAN-A 第 017 轮 · 换成 SOURCE 后，借用 EK-FAC 的校准信息还有用吗？

用户把本任务交给本地 Codex 后执行。沿用 [PLAN-A](https://github.com/L-Dramatic/PLAN-A) 的 AGENTS 与交接规范。只用已有训练结果，CPU，新增训练与重算归因均为 0。最多新增一份作者公开预测缓存。不得使用付费资源、旧 MNIST 数据或 201 个留出目标，不自动开始 018。

## 1. 观察与新问题

[016 报告](https://github.com/L-Dramatic/PLAN-A/blob/a9b7354089903a0af181b5ae2bd7df83aab1665d/reports/016/REPORT.md) 已按原标准保留固定倍率。以下是看过 016 后补做的探索，不能改动原判断。

设 N 为 ordinary Spearman LDS，C 为作者的完整校正结果，R 为另外 20 个种子、全部 300 个训练子集上计算的校正参考分数。下标 E、T、S 分别表示 EK-FAC、TRAK-10 和 SOURCE。第 015 轮 E 的流 0 可以给出两个不同的倍率。

| 标定方式 | 倍率 | 流 0 对 T 公式的 RMSE | 流 1 对 T 公式的 RMSE | 流 0 对 T 参考的 RMSE | 流 1 对 T 参考的 RMSE |
|---|---:|---:|---:|---:|---:|
| mean(C_E) / mean(N_E) | 1.3086694809972839 | 0.00042801 | 0.00041968 | 0.00328187 | 0.00331443 |
| mean(R_E) / mean(N_E) | 1.2999454879371986 | 0.00169713 | 0.00170777 | 0.00254880 | 0.00251184 |

第二个倍率离完整校正结果更远，离高预算参考值更近。但跨划分反复使用同一训练库，且高预算 E 信息有成本。新一轮只问一件事，**换用未在 PLAN-A 015/016 中评测的 SOURCE，并在每次划分内彻底分开校准、估计、参考三组训练种子后，借用 E 的校准能否比 SOURCE 自身完整校正更接近其高预算参考？**

## 2. 先固定历史、输入和规则

- 检查分支、远端、未提交修改和既有断点。016 实验提交 `a9b7354089903a0af181b5ae2bd7df83aab1665d`，随后 `eef5622` 同步对话。允许后续正常提交。先核对旧任务 Git 原始字节 SHA-256 为 `4d8f2e9290e69c9e57b6e2f9984675390d2640fab62550ca0b1ef571692f831d`，按字节归档至 reports/016/TASK.md 并更新报告链接，再替换根任务。若冲突，保留原件，另存本轮任务到未占用路径并记录。不得改历史结果。
- 核对 016 的 checks.json SHA-256 为 `3571b18815d2c3717d10db935d35bc797f212498f83a8c7f873ebdecf2f140f3`，核对 015/016 的任务、脚本、逐重复表和校验信息。独立运行两轮公开复核及本轮相关测试。用附录 A 复原上表。用新的 tools/*017.py、runs/report017 和 reports/017，不覆盖旧文件。
- 固定 [作者代码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7) 与 [数据清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)。沿用 015 独立环境、cifar10/pool.npz、pool_tda_ekfac.npz，先查本地哈希。唯一新增项为 `cifar10/pool_tda_source_L3.npz`，SHA-256 为 `eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2`。只取该文件，数据提交 `8aabc7644540c272f5c10d88df608de6774a0657`。不得全库下载。
- 在查看 SOURCE 数值前写入冻结记录，绑定代码、任务、环境、数据、两流抽样哈希、预算与判定。用作者 load_pool、load_pool_tda、predictions_tda 各选 [0]，核对 CIFAR-10、子集顺序、训练与查询摘要、成员元数据及数值。E、S 预测均为 (300,2000)，共享的训练读出为 (40,300,2000)。只使用预定单元，若标签与预期不同，先查作者保存逻辑，无证据不得更换文件或成员。若有输入无法获得，完成可做的核验，其他记未测。

## 3. 一个目标配置，逐行隔离校准种子

继续用 015 的两条流，各 b = 0…199。每次复用 015 的 20 个参考种子 R、100 个子集 m 和 5 个估计种子 I，剩余 15 个种子 G 专供校准。每行检查三组两两不交且覆盖 40 个种子。训练子集和 2,000 个查询仍共享，跨 b 和跨流的种子会复用。禁止把 400 行视为独立训练重复。

使用 [作者单点估计函数](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L65-L78)，沿用 seed_noise(pool)、nested / stacked、CLIP=2、float64、无查询筛除。下文“完整校正”指 corrected，“普通”指 naive。仅在每行固定的抽样内计算下列量。

1. **参考端**　用 S 在 R 的 20 个种子和全部 300 个子集上得到 R_S。相同 b 两流参考一致，只算 200 次。只在评分时使用 R_S，不参与任何系数确定。
2. **估计端**　用 S 在 I 的 5 个种子和 m 的 100 个子集上得到 N_S、C_S。每个量两流共 400 次。
3. **校准端**　用 E 在 G 的 15 个种子和全部 300 个子集上算一次完整校正 L。按附录 B 打乱后的 G 连续切成三组各 5 个，H 切成三组各 100 个子集。取三组种子与三组子集的全部 3×3 个组合，各算一次 E 普通分数，等权平均为 M。每个组合都是 5×100。令 K = L/M，预测 Q = K × N_S。每行独立计算 K，禁用跨行均值和 S 的信息。若 |M| ≤ 1e−12 或非有限则记无效，保留该行和原因，不截断、不换组。
4. **校准信息对照**　用校准端同一份 G 的训练读出构造一个无需 E 归因分数的噪声对照。按作者 [fig2.py](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/fig2.py#L69-L77) 的逻辑，取校准读出逐查询的种子方差估计 h（每个子集沿 15 个种子求 ddof=1 方差再沿 300 个子集平均），v 为种子平均读出跨子集 ddof=1 方差。求 lambda = nanmedian(h / (v − h/15))，按作者 _corrected_core 令 |v−h/15| < 1e−12 的位置为 NaN，记录数量及非正分母数。算 W = sqrt(1+lambda/5) × N_S。这是本项目将 Pearson 衰减倍率直接用于 Spearman 的粗略对照，不声称等同作者公式。不利用参考端拟合 lambda。无定义时报告，不用其他估计替换。
5. **两项历史对照**　另列 1.3086694809972839 × N_S 与 1.2999454879371986 × N_S。二者来自旧库的跨行汇总，可能包含当行参考种子的信息，只作背景，不得充当隔离后的主结果。

校准每行最多一次 L 和九次普通估计，400 行均从缓存计算。参考与估计按上述次数执行。报告各阶段实际耗时、读取的已有结果数和去重后的资源占用。每行估计端用 500 个训练结果，校准端另用 4,500 个训练结果，九格复用同一份校准数据。参考端用 6,000 个已有训练结果，仅作评估。**新增训练为零不表示 Q 与 C_S 成本相同。**

## 4. 判读与公开交付

- 首先分流计算 RMSE(Q,R_S) 减 RMSE(C_S,R_S)。两条流各 200 对有效且差均为负，才保留“额外校准能迁移到 SOURCE”的研究线索。任一流未改善则停止推广，不能用旧固定倍率替换主结果。数据缺失先查实现，无法补齐记未完成，不能按结果删行。
- 比较 Q 与 W 在完全相同校准信息预算下的误差。若 Q 未能两流都优于 W，不主张 E 的归因信息本身有额外价值。无论方向如何，都不宣称节约训练、恢复真值、外部验证成功或提高归因排名准确率。
- 每流报告 N_S、C_S、Q、W 和两个历史对照相对 R_S 的 bias、样本标准差、RMSE，另列相对 C_S 的 RMS 距离。给出 Q 对 C_S 及 W 的绝对误差更小、更大、持平次数，阈值 1e−12。报告 K 的均值、样本标准差、P10/P50/P90、未定义情况与反例。不得借结果重选组数或倍率。
- 将每流每 b 的跨查询汇总标量、九个 E 子估计、L、M、K、lambda、各预测、参考、异常计数及有效标记放入 repeat.csv。逐行复算 Q，按 b 核对参考一致性。另交 summary.csv、checks.json、REPORT.md，写明来源与许可、失败记录、冻结信息、Windows 复算命令和停止判断。独立脚本仅凭公开表能复算主判定和对照。测试应覆盖三侧交集、九格覆盖、错误哈希、退化分母、无效与重复行、参考值改变不得影响 K 或 W，核对断点与二次导出一致。
- 原始缓存、下标、单查询数据、凭证、原始聊天和个人路径留在本机。遵循 AGENTS 更新 README、HANDOFF，按授权脱敏提交推送并核对远端。完成即停。

## 附录 A · 016 事后诊断复算

```python
import csv
from pathlib import Path
import numpy as np
def col(r, key):
    with (Path("reports")/r/"repeat.csv").open(encoding="utf-8") as f:
        a = sorted(csv.DictReader(f), key=lambda x: (int(x["stream"]),int(x["b"])))
    assert [(int(x["stream"]),int(x["b"])) for x in a] == [(s,b) for s in range(2) for b in range(200)]
    return np.array([float(x[key]) for x in a]).reshape(2,200)
N = col("016","T_N")
C = col("016","T_C")
R = col("016","R_T")
def rms(x):
    return np.sqrt(np.mean(x*x,axis=1))
for key in ("corrected","reference"):
    k = col("015",key)[0].mean()/col("015","naive")[0].mean()
    print(key,k,rms(k*N-C),rms(k*N-R),(abs(k*N-R)<abs(C-R)).sum(axis=1))
```

## 附录 B · 三组种子抽样校验

NumPy 2.3.5。每条流用下列顺序生成所有行并固定摘要。逐行对回 015 原数组，再校验全部新列。公开只报哈希。

```python
import numpy as np, hashlib
for s in (0,1):
    rows=[]
    rng=np.random.default_rng([0,5,100,s,2,7])
    for b in range(200):
        p=np.random.default_rng([0,7,b]).permutation(40)
        R=np.sort(p[:20])
        m=rng.choice(300,100,replace=False)
        I=rng.choice(np.sort(p[20:]),5,replace=False)
        L=np.setdiff1d(p[20:],I)
        gen=np.random.default_rng([17,s,b])
        G=gen.permutation(L); H=gen.permutation(300)
        assert len(set(np.r_[R,I,G]))==40
        rows.append(np.r_[s,b,R,m,I,G,H])
    a=np.asarray(rows,dtype="<i8")
    print(s,a.shape,hashlib.sha256(a.tobytes()).hexdigest(),hashlib.sha256(a[:,1:127].tobytes()).hexdigest())
```

两份 (200,442) 整数数组的 SHA-256 应为

- 流 0　`9367ac13ff7454b25f6be611af14ceab3160b5fac700dae5a74e9c665bf2879a`
- 流 1　`8b572372656561d2243fba9f26c293debe30300c28f8e1e282e94bb0b1599f9e`
