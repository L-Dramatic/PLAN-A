# PLAN-A 第 016 轮 · 校正倍数能从 EK-FAC 用到 TRAK-10 吗？

本任务在用户交给本地 Codex 后执行。在 [L-Dramatic/PLAN-A](https://github.com/L-Dramatic/PLAN-A) 继续，先读 AGENTS、HANDOFF 和 [015 报告](https://github.com/L-Dramatic/PLAN-A/blob/850bdf4548a690c3c4004a82e12df8a3dc03b1ed/reports/015/REPORT.md)。本轮只做一次跨方法检验和解释所需的公式核对。**不要重训模型、重算训练数据归因、改抽样、挑选成员、扩大配置或打开旧 MNIST 留出集。**

## 1. 为什么做这一步

从 [015 逐重复表](https://github.com/L-Dramatic/PLAN-A/blob/850bdf4548a690c3c4004a82e12df8a3dc03b1ed/reports/015/repeat.csv) 事后发现，EK-FAC 在两条流中，校正后与校正前的最终 LDS 分数之比均值分别为 1.308662、1.308995，样本标准差为 0.003076、0.002964。下文 N 为普通 Spearman LDS，C 为作者的完整校正结果。最终比值 C/N 包括好几个计算步骤，不等于内部噪声校正因子。

对同一 b 把两条流的估计相减，参考值被消去。200 对中有 185 对满足 |C₀−C₁| > |N₀−N₁|。两次抽样之差的均方根从 0.00412385 变成 0.00548041，后者除以事后观察值 1.309 得 0.00418672。这里只是数值尺度诊断，不能把除回去视为改善。先只读旧公开表独立核对本段。

**本轮唯一主要问题**　只用 EK-FAC 已知的一个常数，能否在同一评测库、同一抽样下近似 TRAK-10 的完整校正分数？如果不能，差距主要出现在哪一步？这里检验近似误差，不宣布归因方法赢家，也不开发新算法。

## 2. 在读取 TRAK-10 的分数前锁定

1. 检查仓库、分支和远端，保留用户修改。015 实验提交为 `850bdf4548a690c3c4004a82e12df8a3dc03b1ed`，其后 `9a9865d` 同步对话。允许后续正常提交。015 根任务 Git 原始字节 SHA-256 为 `2d854bbdeb0ed8f7fff6b1cc6b7fddbcf5dd6ee5b6c95f9ba1ae797fcabc2608`，核对后归档到 `reports/015/TASK.md` 并修正报告链接，再替换根任务。若根任务已更新或遇到冲突，保留原件，另存不冲突的任务副本并记录。注意旧脚本若读取根任务哈希，在隔离快照中复查，不改历史统计。
2. 核对 015 的 `checks.json` SHA-256 为 `97b54ab6667e41b00a4eaaaa887b123b753369275c0ee41ee43986af1e5bcc71`。核对脚本和三表哈希，运行 `python -B tools/summarize015.py` 和 015 的测试。复用本机 .venv015、源代码、训练读出库及 EK-FAC 缓存。脚本、断点、输出用独立的 016 文件名和目录，旧文件只读。
3. 冻结普通分数的倍率 **k = mean(C_E, 流0) / mean(N_E, 流0) = 1.3086694809972839**，E 表示 EK-FAC。用 015 流 0 的 200 个标量复算并核对到 1e−12。两流后续一律用这个 k。不能改用平均比值、拟合截距、换标定流、按新结果调整 k 或换成 1.309。
4. 固定 CIFAR-10 / ResNet-9、m=100、R=5、CLIP=2、原 2,000 个查询、两流各 b=0…199。复用 015 的 setup 和 split，核对两份抽样摘要与参考侧重合规则。模型 E 用 EK-FAC 的 [0]。唯一新增 T 用 TRAK-10 的 [0]，即一个由十个特征成员构成的 TRAK-10 归因单元，不能平均十个归因单元。两者归因训练成本不同。
5. 写入带哈希的运行前记录，包含任务、环境、代码、常数、预算、划分、判读规则和预期输入哈希。此前 015 未检验此 TRAK-10 配置，但两法共享评测读出和抽样，不能称完全独立的外部验证。

## 3. 数据和计算边界

- 继续用 [作者固定代码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7) 与 [数据清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)。数据版本为 `8aabc7644540c272f5c10d88df608de6774a0657`。检查本地已有文件，可以按原哈希恢复缺失的 015 两个输入。**唯一新增缓存为 cifar10/pool_tda_trak10.npz**，SHA-256 为 `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c`。按 015 的官方 download 和 SHA-256 校验方式单文件获取。禁用全库下载、付费服务和训练。
- 复用作者 load_pool、load_pool_tda、predictions_tda(pool, tda, [0])。核对数据、训练和查询顺序、子集摘要、方法和成员元数据。两法 g 均应为 (300,2000)，读出为 (40,300,2000)。固定版本不改源码。缓存不可得时，完成可做的 E 分解和旧表核验，其余记未测，不能换方法填空。
- 只在 015 的 400 组既有输入上计算 E 和 T 的必要统计。每组的两种方法及两种估计都使用完全相同的 100 个子集和 5 个种子。E 的 N、C 须逐行对回 015 公共表。T 用原作者流程在每个 b 的参考侧 20 个种子、全部 300 个子集上算一次校正参考 R_T，共 200 次，复用于两流。不得使用 E 的参考值代替 T 的参考值。参考与估计的种子不重叠，子集允许重合。只保存本地标量断点，支持输入绑定和中断续算。
- 用 [作者估计函数](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L65-L78) 作数值对照。在原 seed_noise(pool) 上下文中执行。E 逐行核对旧输出，T 核对作者原函数输出。每条流和方法都报最大绝对差，容差 1e−10。若不一致先查实现，仍有差异则交付故障定位，不能用错位结果作研究判断。

## 4. 一个主检验，两个解释步骤

### 主检验

每条流单独用 200 个 b 计算下式，RMS(x) 为各 b 平方均值的平方根。

- 固定倍率预测 P = k × N_T。主量 A = RMS(P − C_T)，衡量用 E 的常数预测 T 完整校正的偏差大小。
- 比较量 B = RMS(C_T − R_T)，表示原校正对其自身参考值的误差。另报 D = RMS(C_T − N_T)，表示整次校正的改动大小。列出 N_T、C_T、P 对 R_T 的 bias、样本标准差和 RMSE。报告 P−C_T 的均值、样本标准差、绝对值 P50/P90/最大值，保留反向重复。核对 C_T−C_E = k(N_T−N_E) + (C_T−kN_T) − (C_E−kN_E)。
- 本轮资源判断预先约定为两流各 200 对都有效且 A < B 和 A < D 同时成立，才把固定倍率保留为后续应比较的简单基线。否则记录是哪一侧未通过，不换系数、不改门槛。这个标准只决定是否值得保留对照，不能当作统计等效、相对真值更准、节省成本或方法获胜的证据。分母缺失时不作通过判断。

### 解释一　秩校正和噪声校正分别改变了多少

每法每个 b 输出 N、平均 Kendall tau-a 的 Tauk、经有限子集去偏的 U、普通 Pearson 的查询均值 rho、校正 Pearson 的查询均值 theta、噪声因子 F 和最终 C。用 float64。按作者实现先在每个查询上沿子集计算，再做查询平均。令 m = 100。

```text
U = ((m + 1) × N − 3 × Tauk) / (m − 2)
F = theta / rho                     若 |rho| ≤ 1e−12，沿用作者回退值 1 并计数
H(x) = 2 sin(π × clip(x,−1,1) / 6)
J(x) = 6 arcsin(clip(x,−1,1) / 2) / π
C = J(F × H(U))
```

将 T 自身的因子换成同一次抽样的 E 因子，得到 S = J(F_E × H(U_T))。比较 RMS(S − C_T) 与 A，并核对 C_T−P = (C_T−S)+(S−P)。分别报告两部分均值、方差和协方差，不把 RMS 直接相加。这个替换只作解释，不能回头改主判据或宣称更便宜。同步报告 U−N、C−U 的分布。

### 解释二　同一组训练读出为何可能产生不同的噪声因子

对每次抽样，v_q 是种子均值读出沿子集的样本方差，h_q 是各子集跨种子样本方差的平均再除以 5。两法共用这两项。p_q 是对应方法的普通逐查询 Pearson。按作者分母下限定义

```text
a_q = sqrt(v_q / max(v_q − h_q, v_q / 4))
l_q = clip(a_q × p_q, −1, 1) − a_q × p_q
theta = mean(a) × rho + Cov_pop(a,p) + mean(l)
```

协方差按查询数作分母。先核对逐查询的校正 Pearson，再核对上式。这个等式可直接看出两法共享的是 mean(a)，各自与放大系数的协方差、裁剪项可能不同。报告 mean(a)、Cov_pop(a,p)、mean(l)、分母触底数、相关系数被裁剪数。只在 rho 有效且未触发回退时才除以它解释 F。遇到零方差、常量列、非有限数，严格保留原函数行为，额外分解不可定义则标为 NA 并报数，不改动原聚合分母，不作逐查询筛选。

## 5. 交付和停止

- 在 reports/016 交付 REPORT.md、summary.csv、repeat.csv、checks.json 和必要的可复现脚本与测试。主表按流列出主判定与依据，再列解释项。逐重复表每行一个 stream,b，完整时 400 行，含 E/T 两套跨查询汇总标量、R_T、P、S、有效状态、异常计数和 E/T 配对核对结果。不要公开具体种子、掩码、训练图片编号、逐查询向量或私有路径。
- 独立公开复算只依赖公开表，不需下载训练库。重建主结果、两条流的分解、k 以及 015 对照，记录误差。测试覆盖固定倍率、相同因子、不同协方差、分母触底、裁剪、回退、缺失和配对错位。核对两次由断点导出 CSV 的一致性，不因核验重跑估计。
- 记录软件版本、实际开销、Windows 命令、失败和未测项。README、HANDOFF 更新到本轮，保留作者署名及来源，按 015 沿用数据许可。遵循 AGENTS，逐项脱敏检查，仅在授权范围内提交并推送到 L-Dramatic/PLAN-A，核对远端，不强推。到此停止，不自动启动下一轮。

## 附录　从 015 公开表复查选题依据

在 PLAN-A 根目录下执行即可。这里用另一条流估出的倍率检查近似程度，这两流共用训练库，结果属于事后诊断。016 的固定 k 只取流 0，不能用此处的交叉检验更新。

```python
import csv
import numpy as np

with open("reports/015/repeat.csv", encoding="utf-8") as f:
    rows = sorted(csv.DictReader(f), key=lambda r: (int(r["stream"]), int(r["b"])))
assert [(int(r["stream"]), int(r["b"])) for r in rows] == [
    (s,b) for s in range(2) for b in range(200)]
def read(name):
    return np.array([float(row[name]) for row in rows]).reshape(2,200)
def rms(x):
    return np.sqrt(np.mean(x*x))
N, C, R = map(read, ("naive","corrected","reference"))
assert np.array_equal(R[0], R[1]) and (N > 0).all()
k = C.mean(1)/N.mean(1)
for s in (0,1):
    n, c, r = N[s], C[s], R[s]
    print("stream, k, ratio mean and sd, correlation",
          s, k[s], (c/n).mean(), (c/n).std(ddof=1), np.corrcoef(n,c)[0,1])
    print("RMSE naive, corrected, rescaled with opposite stream",
          rms(n-r), rms(c-r), rms(k[1-s]*n-r))
    print("closest naive, farthest corrected", min(abs(n-r)), max(abs(c-r)))
x, y = N[0]-N[1], C[0]-C[1]
print("wider, RMS naive, corrected, rescaled",
      sum(abs(y)>abs(x)), rms(x), rms(y), rms(y/1.309))
```
