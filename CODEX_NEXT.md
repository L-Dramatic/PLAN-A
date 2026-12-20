# PLAN-A 第 014 轮 · 离线收尾，现有训练能分辨方法差吗？

在 [L-Dramatic/PLAN-A](https://github.com/L-Dramatic/PLAN-A) 原工作区完成。**新增训练为零。** 013 的预算判据未通过。关闭“F 带来稳定排名收益”的验证分支。保留两面板上固定线性量方差下降的结论。本轮不寻找替代胜负标准，只诊断 6 次平均后的噪声和可跨重复复现的信号各有多大，并给出可从公开表独立重算的收尾记录。

只读 011、012 已有缓存与冻结输入。不得重训、重算归因、换方法、换面板、触碰 201 个留出目标、使用付费服务或启动下一轮。两面板分开，保持原 297 个目标和 20 个删除身份。不按效果、数字或贡献大小筛选列。本轮全部为事后探索。结论不覆盖其他模型或任务。

## 一、先确认输入

1. 检查 Git 状态、分支、远端，读 AGENTS、HANDOFF 和 [013 报告](https://github.com/L-Dramatic/PLAN-A/blob/760c147a25addb62cfee2ceeb8d89b47a43092a8/reports/013/REPORT.md)。实验提交 `760c147a25addb62cfee2ceeb8d89b47a43092a8`，之后 `2ed8757` 同步了对话。保留后续修改。原 013 任务 SHA-256 为 `682d5169a6d0c8b8a905c41e839c037ee9b65f8bb8992adabe300bfc786945bc`。根任务若吻合，原字节存入 `reports/013/TASK.md` 并更新报告链接后才将本文设为根任务。否则保留根任务，把本文放进 `reports/014/TASK.md`，不覆盖同名不同内容。
2. 核对 `reports/013/checks.json` 的 SHA-256 为 `80f12ee29d97199546ad27dfb5dbb10391a575e1f718260ade523103af8d655a`，检查 013 的任务、脚本与五张表哈希。保留旧代码、锁与断点。运行 `python -B tools/export_pair_supplement.py` 与 `python -B tools/summarize013.py` 做公开核验，原环境执行 pip check 与单元测试，记录 161 项基线的实际结果。
3. 新增脚本和测试以 014.py 结尾。记录脚本、输入、任务、口径和环境哈希，使用全新输出目录。优先复用 `freeze013.load()` 的只读迭代器。它返回 tag、source、y、a、b、test_labels、train_labels。若某轮不完整，标记该轮未测。能独立核对另一轮时，可使用 `export_pair_supplement.inputs` 和原有摘要只读复算。哈希有冲突先排查，禁止绕开校验。即使原始缓存不在，也要完成第五节可从公开表复算的部分。

## 二、只看两个预先指定的量

主读出仍为负真类 log odds。两侧 L 为保序压紧 C 与末图补位 F。A 为原始 TRAK-10，B 为十模型特征余弦。Y 形状为 [2,12,20,297]。以 float64 沿被删训练图 i 对每次读出中心化，得 z。冻结分数差 v = xA−xB。定义 G = Σ_i v_i z_i，同时核对用 Y 直接算出的投影。核对 012 主表 V 及 013 的原始 B6。保持原来每轮各自的面板和分数。

- **主诊断 X=G**。每个重复、每个目标一个标量。估计 Q_G = mean_t (E_r G_rt)²，描述两种分数与期望读出之间可复现的投影差有多大。
- **解释性对照 X=z**。每个重复、每个目标一个 20 维向量。估计 Q_z = mean_t ‖E_r z_rt‖²，描述不同单图删除条件之间可复现的读出差异有多大。这里沿删除身份去掉了当次共同偏移，不代表相对全量模型的绝对删除效应。

固定单个删除身份时，两种排布下训练序列的边际分布相同，因此 G 和 z 的总体期望分别在 C、F 间相同。两侧共享随机数，**同一个 r 的 C 和 F 不独立**。这里只用不同 r 的乘积估计可复现信号。Q_z 与 Q_G 的方向和尺度不同，不将两值直接相除。Pearson 归一化能改变数值方差，但在范数为正时不会改变单目标 G 的符号。不要把 013 的结果简单归因于归一化。

## 三、一次性估计信号与噪声

对每个面板、每个 X 分别做。r 始终是完整配对训练重复，n=12。令 W_r=(X_Cr+X_Fr)/2。对 L、M 取 C、F、W 定义

```text
K_LM(r,s) = mean_t < X_Lrt, X_Mst >
Q_LM      = mean_{r != s} K_LM(r,s)
V_L       = mean_t sum_k Var_r(X_Lrtk)           # ddof=1
```

标量 G 仅有一个 k。保留 132 个不同重复的有序对，绝不把同一 r 的跨排布乘积计入 Q_CF。四个输出 Q_CC、Q_FF、Q_CF、Q_WW 估计同一个总体量，结果可以不相等。**以 Q_WW 作为主展示**，其余三个用于检查对评分来源的敏感性。核对以下等式。

```text
Q_WW = (Q_CC + Q_FF + 2 Q_CF)/4
Q_LL = mean_t ‖mean_r X_Lrt‖² − V_L/n
V_L  = mean_{r<s} [K_LL(r,r)+K_LL(s,s)−2K_LL(r,s)]/2
```

三步独立实现。先用重复对直接内积，再用样本均值平方减噪声项，最后用附录总和公式。核对 X=G 时每一对的距离与原 half_sq_G、V 与原主表一致。仅作为计算校验，可按 v 的平方范数加权 z 的逐目标 V 再除以 19，核对 012 全排列线性参照。主对照 Q_z 始终不加权。

- 并列给出 Q_WW、Q_CC、Q_FF、Q_CF 和两侧 V_C/6、V_F/6。后两项估计平均 6 个独立重复时的噪声均方量。这里只比较同一种 X 的量。不要把 V_W/6 当成与单侧等成本，W 使用了两侧已存在的输出。
- 同步去掉每个完整重复一次，用剩余 11 个重算所有量。展示最小、最大、正负平计数和原 12 行。负 Q 原样保留，不截零、不开方、不算需要小分母的比值，不用结果决定采用哪一侧。若 Q 不稳定，表述为“在当前预算下未能稳定分辨”，不能声称真实信号为零。
- 若 Q_z 在两轮方向稳定而 Q_G 不稳定，说明可测的删图差异未必落在这两个方法的差方向。如果两者都不稳，记录现有预算的辨别局限。如果两者都稳定为正，也只说明某些目标存在可重复的投影差，仍不能证明 F 更常判对。报告所有面板不一致之处。内积单位是相应量的平方，不能换算成准确率。
- 132 个配对、多个划分和目标共享模型，不能当作独立重复。既有 013 判据保持不变。任何结果都不启动新训练。

## 四、公开最小充分信息

- `reports/014/repeat_inner.csv` 每轮、每个 X、每个 r,s 各一行，含面板、X、r、s、目标数、K_CC、K_FF、K_CF。r=s 的对角项要保留用于均值和方差重建，在计算 Q 时排除。K_FC(r,s)=K_CF(s,r)。聚合前核对完整目标顺序。完整时共 2×2×12×12=576 行，无逐目标、逐被删图或 ID 明细。
- `summary.csv`、`leave_one.csv`、`checks.json`、`REPORT.md`、必要脚本与测试。只靠公开内积表重建全部 Q、V、去一与 6 次噪声项，同缓存计算一致。不得将某个目标的值拆出来。脚本默认只读公开表，需指定新目录才从原缓存生成。公开核验尽量仅依赖 NumPy，避免导入模型训练模块。记录实际误差、失败、未测和Windows 复算命令。两次从缓存新建输出比较字节。更新 README、HANDOFF，不改旧统计或预算判定。
- 测试覆盖常量信号、零信号、负估计保留、同 r 两侧完全相同、反号、配对同步重排、内积对称与交叉转置、缺失、非有限和去一。用旧 `reports/012/repeat.csv` 的主读出 G 列当单一目标做代码回归，Q_WW 应分别为 011 的 +0.00035740719841 和 012 的 −0.00024383431941，绝对容差 1e−11。**这两个数字是跨目标先平均再平方的验证值，不能当作逐目标 Q_G。**
- 原始 logits、模型、具体身份、逐例读出、私有路径和聊天保留在本机。按 AGENTS 交付，仅在获得用户授权时提交和推送至 L-Dramatic/PLAN-A。禁止强推。该分支到此收尾，不自动转成新实验或重复挑选指标。

## 五、公开表敏感性回归与文献界限

只读 `reports/013/digit_diagnostics.csv` 的十个互斥单数字行，按 n_G 加权重建 B6，按 n_d 重建 ΔP。逐一临时将一个数字的权重置零并重新归一化，其他目标等权。011 只有不计 8 时 B6 从正变负，约为 −0.001515。012 只有不计 1 时从负变正，约为 +0.000540。ΔP 在两轮各自的十种操作下均保持该轮原方向。收录一小张表或报告段落即可，仍以原 297 个目标为判定依据。另核对 `leave_one.csv` 中每面板去一 B 的平均等于完整 B6。每项用 6 个预测重复和 1 个线性评分重复，完全枚举时该等式由组合对称性决定。

研究背景可参考 Vary、Mousavi-Hosseini、Grosse 的 [Efficient and Accurate Causal Validation of Training Data Attribution](https://borowiecki.dev/pdf/2611.19451) 第 3.1 节及附录 D.1。已有工作讨论 LDS 中的重训练噪声、共享种子与跨子集中心化。此处只分析固定单图删除面板中两种排布及同一分数差方向的可辨识性。不能声称首次用跨重复信息估计信号，不能把文中的独立子集假设直接用于本面板。

## 附录　NumPy 复核实现

X=G 时传入 `g[...,None]`。X=z 时将 [2,n,20,T] 转置为 [2,n,T,20]。q 顺序为 CC、FF、CF、WW，v 顺序为 C、F、W。

```python
import numpy as np


def signal(x):
    """x [2, n, T, K]. Linear contrasts use K=1. Axis 0 is C, F."""
    x = np.asarray(x, dtype=np.float64)
    if (x.ndim != 4 or x.shape[0] != 2 or x.shape[1] < 2 or
            min(x.shape[2:]) < 1 or not np.isfinite(x).all()):
        raise ValueError("shape or missing values")
    n = x.shape[1]
    def cross(a, b):
        return ((a.sum(0)*b.sum(0)-(a*b).sum(0)).sum(-1)/(n*(n-1)))
    c, f = x
    w = (c+f)/2
    q = np.stack([cross(c, c), cross(f, f), cross(c, f), cross(w, w)])
    v = np.stack([y.var(axis=0, ddof=1).sum(-1) for y in (c, f, w)])
    chk = np.stack([(y.mean(0)**2).sum(-1) for y in (c, f, w)]) - v/n
    np.testing.assert_allclose(chk, q[[0, 1, 3]], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose((q[0]+q[1]+2*q[2])/4, q[3],
                               atol=1e-10, rtol=1e-10)
    return q.mean(1), v.mean(1)
```
