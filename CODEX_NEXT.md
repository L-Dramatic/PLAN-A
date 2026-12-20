# PLAN-A 第 022 轮 · 同一批训练输出，分组评分的偏移会随子集数翻倍而减半吗？

交给本地 Codex 后执行。先查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md、当前任务和断点。只读现有 CIFAR-10 / ResNet-9 输出库与 TRAK-10 归因缓存，CPU 计算。新增训练、归因重算、下载和付费均为 0。不用 MNIST，不接触 201 个留出目标。禁止调参和补抽。完成即停，不启动 023。

## 1. 唯一主问题

固定每行同一批 20×200 份模型输出。在 TRAK-10 上，先把每个子集的 20 个训练副本分成四组分别评分再平均，相比直接合用 20 个副本评分，完整校正分数 C 是否会偏高？把 200 个子集分为两个 100 个子集的面板再等权平均，这个相对偏移是否变成约两倍？

这里变动的是**评分前如何分组**。四种算法路径都覆盖同一组 4,000 份模型输出。每条路径内每一份恰好用一次。底层训练模型、归因预测、查询与训练预算均不变。m 是每次调用评分器时包含的子集数。

保持 019、020、021 原判。020 的公式检验仍为 stop。本轮不再用选哪五个副本来选公式。用已有 TRAK-10 做同库、跨归因方法检验。020 的 T 单组和全组结果已经看过，新增块和半面板结果尚未看过。不能写成新数据集独立复验。

## 2. 冻结前已见的 SOURCE 现象

参阅 [021 公开报告](https://github.com/L-Dramatic/PLAN-A/blob/6ad457d07f1125fc3a289a2da2697df08fd231a3/reports/021/REPORT.md)。互换主检验通过。以下为看完报告后按 020、021 公开表配对的**事后发现**，附录可独立重现。

- 每行用 I、B1、B2、B3 四个互斥五元组分别评分，取四个分数的算术平均，再减去同一行用 J 的 20 个副本直接算的分数。完整校正 C 在两流各 200/200 行为正，相对均分差为 +0.309035% / +0.316274%。但 400 行中有 387 行至少一个块的分数低于 J。swap 不属于四块。
- 普通 Pearson 均值 rho 的差在 400 行全负，经过噪声校正的 Pearson 均值 theta 全正。跳过秩去偏的 A 仍全正。无方差触底的 385 行也保留 C 的方向。可把定位提前到噪声校正阶段，尚未分清其内部机制。不能把原论文的有限子集秩校正定理当作整个非线性评分在分组下可交换的保证。
- 第 020 轮 H 的两流相对均分差变成 −0.025941% / −0.018547%，逐行差 159/400 为正。G 全负。对历史参考 R，分块 C 比直接 C20 的 RMSE 升高 5.887% / 7.102%。分块 H 对比直接 C20 的降幅分别为 +0.596% / −1.001%。请区分组间一致性与到参考的误差。
- [作者代码](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/src/corrected_lds/pools/runner.py#L42-L49) 的 nested 训练种子是 50000 + 10000 × 副本行号 + 子集编号。I、J 所选的是库的副本行号。不同子集的同一行用的是不同训练种子，不能推断存在跨所有子集的“好种子”。

## 3. 历史归档与输入冻结

1. 实验锚点 `6ad457d07f1125fc3a289a2da2697df08fd231a3`，其后 `7cab0ac` 同步了对话。保留用户所有修改。从 Git 原字节将 021 根任务归档为 reports/021/TASK.md，修复旧报告和交接中相应链接，再将本任务安放于根 CODEX_NEXT.md。若旧根文件已替换，从历史提交取原文。冲突保留双方。旧结果、旧锁和旧代码不可重写。
2. 核验下表、两轮 checks 中的脚本、依赖、文件摘要和历史锁。跑 020、021 公开复核与回归测试、附录复算。用 .venv015 与作者版本 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`。仅加载 runs/report015/cifar10/pool.npz 和 runs/report016/pool_tda_trak10.npz。核对 020 frozen.files、bank、inputs.T。T 为 TRAK-10 第 0 个单元，内含 10 个成员，禁止再平均其他单元。验证 nested、40×300×2000、预测 300×2000、float64、查询顺序、子集顺序、训练顺序与数值有限性。
3. 使用新的 tools/*022.py、runs/report022 和 reports/022。首次评分前，冻结任务、脚本及依赖、输入、环境、抽样计划、预算、阈值和失败处理，持久化并回读。每个断点绑定锁、整行计划摘要、流、b、面板和组别。续算只补缺失，哈希冲突即停。若缺缓存，标未完成并报告，不下载或补训练。

| 历史文件 | SHA-256 |
|---|---|
| 021 原 CODEX_NEXT.md | `95a57cded4655e90d0fa3133802f247432bfa09a3f4345e4a62d9305b44a2f77` |
| reports/021/checks.json | `71cd1dcfa285ab2c440dd070b36292b0deb3a4ac6f16191b45cf082de6c0b025` |
| reports/021/repeat.csv | `916fd3084755d7c847e4bd0cb458b48e627995acae35cdf0d6f64aef2f460836` |
| reports/020/checks.json | `c2127ca92b3dc858759c9b33d8844f8d2436c86b5a593d8215011ba4d7785d5f` |
| reports/020/repeat.csv | `06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146` |

## 4. 抽样和精确预算

逐行沿用 021 两流各 b=0…199 的已验证计划。可通过 freeze021.plans(setup()[1], pins020) 重建，取返回的第一项，核对 021 计划 SHA。每行执行下列操作。行号均保持原有顺序。

```python
a, b = map(int, row021[:2])
M, groups = freeze021.split(row021)
parts = np.sort(np.random.default_rng([22,17,a,b]).permutation(M).reshape(2,100), axis=1)
row022 = np.r_[row021, parts.ravel()]
```

M 为 020 的 200 个子集。左右半面板 L、Rhalf 为 parts 的两行，互不相交且并集为 M。两个半面板必须使用完全相同的 I、B1、B2、B3、J。四块互斥且并集等于 J，J 与 ref 不交。不要使用 019 的旧 100 个子集。对每流 200×467 计划按小端 int64、C 顺序求 SHA-256。

| 流 | 计划 SHA-256 |
|---|---|
| 0 | `93d33c5cb42ca98ccbded3903c3abdca2df5b147cbdfa83c32fdd156db3f21d4` |
| 1 | `9b62e507b43635464ace903020699791d4bdafd1b33574891153ae5a1d18266d` |

| 评分面板 | 复用 020 的 T | 新评分 | 新行数 |
|---|---|---|---:|
| M 整体，m=200 | I、J | B1、B2、B3 | 1,200 |
| L，m=100 | 无 | I、B1、B2、B3、J | 2,000 |
| Rhalf，m=100 | 无 | I、B1、B2、B3、J | 2,000 |

总共 6,000 条逻辑评分，复用 800，新增上限 5,200 次 CPU 缓存评分。按 (T,m=200,r,stream,b) 读旧表，估计字段白名单排除参考 R。对 021 同一面板、同一组的 SOURCE 公开行交叉核对只依赖训练读出的量，如 lambda、触底数，勿用 SOURCE 的相关结果替代 T。

- 切片为 `g_T[panel]` 与 `pool.margins[np.ix_(group,panel)]`。沿用作者 _heldout.seed_noise(pool)、stacked、CLIP=2、全部 2,000 查询。每一片独立估计噪声、秩与转换因子。先算每片完整分数，再平均分数。
- m=200 复用 components020.components。m=100 可在新脚本以 components019.observe 和 020 的公式实现通用版。保持 m 相关的形状、U=((m+1)N−3K)/(m−2)、Kendall 分母 m(m−1)/2、方差 ddof、触底、截断和回退规则。沿用 components020.candidate(m,r,...) 计算 H。不要改历史脚本。两流 b=0、199 的新切片独立核验秩与逐查询公式。若复用 019 的组件，注意其中同名 D 与 020 的含义不同，本轮无需 D。

## 5. 先锁定主判定

对每个分数 X、每流每个 b、每个 panel，令 B(panel) 为四块 X 的平均，P(panel) 为直接 J 的 X。以下写法省略流和 b 下标。

```text
B200 = B(M)                              P200 = P(M)
B100 = (B(L) + B(Rhalf))/2               P100 = (P(L) + P(Rhalf))/2
d_m(b) = Bm(b) − Pm(b)
g_m = 100 × (mean_b Bm / mean_b Pm − 1)
```

每档每流各 200 对。只对组分数先平均，再对 b 求均值，最后做比值。不得平均行比值、半面板比值或两流比值。两档 g 单位为 %。**主分数仅为 T 的作者完整校正 C**。

事前工作预测为偏移约与 1/m 成比例。用 2 的上下各 25% 作为本轮研究取舍的容忍带，属于人为预设的实用界限，不是置信区间或理论定理。每流的三项余量为

```text
g200
g100 − 1.5 × g200
2.5 × g200 − g100
```

- 仅两流六个未舍入余量均严格为正才**保留近似倍数关系的线索**。只能称两个尺度与该预测相容，不能确认函数形式。报告两流的 g100、g200、倍数和余量。
- 任一余量不大于零则**停止近似倍数主张**。若两档同为正但倍数不符，单独保留方向观察。不得改用 theta、H、任一流或新划分替代主判。若分母无效、绝对值 ≤1e−12、配对不足或 C 缺失，标未完成。无效或极小的倍数分母标 NA。保留所有异常，不删除或替补。辅助项缺失不改变有效主判。
- 每次两流全部条件同步去掉同一 b，重算 200 次，报告余量范围、变号与触零数。只衡量单行敏感性。预测、主判、去一与摘要落盘回读后才为辅助分析连接旧参考。

## 6. 预定诊断与交付

1. 逐流、逐档报告 rho、theta、N、A、C、H 的 g，d 的均值、标准差、分位数、极值、正负平计数，以及四块中至少一块低于 J 的行数。m=100 的逐块比较对同名块先跨两半平均。单列无触底、无截断行的计数与方向，保留全表为主。H 在 m=100、200 各用对应 m。另报 C 和 H 的 g100−g200，避免仅从差距缩小推断更准确。
2. 辅助比较到既有参考 R 的误差。按 020 的 T 与 b 核验 R 在流和 r 间一致。每流每档报告 B(C)、P(C)、B(H)、P(H) 各自到 R 的 RMSE、均值误差和标准差。R 是历史高预算估计，具有噪声且共享公式。无论结果如何都不改判。无须新算 R。
3. 测试覆盖两半错配或重叠、少块、重复键、J 混用、跨流错位、先后平均顺序、正负号、阈值等号、缺失、断点和旧结果回归。只用公开表的独立脚本重建主表、全部去一、异常与主要辅助结果。双导出验证一致。
4. 在 reports/022 保留 REPORT.md、summary.csv、repeat.csv、leave_one.csv、checks.json 和必要诊断表。逐片键为 stream、b、panel、group，保留 m、r、N、K、U、rho、theta、F、lambda、C、A、H、触底与裁剪等诊断、有效性与缺失原因。复用项可精确链接至旧表。更新 HANDOFF.md，记录输入版本、命令、预算、失败、反例和停止条件。
5. 共享库和重复抽样不构成独立实验。不要推断训练成本降低、评分排名改进、发现作者错误或跨数据集成立。若主判通过，下一步才考虑在独立任务库冻结外部预测，本轮不启动。遵循已有发布授权，逐项检查暂存文件，脱敏后提交允许公开的内容。不推送缓存、原始输出、种子及子集清单、权重、原始聊天或私人路径。不强推。交付时说明提交与远端核验结果或实际阻塞。

## 附录 · 独立复算 021 后的公开表观察

在仓库根运行。只依赖 NumPy 和公开 CSV。这里读取的是已经发布的 S 历史参考，不向 022 注入任何参考。

```python
from pathlib import Path
import csv
import numpy as np

def read(tag):
    with Path("reports",tag,"repeat.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))

old,new = read("020"),read("021")
def take(group):
    if group in ("I","J"):
        r = 5 if group=="I" else 20
        rows = [z for z in old if z["method"]=="S" and int(z["r"])==r]
    else:
        rows = [z for z in new if z["stage"]==group]
    rows.sort(key=lambda z:(int(z["stream"]),int(z["b"])))
    assert [(int(z["stream"]),int(z["b"])) for z in rows]==[
        (s,b) for s in range(2) for b in range(200)]
    assert all(z["valid"]=="1" and int(z["m"])==200 for z in rows)
    keys = ["rho","theta","A","C","H","G","floor","clip"]
    if group=="J":
        keys.append("R")
    return {k:np.array([float(z[k]) for z in rows]).reshape(2,200) for k in keys}

full=take("J")
pieces=[take(name) for name in ("I","B1","B2","B3")]
def blocks(k):
    return np.stack([p[k] for p in pieces],axis=1)
def avg(k):
    return blocks(k).mean(1)
def g(x,y):
    return 100*(x.mean(1)/y.mean(1)-1)
for k in ("rho","theta","A","C","H","G"):
    delta=avg(k)-full[k]
    print(k,g(avg(k),full[k]),(delta>0).sum(1),delta.min(1),delta.max(1))
print("at least one lower",(blocks("C")<full["C"][:,None,:]).any(1).sum(1))
clean=(blocks("floor").sum(1)+full["floor"]+blocks("clip").sum(1)+full["clip"])==0
print("clean",clean.sum(1),((avg("C")>full["C"])&clean).sum(1))
def rmse(x):
    return np.sqrt(((x-full["R"])**2).mean(1))
for k in ("C","H"):
    print(k,"RMSE reduction vs direct C20",100*(1-rmse(avg(k))/rmse(full["C"])))
swap=take("swap")
for k in ("C","H","G"):
    print(k,"swap",g(swap[k],full[k]))
```
