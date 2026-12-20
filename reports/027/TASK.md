# PLAN-A 第 027 轮 · 联合修正换一种归因方法还有效吗？

交给本地 Codex。只完成 027，结束后停止。仅用既有 CIFAR-10 缓存和 CPU，不新增训练、归因计算、数据下载或付费，不访问 MNIST、201 个留出目标、QNLI 原始缓存或其他任务库。允许只读 026 的公开结果。

## 1. 本轮要作的决定

[026 报告](https://github.com/L-Dramatic/PLAN-A/blob/18d5da5faac0c6248b3b573a0b0dd27543068a38/reports/026/REPORT.md)中，TRAK-10 在 CIFAR-10 上的平均 Pearson 评分 RMSE 从 0.003472675 降到 0.003341961，降低 3.764%。QNLI 上相对 T 虽降低 14.637%，普通 Pearson 有限样本调整 T_F 已取得 T 到 T_J 的 MSE 降幅的 99.56%。相对 T_F 仅降 0.0815% RMSE，未过线。026 的两项判定均保留。

**唯一主问题**为固定 m=100、r=5、Q=2000，在同一 CIFAR-10 / ResNet-9 经验库中把归因预测从 TRAK-10 换成 SOURCE（L=3）和 EK-FAC，冻结的联合修正 T_J 能否在两种归因方法上分别超过原四项对照和通用的整组删一 jackknife？只评价每种方法平均 Pearson 分数的误差。两种方法都必须通过。TRAK 用同一批新抽样复核，不能挽救主判。

**次问题**为评价两种方法的分差时，共同偏移会相减。绝对评分改善，能否传到两两分差？单报，不将分差精度等同于排名改善。三种方法共用同一个 Y，不能算成三套独立训练库。本轮不寻找新公式，不调系数、不挑查询数、不扫预算。

## 2. 先核验、归档、冻结

先查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md、CODEX_NEXT.md 和已有断点。实验锚点 `18d5da5faac0c6248b3b573a0b0dd27543068a38`，之后 `dce4723` 同步对话。由实验锚点按 Git 原字节归档 026 根任务到 `reports/026/TASK.md`，若已有则先比对，更新必要链接，把本文件作为根 `CODEX_NEXT.md`。不覆盖用户改动，不改旧实现、旧锁、旧数据和旧判定。020、024 仍为 stop。

| 旧文件 | SHA-256 |
|---|---|
| 026 原 CODEX_NEXT.md | `9cb932ec0468e86a0fce78e305bb2e7e2725b31b8d3c78024a1a281cf50f156e` |
| reports/026/checks.json | `843f252587c6d994693ba2557c29d672b71ecf87ff87f03cd7e2f87566a2a4fb` |
| reports/026/repeat.csv | `21533d06ec04b89bd5cdb5fa732a0a110a9020e1c18d192b7333d6bda1fd7cab` |
| reports/026/summary.csv | `905d57a3ed64973fdb054b15f7b023e1ce6bac81d9c938b6f61818c2a537eca5` |
| reports/026/decomposition.csv | `7b8bb62b084736300aed42bbb98c0b0a43a0e8dc6b8d369336da88db62a35d0c` |
| tools/score025.py | `6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685` |

运行 `python -I -S -B tools/summarize026.py`、`python -B -m unittest discover -s tools -p 'test_*026.py'` 和附录的 026 公开复核。按仓库惯例使用 .venv015，记录版本、线程和命令。新增 tools/*027.py 和小矩阵测试。用合成数据打通所有环节后，在 runs/report027 中写入唯一事前锁并回读，再打开正式数组。锁定任务与脚本摘要、环境、输入清单、计划摘要、方法、主次问题、预算、异常处置和导出格式。既有库和历史观察已知，如看过 027 新流的结果，写明范围。旧断点仅在所有绑定一致时续用。

### 只读输入

使用 vendor/corrected-lds015 的[固定源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。按本地 manifest、数据卡和 fig2.json 核验，无网络下载。仅下列文件或同 SHA 的本项目既有副本。

| 路径 | SHA-256 |
|---|---|
| runs/report015/cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| runs/report017/pool_tda_source_L3.npz | `eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2` |
| runs/report015/cifar10/pool_tda_ekfac.npz | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |
| runs/report016/pool_tda_trak10.npz | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |

沿用 tools/run017.py 与 tools/predict026.py 的核验逻辑，调用作者 load_pool、load_pool_tda、predictions_tda(pool,tda,[0])，验证与 tda.g[0] 完全相等。检查 cifar10、nested、bank_stamp、训练与查询顺序、子集摘要、方法和单元元数据、float64、有限性。记 S=source_L3[0]、E=ekfac[0]、P=TRAK-10[0]。三份 X_i 均为 (300,2000)，Y 为 (40,300,2000)。TRAK 的 10 与读出副本数 r=5 无关。缺失或冲突时不换输入，保留错误。主输入 Y、S 或 E 缺失则主判未完成，仅 P 缺失不能否决完整主判。可做部分照常交付。

## 3. 抽样、目标与隔离

沿用 026 的有限经验总体和两级有放回抽样，使用 027 新随机流。每个 b 只抽一次计划，所有归因方法、评分器、查询和诊断共用。每次抽 100 个子集位置，每个位置独立抽 5 个训练副本。子集重复出现时也重抽 5 个，保留全部重数。每个读出覆盖全部 2,000 个查询。

```python
import numpy as np
from hashlib import sha256
rows = []
for b in range(2048):
    a = np.random.default_rng([27,0,b,0]).integers(300,size=100,dtype=np.int64)
    u = np.random.default_rng([27,0,b,1]).integers(40,size=(100,5),dtype=np.int64)
    rows.append(np.r_[b,a,u.ravel(order="C")])
arr = np.asarray(rows,dtype="<i8")
assert arr.shape == (2048,601)
assert sha256(arr.tobytes()).hexdigest() == "2cd229cdcf303725e2da77d0a69df2540d419370844555c0f7f8d9d2d33a9fce"
```

只给评分器 X_i[a,:] 和 Y[u,a[:,None],:] 的观测统计量，以及 m、r。不得使用全库矩、标签、历史误差、其他 b 或其他归因方法调分。可共用 Y 的统计量。每 32 个 b 封存预测和摘要，绑定锁、输入、代码、计划切片与维度。全部可用预测在本机回读核验后，再由独立评测模块计算真值。

逐查询定义 μ[s,q]=mean_r Y[r,s,q]，使用全库 40 个训练副本。τ_i[q]=Pearson_s(X_i[:,q],μ[:,q])，在 300 个子集上枚举，τ̄_i 为全部查询平均。用中心化点积与逐列相关双算。P 的 τ̄ 应与 026 公开值 0.2540725087412649 一致。μ 不再扣方差。真值仅针对这个有限库，允许重抽与库重叠。不作无放回训练库修正，不做 W 或秩变换。

## 4. 五个冻结评分与一个强对照

对每个归因方法 i、重抽 b、查询 q 单独计算。令 x_j 为位置 j 的归因预测，y_j 为该位置五副本读出的均值，h_j 为五副本样本方差（分母 4）。A、V、Bxy 依次为 x、y 的样本方差和样本协方差（分母 99），H=mean_j h_j。原五项直接调用 `tools/score025.py` 的 `score(A,Bxy,V,H,100,5)`，保留 T、T_F、T_beta、T_L、T_J。逐查询先计算、截断，再求均分。

增加一项通用对照 T_JK。它与 T_J 是不同的估计器。记

- T_m=clip(Bxy/√[A·max(V−H/5,V/4)],−1,1)。
- 对 j=1,…,100，每次删去一个抽样位置及该位置全部五副本，保留其余 99 个位置。若同一个物理子集还出现在其他位置，其他位置保留。以分母 98 和剩余 99 个 h 的平均重算 A、V、Bxy、H，重新触底并截断，得到 T_{−j}。
- 每个查询先求 J_raw=m·T_m−(m−1)·mean_j T_{−j}，正式对照 T_JK=clip(J_raw,−1,1)。记录最终截断计数、J_raw 的越界幅度和未截断均分误差，仅以截断版作判定。不得把删一后的 T_J 或 T_F 当作 T_{−j}。

推荐用中心化和向量化删一。对任意两列 x、y，以 C_xy=Σ(x_j−x̄)(y_j−ȳ) 表示中心化交叉和。删去 j 后变为 C_xy−m/(m−1)·(x_j−x̄)(y_j−ȳ)，再除以 m−2。自乘项同理，H_{−j}=(mH−h_j)/(m−1)。必要时按查询分块，勿将所有 b 的删一张量一起落盘。检查舍入误差，异常可用直接中心化逐项核对，禁止加 ε、删查询或替换抽样。记录完整样本和删一中的方差触底、非正、截断及对应分母。真值或必需评分无法定义、非有限、丢失 b，受影响的比较记为未完成。

## 5. 主判与报告

对归因方法 i、评分器 h、重抽 b，令 e[i,h,b,q]=score[i,h,b,q]−τ_i[q]，z[i,h,b]=mean_q e[i,h,b,q]。主损失是 L[i,h,b]=z[i,h,b]²。先平均再平方。另存逐查询平方误差均值 single_mse。两者不能混用。

主判只用 i∈{S,E}。逐 b 计算 Δ[i,h,b]=L[i,T_J,b]−L[i,h,b]，h∈{T,T_F,T_beta,T_L,T_JK}。共 2×5 项配对比较。SE=sd_b(Δ,ddof=1)/√2048。不要把两个方法、2,000 个查询或 100 个删一值当独立重复。

1. 十项均满足 mean(Δ)+3SE<0，保留“在这两个额外归因方法的当前经验库上，联合修正降低均分误差”的主张。
2. 数据完整且任一项 mean(Δ)−3SE>0，停止这项统一优势主张，列明输给哪一项，保留已成立的局部结果。
3. 其余完整情形为证据不足，等号不算通过。主数据不完整优先记未完成，不补抽、不加预算。任何次诊断都不能改判。

逐方法逐对照列偏差、MSE、RMSE、绝对差、相对降幅 100·(1−RMSE_J/RMSE_h)、Δ 均值、SE、两端余量、胜负平、最强对照和极端反例编号。分母为零时报 NA 并列原值。3SE 是给定经验库下的模拟精度门槛。以原顺序每 32 个 b 为一块，同步去掉一块，剩余 2,016 个 b 重新计算 64 次并报告改判次数。去块只作稳健性诊断。P 同口径单报，必须列 T_J 与 T_JK，防止只和弱对照比较。记录两者计算时间、内存与读出预算，不能将读出复用换算为实际训练成本节省。

### 分差诊断

同时使用相同 b 的 S−E、S−P、E−P 三对，分差误差为 z_i−z_j。报告每对真值差、预测差的偏差、RMSE、MAE、严格反序与并列计数。真值并列时单列，不计反序。按 b 定义 G_h=mean_{i<j}(z_i−z_j)²，先取三对平均，再按 b 做与主判相同的配对比较，禁止把三对当作独立样本。某方法缺失时只报可用对，三对合并项未测。

对每个 h 和 b 核验恒等式 mean_i(z_i²)=(mean_i z_i)²+G_h/3。逐项报告 T_J 相对 T 与 T_JK 的风险差分解，区分共同偏移和方法间分差。若均分风险下降但 G 未降，明确写出。即使 G 降了，也不能据此声称排名更可靠。若所有方法顺序一直不变，直接记录排名没有区分度。

## 6. 工程验收、交付和停止

- 先用合成小矩阵校验两级有放回抽样、重复位置、共享选择、输入错配、零噪声、触底、截断、J_raw 越界、零方差、评分隔离、差分恒等式、配对 SE 与等号边界、断点和只读复算。逐项对照显式去行和向量化删一。另测所有方法加同一偏移时 G 不变。
- 正式预算固定一次计划、2,048 个 b，三个归因方法共用。首尾 b 的三方法用另一实现核对原评分，且固定查询位置 0、1、17、1999 显式删一核对所有 100 个位置。报告最大绝对差、失败和原因。验收核对不作为额外样本。只保留本地必要的预测和标量，不保存全体删一向量。
- 交付 reports/027/REPORT.md、summary.csv、repeat.csv、comparison.csv、gaps.csv、leave_one.csv、checks.json、必要代码与测试、只读复算入口及 HANDOFF.md。repeat.csv 每行 (i,h,b)，完整时 36,864 行，含评分均值、目标均值、z、single_mse、有效分母与异常计数。T_JK 行要含 J_raw 均分、越界计数及幅度。公开表足以复算主判、分差、共同偏移、反例与去块。留足精度，独立复算，双导出逐字节一致。
- 报告首段直答 S、E 是否都通过，分别输赢哪个最强对照，分差是否也改善。附录复核另放 027 报告的“026 事后分析”小节，勿改写 026。公开仓库遵循 AGENTS.md 和许可，逐查询读出、身份、抽样索引、缓存、私有路径、原始聊天和密钥均留本地。获授权时才提交推送脱敏结果，核对远端，不强推。到此停止，不启动 028。

## 附录 · 复核 026 平均多少个查询会改变效果

这是 026 完成后的探索，不参与 027 主判，也不据此挑选 k。固定某 b 的 Q=2,000 个逐查询误差，均值为 z，平方均值为 s。若从 Q 个查询均匀无放回抽 k 个，评价这 k 个查询自身目标的均分，则子集均值的期望为 z，方差为 (Q−k)/(k(Q−1))·(s−z²)。故条件期望平方误差恰为

**R_b(k)=z²+(Q−k)/(k(Q−1))·(s−z²)。**

这里抽的是查询。训练子集及副本仍用 026 的有放回方案。此式已经平均了随机查询选择，不需要额外重抽。它不描述特定固定子群的表现，也不用于估计全库均值。可用小矩阵枚举所有查询组合核验。以下只读脚本在仓库根执行。

```python
import csv
from itertools import groupby
import numpy as np

with open("reports/026/repeat.csv",encoding="utf8",newline="") as f:
    rows = list(csv.DictReader(f))
names = ["T","T_F","T_beta","T_L","T_J"]
assert len(rows) == 20480
for bank in ("cifar10","qnli"):
    groups = [sorted((r for r in rows if r["bank"]==bank and r["method"]==n),
                     key=lambda r:int(r["b"])) for n in names]
    for g in groups:
        assert [int(r["b"]) for r in g] == list(range(2048))
        assert all(int(r["q"])==2000 for r in g)
    def array(field):
        return np.array([[float(r[field]) for r in g] for g in groups])
    full = array("z")**2
    single = array("single_mse")
    out = []
    for k in range(1,2001):
        w = (2000-k)/(1999*k)
        risk = (1-w)*full+w*single
        d = risk[-1]-risk[:-1]
        a = d.mean(axis=1)
        t = 3*d.std(axis=1,ddof=1)/np.sqrt(2048)
        gate = ("win" if (a+t<0).all() else
                "lose" if (a-t>0).any() else "uncertain")
        out.append((names[int(risk.mean(axis=1).argmin())],gate))
        if k in (1,50,100,200,500,1000,2000):
            r = risk.mean(axis=1)
            print(bank,k,names[int(r[:-1].argmin())],100*(1-np.sqrt(r[-1]/r[:-1].min())),gate)
    for j in (0,1):
        start = 1
        for value,run in groupby(row[j] for row in out):
            end = start+len(list(run))-1
            print(bank,j,start,end,value)
            start = end+1
```

核对以下结果。CIFAR-10 的点估计最佳项依次为 1–14 的 T_L、15–84 的 T_beta、85–2,000 的 T_J。逐点同时过四项 3SE 的区间为 131–2,000。QNLI 的 T_J 从 9 开始点估计最小，但逐点同时过线仅在 11–95，且相对最强对照的 RMSE 降幅均小于 0.023%。两个区间没有交集。逐点判据没有校正扫描多个 k 的选择，不能把边界当普遍阈值，更不能当作独立验证。
