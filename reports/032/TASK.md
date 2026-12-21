# PLAN-A 第 032 轮 · 相同读出预算下，改变抽样方式会改变总误差更低的配置吗？

给本地 Codex。只执行 032，完成后停止。仅使用已有 CIFAR-10 和 QNLI 训练输出及 TRAK 缓存，单机 CPU。新增训练、归因重算、实验数据下载、付费均为零。禁读 MNIST、201 个留出目标、GPT-2 或其他任务的缓存。不要新建任务仓库、修改账号配置或改造交接流程。

## 1. 研究问题和事前承诺

[031](https://github.com/L-Dramatic/PLAN-A/blob/65891edfeed080e2c220a8c409242e816b68b86a/reports/031/REPORT.md) 的唯一主判通过。CIFAR-10 单元 0 在 2,000 个查询上，平衡重复模式后 TRAK 的 A、B 方差优劣翻转，总均方误差仍支持 B。QNLI 仍支持 A。保持原判。附录是读取 031 后的事后分析，必须标明 500 这个查询数的来源。

**唯一主问题**为 CIFAR-10 / ResNet-9 / TRAK-10 上，用新重抽流、固定归因单元 2、3、4、5，评价从 2,000 个查询中均匀无放回抽取 500 个查询自身的均分，四单元等权平均的 MSE 是否在 W 选 B、在 L 选 A？

这里有两个不同的 500。训练读出预算固定为 500 份，A=250 个子集位置各取 2 份，B=100 个位置各取 5 份。查询数 k=500 是用多少个查询计算平均 Pearson。每次读出同时覆盖查询。单元分别独立评分后平均损失，禁止先平均归因预测、分数或有符号误差再平方。各单元共享抽样，统计分母仍是每库 2,048 个 b。四单元固定取相继的编号，不选表现最好的单元。新随机数和单元仍来自同一个经验库，不能宣称独立新训练或全新数据集。

保留两条对照。位置内无放回且修正扣噪的 N 用于检验一个简单方案能否得到同样甚至更低的风险。QNLI / BERT-base / TRAK-5 固定作为另一噪声环境的对照。二者皆不挽救主判。不额外引入试跑、Jackknife 评分、N0、新公式调参或新查询数搜索。

## 2. 归档和隔离

先查分支、Git 状态、远端、AGENTS.md、HANDOFF.md、已有锁、断点和用户修改。实验锚点 `65891edfeed080e2c220a8c409242e816b68b86a`，随后 `dabff46` 仅同步脱敏对话。将 031 原 CODEX_NEXT.md 按 Git 原字节归档为 `reports/031/TASK.md`，已有则比对。只维护必要链接，以本文件作为根 CODEX_NEXT.md。保留旧锁、数据、代码、判断与已有修改。020、024、029 仍为 stop，027、030 仍为证据不足。若已完成 032 则只回报，不重跑。

| 历史文件 | SHA-256 |
|---|---|
| 031 原 CODEX_NEXT.md | `789239235006985bf8a87fe50f9f02237460f44b9a1667cc249587cba97ca228` |
| reports/031/checks.json | `0024f547460810794e9b7a4c004eaf2cf2bd2fdfea5de6f77a5fcd39ec58efcc` |
| reports/031/forecast.json | `b22acab4fd2ad58bcebecd4ddd912a46c691c6f10d1544fdd627c5011fefd382` |
| reports/031/repeat.csv | `1b04b46c88acc92661ad95bb319194a2f68a272e8e3621f6478a22cc0ccf23ea` |
| reports/031/summary.csv | `f399118fdf2c0ce3d50f53750c8b5be31c115a61243e928b19bb8e5cf604b209` |
| tools/freeze031.py | `5dee67c67cb97fd8e8c7291093d6e5d334fbbcc9dc7f70af1b6dbfc5712754fe` |
| tools/predict031.py | `fa832bab70a760f8fd26c6df1b310674ecbc81cfa44dd1a85f966a70226e3f3e` |
| tools/forecast031.py | `2726f16f05643d4d203240d38b9e7e060f932cbdcb341cd5b3eee4d46e1dbc55` |

先跑 `python -I -S -B tools/summarize031.py`、`python -B -m unittest discover -s tools -p "test_*031.py"` 和文末附录。新增 tools/*032.py，沿用 .venv015、NumPy 2.3.5、float64、CPU 单线程。按[作者固定源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)与[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)核验。数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。

| 只读缓存 | SHA-256 |
|---|---|
| runs/report015/cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| runs/report016/pool_tda_trak10.npz | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| runs/report023/qnli/pool.npz | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| runs/report023/qnli/pool_tda_trak5.npz | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |

1. 小矩阵通过后、加载正式数组前，在 runs/report032 写入并回读事前锁，绑定任务书、代码与依赖、已有观察、输入、采样摘要、128 组查询摘要、判据和全部分析。记录是否曾在旧工作中见过这些单元。不要将本轮称为事前未知 k 的盲测。
2. 逐库核对 nested、bank_stamp、训练和查询顺序、子集摘要、方法、单元类型、特征数、维度和有限性。CIFAR 的 Y[R,M,Q]=[40,300,2000]，TRAK-10 共 50 个单元。QNLI 对应 [20,400,2000]、TRAK-5 共 20 个单元。通过 load_pool、load_pool_tda 与 `predictions_tda(pool,tda,[u])` 逐单元取 X[M,Q]，核对等于 tda.g[u]。不得一次传四个编号做集成。不要调用会写旧目录的旧入口。
3. 全库模块只计算真值和第 4 节预报。不读取新计划上的风险。封存 forecast.json 和本地真值，回读后再开始评分。评分模块只用当次观测和指定常数，不能读取真值、预报、旧回归或查询面板来调整评分。按库、配置、每 32 个 b 分块，绑定代码、输入、计划切片、单元、维度、两次封存和摘要。预测完整回读后再评测。
4. 正式评分为 2 库 × 2 档 × 3 方案 × 2,048 次，每次共用观测计算 4 个单元。按块流式处理。工作区足够时预测数组共约 1.57 GB。缺某库先独立处理另一库，缺单元如实记缺，不能缩小主判分母。允许仅复用完全匹配的断点。失败、缺 b、零核心方差、非有限、摘要冲突均不得补抽、换单元或覆盖。

## 3. 固定抽样设计

在新脚本中按已校验的 `tools/freeze031.py` 原样实现 table、balance、moments、plans。只把 plans 内的种子前缀 `[31,R,b,j]` 改为 `[32,R,b,j]`。保持 j=0…4 的调用顺序、permuted 和 permutation 区别、K=R⁵、平移和模式排序，计划每行依次为 b、250 个位置、A 的 W/L/N 各 500 个编号、B 同样三组，矩阵形状 (2048,3251)，按 C 顺序以小端 int64 字节求 SHA-256。不要调用带旧 PIN 的 get_plan。A、B 配对，共用前 100 个位置。重复的物理子集在新位置重新取副本。相同库内所有单元、查询与诊断共用计划。

- W 每一位置的 r 个编号独立均匀有放回，各位置独立。
- L 沿用平移格点与随机秩。每个位置的有序 r 元组与 W 同分布，位置间依赖改变。D 是同一位置内同编号无序槽位对的总数，三份同号贡献三对。L 平衡的是重复模式，不能断言非线性评分的变化全部由 D 单独造成。
- N 每位置独立无放回取 r 个副本，子集位置仍有放回。按有限总体修正。它与 W 同时改变了位置内分布和扣噪，不用 W 与 N 的差识别单一原因。

另固定 128 组各 500 个查询。每组内部无放回，组间可重叠。第 h 组在全部 b、配置、方案和单元中固定不变。这是次诊断，不能替换主判的解析期望。

~~~python
import numpy as np
from hashlib import sha256
def panels(R):
    p=np.asarray([np.random.default_rng([32,R,9000,h]).permutation(2000)[:500]
                  for h in range(128)],dtype='<i8')
    assert p.shape==(128,500) and all(len(set(v))==500 for v in p)
    return p,sha256(p.tobytes(order="C")).hexdigest()
~~~

| 库 | 训练读出抽样计划 | 查询组计划 |
|---|---|---|
| CIFAR | `a9e2f7c17a1abcfb08230f5244bf9c08c7953e471607d2c70253bf71373d783a` | `17832a2c6e718d93fa8f3e21975a587b0b6dbced78523868daa338a9c6edc046` |
| QNLI | `bb007b3e788ddfc797c6d6f4442177bfeaf0b0cb375bc9b64331f14689afcaea` | `b0c3d5c6ceb7b0c60d5508a4d75f6908c90202d85410b4bb7619fbc85ec6cf8b` |

以上摘要已用 NumPy 2.3.5 检查。若不符先排查生成器、字节序和索引顺序，不得改写预设摘要。具体序列及查询编号留在本地。

## 4. 冻结理论预报

预报唯一针对从 W 改为 L 时 **A−B 差值的变化量**。预报材料来自全库，不能称为只用 500 份读出就能执行的选择器。对各库和各单元分别计算。

1. 逐子集 μ=mean_t Y，逐查询 τ_q=Pearson_s(X,μ)，真值均分为 mean_q τ_q。μ 不再扣噪。用中心化点积和独立相关双算，误差应 ≤10⁻¹¹。令 λ_q=mean_{s,t}(Y_ts,q−μ_s,q)²/Var_s μ_s,q，总体分母，g_q=τ_q λ_q。
2. 对固定查询组 I，令 η_I=mean_{q∈I}g_q。031 的线性化误差中，条件于重复模式的期望为 β_r(I)(D−ED)，其中 β_r(I)=−R η_I/[(R−1) m r(r−1)]。对均匀无放回 k 查询，E η_I² 可解析积分。先平方再跨单元平均。
3. 令 α_k=(Q−k)/[k(Q−1)]。W、L 的 Var(D) 用 031 的精确矩，不能用本轮实测值替换。

~~~text
U(k) = (1−α_k)·(mean_q g_q)² + α_k·mean_q g_q²
F_r(k) = [R/((R−1)m r(r−1))]² · U(k) · [Var_W(D)−Var_L(D)]
Ĵ(k) = mean_u [F_2(k)−F_5(k)]
~~~

这对一阶误差方差变化成立，真实非线性 MSE 还含偏差与高阶项。仅锁定 k=100、500、2,000。预报 Ĵ(500) 与实测 J、零变化、用 Ĵ(2000) 直接代入的简式比较。后一项检验在预报变化量时是否确实需要 k 修正。若不能胜过简式，明确写出。禁止用 031 的实测偏差调数。不要从 Ĵ 单独推断 A 或 B 更准确。

## 5. 计算和唯一主判

保持 031 的 T。每位置副本读出均值 Z，位置内样本方差 h 的分母 r−1，H=mean h。样本方差 A_x、V 和协方差 Bxy 的分母 m−1。W、L 的 c=1/r，N 的 c=1/r−1/R。逐列

~~~text
T = clip(Bxy / sqrt(A_x max(V−cH,V/4)), −1, 1)
e_q = T_q−τ_q
z = mean_q e_q                 s = mean_q e_q²
o = [(Σ_q e_q)²−Σ_q e_q²] / [Q(Q−1)]
R_bu(k) = (1−α_k) z² + α_k s = s/k + (1−1/k) o
~~~

o 是不同查询上有符号误差的平均乘积，可为负，含系统偏差。不可称为纯协方差。R_bu 是所抽 k 个查询**自身均分**的条件期望平方误差。先验证两种计算一致，再得到同一 b 内四单元的风险均值。记录不同子集数、重数、D、触底、扣噪后非正、截断和反例。首尾 b 全列独立核验。未删任何极端值。

每个方案 a，令 δ_ab(k)=mean_u[R_Aabu(k)−R_Babu(k)]，Δ_a=mean_b δ_ab。负数表示 A 的总误差更低。先平均 MSE 再开方得到 RMSE。差值和交互项均用 b 同步配对，SE=sd_b(ddof=1)/√2048，区间为均值 ±3SE，只反映给定经验库和单元的模拟精度。

**主判固定 CIFAR，k=500，四单元等权，W 和 L。**

- Δ_W 下端 >0 且 Δ_L 上端 <0，保留“抽样方式改变总误差更低的配置”。
- Δ_W 上端 <0 或 Δ_L 下端 >0，停止这项指定方向的翻转主张。
- 其余含等号记证据不足，缺任一主数据优先记未完成。同步去掉 64 个连续 32 次块，每次剩余 2,016 个 b，逐次复核。次项和去块不能替代主判，不追加重复或挑选 k。
- 报 J=Δ_W−Δ_L 的配对区间。若 J 很大但两项同号，不能称翻转。两个对照 h∈{0,Ĵ(2000)} 的预报损失差为 (Ĵ(500)−h)[Ĵ(500)+h−2(δ_Wb−δ_Lb)]，固定预报，报均值及 ±3SE，上端<0 才支持定量优势。预报检验不改主判。

### 次诊断

1. **核对选择与绝对收益。** 两库逐单元和等权合并报 W、L、N 在 k=100、500、2,000 的 Δ、RMSE、负正平、极值和 b。固定 k=500 比较 L-A 与 W-B、L-A 与 W-A、L-B 与 W-B、N-A 与 L-A、N-B 与 L-B、N-A 与 W-B，给出配对 MSE 差和 RMSE 降幅。写清哪一档变好、哪一档变坏。若 N 同等或更好，明确限制 L 的方法优势。N 不估计 W 协议的原风险。检查若删去任意一个单元，剩余三个等权的主方向是否保持，不将单元当独立重复。
2. **拆开变化。** 在 k=500 对 Δ_W、Δ_L、Δ_N 和 J 分别给出 s/k 与 (1−1/k)o 两项的均值和配对区间，按 b 核对和式。另对每个配置和单元，用全部 b 的逐查询 e 求均值向量 μ_e。将 mean_b o 拆为不同查询均值的乘积均值 off(μ_e) 与剩余的不同查询误差协方差均值，off(v)=[(Σv)²−Σv²]/[Q(Q−1)]。协方差分母取 n，另可报 n/(n−1) 修正，主恒等式用未修正量。只保存汇总，不上传查询向量。按 32 次块累计向量，避免构造 Q×Q 矩阵。公开每单元的 mean_q μ_e² 与 mean_q μ_e 即可复算。区分方向一致的偏差和共同波动，不能根据交叉项大就断言机制已完全解释。
3. **真正固定查询组。** 对 128 组 I_h，逐 b 算 mean_u[(mean_{q∈I_h}e_q)²]，再作 A−B。按 h 报三方案 Δ 和 ±3SE，统计 W 正且 L 负的组数、两者各自区间都过线的组数，以及 W 正且 N 负的组数，给出反例和分位数。用块矩阵乘法一次算多组。各组共用 b 且可重叠，不能按 128×2048 推断。若均值翻转但多数固定组不翻转，明确说明。不得把 128 组的平均替代主判解析值。
4. **边界。** 仅作诊断，由每方案的 Δ(1) 与 Δ(Q) 两端求零点 k*=Q[Δ(Q)−Δ(1)]/[QΔ(Q)−Δ(1)]，Δ(1) 直接从 s 得到。不在 [1,Q] 或两端同号时写区间内无交点，等于零、恒等和分母为零单列。不以搜索到的新点改主判。保留 k=2,000 的方差与偏差平方分解，按单元分别平方后等权。

## 6. 验收与交付

- 小矩阵验收覆盖 031 的模式、边际、有限总体扣噪、重数、评分隔离和断点损坏。另对小 Q 枚举全部非空子集，逐项核对 U(k)、R_bu、交叉项分解和组内均值真值，核验恒定误差、零和误差、单元误差互相抵消、交点退化、等号及缺项。直接循环与矩阵乘法核验固定组。确保没有把 4 个单元或 128 组计为额外重复。
- 交付 reports/032 下的 REPORT.md、forecast.json、summary.csv、repeat.csv、comparison.csv、leave_one.csv、panels.csv、checks.json、旧轮诊断及对应代码、测试、标准库只读复算入口，更新 HANDOFF.md。repeat 共 2 库 × 2 档 × 3 方案 × 4 单元 × 2,048 = 98,304 行，含 bank、config、arm、unit、b、m、r、R、c、score、target、z、s、D、duplicate、distinct、floor、nonpos、clip。由 z、s 即可复算所有 k 的期望风险。panels 按库、h、方案公开 A、B 风险均值、配对差的和与平方和、n、SE、方向和区间，足以核算组数，严禁上传查询编号。所有数值用可往返精度，双导出逐字节比对。
- 报告首段回答是否按冻结主判翻转、绝对精度是否改善、N 是否更好、固定查询组是否支持、QNLI 是否同向。写清实际耗时、资源、失败项、来源和许可。只报告经验库的 Pearson 平均分误差。未测真实新训练、完整 Spearman LDS、榜单或成本节省。不将平衡后得到的 MSE 当作原独立抽样风险的无偏估计。
- 上游派生汇总按原数据卡和项目许可交付。具体索引、原始数据、逐查询数组、锁中的私有路径、令牌和原始聊天留在本地。遵守 AGENTS.md，按已有授权逐项审查、提交推送、核验远端，不强推。完成或记录阻塞后停止，不启动 033。

## 附录 · 031 事后复核，不能回写原判

旧表已包含每次重抽的 z 和 s，因而仅凭公开数据就能计算任意 k 下的期望风险。以下 500 查询结果是看到 031 后选出的复核问题。区间仅为逐点模拟精度，不能当作搜索整个 k 区间后的同时置信带。

~~~python
import csv, numpy as np
with open("reports/031/repeat.csv",encoding="utf8",newline="") as f:
    rows=[r for r in csv.DictReader(f) if r["scope"]=="P"]
d={(r["bank"],r["config"],r["arm"],int(r["b"])):r for r in rows}
assert len(d)==len(rows)==32768
for bank in ("cifar10","qnli"):
    delta={}
    for arm in ("W","L","N","N0"):
        def get(key):
            return np.array([[float(d[bank,c,arm,b][key]) for b in range(2048)] for c in "AB"])
        z,s=get("z"),get("s")
        t=s[0]-s[1]
        f=z[0]**2-z[1]**2
        off=(2000*f-t)/1999
        a=3/1999
        v=(1-a)*z*z+a*s
        x=delta[arm]=v[0]-v[1]
        np.testing.assert_allclose(x,t/500+499*off/500,atol=1e-16,rtol=1e-12)
        pct=100*(1-np.sqrt(v[0].mean()/v[1].mean()))
        root="none"
        if t.mean()*f.mean()<0:
            root=2000*(f.mean()-t.mean())/(2000*f.mean()-t.mean())
        print(bank,arm,x.mean()*1e6,3*x.std(ddof=1)/np.sqrt(len(x))*1e6,pct,root)
    j=delta["W"]-delta["L"]
    print("W-L",j.mean()*1e6,3*j.std(ddof=1)*1e6/np.sqrt(len(j)))
~~~

CIFAR 的 Δ(500) 单位 10⁻⁶，W 为 +6.937804 ±2.297063，L 为 −2.745887 ±1.150158，N 为 −1.501437 ±1.100674。W、L、N 的点估计交点约 292、697、605。J 约 9.68369，其中不同查询误差乘积项约 9.67761，单查询平方项约 0.00608。N-A 的 RMSE 又比 L-A 低约 1.32%。QNLI 在三种方案下均支持 A。以上均为已知的 031 单元 0 结果，不得当作 032 的独立检验。
