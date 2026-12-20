# PLAN-A 第 026 轮 · 共享训练输出时，五副本联合修正还有优势吗？

交给本地 Codex 执行。只用指定的现有缓存和 CPU，不训练、不重新计算归因、不下载、不付费，不访问 MNIST、201 个留出目标或其他任务库。仅完成 026，勿启动 027。

## 1. 决策问题与理由

[第 025 轮](https://github.com/L-Dramatic/PLAN-A/blob/9b3dca776906efd02a8893f52db8fc4cf81defef/reports/025/REPORT.md)在高斯、独立同分布查询下通过了四格偏差预报和八项候选筛查。τ=0.45、Q=2000、m=100/400 时，联合修正 T_J 相对原校正 T 的 RMSE 降低 5.39%–27.14%。相对只做普通 Pearson 有限样本修正的 T_F，低噪声两格差距很小，高噪声则分别降低约 44.78% 和 17.77%。单查询下 T_J 在四个主格均不及等比缩小 T_L。

**025 后的探索。** 保持 τ=0.45，用 025 旧随机流把每组查询改成低、高噪声各 1,000 个。m=100/400 时 T_J 相对 T 的 RMSE 降幅变成 0.042% / 0.094%。m=100 时 T 的两组原始平均偏差约 −0.001764 和 +0.002045，合在一起只剩 +0.000141。这是事后压力测试，未改变 025 判定。复算见附录。

**本轮唯一主问题**是在 CIFAR-10 / ResNet-9 / TRAK-10 的现有输出库上，当查询有差异且共享同一批训练读出时，固定的 T_J 能否在 m=100、r=5、Q=2000 下，稳定降低平均 Pearson 评分的均方误差，超过 T 和三种简单对照？QNLI / BERT-base / TRAK-5 作为事先选定的第二任务，完全相同口径单报，不能补救主判。

把缓存定义为一个可以精确枚举的有限总体。目标是这个总体自身的 Pearson 均值。这样五个估计器都不会充当真值。估计样本可以与总体有重合。此设计属于**固定训练库条件下的经验重抽实验**。不能把所得真值等同于无限次重新训练的结果，不声称独立新训练库、完整 Spearman LDS、实际归因排名或训练成本改善。

## 2. 先核验和冻结

先检查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md 和断点。实验锚点 `9b3dca776906efd02a8893f52db8fc4cf81defef`，之后 `52e6935` 同步对话。把 025 根任务从实验提交原字节归档至 reports/025/TASK.md，更新必要引用，将本文件设为根 CODEX_NEXT.md。保留用户改动，勿改历史代码、数据、锁与判定。020、024 的停止结论不变。

| 旧文件 | SHA-256 |
|---|---|
| 025 原 CODEX_NEXT.md | `49150cfb487a8f50874e2c5010abfdd5c0b522319775a36faa425ee28fc4d5cc` |
| reports/025/checks.json | `e73a8b00dc4adbbef57126d3bee5f14f44de5323d3024f40e32b2e72f4543b5b` |
| reports/025/blocks.csv | `46f63f246224da0f1161fbc712ce39ebf1ecffc040d55fdf1a5778371bf19f52` |
| reports/025/methods.csv | `1a64dbd283f1e0d4aee98f19add325476cd9fb7ca33d113743611ef295d406d2` |
| tools/score025.py | `6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685` |
| tools/sim025.py | `49e82687445147e4943d4f3fd8decefc3191f6459ee8d4e36ba4bd4454df1f37` |

先运行 `python -I -S -B tools/summarize025.py`、025 回归和附录旧流复核。新增 tools/*026.py 和测试。用小型非正式合成数据打通输入、真值计算、重复抽样、候选隔离、断点、统计与导出。将任务、脚本与依赖、环境、输入哈希、采样计划及摘要、评价对象、方法、主次判据、预算与失败处理写入 runs/report026 事前锁并回读，再打开正式数组。原缓存和旧观察已知。如已看过本轮新抽法的结果，记录已知范围，不声称全盲。

### 只读输入

使用 .venv015 和 vendor/corrected-lds015 的[固定提交](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。复核 [manifest](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)、[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md) 和 fig2.json 的 bank_stamp。仅以下四份，允许本项目相同 SHA 的已有副本。禁止调用下载入口或写入旧运行目录。

| 本地路径 | SHA-256 |
|---|---|
| runs/report015/cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| runs/report016/pool_tda_trak10.npz | `f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c` |
| runs/report023/qnli/pool.npz | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| runs/report023/qnli/pool_tda_trak5.npz | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |

沿用 load_pool、load_pool_tda、predictions_tda(pool,tda,[0])。取第 0 个归因单元，核验与 tda.g[0] 一致。检查任务名、TRAK 特征数 10/5、nested、训练与查询顺序、子集摘要、float64 和有限性。记输出为 Y[R,M,Q]，归因预测为 X[M,Q]。两库分别 (R,M,Q)=(40,300,2000)、(20,400,2000)。TRAK 特征数与当前 r=5 不混用。若某库缺失或核验失败，保留冲突和记录，该库未完成，不换版本、任务或方法。另一库能做则按原角色完成。

## 3. 经验总体与严格配对

每个任务固定以下概率模型。一次子集抽样在 M 个实际子集中等概率有放回选取。条件于抽到的子集，在该子集的 R 个训练副本中等概率、有放回、独立选 r=5 次。每次取整条 Q 维读出，所有查询共用相同选择。重复抽到同一子集时重新抽副本。允许重复子集和重复副本，保留抽样重数。此设计定义了经验总体的独立抽样，不能套用旧的无放回有限库修正。

对查询 q，令 μ[s,q]=mean_r Y[r,s,q]，τ[q]=Pearson_s(X[:,q], μ[:,q])，目标 τ̄ 为全体 Q 个 τ[q] 的算术平均。这是对当前经验总体逐子集取条件期望后枚举所得的精确目标。不要对 μ 再扣噪声方差，不做秩或 W 转换。不得从真实无限训练的角度解释该目标。另用中心化点积和逐列相关两种实现核对真值。

每库 B=2048 次重抽，各次 m=100。共享一个 b 下的所有评分输入，使用 np.int64，按以下程序生成和哈希计划。记录抽中不同子集数和同一子集一次抽出的五个副本内出现重复的频率。不要筛掉重复。

```python
import numpy as np
from hashlib import sha256
for k,M,R in [(0,300,40),(1,400,20)]:
    rows=[]
    for b in range(2048):
        a=np.random.default_rng([26,k,b,0]).integers(M,size=100,dtype=np.int64)
        u=np.random.default_rng([26,k,b,1]).integers(R,size=(100,5),dtype=np.int64)
        rows.append(np.r_[b,a,u.ravel(order="C")])
    arr=np.asarray(rows,dtype="<i8")
    print(k,arr.shape,sha256(arr.tobytes()).hexdigest())
```

| k | 任务 | (2048,601) 矩阵的 SHA-256 |
|---|---|---|
| 0 | CIFAR-10，主任务 | `8ed81213ac283a3d90905f678196e10aa5838b79b993c058e801aa340449f61d` |
| 1 | QNLI，辅助 | `785e0854e3ac68560eaad0e169488d50f56d2098dd6d0c4d3ab3b5623e736f89` |

每次取 Xb=X[a,:] 和 Yb=Y[u,a[:,None],:]，形状 (100,2000) 和 (100,5,2000)。每列分别计算 Xb 样本方差 A、五副本均值 Z 的样本方差 V、样本协方差 Bxz，均用分母 99。H 为每个子集内五副本方差（分母 4）再跨 100 个子集平均。直接调用冻结的 `tools/score025.py` 中 score(A,Bxz,V,H,100,5)，五法全部保留。首尾 b 用独立逐列公式交叉核对。

评分器仅接收上述四个观测统计量和 m、r，不能访问全库真值、其他 b、噪声分组、标签或历史误差。将预测结果和摘要先在本机落盘回读，再调用独立的真值与评测模块。允许分块保存向量在本地，按任务、计划、输入和实现摘要绑定断点。不得把全库统计引入候选。保留触底和各法截断计数。全库真值或核心分数未定义、输入非法、丢失重复均记该库未完成，明确原因，禁止删查询重抽。

## 4. 唯一主判与退出条件

T 是原校正 Pearson，T_F 只做普通 Pearson 有限样本调整，T_beta 只做训练噪声调整，T_L 为等比缩小，T_J 为 025 联合候选。**不得重调系数或按查询选方法。**

对每个方法 k、重抽 b、查询 q，令 e[b,q,k]=score[b,q,k]−τ[q]，z[b,k]=mean_q e[b,q,k]。实际目标是平均分的平方误差 z²。先平均再平方。单查询平方误差的均值单列。

主任务 CIFAR-10，四个固定对照 h∈{T,T_F,T_beta,T_L}。逐 b 配对，定义 Δ[b,h]=z[b,T_J]²−z[b,h]²。对每个对照计算均值、样本标准差除以 √2048 得到的 SE、两个 3SE 余量、RMSE 变化率、胜负平和极端反例。3SE 是预设模拟精度门槛，只描述给定经验库的重抽，不是跨训练库显著性。

- 四个对照的 mean(Δ)+3SE 均严格小于 0，才保留“T_J 在此经验总体超过所有简单对照”的主张。
- 若任一 mean(Δ)−3SE 严格大于 0，停止此优势主张，写明输给谁。
- 其余完整结果记为证据不足。等号不算过线。不得用单查询、子组或另一任务挽救。输入或主数据失败另记未完成。
- 同口径单报 QNLI。若仅 CIFAR 通过，限定在该任务。即使两库都通过，也要报告相对最强对照的绝对及相对收益，讨论效果大小，不宣称真实应用已验证。

按原顺序每 32 个 b 合为一块，做 64 次同步去一块复核，去掉同一组 32 行，再按剩余逐 b 结果计算 SE。禁止临时加预算、换参考或更换主任务。

## 5. 区分两个可能压低收益的原因

以下诊断均不改判。每个方法单独计算，并给出 T_J 相对各对照的变化。所有统计保留正负号。

### 5.1 查询共用模型时，平均误差里有多少来自相关性？

对每个查询，计算误差在 B 次重抽间的样本方差 s²_q。再对每次查询平均误差 z 计算样本方差 s²_z。两者均使用 ddof=1。令

```text
U = mean_b(z)² − s²_z / B
V_ind = Σ_q s²_q / Q²
V_cross = s²_z − V_ind
R_shared = mean_b(z²) = U + V_ind + V_cross
R_ind = U + V_ind
```

U 用来估计整体偏差平方，可能为负，不能截为零。V_cross 收集所有非对角协方差的贡献，可正可负。R_ind 是保留每个查询边际分布、让不同查询独立抽样时的风险估计，无需新增模拟。若非正，原值保留并将相应根号或比例标 NA。核验恒等式。**不要假设所有候选共享同一个查询相关系数。** 并列 R_ind 和 R_shared 下 T_J 的优劣，列出其中发生变化的比较。

### 5.2 不同噪声的查询是否相互抵消？

只在评测端按经验总体计算 λ[q]=mean_s Var_r(Y[:,s,q])/Var_s(μ[:,q])，两处均用总体方差 ddof=0。按 λ 升序稳定排序，平局保留原顺序。前后各 1,000 个查询分别为库内较低和较高噪声组，同一库所有 b 和候选使用同一分组。记录 λ 的中位数、四分位数和两组目标均值。不得将在库内分组等同于 025 的两个固定噪声值。

对每个 b 输出两组的平均误差 z_lo、z_hi，核对 z=(z_lo+z_hi)/2。报告两组各自的平均偏差、RMSE、两组平均偏差是否异号。计算下式并核对

```text
K = mean(z_lo) mean(z_hi) − Cov_b(z_lo,z_hi)/B
U_all = (U_lo + U_hi + 2K)/4
```

其中协方差为样本协方差，U_lo、U_hi 使用各组的 z 算。K<0 指向两组系统偏差相互抵消。不能用某一次抽样一正一负就宣布抵消。对 U、K、V_ind、V_cross 和相应的 T_J 减 T 差，报告同步去块范围。原评分若已因抵消而接近真值，注意逐组改善与全体改善可能分离。

## 6. 交付和审计

- 报告、summary.csv、repeat.csv、comparison.csv、decomposition.csv、leave_one.csv、checks.json、代码及复算命令放在 reports/026 或仓库惯例目录。更新 HANDOFF.md。首段写 CIFAR 主判、最强对照和 QNLI 结果。分别报告有效分母、成本、异常、失败、原始误差和反例。
- 每行 (bank,b,method) 至少保留全体和两组的平均误差、均分、目标均值、单查询误差平方均值、触底/截断及分母。保留足以复算 V_ind 的匿名标量。可在完整样本和每个去块集合上保存 mean_q[(mean_b e[b,q])²]，再用 mean_{b,q}(e²) 减去它，乘 B/(B−1)/Q 复核 V_ind。去块使用实际剩余 B。公开表需能重算主判、两组抵消、方差分解和去块结果。全精度，双导出字节一致。
- 小型验收涵盖子集有放回、相同子集再次出现时重抽副本、全查询共用选择、估计器不接触总体、零噪声、相关截断、真值方差为零、独立与完全相同查询、正负抵消、分母、SE 边界、断点和只读复算。小矩阵上显式求协方差矩阵并核对 V_cross。对真实输入做首尾逐列核验，禁止额外超预算评分。
- 遵循上游许可和仓库规则。真实样本、查询身份、排列、逐查询统计量和读出仅留本地。只按已有授权脱敏提交，获推送授权时核验远端，不强推。任何结果到此停止。

## 附录 · 025 旧流重组复核

此项只回放 025 的四个既有 r=5 主格共 16,384,000 条原查询，禁止追加随机种子。先核对每个旧块的偏差和 Q=1、2000 的 MSE，再按同一 m 和 b，把低、高噪声各自按原始顺序分成 64 组各 1,000，逐组拼成 2,000，平均后再平方。每个 m 共 4,096 组。使用各块 64 个组的 MSE 均值做配对比较，SE 基于 64 个块。各条件使用不同随机流，不需把两个噪声层配成同一训练模型。下段在仓库根运行。

```python
import sys, csv
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path("tools").resolve()))
from sim025 import LAM, TAUS, N, common, draw
from score025 import score
with open("reports/025/blocks.csv",encoding="utf8") as f:
    old={tuple(int(t[k]) for k in ("i","j","m","r","b")):t for t in csv.DictReader(f)}
def one(j,m,b):
    pref=[25,0,j,m,b]
    v=draw(pref,m,TAUS[0],LAM[j],5,common(pref,m,N))
    out=score(*v,m,5)[0]
    z=old[0,j,m,5,b]
    for k,x in out.items():
        assert abs(np.mean(x-TAUS[0])-float(z[k+"_bias"]))<1e-12
        for q in (1,2000):
            loss=(x.reshape(-1,q).mean(1)-TAUS[0])**2
            assert abs(loss.mean()-float(z[k+"_mse"+str(q)]))<1e-12
    return np.stack([out[k] for k in ("T","T_beta","T_F","T_J","T_L")])
for m in (100,400):
    rows=[]
    for b in range(64):
        lo,hi=[one(j,m,b).reshape(5,64,1000).mean(-1) for j in (1,2)]
        err=(lo+hi)/2-TAUS[0]
        rows.append((err**2).mean(-1))
    a=np.array(rows)
    rmse=np.sqrt(a.mean(0))
    delta=a[:,3]-a[:,0]
    print(m,rmse,100*(1-rmse[3]/rmse[0]),delta.mean(),delta.std(ddof=1)/8)
```

m=100 的原评分和联合候选 RMSE 约为 0.00224499 和 0.00224405。m=400 约为 0.00109163 和 0.00109060。两格的配对 MSE 差均未越过负 3SE。这是事后描述，不追加到 025 的冻结筛查。不得将相等混合视为真实库的噪声分布。
