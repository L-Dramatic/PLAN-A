# PLAN-A 第 030 轮 · 从图像转到语言任务，预算分配的预报还成立吗？

给本地 Codex。仅执行 030，完成后停止。限定 QNLI / BERT-base 的公开训练输出库，CPU 即可。新增训练、归因重算和付费均为零。已有文件先验哈希，最多补齐下文指定的两个公开归因缓存。不下载整库，不访问 MNIST、201 个留出目标、GPT-2 或其他任务的原始缓存。

## 1. 本轮决策

[第 029 轮](https://github.com/L-Dramatic/PLAN-A/blob/07e2b720f516d2f9b19b81e747af276bfac9dd94/reports/029/REPORT.md)的试跑策略 J 比按目标直接选配置的 H 多 5.5865% 等权 RMSE，按原判停止该优势主张。第 0、1 单元上比较三对分差时 A 都好，单算 TRAK 全部查询时 B 都好，单算随机 100 个查询自身均分时 A 都好。它们共用 CIFAR-10 / ResNet-9 的同一份训练输出。029 的事后错配诊断见附录。本轮不调试跑，不改旧实验，不需要生成 A′。

**唯一主问题**为把 [028 的一阶分差预报](https://github.com/L-Dramatic/PLAN-A/blob/ce441e718513c1b5154df5f401b16140a2bd6aaa/reports/028/REPORT.md)原样迁移到 QNLI，在全体 2,000 查询、500 份读出下，它能否预报三对方法合并分差 MSE 的变化方向，并比零变化和忽略方法间协方差更准？主判沿用 028，不挑任务、不换方法。允许方向与 CIFAR 相反。

**固定次问题**为 CIFAR 的按目标分配规则 H 和查询数反转能否跨库复现。用同一预测公式分别预报 G、P 在 k=100、2000 下的变化。分别报告理论是否预测准确、历史方向是否复现。即使两个 k 的最优选择相同，也要核对理论是否预见这一结果。

023、026 使用过本库和 TRAK-5，旧结果已知。026 的经验噪声比中位数为 QNLI 0.177174、CIFAR-10 3.090552，本轮可检验不同噪声环境下的适用范围。任务、网络、方法集合、噪声与库大小均有变化，不能单独归因于某一项。全库矩预报是机制实验，不能称为仅用 500 份即可部署的策略。指标仍为平均 Pearson，不能声称完整 Spearman LDS、生成式大模型或榜单准确性已验证。

## 2. 归档和封存

先查 Git 状态、分支、远端、AGENTS.md、HANDOFF.md、旧断点及工作区已有修改。实验锚点 `07e2b720f516d2f9b19b81e747af276bfac9dd94`，随后 `5e8eb91` 同步对话。由实验提交将 029 根任务按 Git 原字节归档为 `reports/029/TASK.md`，若已有先比对。维护必要链接，本文件作为根 CODEX_NEXT.md。不要覆盖用户改动、旧代码、数据、锁或判定。020、024、029 仍为 stop，027 仍为证据不足。

| 文件 | SHA-256 |
|---|---|
| 029 原 CODEX_NEXT.md | `76f026df580a4308154529fb5e8695c66a88eb41cd4fca6a9cb0372625212e43` |
| reports/029/checks.json | `b7def62006690d4b9127dd213bcf357e31020fc42e58b71bcac19368acbb1f9e` |
| reports/029/repeat.csv | `7e0f33f30d6d032a6591708f3bd515b8d61849a25b38d96e5f8c1d6d90e6fd5a` |
| reports/029/pilot.csv | `60c7c1803cb34e4a9e12ada3173093cc25f05d32e94ba74f1eb33903d67d455c` |
| reports/029/summary.csv | `2168bb672d3d419b968b20cd35465a3c3af86af6805fad46efbb1821fe015be8` |
| tools/forecast028.py | `5def1e472b1751907e19695316a0ab774dec48cbb1df6f58920a68dc4c6a80e2` |
| tools/predict028.py | `bb2122071ed4685fe37e0f55ca66b539b510b5b3c89d1f9d60af7f79b258a163` |

运行 `python -I -S -B tools/summarize029.py`、`python -B -m unittest discover -s tools -p 'test_*029.py'` 及附录公开复核。新增 tools/*030.py，沿用 .venv015 和 vendor/corrected-lds015 的[固定源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)，按[清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)与[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)逐项核对。数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。

1. 小矩阵验收后、下载或加载正式数组前，在 runs/report030 写入并回读事前锁。绑定任务、源码及依赖、环境、输入清单、方法与单元、计划摘要、预报、判断规则、异常与交付。记录既有结果和是否看过本轮新计划。
2. 只由总体模块枚举全库矩，生成含真值、系数、预报、预报方向、触底风险的 forecast.json，写入、回读并单独封存后才允许计算 030 的重抽评分。严禁先试算真实 A−B 再补写预报。总体模块禁止计算任何新计划切片上的风险。
3. 评分模块只见当前抽样观测，不能用全库矩、真值、预报数值或旧结果修正分数。先封存全部可用预测并回读，再评测。每 32 个 b 一块，绑定两次封存、输入、实现、单元、计划切片与维度。只复用全部匹配的断点。

## 3. 输入边界和比较对象

| 角色 | 文件 | SHA-256 |
|---|---|---|
| Y，复用 | runs/report023/qnli/pool.npz | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| P，复用 | runs/report023/qnli/pool_tda_trak5.npz | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |
| E，EK-FAC | qnli/pool_tda_ekfac.npz | `b071423edf9c06bf62099d69126af1e75092c9a19511b2341c18497a0b8f3161` |
| Tn，TracIn | qnli/pool_tda_tracin.npz | `adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3` |

先在项目内查同 SHA 副本。仅 E、Tn 缺失时，允许用 023 的作者接口 corrected_lds.banks.hub.download，按固定 manifest 中的 url + "/qnli/" + 文件名下载缺少的公开文件到 runs/report030/qnli。下载后独立复验，不覆盖冲突文件，不改旧目录，不使用付费服务或私有源。如无法取得，保留失败与排查记录，不换版本、不用其他方法冒名。缺 E 或 Tn 时 G 主判未完成，仍完成可行的 P 和现有方法对的次诊断。缺 Y 无法评分。P 不足时也不得换成另一档 TRAK。

调用 load_pool、load_pool_tda、predictions_tda(pool,tda,[0])。逐项验证与 tda.g[0] 一致，核对 QNLI、nested、bank_stamp 与 paper/plotdata/fig2.json 的 banks.qnli、训练集与查询顺序、子集摘要、方法、成员类型、e_features、float64 和有限性。Y[20,400,2000]，X_i[400,2000]，n=50000，alpha=0.5。P 取 TRAK-5 的第 0 单元，E、Tn 各取第 0 单元。记录真实元数据。不能套用 CIFAR 的 40×300、硬编码真值或方法名 S。Tn 是归因方法，T 是评分器。三对固定为 E−Tn、E−P、Tn−P。不同任务的 G 不做跨库合并。

## 4. 全库预报，先算系数再看样本

用 028 的总体矩。s 在 400 个子集上均匀取，t、u 在该 s 的 20 个副本上独立均匀取，含 t=u。每列 q 计算 μ=E_t Y、D=Var_s μ、A_i=Var_s X_i、x_i=(X_i−E_s X_i)/√A_i、d=(μ−E_s μ)/√D、ε_t=(Y_t−μ)/√D。所有总体方差用总体分母。D 和 A_i 必须为正。τ_i=E_s(x_i d)，目标为 τ̄_i=mean_q τ_i。独立中心化点积与逐列相关双算。P 的 τ̄ 对照 026 的 0.458608081826417，绝对差不超过 10⁻¹¹。μ 不再扣噪。

**统一表示。** 单方法取 x=x_i，τ=τ_i。方法对取 x=x_i−x_j，τ=τ_i−τ_j。定义下面三项，a 必须先各自计算再相减，不能代入差值再平方。

~~~text
a_i(s,q) = x_i d − τ_i (x_i² + d²)/2
a = a_i 或 a_i−a_j
l(s,t,q) = (x − τ d) ε_t
w(s,t,u,q) = −τ ε_t ε_u / 2
~~~

令 Q=2000，ν(s,q)=E_t ε_t²。先计算两个端点。Cj(Q) 先跨查询平均再平方，以保留查询和方法的共享误差。Cj(1) 每列先平方再平均。

~~~text
C0(Q)=E_s [(mean_q a)²]             C0(1)=E_{s,q} a²
C1(Q)=E_{s,t} [(mean_q l)²]         C1(1)=E_{s,q} [(x−τ d)² ν]
C2(Q)=2 E_{s,t,u} [(mean_q w)²]     C2(1)=0.5 E_{s,q} [τ² ν²]
~~~

C2(Q) 可按 s 算 20×20 加权 Gram 矩阵，全部有序对含对角线。C2(1) 的 ν² 来自 t,u 条件独立。不要生成全库四维数组。对方法对再独立用 028 的三个已聚合影响量逐方法相减验证 Cj(Q)。

均匀无放回取 k 个查询并评价这些查询自身的均分。任一向量 h 的子集均值平方的期望等于 (1−α)(mean h)²+α mean(h²)，α=(Q−k)/[k(Q−1)]。逐项使用该恒等式。每对使用相同查询。只固定 k=100、2000 两档，k=1 仅作计算和校验端点。

~~~text
Cj(k) = (1−α) Cj(Q) + α Cj(1)
L(r,k) = [r C0(k) + C1(k) + C2(k)/(r−1)] / 500
p(k) = L(2,k)−L(5,k) = [−3 C0(k)+0.75 C2(k)] / 500
~~~

G 先等权平均三对系数。负值预测 A 更准，正值预测 B 更准。以上是一阶近似，没有保证包括有限样本偏差与截断的风险都遵循它。报告各方法、三对、G 的两组端点、两档系数、L、p、方向、两项贡献和 C2/C0（分母为零记 NA）。用 λ_q=E_s ν 检查 λ_q>3r 和等号，报告分位数、理论触底数量及目标漂移 τ_i/√max(1,(1+λ_q/r)/4)−τ_i。不删列，不按漂移调预测。

**主对照**仅作用于 G(2000)。h0=0，h1=mean_pairs[p_i(2000)+p_j(2000)]，后者忽略同一位置上两方法之间的协方差。另锁定两个强诊断对照，h_short=−3C0_G/500（共享计算但去掉 C2），h_scale=(2/5−1)·L_G(5,2000)（只按子集数缩放已知的五副本一阶风险）。两者不改主判。若无法胜过简式，必须明确指出，不能声称全式每项均有实证必要性。

## 5. 预算与实测风险

固定 2,048 个 b，使用 030 新流。子集有放回，条件于每个位置副本有放回，重复物理子集再次抽取副本。所有方法和查询共享相同选择。A 用 a 和 u[:,:2]，B 用 a[:100] 和 u[:100,:]。两档按 b 配对，各有 500 份带重数的读出。未用的 u 元素只作计划占位。无试跑，无 B′，不扩大重复数。

```python
import numpy as np
from hashlib import sha256
rows=[]
for b in range(2048):
    a=np.random.default_rng([30,b,0]).integers(400,size=250,dtype=np.int64)
    u=np.random.default_rng([30,b,1]).integers(20,size=(250,5),dtype=np.int64)
    rows.append(np.r_[b,a,u.ravel(order="C")])
arr=np.asarray(rows,dtype="<i8")
assert arr.shape==(2048,1501)
assert sha256(arr.tobytes()).hexdigest()=="3ec4b0cf2643c3a417386f4d76497efbbf0a6bdcc5ab95ae353d3e271f95257d"
```

只用原 T。每个 b 中 X 与每位置 r 份均值 Z 的样本方差 A_x、V 及协方差 Bxy 用分母 m−1，H 为每位置 r 份样本方差（分母 r−1）在 m 个位置的均值。逐查询 T=clip(Bxy / √[A_x·max(V−H/r,V/4)],−1,1)。首尾 b 完整逐列另算核对，记录触底、扣噪后非正、截断、不同子集数及副本重数。真实核心方差为零、非有限、断点不符或缺 b 记受影响部分未完成，不补抽、不调超参。

令 e_i(q)=T_i(q)−τ_i(q)，对任一单方法或分差，e=e_i 或 e_i−e_j。保存每个 b 和配置下的 z=mean_q e 和 s=mean_q e²。尤其要保存**逐查询误差之差的平方均值**，不可用两方法的 s 相加替代。按 R_b(k)=(1−α) z²+α s 算条件期望损失。先逐对算 R_b，再等权平均三对得到 G_b(k)。无需重新抽查询。每个 k 均评价那 k 个查询自身均分，不能解释为用它们估计全体均分。

## 6. 主判与次诊断

主判固定 k=2000 和 G。令 δ_b=G_A,b−G_B,b，Δ=mean_b δ_b。每项统计量 y 的区间为 mean_b(y) ± 3·sd(y,ddof=1)/√2048，SE 只衡量当前经验库的模拟精度。三个主统计量为

1. (p−h0)·(p+h0−2δ_b)。
2. (p−h1)·(p+h1−2δ_b)。
3. −sign(p)·δ_b。

前两项是预测平方损失差。三个上端全严格小于零则保留跨库预报优势，任一下端严格大于零则停止这项优势主张，其余记证据不足。等号不通过。缺主数据优先记未完成。p=0 时方向项为零。这些检验来自同一组 δ，不算独立复现。另报 Δ、SE、3SE 两端，p 与各对照的有符号和绝对预测误差。对 h_short、h_scale 同算差和区间但不可挽救主判。同步去掉每个连续 32 次块后复核，64 次各剩 2,016 个 b，预报保持固定。

次诊断均提前指定，不改变主判。

- **历史规则。** 对 G(2000)、P(2000)、P(100) 的 A−B，实测上端<0 记 A，下端>0 记 B，其他记不确定。CIFAR 的目标反转要求 G(2000) 为 A 且 P(2000) 为 B。查询反转要求 P(100) 为 A 且 P(2000) 为 B。分别列实际、理论、历史三列。方向相反与证据不足分开写。报告 H（G 用 A，P 用 B）和固定 A、固定 B 的两目标等权风险，仅用 k=2000，每次只接一个任务。
- **共享机制。** 报告各单方法、各对、G 的 k=100 与 2000 结果。按 b 汇总后再开方。列 A 与 B 各对在 k=2000 的均分误差相关系数，并以同次分差 MSE 加两倍样本协方差计算跨编号错开的期望 MSE。比较两档，读出复用方式不同，不能当作独立重抽或部署收益。另报两档各对真值分差、反序、并列和最小绝对分差。若无反序明确说明排名没有区分度。
- **分解。** k=2000 分开记录方差（分母 2048）、偏差平方及 L 的残差。报告实际触底、非正和截断的有效分母。不因极端重抽损失而删行。各项保留胜负平和极端 b。

## 7. 交付与停止

- 小矩阵验收覆盖有放回重数、两级配对、无噪声、相同归因方法（分差系数全零）、正负相关、异方差、协方差保留、边界、截断、预报等号与缺项、评分隔离、断点损坏及公开复算。用小 Q 枚举所有大小为 k 的查询组合，直接验证每项 Cj(k) 和实测 R_b(k) 的恒等式。独立穷举副本序列核对 C2 含 t=u。
- 交付 reports/030/REPORT.md、forecast.json、summary.csv、repeat.csv、comparison.csv、pairing.csv、leave_one.csv、checks.json、代码、测试、只读复算入口及 HANDOFF.md。完整 repeat 每行 (配置,方法或方法对,b)，2×6×2048=24,576 行，保留均分或分差、目标、z、s、分母和异常计数。计算 G 使用同 b 三对，勿将其算成更多独立重复。公开数据足以复算主次结果、分解和去块。全精度，双导出逐字节核对。
- 报告先说预报能否跨库、实际配置谁更好、两种历史反转是否复现、完整预测是否胜过简式。列来源、真实下载范围、CPU 时间、峰值内存、失败项与限制。遵循许可和 AGENTS.md，真实缓存、查询明细、抽样索引、路径、密钥和原始聊天留在本机。获授权才提交推送脱敏结果，核验远端，不强推。完成或记录阻塞后停止，不启动 031。

## 附录 · 029 试跑是否识别了当次抽样的额外信息

本附录只读 029 公开表，结果归入 030 报告的事后复核小节，不改 029。固定每个任务的 A′ 选择比例，比较 J 与把同一批决定按所有不同 b 重新配对的结果。令 I 为选 A′ 的指示量，d=L_A′−L_B。同次方案减全部错配方案的均方损失差恰为样本协方差 cov(I,d)，分母 B−1。用按 b 同步删一的 jackknife 估计差值 SE。错配组合非独立，不能按 B(B−1) 计算 SE。试跑与最终评分共享部分读出，错配只用于诊断。由样本确定的比例也不能当作事前可部署规则。

```python
from pathlib import Path
import csv, numpy as np
folder=Path("reports/029")
def read(name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))
r={(x["config"],x["attr"],int(x["b"])):x for x in read("repeat")}
p={(x["scope"],int(x["b"])):x for x in read("pilot")}
assert len(r)==18432 and len(p)==16384
n=np.arange(2048)
def loss(c):
    z=np.array([[float(r[c,i,b]["z"]) for b in n] for i in "SEP"])
    g=((z[0]-z[1])**2+(z[0]-z[2])**2+(z[1]-z[2])**2)/3
    return np.stack([g,z[2]**2])
a,b=loss("Ap"),loss("B")
i=np.array([[p[t,j]["choice"]=="Ap" for j in n] for t in "GP"])
def stat(t):
    y=np.array([np.cov(x[t],d[t],ddof=1)[0,1] for x,d in zip(i,a-b)])
    return np.r_[y,y.mean()]
change=stat(n)
loo=np.stack([stat(n[n!=j]) for j in n])
se=loo.std(axis=0,ddof=0)*np.sqrt(len(n)-1)
paired=np.where(i,a,b).mean()
off=paired-change[-1]
print(i.sum(1),change,se,np.sqrt(paired),np.sqrt(off),100*(1-np.sqrt(paired/off)))
for j,key in enumerate("GP"):
    x=np.array([float(p[key,t]["Ap"])-float(p[key,t]["B"]) for t in n])
    print(key,np.corrcoef(x,(a-b)[j])[0,1])
```

等权同次 RMSE 约 0.00402368，错开约 0.00403464，只低约 0.272%。等权 MSE 差 −0.08828×10⁻⁶，删一 SE 约 0.14999×10⁻⁶。G、P 各自的预报差与当次损失差相关约 0.0100、−0.0123。该结果未显示按本次试跑作决定的清晰增量。不能用它断言所有试跑方法无效。
