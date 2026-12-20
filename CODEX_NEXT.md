# PLAN-A 第 023 轮 · 把分组偏移的倍数预测带到 QNLI / BERT

本任务交给本地 Codex 后执行。先看 AGENTS.md、HANDOFF.md、根任务、工作区、分支、远端和断点。使用现有 CPU 环境与作者已发布的缓存。只在缺失时获取第 3 节指定的两份公开 QNLI 文件。禁止新增训练、重新计算归因、付费、访问 MNIST 或 201 个留出目标。结束即停，不开始 024。

## 1. 主问题与已知信息

**唯一主判沿用 022 的完整校正分数 C 和原来的倍数范围。** 这次把 CIFAR-10 / ResNet-9 / TRAK-10 换成 QNLI / BERT-base / TRAK-5。仍使用同一批训练输出比较四个 5 副本组分别评分再平均，与直接合用 20 个副本评分。检验每次计算 100 个子集的正向偏移是否约为计算 200 个子集时的两倍。

另作一项预先量化的机制诊断。校正 Pearson 均值 theta 的偏移随面板变化的**绝对幅度**能否由作者已经公布的噪声水平预测？即使诊断成功，也不得挽救失败的 C 主判。

- [022 报告](https://github.com/L-Dramatic/PLAN-A/blob/e3306362cf51759cb8564275ef784af2bdd70494/reports/022/REPORT.md) 的 C 倍数为 2.009788 / 2.022993，两档各流 200 行差均为正。保留 019–022 的全部原判，尤其 020 仍为 stop。
- 022 后事后复算见文末。按行计算相对偏移倍数时，有 377/400 行落在 (1.5,2.5)，23 行超过上界。原主检验仍用均值之比。m=200 时 SOURCE 和 TRAK 的 theta 偏移均约 +0.35%，转换到 C 后分为约 +0.31% 和 +0.39%。直接合用 20 个副本的 C 在 022 的四格中，对旧参考的 RMSE 均低于分组 C 和分组 H。
- 本轮更换了数据、模型和归因配置。QNLI 与 CIFAR-10 来自不同任务库，不能把所有差异归于某个单独因素。作者已公布 QNLI 噪声及其他结果。新证据只涉及下述尚未打开的分组对照。没有独立参考副本，不评估真实 LDS、排名、成本节省或准确性改善。

## 2. 先冻结，后打开新库

历史实验锚点 `e3306362cf51759cb8564275ef784af2bdd70494`，另有对话同步 `7808a1c`。从 Git 原字节将 022 任务归档为 reports/022/TASK.md，更新旧报告和交接里的链接，再把本任务放入根 CODEX_NEXT.md。若已替换，从历史提交取旧文件。保留用户改动，禁止覆盖旧任务、结果、代码与锁。

| 旧文件 | SHA-256 |
|---|---|
| 022 原 CODEX_NEXT.md | `037a92b3b9bd977b0fdf56819c838ccef1d4f635054a6e84e03ef8694003f6ab` |
| reports/022/checks.json | `64a7b49d0dc2bf4b20c0574970835e69f090033330bf236703fb69b4c9e9e8d5` |
| reports/022/repeat.csv | `ce4e8304edd2b9e027b58f7a7f6b5633215b0772a674659e7132a1f2d31a362a` |
| reports/021/repeat.csv | `916fd3084755d7c847e4bd0cb458b48e627995acae35cdf0d6f64aef2f460836` |
| reports/020/repeat.csv | `06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146` |

先核验历史摘要与依赖，运行 `python -I -S -B tools/summarize022.py`、022 回归和附录。先写 tools/*023.py 及合成测试。核验作者源码、清单和论文已发布的标量，使用合成输入验证完整流程。把任务、脚本、依赖、环境、预期输入 SHA、预测数值、两个面板、全部判据、失败处理与预算写入 runs/report023 新锁并回读。**此后**才获取或打开 QNLI 两份文件。记录实际输入核验回执，不重写事前锁。若已有新库读数或其他未预期观察，诚实记录何时看过哪些，不能声称全盲。断点绑定锁、输入和切片，已有有效结果只做复用。

## 3. 输入与口径

固定作者[源码](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7)、[文件清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json)、[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md)。沿用 .venv015 和 vendor/corrected-lds015，核对 Git 版本 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`。数据版本 `8aabc7644540c272f5c10d88df608de6774a0657`。只需如下两个文件，放 runs/report023/qnli/ 或引用相同 SHA 的已有副本。禁止全库下载。

| 文件 | SHA-256 |
|---|---|
| qnli/pool.npz | `28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502` |
| qnli/pool_tda_trak5.npz | `94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd` |

先读本地 pinned manifest，按其 url + "/qnli/" + 文件名，用作者 corrected_lds.banks.hub.download 和清单 SHA 获取缺失项，再单独复验。若文件已有但哈希冲突，保留冲突文件，不覆盖。不得换版本、换模型、绕过配对检查或改用其他任务。若不可用，保存锁与排查结果，报告未完成。

调用 load_pool、load_pool_tda、predictions_tda(pool,tda,[0])。核验 _harness.bank_stamp 与 paper/plotdata/fig2.json 的 banks.qnli 完全一致。训练数 50,000，子集占比 0.5，输出 20×400×2,000，预测 400×2,000。检查 nested、训练和查询顺序、子集摘要、float64、全有限、TRAK-5 的 e_features=5、单个归因单元 0 与 tda.g[0] 一致。记录实际元数据和载入版本。TRAK-5 内的五个成员与训练输出的五副本组是两条不同的轴。

## 4. 固定面板与预算

QNLI 共 20 个训练副本行，全部用于估计。J=np.arange(20)。先将全部 400 个子集固定分成不重叠的面板 0 和 1，各 200 个。每个面板内部做 200 次重分组。同一 b 的 L、Rhalf 与 M 使用完全相同的副本组。m=100 的两半不重叠且覆盖 M。每个副本组的五个行号升序，保留四组抽取顺序。

```python
import numpy as np
import hashlib
panels = np.sort(np.random.default_rng([23,400]).permutation(400).reshape(2,200),axis=1)
for a,M in enumerate(panels):
    plan = []
    for b in range(200):
        half = np.sort(np.random.default_rng([23,100,a,b]).permutation(M).reshape(2,100),axis=1)
        G = np.sort(np.random.default_rng([23,5,a,b]).permutation(20).reshape(4,5),axis=1)
        plan.append(np.r_[a,b,M,half.ravel(),G.ravel()])
    arr = np.asarray(plan,dtype="<i8")
    print(a,arr.shape,hashlib.sha256(arr.tobytes()).hexdigest())
```

| 面板 | (200,422) 矩阵的 SHA-256 |
|---|---|
| 0 | `246ac571d4a81a9157f74053212f5ffb4279c34dc533744c93bca5c87b1e6d06` |
| 1 | `4fc11ea3fc18fde5b0f3774051167fc31683976c8f7c5a39ad6097f0a8068f3d` |

对每行核对四条路径均恰好覆盖 J×M 的 4,000 个单元一次。每个面板各 200×3×5=3,000 条逻辑评分。按同一输入下有序的 (子集向量, 副本向量) 精确去重，分别应有 2,775 / 2,782 个不同切片，合计上限 5,557 次新评分。M 的 J 只需每面板算一次，个别五元组也会碰巧重复。保留抽样重数、所有 6,000 个逻辑键和复用映射。不要把重复行当成新训练。

按 022 路径取 g[panel] 和 pool.margins[np.ix_(group,panel)]。m=200 用 components020.components，m=100 用 components022.half_components。保持作者 _heldout.seed_noise(pool)、stacked、CLIP=2、2,000 查询，原有方差触底、相关截断、回退和无效处理。先评分再等权平均。首尾 b 的独立秩和逐查询校验应覆盖必要的去重键。沿用 022 的断点和回读逻辑，在本轮新文件内适配 QNLI，勿调用固定依赖 CIFAR 的旧运行入口。

## 5. 主判与独立报告的机制预测

对每一分数 X 和面板 a 分开计算。B(panel) 为四个五副本分数的均值，P(panel) 为 J 直接评分。定义与 022 一致。

```text
B200 = B(M)                      P200 = P(M)
B100 = [B(L)+B(Rhalf)] / 2       P100 = [P(L)+P(Rhalf)] / 2
d_m(b) = Bm(b) − Pm(b)
g_m(X) = 100 × [mean_b Bm(b) / mean_b Pm(b) − 1]
```

g 用百分数，两个 g 的差用百分点。先在 b 内组合，再跨 b 分别求均值，最后求比值。禁止直接平均行比值、半面板比值或跨面板比值。

### 主判只用 C

每个面板各 200 对。下列三项用于两个面板，共六项未舍入余量均严格为正才保留跨库倍数线索，任一为零或负即停止该主张。

- g200(C)
- g100(C) − 1.5 × g200(C)
- 2.5 × g200(C) − g100(C)

沿用 022 的实用界限。完整报告两个 g、各自绝对分数差、倍数、最小余量和增减平，无论成败都保留反例。若主数据不全、核心计算非有限、P 均值绝对值不大于 1e−12 则未完成，不删行重抽。接近零的 g200 不报告不稳定倍数，按余量判定。同步去掉同一 b 做 200 次复算，报告范围与变号。给出各面板 b 按原顺序分成十组、每组 20 行的 g 和两档差，描述随机划分敏感性。不得把 b、两面板或十组当作独立训练库。

### 机制诊断只用 theta，不参与主判

取作者 [paper/plotdata/fig2.json](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/plotdata/fig2.json) 中 fig2.a.series 的 bank=qnli 且 tda=pool_tda_trak5 条目的 lambda_median，固定为 0.18777943860856183。对照 CIFAR-10 的对应 TRAK-10 条目为 3.4301459729446515。采用全库已发布中位数，不取 lambda_median_fit、rmse 的 lambda_med 或本轮均值。下式是从原有局部近似延伸到校正 Pearson 分组差的**新工作预测**。作者没有给出这条预测。中位数可能无法覆盖查询异质性，也不能据此推出最终 C 的偏移。

```python
def predict(m,lam):
    def beta(r):
        t=lam/r
        return (0.5*t+0.75*t*t)/(m-1)+0.75*t*t/(m*(r-1))
    return 100*((1+beta(5))/(1+beta(20))-1)
lam=0.18777943860856183
p=predict(100,lam)-predict(200,lam)
print(predict(100,lam),predict(200,lam),p)
```

- 预计 g100(theta)≈+0.015488%，g200(theta)≈+0.007706%。唯一量化诊断为两者之差 Δtheta，预测 p=+0.0077819141 个百分点。相同公式代入 CIFAR-10 约 +0.341530 个百分点。两项预测均在打开 QNLI 结果前锁定。
- 分别报告 Δtheta、相对 p 的带符号误差、绝对误差、相对零预测的误差及各自去一范围。只有两个面板均满足 0.5p < Δtheta < 1.5p，才称本次幅度预测命中。这要求实测 Δtheta 到 p 的距离小于到 0 和 2p 的距离，即 |Δtheta−p| 同时小于 |Δtheta| 与 |Δtheta−2p|。这是自定的比较标准，不是置信区间。缺数据单列未测，不能替换指标。
- 保留 rho、theta、N、A、C、H、W 的 g 与方向，其中 W=2 sin(π clip(U,−1,1)/6)/rho。对非回退片核对 C=h(theta×W)，h(t)=6 asin(clip(t,−1,1)/2)/π。固定同一小面板 J 的 W，用各块自己的 theta，算 C_fixed=h(theta_block×W_J) 再按常规求 g。只作定位，不能说是五副本可用的新算法。有回退时保留原始 C，相关分解缺失记 NA。不改变主判。
- 若 C 失败而 theta 命中，明确停止完整评分的跨库倍数主张。若 C 成功而 theta 失败，保留现象，拒绝本次精确幅度解释。若两者失败，不继续调 λ 或挑方法。两者均成功也只报告两个任务、两个尺度的证据。任何结果本轮都结束。

## 6. 交付和复核

在 reports/023 保留 REPORT.md、summary.csv、repeat.csv、diagnostics.csv、leave_one.csv、checks.json 与复现命令，更新 HANDOFF.md。首段写 C 主判和 theta 诊断两项结论。报告条件、有效分母、未测、触底裁剪、失败与预算，明确同一面板的 P200 恒定。保持逐片逻辑键 a、b、panel、group 和 022 组件精度，支持按键追溯复用，不能删去反例。公开表足以复算所有主判、去一及关键机制诊断。

测试覆盖错误输入配对、半面板混入、五元组重叠、重复键、同一切片跨 b 复用、阈值等号、极小分母、无效与续算。独立脚本只用公开表重建，双导出一致。按既有授权范围脱敏提交及核验远端，不强推。加入上游数据来源、版本和许可。原始模型、样本、查询、逐例输出、实际副本或子集清单、绝对私有路径和原始聊天不上传。

## 附录 · 复算 022 后的观察

运行位置为仓库根。无需训练缓存。第一项检查逐行偏移。第二项给出有限扰动界。022 的 J 全无触底，所有片均无相关裁剪。若**只在原触底位置**把放大倍率从 2 任意调低到 [1,2]，保留其他位置、普通 Pearson 和秩统计量，则每个相关项最多移动 0.5，因为原来 |2p_q|≤1。故 theta 最大移动 floor/4000。通过单调转换传播至 C，再对两档作最保守的上下界组合。此界不覆盖改变触底集合、完全解除上限或改动其他分量。最后对同库同面板 SOURCE、TRAK 做 W 固定诊断。

```python
import csv
from pathlib import Path
import numpy as np

def read(tag):
    with Path("reports",tag,"repeat.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))
old,src,cur=map(read,("020","021","022"))
def load(panel,method="T"):
    rows=[]
    for k in ("I","B1","B2","B3","J"):
        if panel=="M" and k in ("I","J"):
            r=5 if k=="I" else 20
            v=[z for z in old if z["method"]==method and int(z["r"])==r]
        elif method=="S":
            v=[z for z in src if z["stage"]==k]
        else:
            v=[z for z in cur if z["panel"]==panel and z["group"]==k]
        v.sort(key=lambda z:(int(z["stream"]),int(z["b"])))
        assert [(int(z["stream"]),int(z["b"])) for z in v]==[
            (a,b) for a in range(2) for b in range(200)]
        rows.extend(v)
    def col(k):
        return np.array([float(z[k]) for z in rows]).reshape(5,2,200)
    u,rho,theta,floor,clip,c=map(col,("U","rho","theta","floor","clip","C"))
    assert np.all(u>0) and np.all(rho>0) and not clip.any() and not floor[4].any()
    w=2*np.sin(np.pi*np.clip(u,-1,1)/6)/rho
    def h(t):
        return 6/np.pi*np.arcsin(np.clip(t,-1,1)/2)
    assert abs(h(theta*w)-c).max()<1e-12
    return np.stack([c,h((theta-floor/4000)*w),h((theta+floor/4000)*w),
                     theta,h(theta*w[4])])
def gap(x):
    return 100*(x[:,:4].mean((1,3))/x[:,4].mean(2)-1)
def each(x):
    return 100*(x[0,:4].mean(0)/x[0,4]-1)
full=load("M")
half=(load("L")+load("Rhalf"))/2
ratio=each(half)/each(full)
print("larger, inside, above",(ratio>1).sum(1),
      ((ratio>1.5)&(ratio<2.5)).sum(1),(ratio>2.5).sum(1))
print("bounds",gap(half)[1]/gap(full)[2],gap(half)[2]/gap(full)[1])
for name,x in (("SOURCE",load("M","S")),("TRAK",full)):
    print(name,"C, theta, fixed W",gap(x)[[0,3,4]])
```
