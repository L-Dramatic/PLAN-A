# 第 015 轮 · corrected-lds 图 2(a) 单点复现

2026-12-20 · [任务书](../../CODEX_NEXT.md) · [主表](summary.csv) · [同抽样对照](paired.csv) · [逐重复表](repeat.csv) · [核验记录](checks.json)

**原图单点复现通过。固定相同抽样后，校正估计离作者参考值更近，但误差标准差更高。** 仅测 CIFAR-10 / ResNet-9、EK-FAC 单模型、100 个子集 × 5 个种子。两条流都显示，校正将约 −0.032 的平均误差移至略高于零，抵消了误差波动上升对 RMSE 的影响。

## 原图数值验收

从两份作者缓存实际计算。先计算 200 个共享参考值，随后按原图分别计算流 0 的 naive 和流 1 的 corrected，两行均为 **200/200**。首次验收 8 项全部通过，最大绝对差 6.94×10⁻¹⁸，预定容差 10⁻⁸。未改抽样、公式、门槛或分母。

| 统计 | 本地实测 | 作者图表 | 绝对差 |
|---|---:|---:|---:|
| 参考均值 | 0.1390340234376395 | 0.1390340234376395 | 0 |
| 参考样本标准差 | 0.0004638865178333982 | 0.00046388651783339834 | 1.6263032587282567e−19 |
| naive bias | -0.03208028981742146 | -0.032080289817421455 | 6.938893903907228e−18 |
| naive sd | 0.0031004125253865688 | 0.0031004125253865688 | 0 |
| naive RMSE | 0.03222901627118319 | 0.03222901627118319 | 0 |
| corrected bias | 0.0008389872593809731 | 0.0008389872593809733 | 2.168404344971009e−19 |
| corrected sd | 0.004122361722471112 | 0.004122361722471112 | 0 |
| corrected RMSE | 0.004196760233971452 | 0.004196760233971452 | 0 |

## 复用相同子集和种子

通过主验收后，仅补算流 0 的 corrected 和流 1 的 naive，各 200 次。两流内各 200 对输入完全一致。没有无效划分、缺失或剔除，单方法分母与配对分母相同。差值行按 corrected 减 naive 计算。

| 流 | 方法 | 有效数 | bias | sd | RMSE |
|---|---|---:|---:|---:|---:|
| 0 | naive（原图） | 200 | −0.03208029 | 0.00310041 | 0.03222902 |
| 0 | corrected | 200 | +0.00093306 | 0.00407940 | 0.00417479 |
| 0 | 差值 | 200 | +0.03301335 | +0.00097899 | −0.02805422 |
| 1 | naive | 200 | −0.03218043 | 0.00311888 | 0.03233046 |
| 1 | corrected（原图） | 200 | +0.00083899 | 0.00412236 | 0.00419676 |
| 1 | 差值 | 200 | +0.03301942 | +0.00100348 | −0.02813370 |

| 流 | 绝对误差变小 / 变大 / 持平 | 差值 P10 | 中位数 | P90 |
|---|---:|---:|---:|---:|
| 0 | 200 / 0 / 0 | −0.03262508 | −0.03038571 | −0.02203880 |
| 1 | 200 / 0 / 0 | −0.03265266 | −0.03088159 | −0.02259066 |

两条流各自都未观察到绝对误差反向的划分。但校正后误差标准差分别增加 0.000979 和 0.001003，不能把 RMSE 下降解释为重复间波动变小。参考值由另一组种子估计，仍有噪声，且与 corrected 共享公式。这里衡量的是到该参考值的距离，无法据此判定谁更接近真值、归因排名是否更准、方法是否存在漏洞，或结论能否推广到其他数据集。

## 数据、署名和范围

[Simon Vary、Alireza Mousavi-Hosseini、Roger Grosse，Efficient and Accurate Causal Validation of Training Data Attribution](https://arxiv.org/abs/2611.19451)。作者和版本据[引用文件](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/CITATION.cff)。[corrected-lds 1.0.0](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7) 代码 © 2026 Simon Vary 与 Alireza Mousavi-Hosseini，MIT，另见上游 THIRD_PARTY_NOTICES。固定提交 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`，未修改作者源码。

[作者清单](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json) 指向 [corrected-lds/data 的 CIFAR-10 缓存](https://huggingface.co/datasets/corrected-lds/data/tree/8aabc7644540c272f5c10d88df608de6774a0657/cifar10)，数据提交 `8aabc7644540c272f5c10d88df608de6774a0657`。[数据卡](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/docs/hf-dataset-card.md) 标注 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。本轮对该数据做抽样、估计和汇总，公开的派生统计表沿用此许可。只下载以下两份缓存，分别经作者下载器和本轮驱动校验。

| 文件 | 实测 SHA-256，与清单一致 |
|---|---|
| pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| pool_tda_ekfac.npz | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |

作者 `load_pool`、`load_pool_tda`、`predictions_tda(pool, tda, [0])` 通过配对检查。训练集 50,000、查询 2,000，摘要分别为 `0c79d6744e51f344`、`72eeeba5111be6e3`，训练和查询顺序一致，子集顺序摘要 `5a80022843ba3099`。读出形状 (40, 300, 2000)，预测库 (30, 300, 2000)，实际预测 (300, 2000) 与成员 0 完全一致，数值均有限。缓存制作版本戳 `corrected-lds-0.1.0` 与图表一致。

## 计算与复算口径

- 从 [fig2.json](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/plotdata/fig2.json) 先读 params、banks.cifar10、rmse.cifar10，再按 kind、R=5、m=100 各定位唯一一行。目标只用于核对。驱动仅导入作者 [fig2.py 单点逻辑](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/fig2.py#L78-L119) 对应的辅助模块，未导入整图或调用全量 compute。
- 对 b=0…199，用作者 `_heldout.split(40,b,20)` 分成两侧。每次参考使用全部 300 个子集和参考侧 20 个种子。估计侧与之无交集，子集允许重合。每流仅初始化一次 RNG，依次无放回抽取 100 个子集、5 个种子，保持抽取顺序。每次估计 N=500 表示读取的已缓存训练结果数。两流 (200,126) 数组分别与附录逐项相符，完整摘要见 checks.json。
- 全程在 `_heldout.seed_noise(pool)` 内调用原始 `_rmse_corrected._estimate`。nested 使用 stacked 种子噪声估计，CLIP=2.0。先在所选种子上平均读出，naive 对每个查询跨子集计算 Spearman，再跨查询聚合。corrected 按作者实现组合去偏秩相关与噪声校正系数。参考也用 corrected。主验收通过后，在各自原数组上补算另一方法，按流和 b 核对输入指纹，共用同一参考向量。
- [repeat.csv](repeat.csv) 每行一个 (stream,b)，仅含跨查询标量。误差为估计减参考。无效值留空并注明原因，有效标志为 1 时参与统计。按 b 去重后计算参考统计。每格单独在有效误差上计算 bias（有符号均值）、sd（样本标准差，ddof=1）、RMSE（平方均值开方）。偏差绝对值、sd、RMSE 越小分别表示偏移、波动、相对该参考的均方根误差越小。
- [summary.csv](summary.csv) 每行一个流和方法，original 标记原图，补算行没有原图目标。[paired.csv](paired.csv) 每行一个流，在共同有效 b 上重算两侧统计。delta 均为 corrected 减 naive。分位数按绝对误差差值线性插值，绝对差不超过 1e−12 记平局。重复间会复用缓存，两流共享参考，不能当作 400 个独立实验。此点不涉及按数字分组或同步去一，未导出逐查询数据。

## 执行记录与 Windows 复算

在仓库根目录运行。只复核公开结果时，一条命令即可，无需作者代码、第三方 Python 包或训练缓存。

```powershell
python -B tools/summarize015.py
```

本机 Windows，CPU，Python 3.13.4，NumPy 2.3.5，SciPy 1.16.3。以下为本轮从固定版本复算的等价命令，首次建环境及克隆仅执行一次。原有虚拟环境保留。只用辅助模块，无需 figs 绘图依赖。

```powershell
git clone --no-checkout https://github.com/simonvary/corrected-lds.git vendor/corrected-lds015
git -C vendor/corrected-lds015 checkout --detach 3cccdeab679bbcd5597ddecfb5be3ec04904e1c7
python -m venv .venv015
$env:PATH = "$PWD\.venv015\Scripts;" + $env:PATH
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
python -m pip install numpy==2.3.5 scipy==1.16.3
python -m pip check
python -B tools/inputs015.py --download
python -B tools/run015.py
python -B -m unittest discover -s tools -p "test_*015.py" -v
python -B tools/export015.py
python -B tools/export015.py runs/rebuild015/public
```

[输入](../../tools/inputs015.py)先核对作者版本、目标和两流摘要，再按完整哈希复用或下载。[驱动](../../tools/run015.py)每 10 次将标量写入本地断点，续跑重放抽样，核验输入、版本、脚本和断点摘要。[导出](../../tools/export015.py)只读已完成的本地结果，[独立复算](../../tools/summarize015.py)用标准库从公开逐重复表重建，核对主表、配对表和验收差异。[测试](../../tools/test_point015.py)使用合成数组，首次重复键测试遗漏写表函数的文件名参数，修正测试调用后全部通过。此错误未影响估计器、输入或预算。

另一次本地断点审计最初把运行结束后生成的配对计数也计入运行前输入摘要，导致摘要比对失败。按驱动写入时的字段复核后，五份断点的校验和、输入绑定、两侧抽样指纹及所有逐重复标量均与记录相符。已将这项核验纳入导出脚本，三份 CSV 未变，未重跑估计。

## 核验与停止

10 项本轮测试通过，pip check 通过。两次导出的 3 份 CSV 和 checks.json 逐字节一致。独立重建最大绝对差 6.94×10⁻¹⁸。四格分别检查 RMSE² = bias² + (n−1)/n × sd²，主表与重建统计的最大恒等式残差均小于 3×10⁻¹⁹。另用 `python -I -S -B tools/summarize015.py` 隔离第三方包复核。checks.json 的 SHA-256 为 `97b54ab6667e41b00a4eaaaa887b123b753369275c0ee41ee43986af1e5bcc71`。

仅 CPU，新增训练 0 次，重算训练数据归因分数 0 次。只运行 200 次参考估计、400 次原图估计及 400 次同抽样补算。没有使用付费服务。原始缓存、断点、作者仓库和独立环境留在本机。未加载旧 MNIST 数据、模型或 201 个留出目标，历史分支保持关闭。其他配置、整图和其他数据集均未测。按任务书在此停止，未启动 016。
