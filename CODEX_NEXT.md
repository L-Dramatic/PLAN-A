# PLAN-A 第 015 轮 · 复现 corrected-lds 图 2(a) 的一个点

**给本地 Codex 的执行任务。** 在原 [L-Dramatic/PLAN-A](https://github.com/L-Dramatic/PLAN-A) 工作区开一条新的论文复现线。只复现 **CIFAR-10 / ResNet-9，EK-FAC 单模型，100 个训练子集，每个子集 5 个种子**。先按作者流程复原结果，再检查在完全相同的抽样输入下，两种估计器的误差有什么区别。只做这一个配置，完成后交接并停止。

本轮**新增训练 0 次、重新计算训练数据归因分数 0 次**。允许下载作者的公开代码、必要依赖和两份指定的训练缓存。只用 CPU，不用付费服务。不要加载旧 MNIST 的数据、模型和 201 个留出目标，不重开第 014 轮已关闭的排名分支，不扫参数、不扩数据集、不自动开始 016。

## 一、固定版本和输入

1. 先检查分支、远端、工作区、AGENTS、HANDOFF、当前根任务以及已有的 015 结果。014 实验提交 `4aa9fe02c08f4e3915f787dc1a1639721533c415`，之后 `0ee8e50` 同步对话。允许后续正常提交。保留用户修改，已有匹配缓存或断点先核验再复用。
2. 若根目录 `CODEX_NEXT.md` 的原始 Git 内容 SHA-256 为 `b7a6bdcdd63c21e3b9f5cc018ba4f07d5acdc8fc9d949f4bbac01566c6cb238f`，把该原文按字节归档到 `reports/014/TASK.md`，修复 014 报告的任务链接，再将本任务设为根任务。若已是本文，查历史确保 014 原文已保存。遇到其他版本或同名冲突则保留原件，另存本轮任务到 `reports/015/TASK.md` 或未占用的同级文件并说明。勿改历史结果。
3. 论文为 [Vary 等，Efficient and Accurate Causal Validation of Training Data Attribution](https://arxiv.org/abs/2611.19451)。固定 [simonvary/corrected-lds](https://github.com/simonvary/corrected-lds/tree/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7) 提交 `3cccdeab679bbcd5597ddecfb5be3ec04904e1c7`。代码放在本地被忽略的 vendor 或 runs 目录。使用独立环境，Python ≥ 3.11、NumPy ≥ 1.26、SciPy ≥ 1.11。直接导入整份图脚本时装作者的 figs 依赖。保留旧环境，不改作者源码或旧依赖。
4. 先独立读取 [作者作图文件](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/plotdata/fig2.json) 的 `rmse.cifar10` 和 `params`。按 kind、R、m 精确定位两行。它们只用于对照，不能填入实测列。先验证下方抽样摘要，即使下载缓存受阻也能完成这一步。
5. 依据 [banks-manifest.json](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/banks-manifest.json) 的 `url` 与 `banks.cifar10`，只下载下面两项。固定数据提交 `8aabc7644540c272f5c10d88df608de6774a0657`。可调用 `corrected_lds.banks.hub.download(manifest["url"] + "/cifar10/" + filename, dest, sha256)`，已存在的文件先核对哈希。不运行全量 fetch-banks、全图重算或训练库构建。

| 文件 | SHA-256 |
|---|---|
| cifar10/pool.npz | `28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1` |
| cifar10/pool_tda_ekfac.npz | `596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3` |

两个文件都通过完整校验后，用作者的 `load_pool`、`load_pool_tda` 和 `predictions_tda(pool, pool_tda, [0])` 做配对检查。读出形状应为 (40, 300, 2000)，预测为 (300, 2000)。E=1 取第 0 个 EK-FAC 成员，不能用 30 个成员的平均。核对训练集和查询摘要、子集顺序、数值有限性。记下代码、数据、参数和环境版本，下载或校验失败时先查缓存、官方固定版本替代下载方式与本地依赖，不放宽校验。

## 二、原样复现两个主结果

以 [paper/fig2.py 的单点循环](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/fig2.py#L78-L119)、[抽样划分](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_heldout.py) 和 [估计函数](https://github.com/simonvary/corrected-lds/blob/3cccdeab679bbcd5597ddecfb5be3ec04904e1c7/paper/_rmse_corrected.py#L65-L78) 为准。只写外层单点驱动，复用原始估计函数。不要调用另一个图的全量 compute。

- 对 b = 0 到 199，使用 `_heldout.split(40,b,20)`。20 个种子用于参考值，另 20 个供估计抽样。每个 b 用全部 300 个子集及参考种子调用 `_rmse_corrected._estimate("corrected", g, pool.margins[ref])`，两法共享该参考值。参考与估计的种子必须不重合。子集可以重合。按原代码使用 `with _heldout.seed_noise(pool):`，保留 CLIP=2.0。
- 原论文普通估计 naive 用抽样流 0，校正估计 corrected 用流 1。每条流只初始化一次，连续抽取 200 次。先抽 100 个子集，再从估计侧抽 5 个种子。保留抽取顺序。每次调用 `_estimate(kind, g[masks], pool.margins[np.ix_(seeds, masks)])`。若中断续跑，可从头只回放抽样序列，跳过已校验的计算。
- 每次误差为本次估计减同一 b 的参考值。bias 是误差均值，sd 是误差样本标准差（ddof=1），RMSE 是误差平方均值的平方根。按作者规则记录有效数和异常，不按结果删划分。N=500 是每次估计调用的已缓存训练结果数量，不能写成新训练次数。

| 作者对照值 | 有效数 | bias | sd | RMSE |
|---|---:|---:|---:|---:|
| naive | 200 | -0.032080289817421455 | 0.0031004125253865688 | 0.03222901627118319 |
| corrected | 200 | 0.0008389872593809733 | 0.004122361722471112 | 0.004196760233971452 |

作者参考值的均值为 0.1390340234376395，样本标准差为 0.00046388651783339834。**本轮数值验收**要求两行均为 200/200，参考值及上表共 8 个浮点统计与图表文件逐项绝对差 ≤ 1e−8。这是项目复现容差。另核对 RMSE² = bias² + (n−1)/n × sd²。输出每项实测、目标和绝对差。

若未通过，先依次定位版本、输入、成员索引、种子切分、随机流消耗顺序、噪声估计器、平均顺序及数值精度。保留首次失败和修复记录。不按答案调公式、换随机种子或放宽门槛。若仍不一致，交付差异报告，第三节记未测。

## 三、主复现通过后，只补一个同抽样对照

**问题**　作者图中的两条曲线抽样不同。固定相同输入时，校正估计的 RMSE 是否仍更低、误差标准差是否仍更高？

复用前面 200 个参考值及两条流所有抽样。保留原始结果，只补两个空格。每格 200 次估计，无需新训练或新抽样。

| 使用的子集和种子 | naive | corrected |
|---|---|---|
| 流 0 | 原图结果 | 补算 |
| 流 1 | 补算 | 原图结果 |

每条流分别报告两法的 bias、sd、RMSE 和 corrected 减 naive 的差。再按 b 配对，统计校正后绝对误差变小、变大、持平的次数及差值的 P10、中位数、P90。分母用两法共同有效划分，平局为绝对误差之差绝对值 ≤ 1e−12。另保留各自全有效统计，缺失列明原因。核对每条流两侧参考值一致且选择的子集、种子完全一致。不要合并两条流充当 400 次独立实验。按两条流各自方向解释，一致和反向都保留，不设新的成功门槛。

参考值来自另组种子上的校正估计，仍有估计误差，并与校正方法共享公式。只能说某法离该参考值更近。不能据此宣布真实胜负、归因方法排名更准、所有数据集普遍受益或证明校正方法有漏洞。不要根据结果扩大范围。

## 四、公开交付与停止

- 新增独立的 015 驱动、公开复算脚本和测试。公开复算默认只读公开表，不要求下载论文缓存。测试覆盖两流连续抽样、参考无交集、复用同一输入、缺失或非有限记录、错误哈希、样本标准差及 RMSE 恒等式。记录实际执行的命令、环境、测试和未测项。
- `reports/015/REPORT.md` 写清版本、数据来源和署名、预算、原图复现与同抽样对照、失败及反例、结论边界。附 Windows 环境可运行的复算命令。更新 README 与 HANDOFF。
- `summary.csv` 保留两条流 × 两种估计器及原图标记、有效分母、三项误差统计及适用的原图对照值。`repeat.csv` 完整时 400 行，每行一个流和 b，列含 stream、b、reference、naive、corrected、两侧误差、有效标记与异常原因。两法的值都是跨查询的标量汇总。主复现未通过时允许补算列为空，绝不把未测填成零。
- `checks.json` 写入输入哈希、任务和脚本哈希、环境、两个抽样摘要、形状和配对检查、8 项复现差异、测试与公开重建误差。用独立脚本仅凭公开表重建两行原图结果、两条流的配对结果和参考值统计。参考值按 b 去重。能完成的部分都交付，下载受阻时明确区分“已读取作者数据”和“已由缓存复现”。
- 依 AGENTS 逐项检查公开内容。第三方仓库、数据缓存、抽样下标、逐查询读出、模型、私有路径、下载凭证和原始聊天留在本机。注明作者、论文、代码和数据来源及适用许可。仅在已有授权范围内提交并推送到 L-Dramatic/PLAN-A，核对远端提交，禁止强推。汇报时给出报告链接、提交号和下一步判断。完成即停。

## 附录　下载数据前可做的抽样回归

以下仅检查抽样顺序，不生成模型结果。用本轮驱动实际生成的数组独立比对。摘要基于 NumPy 2.3.5，若版本差异导致不一致，先对齐抽样实现和环境并记录。

```python
import hashlib
import numpy as np

def plan(flag):
    rng = np.random.default_rng([0, 5, 100, flag, 2, len("cifar10")])
    for b in range(200):
        p = np.random.default_rng([0, 7, b]).permutation(40)
        ref, available = np.sort(p[:20]), np.sort(p[20:])
        masks = rng.choice(300, size=100, replace=False)
        seeds = rng.choice(available, size=5, replace=False)
        assert len(set(ref) | set(seeds)) == 25 and len(set(masks)) == 100
        yield b, ref, masks, seeds

for flag in (0, 1):
    a = np.stack([np.r_[b, ref, masks, seeds] for b, ref, masks, seeds in plan(flag)])
    assert a.shape == (200, 126)
    print(flag, hashlib.sha256(a.astype("<i8").tobytes(order="C")).hexdigest())
```

| 流 | 预期 SHA-256 |
|---|---|
| 0 | `91f84ce41dbab451700031832fc07a2d3234b760f66b5b25022e6ceb6c50eb96` |
| 1 | `9661ccabdefd83cfc03271a5b60ff59f7914a2f8671948584b933e15926efa9c` |
