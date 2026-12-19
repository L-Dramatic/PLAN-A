# PLAN-A 第 009 轮 · 复现 dattri 的逐图删除评价，检查相邻训练编号是否产生相似读出

请在 [L-Dramatic/PLAN-A](https://github.com/L-Dramatic/PLAN-A) 原工作区执行。先给第 008 轮补一张描述性分解表并更正一行笔误，随后开始本轮唯一的新问题。使用原 299 个探索目标及已有训练图。只新增两份官方单图删除数据文件，合计约 10 MB。全程 CPU，不训练、不前向、不新增投影或掩码、不访问付费服务。禁止计算、导出或查看其余 201 个目标的读出。

**008 的决定已经生效。** D10 与 Out 的排名比较结束，不再用其他指标、子群或面板重选胜者。半集名单针对性 S、单张删除 LOO 和十张联合删除 H 是三个不同的问题。H 仍为未测。本轮不启动任何删除重训。

## 1　先锁定与归档

先核对 Git 状态、分支、远端，读 AGENTS、HANDOFF、README、第 001、008 轮任务与报告。运行 `python -B -m unittest discover -s tools -v`，基线 109 项，写清实际通过、失败、跳过和依赖版本。保护用户修改、旧代码、旧结果、聊天同步和缓存。新文件写入新建的 runs 子目录。

- 若根任务仍为 008 且 SHA-256 为 `85ce18db7a46f0ab9e8dd4b6da47b0481ad3ee1118f848f659d8e878f2cfb676`，先将原字节归档到 `reports/008/TASK.md`，修正报告链接，再用本文更新根任务。若已有其他修改，保留原件，将本文置于 `reports/009/TASK.md`，不覆盖同名不同内容的文件。
- 核对 `reports/008/checks.json` SHA-256 为 `a4febf277b82bdeccf142894d3e03c5571de4ddeb85635e85f5e138e2c4bb936`，逐一验证其中 CSV 和脚本哈希。对照 `jackknife.csv` 与 checks 的 old / jackknife / S_D10，自动格式化 008 报告 §4 中这一行，保留更正说明。其余 008 数字原样保留，不改原始表和判定。

```text
| 旧 | D10 S | 0.203752 | 0.231317 | 0 | 0.039445 |
```

- 从 `reports/001/checks.json` 和原 `runs/expanded01/trained_10/cache.npz` 冻结第一轮原始 TRAK-10 分数。该缓存 SHA-256 应为 `f2ae2b11720bd541df85d9ea2c99e44532ffe83305fcb201d8fb931927479871`。参照 `tools/verify002.py` 的 metadata 复核训练 ID 0…4999、标签、训练图像顺序、探索 ID 与顺序、分数形状 [5000,299]。只取这一份分数，不换稳定版、Ridge、D10 或 Out。回放原 298 个有效目标上的 LDS 至第一轮记录的精度。它只用于核对输入。
- 在读取 LOO 数据值之前，记录任务哈希、代码版本、原始缓存和 ID 绑定、被评估的方法、数据版本、主量、区块与规则。实现和合成测试先于观察真实 LOO 数值。若已有 LOO 被本项目读过，说明用途。若无法核实某项必要输入，停下依赖该项的计算，独立部分照做，不用近似数据补齐。

## 2　仅用现有缓存给第八轮收尾

这部分只回答两法共有的 S 为什么集中，最多一张附表和一段说明。008 公开主表中按类均值乘以类内对数，数字 3、7、9 共 33 对，分别占新面板 Out、D10 有符号总 S 的 80.17%、79.41%，旧面板为 81.49%、81.15%。这三类是在读表后选定，两个面板共用目标，须标明事后描述。

1. 复用 `freeze008.load()` 和 `panel008.verified(x)`，检查冻结哈希、脚本与数组和 111 对绑定。不要调用采集入口。按 `metrics008.support` 复核旧、新主表和类均值，两面板分开，两法分开。对每一对定义 X 为两张目标各自前十图入样数之差，T 为两端发布读出之差，方向都用 i 减 j。令 b = 2 sd(X) sd(T)，样本标准差分母 m−1。核对 S = b × Pearson(X,T)。b 为 0 时 S 为 0，相关系数未定义。
2. 将 33 对与其余 78 对分别汇总。报各组的均值 S、sd(X) 的均值、sd(T) 的均值、均值 b、ΣS/Σb 及有定义的逐对相关中位数和分母。Σb 为零时比值记缺失。再以 B = 均值 b、R = ΣS/Σb 验证两组均值差的恒等式。

```text
mean(S)_G − mean(S)_其余
= (B_G − B_其余) × (R_G + R_其余)/2
+ (R_G − R_其余) × (B_G + B_其余)/2
```

前项描述尺度，后项描述按 b 加权的相关。两项可互相抵消，不宣称因果。只对新 30 行，用经核实的同一份 `panel.npz` 内 log_odds 再做一次同表诊断。核实 Y = −logaddexp(0,−log_odds) 和逐列秩是否一致，若有差异先报并列与数值误差。不得由旧平均真值倒推 log odds，不用辅助读出重做方法排名。

3. 用原配对键局部对齐，报告新旧最负的 ΔS 是否同一对、两边按 |ΔS| 排名前五的交集数、最大单对 |ΔS| / Σ|ΔS|。平局用原配对序号打破，分母为零记缺失。新面板最负一对约为净差的 79.84%，这个分母有正负抵消。不要据此删除配对或称其解释了 80% 的变异。所有逐对数据和 ID 留在本机。到此结束 008。

## 3　复现原论文中的另一个观测

[dattri，NeurIPS 2024，§4.2 图 2c、2d](https://proceedings.neurips.cc/paper_files/paper/2024/file/f732683302d91e47610b2416b4977a66-Paper-Datasets_and_Benchmarks_Track.pdf#page=8) 报告 MNIST + MLP 上多种方法的 LOO 相关性很弱，LDS 仍能测到信号。先在冻结的 TRAK-10 探索子集按作者定义复算。没有重现论文的完整超参搜索和 500 列，不能声称精确复现整张图。

核心问题来自 [retrain_loo 源码](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/model_util/retrain.py#L89-L126)。这条实现路径删除一个 ID 后保序压紧其余训练样本，重建的 DataLoader 默认不打乱，调用训练函数时传入同一个 seed 参数。若执行条件固定，分别删掉相邻编号 a 和 a+1，两个保序序列仅一个位置不同，删 a 和 a+h 则有 h 个位置不同。这里数的是输入位置，不能直接推出模型输出的变化。原始图像按编号可能也有结构，发布时具体命令、批大小、初始化和顺序未必可追溯。

**本轮只问发布的单图删除读出有没有额外的局部相似性。** [Wang 等的研究](https://arxiv.org/abs/2412.09538) 已讨论训练顺序和按训练轨迹定义的删除影响。发现编号相关也不能单凭关联宣称找到了原因、推翻 LOO 或取得首创。

### 获取与对齐

只在本地没有哈希一致的文件时，取 [官方 LOO 目录](https://huggingface.co/datasets/trais-lab/dattri-benchmark/tree/main/mnist_mlp/loo) 的两个文件。沿用 `tools/capture_dattri.py` 的 HF_REV 与 `tools/prepare_mnist.py` 的校验下载逻辑，URL 为下方前缀加文件名。单独缓存，不修改历史 SHA 字典。先检验文件 SHA-256，勿误用 Xet 哈希。遇到网络错误先查缓存并重试同版，不切换任意镜像或版本。

```text
https://huggingface.co/datasets/trais-lab/dattri-benchmark/resolve/00fb060433b9106f62f91e1cbb21164d693f8ed5/mnist_mlp/loo/
indices_loo.pt        ac3f64d7e8dee30cf11d22f5ebdff6d74019464da348f9fb65045a116739e8b3
target_values_loo.pt  f7082ed8e224536cdf4e483c7c95b65d9bb40505d5b0c982c8a82e8c99041697
```

- 按 [发布读取代码](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/benchmark/load.py#L313-L338) 核验语义。用 CPU、`torch.load(..., map_location="cpu", weights_only=True, mmap=True)`。官方文件整体含 500 列，确认形状后第一步就按 001 探索 ID 取 299 列，释放全映射。除整文件哈希与形状外，不统计、导出、打印或检查另外 201 列。若无法安全限定列，停止这部分。合成测试修改未选列为 NaN 仍须保证输出不变。
- [真值生成函数](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/metric/ground_truth.py#L67-L95) 可能以浮点存储 ID。先验证所有值有限、逐项为精确整数、长度 5000 及恰为 0…4999 的排列。先报告原序是否为恒等，再按被删 ID 对齐行，校验逆置换。缺失、重复、方向或列绑定不明时不得猜测排序。原始目标须确认为 [5000,500]，切片后 [5000,299]。
- [loo_corr](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/metric/metrics.py#L78-L128) 忽略 indices，按行位置逐列做 Pearson。对齐后用作者函数和独立 float64 中心化点积复算。若原序非恒等，另列未对齐作者调用，仅作错位诊断。保留发布数值及符号，不因相关性低或负而翻转。若实际目标定义未能核实，称为发布读出。无须减全量模型的逐列常数。
- 报有效目标数、均值、中位数、正负零、常量列和非有限列，区分分数与读出问题。核对逐列有效掩码与最大数值误差，保留作者精度结果。统计逐列并列比例和相邻行完全相同率。LDS 与 LOO 可另报共同有效目标上的各自均值，不对两种相关系数做差来判断谁更好。若 LOO 读出存在非有限值，不静默删行，定位来源并将相应结论标待定。

## 4　主诊断只看相邻删除 ID

按删除的训练 ID 从小到大排列。对每个探索目标，沿 5000 行做平均秩并中心化，除以样本标准差，得到矩阵 U。保留所有非恒定且有限的 LOO 目标，不因 TRAK 分数是否有效而筛掉读出。若无有效目标则停止。用秩是为了避免少数输出尺度大的目标支配距离，保持发布 Pearson 复算不变。

**观测量。** 按原编号连续分成 20 个各 250 行的区块，边界为 0、250、…、5000。只取块内相邻行，共 4980 条边，跨块 19 条不参与。每条边计算两行之差的逐列平方，跨边与列等权取均值得 D。参考 E 是在每个区块内仅打乱同训练标签的行时 D 的精确期望。保持行向量完整，所有目标共用同一置换。主量 A = 1 − D/E，正值表示相邻行比打乱参照更接近。E 为零时记未定义。区块宽度只用于控制局部数据顺序，与原训练批大小无关。

**计算 E。** 对某一列，令一个区块内标签 g 的行数为 n_g、均值为 μ_g、总体方差为 v_g（除以 n_g）。边两端标签不同，平方差的期望是 v_g + v_h + (μ_g − μ_h)²。同标签时为 2 n_g v_g/(n_g−1)，因为是无放回抽两个不同位置。单例标签不会在同标签边上出现。先对每条边和列平均，再取比值。附录代码给出分块分列结果。无需跑大量随机置换或汇报显著性。

固定输出以下核验，主量和规则不随结果变更。

- 报 D、E、A、逐目标 A 中位数和正负零分母。固定全表秩和标准化，只删除一个区块的边及其参考贡献，报 20 个剩余比值的范围和非正次数。另报用未取秩的发布值逐列标准化后得到的 A。后一项只诊断并列和尺度。不要把行、目标或区块数当成独立训练次数。
- **两项对照**。用同样的算法处理已绑定的 5000 张训练图和第一轮 TRAK-10 分数。训练图用原始 784 像素除以 255，不逐像素标准化。分数用逐列标准化平均秩。三张表的行都依训练 ID 排列、用相同标签和区块。另列 LOO 与分数在共同有效列上的 A。原图和分数可暴露训练数据自身的顺序结构，不能排除所有混杂。
- 报 LOO 秩距离在同区块内间隔 h = 1、2、4、8、16、32、64、128 的 D、E、A 和边数 20 × (250−h)。每个 h 用实际端点标签重算 E，勿平移套用 h=1 的参考值。这张表仅作解释，不能选最好的 h。另给每个 h 的同标签边占比。
- **探索性投入规则**。只有 h=1 的 LOO 主量 A ≥ 0.10，逐目标 A 中位数为正，20 次去掉一个区块都为正，且在共同有效列上 LOO A 高于分数 A、主量高于原图 A，才保留“值得核对训练顺序的编号结构”这条线索。10% 是本次为决定是否再投入而设的降幅，没有统计显著性含义。若原图或分数也有同等或更强结构，报告混杂未排除。其余情况停止该线索。缺必要输入或分母为零则记待定。所有情况都不改块宽、不换方法、不追加目标和训练，不用 LOO 评价 D10 与 Out。

即便通过，也只说明有编号结构。还没有证据证明相邻性造成 LOO 相关性低、改变方法选择或影响 H。若后续需要验证机制，必须另行设计只改变删除后排布、控制初始化和批顺序的实验，本轮不执行。若未通过，不继续在同一张表上寻找其他周期或阈值。

## 5　测试与交付

合成测试覆盖 ID 乱序和逆置换、精确浮点整数与非法 ID、留出列隔离、常量和并列、正负 Pearson、异标签与同标签无放回、单例层、跨块边界、不同间距、线性平移与翻号、零分母及 S 分解。独立枚举几组不超过 6 行的全部合法排列验证 E，另用仅标签决定、纯常量、连续趋势的合成数组检验方向。无需下载数据运行离线测试。用第二种实现核对真实数据的 D 和 E。

提交必要脚本和测试、`reports/009/REPORT.md`、`summary.csv`、`distance.csv`、`closeout008.csv`、`checks.json`。首屏写原始 TRAK-10 的 LOO 和有效分母、相邻距离降幅及两项对照、停止判断。008 分解放附表，保留反例、有效分母、未测项、下载量、实耗、版本及 Windows 复算命令。冻结输入后在两个新目录重建公开数据，核对哈希。把计时放报告，别混入确定性输出。原始数据、模型、逐行逐对读出、个人路径和凭证不提交。更新 README 与 HANDOFF，按用户授权逐项检查暂存并提交、推送到 L-Dramatic/PLAN-A，不强推。

## 附录　可核验的 h = 1 参照实现

输入 x 是上文已处理的二维矩阵。下列函数返回观测项与期望项，先各自对全部块和列求均值，再求 A。逐列诊断时只对块求均值。其他间距在调用方实现，先验证与 h = 1 完全相符。

```python
import numpy as np


def adjacency_reference(x, labels, width=250):
    """返回每个连续区块内各列的实测距离和打乱期望，形状均为 [块数, 列数]。"""
    x, labels = np.asarray(x, dtype=np.float64), np.asarray(labels)
    if (x.ndim != 2 or not x.size or not np.isfinite(x).all()
            or labels.shape != (len(x),) or labels.dtype.kind not in 'iu'
            or not isinstance(width, int) or width < 2 or len(x) % width):
        raise ValueError('check rows, labels or block width')
    obs, ref = [], []
    for start in range(0, len(x), width):
        a = x[start:start+width]
        _, k = np.unique(labels[start:start+width], return_inverse=True)
        size = np.bincount(k)
        mu = np.stack([a[k == i].mean(0) for i in range(len(size))])
        var = np.stack([a[k == i].var(0, ddof=0) for i in range(len(size))])
        l, r = k[:-1], k[1:]
        expected = var[l] + var[r] + (mu[l]-mu[r])**2
        eq = l == r
        count = size[l[eq], None]
        expected[eq] = 2 * var[l[eq]] * count / (count-1)
        obs.append(np.mean(np.diff(a, axis=0)**2, axis=0))
        ref.append(expected.mean(0))
    return np.stack(obs), np.stack(ref)
```
