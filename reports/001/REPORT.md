# 第 001 轮 · MNIST + MLP 的 TRAK 与 LDS 复现

2026-12-19 · PLAN-A · 初始提交 `19fb052`

在 Windows 上修复权重路径兼容问题后，作者脚本与本项目采集器得到相同的全基准 LDS 均值。**TRAK-1 为 0.104488，TRAK-10 为 0.331452**。两者分别只用了 471 和 497 个有效目标，不能把均值之差当成配对增益。复现支持继续做探索性诊断，尚不足以作独立确认。

## 结果与分母

| 方法 | 全基准有效数 / 500 | 全基准 LDS | 探索有效数 / 299 | 探索 LDS | 与作者函数的最大绝对差¹ |
|---|---:|---:|---:|---:|---:|
| TRAK-1 | 471 | 0.104488343 | 280 | 0.103487 | 1.735e−8 |
| TRAK-10 | 497 | 0.331451863 | 297 | 0.328282 | 2.937e−8 |
| 新初始化 1 | 499 | 0.079018 | 298 | 0.082081 | 1.488e−8 |
| 新初始化 10 | 499 | 0.192264 | 298 | 0.200577 | 2.701e−8 |
| 同标签像素余弦 | 未测 | 未测 | 298 | 0.117706 | 未测 |

¹ 探索列中，逐列用 float64 子集和与平均秩内积复算，对照同一归因矩阵的 `dattri.metric.lds`。四组有效性判定分歧均为 0。全基准用作者口径在排除 NaN 后取均值，仅保留汇总。新初始化取种子 41000 及 41000–41009，没有还原作者训练前的参数。像素对照使用原始像素余弦乘以标签相同指示量。

[总表](summary.csv) 中 `full_*` 为完整基准，`explore_*` 为探索集。`one_way_n` 是本人、同类和跨类均有定义的目标数，后三列为这批目标按原图组等权的均值。`pairs` 起为双向配对统计。空白表示未测或该对照不适用。

## 输入、顺序与评分

- [锁定作者源码](https://github.com/TRAIS-Lab/dattri/tree/ef50a35e6cdfa358ca104b7655ef15dcb9650afe) 与 [锁定数据](https://huggingface.co/datasets/trais-lab/dattri-benchmark/tree/00fb060433b9106f62f91e1cbb21164d693f8ed5/mnist_mlp) 保持不变。全量与半量权重包各有 50 个检查点，SHA-256 分别为 `ff8354a3f72e5fa94c441c65a9acf5e4570f4963bb7c7cc199cef0d892755869`、`76d0144a9dd99cca83c9bc4604eeaf6700cf8c0759d7afc501607895b62e0382`。真值、选用权重、划分及缓存摘要见 [checks.json](checks.json)。
- 顺序采样训练行 0–4999、测试列 0–499，逐批核对所有图像、归一化和标签，批大小 500。训练与测试没有字节相同的原图。以原图哈希分组，按标签分层取约 60% 作探索，共 299 列、299 组。其余 201 列仅参与原定全基准汇总，未导出逐例结果，未做错配、置换或独立检验。
- 50 个不同子集各含 2500 个不重复的合法训练 ID。每行出现在 12–38 个子集中。真值为 50 × 500。依据 [真值生成代码](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/metric/ground_truth.py#L180-L198)，逐例交叉熵在重训重复间求平均后取负，直接使用发布值。探索真值 14950/14950 有限，范围 [−20.765463, 0]，127 列有并列，其中 1 列恒定。
- 归因使用 `models_half[:m]`，全量模型 0 只提供匹配所用的分类间隔。按[作者答疑](https://github.com/TRAIS-Lab/dattri/issues/189#issuecomment-3092406052)，归因模型和生成真值的重训模型用途不同。未按编号配对。投影为 CUDA 高斯、512 维、种子 0、最大投影批参数 32、正则化 0。[论文附录 C.1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f732683302d91e47610b2416b4977a66-Paper-Datasets_and_Benchmarks_Track.pdf) 搜索过 512 和 2048，本轮复现锁定脚本的 512，没有从图反推数值或更换种子。
- 对每列将各子集的 2500 个训练分数相加，再用这 50 个和与真值计算 Spearman。按测试 ID 取首个双方有效的探索目标，TRAK-1 全部 50 项经 `math.fsum` 独立核对，与 float64 和的最大差 4.16e−17，与 torch 和的最大差 6.77e−9。独立相关 0.1565906363，作者函数 0.1565906405。逐项表保留在本地 `runs/expanded01_audit/trained_1_target.csv`。四组均无求和导致的秩变化。近并列定义为非零相邻间隔不超过该列最大实测求和偏差的两倍，命中 0 列，精确并列另计。

## 数值异常

1. 原始入口在 `task.py` 把 WindowsPath 传给 `load_state_dict`，报 `TypeError: Expected state_dict to be dict-like`。用 [入口适配器](../../tools/run_official.py) 指向同一缓存并将权重路径转成字符串，作者源码无修改。读取首次输出及其未舍入值，未使用从 0 起算的最佳值代替。
2. 首次采集的 TRAK-1 用 NumPy 求均值为 0.10448833555，与作者 torch 均值差 7.45e−9。统一归约后同种子复核，探索缓存 SHA-256 完全相同，两种 TRAK 的全基准均值均与适配入口一致。首次独立核验因 SciPy 返回 float32 秩而未通过 1e−12 自检，改为归一化前转 float64 后通过。
3. 作者原式 `logp − log(1 − exp(logp))` 在高置信度下有数值风险。TRAK-1 在 `nan_to_num` 之前出现非有限梯度的训练行数为 398/5000，探索列数为 19/299。TRAK-10 对应 4049/50000 和 151/2990 个模型与样本组合，39 列至少出现过一次。所有参考模型梯度都非有限的探索列正好对应全零归因列，分别为 19 和 2，均包含唯一恒定真值列。两组最终分数矩阵均没有非有限探索列。恒定输入的相关系数无定义，未填零。
4. 额外用正确类 logit 减其余类 logsumexp 做[稳定性检查](stability.csv)，仅测探索集。两组非有限梯度均降为 0，各有 298 个有效目标。在原本共同有效的 280 / 297 列上，均值分别从 0.103487 到 0.104870、从 0.328282 到 0.331470。该检查同时改变训练与测试梯度的计算及测试批大小，保留原公式结果作为基线。

## 探索对照与反例

分类间隔差上限为探索组四分位距的 0.1 倍，即 0.659622。单向匹配允许供体复用，TRAK-1 共同有效 223 组，其余各 235 组。双向匹配在同标签内先最大化不复用的对数，再最小化间隔差总和。111 对中 105 对对五种方法均有效。原检查遇到无效对会跳过全部置换，现保留原对中共同有效的 105 对，不重新匹配。中心化及置换使用相同 210 个端点。

| 方法 | 本人 | 互换 | D = 本人 − 互换 | D < 0 对数 | 中心化 D | 类内置换平均 D |
|---|---:|---:|---:|---:|---:|---:|
| TRAK-1 | 0.096371 | −0.001476 | 0.097848 | 23 | 0.097320 | −0.003758 |
| TRAK-10 | 0.321644 | 0.029998 | 0.291646 | 3 | 0.291868 | −0.003327 |
| 新初始化 1 | 0.079870 | 0.010720 | 0.069149 | 32 | 0.069062 | −0.002127 |
| 新初始化 10 | 0.207874 | 0.030617 | 0.177257 | 10 | 0.179547 | 0.001083 |
| 同标签像素余弦 | 0.129607 | 0.094198 | 0.035409 | 11 | 0.135119 | 0.000259 |
| 子集内同类计数 | 0.092016 | 0.092016 | 0 | 0 | 未测 | 未测 |

- **同类前十名不变，D 仍能变化。** 对每列按训练类别减去类均值，余弦对照下同标签前十名改变 0/210，本人 LDS 升至 0.150328，互换分降至 0.015209。D 的变化主要来自互换分降低。各子集类别计数并不固定，各类别的计数极差为 39–58，类内平移会改变子集和的排序。可用 [offsets.csv](offsets.csv) 复核四个均值与 `changed_topk`。这只涉及同标签排序，不能据此断言全局排名不变或因果归因改善。
- [32 次类内训练 ID 置换](permutations.csv) 固定测试目标和子集索引，种子 12000–12031。`top10_kept` 是同标签前十名平均仍重合的个数，约 0.19–0.20 个。每次置换的 D 都在相同配对上计算。新初始化 10 也有正的 D，且训练后仍存在负差对，故不能将正均值全部归因于训练，或外推到所有目标。未做显著性推断。

## 复现命令

Windows，Git 2.49.0.windows.1，Python 3.13.4 独立环境，RTX 4060 Laptop GPU 8 GB，驱动 566.07，CUDA 12.6。初查项目盘剩余约 89 GiB，未发现已有实验缓存。复用经官方 SHA-256 校验的 cu126 轮包，以下给出无缓存时等效安装命令。环境只装 MNIST 路径所需依赖，未安装作者完整开发测试套件。

```powershell
git pull --ff-only
py -3.13 -m venv .venv
$env:PATH = "$PWD\.venv\Scripts;" + $env:PATH
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
python -m pip install -r requirements.txt numpy==2.5.5 scipy==1.18.1 threadpoolctl==3.8.0
python -B -m unittest discover -s tools -v
git clone https://github.com/TRAIS-Lab/dattri.git vendor/dattri
git -C vendor/dattri checkout ef50a35e6cdfa358ca104b7655ef15dcb9650afe
python -m pip install torch==2.6.0+cu126 torchvision==0.21.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e vendor/dattri requests==2.34.2 scikit-learn==1.10.0 pydantic==2.14.4
python -m pip check
python -B tools/prepare_mnist.py
# 原入口复现 Windows 错误，仅在该进程临时重定向缓存
& { $old = $env:USERPROFILE; try {
  $env:USERPROFILE = "$PWD\cache"
  python -B vendor/dattri/experiments/benchmark_result.py --dataset mnist --model mlp --metric lds --method TRAK-1 --device cuda
} finally { $env:USERPROFILE = $old } }
python -B tools/run_official.py --method TRAK-1
python -B tools/capture_dattri.py --repo vendor/dattri --data-root cache/.dattri --device cuda --out runs/base01 --counts 1
python -B tools/audit_lds.py --root runs/base01 --out runs/audit01
python -B tools/explore.py --root runs/base01 --out runs/check01 --repeats 32
python -B tools/run_official.py --method TRAK-10
python -B tools/capture_dattri.py --repo vendor/dattri --data-root cache/.dattri --device cuda --out runs/expanded01 --counts 1 10 --with-init --reuse-one runs/base01
python -B tools/audit_lds.py --root runs/expanded01 --out runs/expanded01_audit
python -B tools/explore.py --root runs/expanded01 --out runs/diag01 --repeats 32
python -B tools/capture_dattri.py --repo vendor/dattri --data-root cache/.dattri --device cuda --out runs/stable01 --counts 1 10 --stable-logodds
python -B tools/audit_lds.py --root runs/stable01 --out runs/stable01_audit
```

已有本地结果时跳过以上计算。首次执行为对齐 torch 归约额外跑了与 `base01` 同参数的 `runs/meancheck01`，并用 `--one-check runs/meancheck01` 核对缓存。使用当前版本从头运行无需重复这一步。`checks.json` 的协议哈希对应实际扩展运行时脚本，其后加入了只对探索列做稳定性检查的分支。初始离线测试 11/11，新增秩精度与无重配回归测试后 13/13，`pip check` 通过。

```powershell
python -B tools/summarize_001.py --root runs/expanded01 --diag runs/diag01 --audit runs/expanded01_audit --stable runs/stable01 --stable-audit runs/stable01_audit --out runs/public_rebuild
```

下轮建议先在探索集固定共同端点及相同批形状，分别只改变训练或测试侧的 log odds，区分梯度处理与目标筛选的影响。再检查类别计数与中心化反例。独立确认、2048 维、TRAK-50、大规模重训均未测。
