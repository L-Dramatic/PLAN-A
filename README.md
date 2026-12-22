# PLAN-A

研究训练数据归因的评估。第 015 轮复现 corrected-lds 图 2(a) 的一个点，016、017 轮检验跨方法校准，018 轮比较 SOURCE 同预算评分，019 轮观察到跳过秩去偏的收益在两档种子数间反转。第 020 轮的子集数依赖公式未通过预设检验。第 021 轮在同一 CIFAR-10 / ResNet-9 库内固定评测子集和 20 种子分母，交换两流选中的 5 个训练种子后，SOURCE 两流的相对差顺序反转。此次同库诊断保留 019、020 原判。此前的 dattri / MNIST + MLP 排名验证分支已在第 014 轮收尾。

## 从这里开始

- [第 044 轮 英文科研图表与独立核验](reports/044/REPORT.md) · [图 1](reports/044/fig1.svg) · [图 2](reports/044/fig2.svg) · [表 1](reports/044/table1.tex) · [绘图数据](reports/044/summary.csv)
- [第 043 轮 公开证据核对与复现边界](reports/043/REPORT.md) · [E1–E7、X1 索引](reports/043/summary.csv) · [核验](reports/043/checks.json) · [独立复算](tools/evidence043.py)
- [第 042 轮 EK-FAC 全 30 集成下的副本效应与 Plug 干预](reports/042/REPORT.md) · [主表](reports/042/summary.csv) · [区间图](reports/042/intervals.svg) · [作者回放](reports/042/replay.csv) · [新流重复表](reports/042/repeat.csv) · [预报](reports/042/forecast.csv) · [核验](reports/042/checks.json)
- [第 041 轮 同追加预算、48 行事前预报与固定组合](reports/041/REPORT.md) · [主表](reports/041/summary.csv) · [曲线图](reports/041/budget.svg) · [预报](reports/041/predictions.csv) · [误差](reports/041/forecast.csv) · [Half](reports/041/fixed.csv) · [逐重复表](reports/041/REPORT.md#公开数据与复算) · [核验](reports/041/checks.json)
- [第 040 轮 训练子集互斥参考下的风险反转与条件预测](reports/040/REPORT.md) · [主表](reports/040/summary.csv) · [参考分解](reports/040/movement.csv) · [预测](reports/040/forecast.csv) · [MAE](reports/040/mae.csv) · [方法比较](reports/040/comparison.csv) · [公开矩表](reports/040/REPORT.md#公开数据与复算) · [核验](reports/040/checks.json)
- [第 039 轮 查询规模与第三份训练读出的风险反转](reports/039/REPORT.md) · [主表](reports/039/summary.csv) · [预报与误差](reports/039/forecast.csv) · [分解](reports/039/risk.csv) · [逐重复清单](reports/039/REPORT.md#公开数据与复算) · [去块与去单元](reports/039/leave_one.csv) · [配对比较](reports/039/comparison.csv) · [核验](reports/039/checks.json)
- [第 038 轮 完整 Spearman LDS 比值校准与副本反升](reports/038/REPORT.md) · [主表](reports/038/summary.csv) · [配对比较](reports/038/comparison.csv) · [副本变化](reports/038/replica.csv) · [逐重复](reports/038/repeat.csv) · [参考](reports/038/reference.csv) · [合并 RMSE](reports/038/pooled.csv) · [核验](reports/038/checks.json)
- [第 037 轮 增加训练副本对均分误差的影响与三阶校准](reports/037/REPORT.md) · [主判与分解](reports/037/replica.csv) · [主表](reports/037/summary.csv) · [逐重复清单](reports/037/REPORT.md#逐重复清单) · [配对比较](reports/037/comparison.csv) · [去块与去单元](reports/037/leave_one.csv) · [冻结预报](reports/037/forecast.json) · [预报误差](reports/037/mae.csv) · [核验](reports/037/checks.json)
- [第 036 轮 校正 Pearson 均分偏差的双向预测与干预](reports/036/REPORT.md) · [冻结预报](reports/036/forecast.json) · [方向](reports/036/direction.csv) · [主表](reports/036/summary.csv) · [逐重复清单](reports/036/REPORT.md#逐重复清单) · [量级误差](reports/036/mae.csv) · [校准](reports/036/comparison.csv) · [去块与去单元](reports/036/leave_one.csv) · [核验](reports/036/checks.json)
- [第 035 轮 400 份校准读出与 498–500 份原评分的比较](reports/035/REPORT.md) · [主表](reports/035/summary.csv) · [逐重复清单](reports/035/REPORT.md#逐重复清单) · [配对比较](reports/035/comparison.csv) · [去块与去单元](reports/035/leave_one.csv) · [机制](reports/035/mechanism.csv) · [方法分差](reports/035/gaps.csv) · [旧轮复核](reports/035/history.txt) · [核验](reports/035/checks.json)
- [第 034 轮 按 Pearson 分母触底比例校准均分](reports/034/REPORT.md) · [主表](reports/034/summary.csv) · [逐重复](reports/034/repeat.csv) · [配对比较](reports/034/comparison.csv) · [去块与去单元](reports/034/leave_one.csv) · [机制](reports/034/mechanism.csv) · [旧轮复核](reports/034/history.txt) · [核验](reports/034/checks.json)
- [第 033 轮 互斥留出评测下的预算建议](reports/033/REPORT.md) · [主表](reports/033/summary.csv) · [逐重复](reports/033/repeat.csv) · [配对比较](reports/033/comparison.csv) · [去块与去单元](reports/033/leave_one.csv) · [旧轮复核](reports/033/history.txt) · [核验](reports/033/checks.json)
- [第 032 轮 CIFAR 上 500 查询的总误差选择翻转](reports/032/REPORT.md) · [预报](reports/032/forecast.json) · [主表](reports/032/summary.csv) · [逐重复](reports/032/repeat.csv) · [比较](reports/032/comparison.csv) · [去块与去单元](reports/032/leave_one.csv) · [固定组](reports/032/panels.csv) · [旧表诊断](reports/032/history.json) · [核验](reports/032/checks.json)
- [第 031 轮 平衡重复模式后，CIFAR 的 TRAK 仅方差翻转](reports/031/REPORT.md) · [预报](reports/031/forecast.json) · [主表](reports/031/summary.csv) · [逐重复](reports/031/repeat.csv) · [比较](reports/031/comparison.csv) · [去块](reports/031/leave_one.csv) · [旧表诊断](reports/031/history.json) · [核验](reports/031/checks.json)
- [第 030 轮 预算分配预报迁移到 QNLI](reports/030/REPORT.md) · [封存预报](reports/030/forecast.json) · [主表](reports/030/summary.csv) · [逐重复](reports/030/repeat.csv) · [比较](reports/030/comparison.csv) · [配对](reports/030/pairing.csv) · [去块](reports/030/leave_one.csv) · [核验](reports/030/checks.json)
- [第 029 轮 先试跑再分配是否值得](reports/029/REPORT.md) · [主表](reports/029/summary.csv) · [试跑](reports/029/pilot.csv) · [逐重复](reports/029/repeat.csv) · [配对比较](reports/029/comparison.csv) · [去一块](reports/029/leave_one.csv) · [核验](reports/029/checks.json)
- [第 028 轮 500 份读出怎样分配](reports/028/REPORT.md) · [事前预报](reports/028/forecast.json) · [主表](reports/028/summary.csv) · [逐重复](reports/028/repeat.csv) · [配对比较](reports/028/comparison.csv) · [共享诊断](reports/028/pairing.csv) · [去一块](reports/028/leave_one.csv) · [核验](reports/028/checks.json)
- [第 027 轮 联合修正跨归因方法检验与整组删一对照](reports/027/REPORT.md) · [主表](reports/027/summary.csv) · [逐重复](reports/027/repeat.csv) · [配对比较](reports/027/comparison.csv) · [分差](reports/027/gaps.csv) · [去一块](reports/027/leave_one.csv) · [核验](reports/027/checks.json)
- [第 026 轮 共享训练读出下的 Pearson 联合修正](reports/026/REPORT.md) · [主表](reports/026/summary.csv) · [逐重复](reports/026/repeat.csv) · [配对比较](reports/026/comparison.csv) · [风险分解](reports/026/decomposition.csv) · [去一块](reports/026/leave_one.csv) · [冻结与核验](reports/026/checks.json)
- [第 025 轮 合成真值与校正 Pearson 偏差](reports/025/REPORT.md) · [主表](reports/025/summary.csv) · [冻结预报](reports/025/predictions.csv) · [分块汇总](reports/025/blocks.csv) · [去一块](reports/025/leave_one.csv) · [副本差](reports/025/differences.csv) · [候选指标](reports/025/methods.csv) · [配对误差](reports/025/comparison.csv) · [核验](reports/025/checks.json)
- [第 024 轮 QNLI 全部 400 个子集的三种预测](reports/024/REPORT.md) · [主表](reports/024/summary.csv) · [逐片与复用](reports/024/repeat.csv) · [诊断](reports/024/diagnostics.csv) · [连续分组](reports/024/batches.csv) · [同步去一](reports/024/leave_one.csv) · [冻结、配对和重抽](reports/024/checks.json)
- [第 023 轮 QNLI / BERT 分组偏移与幅度预测](reports/023/REPORT.md) · [主表](reports/023/summary.csv) · [逐片与复用](reports/023/repeat.csv) · [诊断](reports/023/diagnostics.csv) · [连续分组](reports/023/batches.csv) · [同步去一](reports/023/leave_one.csv) · [冻结和核验](reports/023/checks.json)
- [第 022 轮 TRAK-10 分组评分与面板大小](reports/022/REPORT.md) · [主表](reports/022/summary.csv) · [逐片组件](reports/022/repeat.csv) · [分布与反例](reports/022/diagnostics.csv) · [参考误差](reports/022/reference.csv) · [异常计数](reports/022/counts.csv) · [同步去一](reports/022/leave_one.csv) · [冻结和核验](reports/022/checks.json)
- [第 021 轮 SOURCE 训练种子互换](reports/021/REPORT.md) · [主表](reports/021/summary.csv) · [逐重复组件](reports/021/repeat.csv) · [增减与反例](reports/021/changes.csv) · [分块协方差](reports/021/covariance.csv) · [同步去一](reports/021/leave_one.csv) · [冻结和核验](reports/021/checks.json)
- [第 020 轮 子集数与噪声校正](reports/020/REPORT.md) · [主表](reports/020/summary.csv) · [逐重复组件](reports/020/repeat.csv) · [理论与观测](reports/020/scale.csv) · [参考误差](reports/020/scores.csv) · [同步去一](reports/020/leave_one.csv) · [冻结和核验](reports/020/checks.json)
- [第 019 轮 SOURCE 秩去偏与噪声校正](reports/019/REPORT.md) · [主表](reports/019/summary.csv) · [逐重复组件](reports/019/repeat.csv) · [分解路径](reports/019/paths.csv) · [分组反例](reports/019/groups.csv) · [同步去一](reports/019/leave_one.csv) · [冻结和核验](reports/019/checks.json)
- [第 018 轮 SOURCE 同预算比较](reports/018/REPORT.md) · [结果与误差分解](reports/018/summary.csv) · [逐重复预测](reports/018/repeat.csv) · [同步去一](reports/018/leave_one.csv) · [冻结和核验](reports/018/checks.json)
- [第 017 轮 SOURCE 隔离校准](reports/017/REPORT.md) · [分流结果](reports/017/summary.csv) · [逐重复与九格校准](reports/017/repeat.csv) · [冻结和核验](reports/017/checks.json)
- [第 016 轮倍率跨方法检验](reports/016/REPORT.md) · [主检验与分解](reports/016/summary.csv) · [逐重复配对标量](reports/016/repeat.csv) · [冻结和核验记录](reports/016/checks.json)
- [第 015 轮单点复现](reports/015/REPORT.md) · [误差主表](reports/015/summary.csv) · [同抽样对照](reports/015/paired.csv) · [逐重复标量](reports/015/repeat.csv) · [核验记录](reports/015/checks.json)
- [第 014 轮离线收尾报告](reports/014/REPORT.md) · [信号与六次平均噪声](reports/014/summary.csv) · [同步去一](reports/014/leave_one.csv) · [重复内积](reports/014/repeat_inner.csv) · [核验记录](reports/014/checks.json)
- [第 013 轮实验报告](reports/013/REPORT.md) · [逐目标交叉评分](reports/013/summary.csv) · [去一](reports/013/leave_one.csv) · [分半反序分解](reports/013/split_summary.csv) · [数字分组](reports/013/digit_diagnostics.csv) · [重复子集](reports/013/subsets.csv) · [核验与停止判断](reports/013/checks.json)
- [第 012 轮实验报告](reports/012/REPORT.md) · [独立删除面板复验](reports/012/summary.csv) · [逐重复与同步去一](reports/012/repeat.csv) · [归因分数换行](reports/012/diagnostics.csv) · [分半结果与判定](reports/012/checks.json)
- [第 011 轮实验报告](reports/011/REPORT.md) · [两种排布的方差与 Pearson 波动](reports/011/summary.csv) · [逐重复胜负及删一结果](reports/011/repeat.csv) · [核验与判定](reports/011/checks.json)
- [第 010 轮实验报告](reports/010/REPORT.md) · [单图删除排布实验](reports/010/summary.csv) · [Pearson 区块分解](reports/010/projection.csv) · [核验与判定](reports/010/checks.json)
- [第 009 轮实验报告](reports/009/REPORT.md) · [原始 TRAK-10 的 LOO](reports/009/summary.csv) · [编号间距与对照](reports/009/distance.csv) · [008 描述性分解](reports/009/closeout008.csv) · [核验与判定](reports/009/checks.json)
- [第 008 轮实验报告](reports/008/REPORT.md) · [半集预测与名单针对性](reports/008/summary.csv) · [直接比较名单](reports/008/overlap.csv) · [整行删一](reports/008/jackknife.csv) · [核验与停止判断](reports/008/checks.json)
- [第 007 轮实验报告](reports/007/REPORT.md) · [入样平衡与未入样对照](reports/007/summary.csv) · [条件权重分布](reports/007/membership.csv) · [置换负对照](reports/007/placebo.csv) · [核验与停止判断](reports/007/checks.json)
- [第 006 轮实验报告](reports/006/REPORT.md) · [前向 Dropout 与 LDS](reports/006/summary.csv) · [前十入选频数](reports/006/frequency.csv) · [Q 与 K 互换](reports/006/swap.csv) · [核验与停止判断](reports/006/checks.json)
- [第 005 轮实验报告](reports/005/REPORT.md) · [常数迁移与 LDS](reports/005/summary.csv) · [跨权重组名单](reports/005/cross_group.csv) · [同种子对比](reports/005/direct.csv) · [SI 校准](reports/005/selection.csv) · [耗时](reports/005/costs.csv) · [核验与停止判断](reports/005/checks.json)
- [第 004 轮实验报告](reports/004/REPORT.md) · [投影稳定性与 LDS](reports/004/summary.csv) · [同目标与互换交集](reports/004/paired.csv) · [核验与停止判断](reports/004/checks.json)
- [第 003 轮实验报告](reports/003/REPORT.md) · [等量屏蔽](reports/003/summary.csv) · [贡献回放](reports/003/replay.csv) · [覆盖与排名间隔](reports/003/coverage.csv) · [核验摘要](reports/003/checks.json)
- [第 002 轮实验报告](reports/002/REPORT.md) · [LDS 与交换差](reports/002/summary.csv) · [前十名变化](reports/002/topk.csv) · [方法比较](reports/002/methods.csv)
- [第 001 轮实验报告](reports/001/REPORT.md) · [结果汇总](reports/001/summary.csv) · [数值稳定性检查](reports/001/stability.csv)

- 本轮任务见 [CODEX_NEXT.md](CODEX_NEXT.md)，交接记录见 [HANDOFF.md](HANDOFF.md)。
- 执行约定见 [AGENTS.md](AGENTS.md)。用 Python 3.11+ 标准库在根目录执行 `python -I -S -B tools/summarize026.py` 可离线复算本轮。015–025 同理使用对应编号。025 仅使用合成数据和历史公开表。
- 早期 dattri 复现步骤见 [tools/CAPTURE.md](tools/CAPTURE.md)。下面的离线检查从仓库根目录执行。

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tools -v
```

离线测试使用合成数组，不下载权重。正式运行另需 PyTorch、torchvision 及对应版本的 dattri。未验证的官方结果一律标记为未测。

## 来源

[作者论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/f732683302d91e47610b2416b4977a66-Paper-Datasets_and_Benchmarks_Track.pdf) · [作者代码](https://github.com/TRAIS-Lab/dattri) · [公开基准数据](https://huggingface.co/datasets/trais-lab/dattri-benchmark/tree/main/mnist_mlp)
