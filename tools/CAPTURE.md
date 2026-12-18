# 官方基准运行说明

在仓库根目录执行。使用独立 Python 环境，建议 3.10 或 3.11。先安装适合当前设备的 PyTorch 与 torchvision，按 README.md 完成离线检查。下列操作需要可以访问 GitHub、Hugging Face 及 MNIST 下载源。已有仓库先检查版本和本地修改，避免重复克隆。请用新运行目录，保留旧结果。

## 作者基线

第 001 轮 Windows 运行命令见[复现记录](../reports/001/REPORT.md#复现命令)。用 `python -B tools/prepare_mnist.py` 校验并准备锁定的 LDS 文件、权重和 MNIST。用 `python -B tools/run_official.py --method TRAK-1` 处理 Windows 权重路径，采集时追加 `--data-root cache/.dattri` 复用输入。已有基线可在扩展时加 `--reuse-one runs/base01`。额外的 `--stable-logodds` 仅打分探索列。

```bash
git clone https://github.com/TRAIS-Lab/dattri.git vendor/dattri
git -C vendor/dattri checkout ef50a35e6cdfa358ca104b7655ef15dcb9650afe
python -m pip install -e "vendor/dattri[test]"
python -m pip check
python vendor/dattri/experiments/benchmark_result.py --dataset mnist --model mlp --metric lds --method TRAK-1 --device cuda
```

若没有 CUDA，可尝试将两处设备参数改为 cpu，注明投影实现和运行环境。核对作者首次打印的实际均值，最佳值从零起算可能掩盖负分。论文附录搜索了 512 和 2048 维，本次锁定脚本为 512 维。作者发布的参考权重与生成真值的模型有不同用途，见[作者答疑](https://github.com/TRAIS-Lab/dattri/issues/189#issuecomment-3092406052)。

## 采集及复算

```bash
python -B tools/capture_dattri.py --repo vendor/dattri --out runs/base01 --counts 1 --device cuda
python -B tools/explore.py --root runs/base01 --out runs/check01 --repeats 32
```

检查协议文件、每种方法的 run.json、复算产生的 summary.csv 及 original_trained_1/summary.json。核对有效列、近并列、抽样顺序、非有限梯度和官方分数偏差。不要拿不同运行的随机投影矩阵作逐元素验收。只对探索列导出明细。真实 PyTorch 采集路径待首次联调。发现错误时记录补丁与影响。

## 基线可信后继续

```bash
python -B tools/capture_dattri.py --repo vendor/dattri --out runs/expanded01 --counts 1 10 --with-init --device cuda
python -B tools/explore.py --root runs/expanded01 --out runs/diag01 --repeats 32
```

扩展组使用新初始化模型，无法还原作者已训权重的初始状态。按相同目标、训练 ID 和子集顺序比较。分开报告原始单向匹配与双向不复用配对的分母。报告只保留可公开的汇总和复现信息。
