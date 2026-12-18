"""在锁定版 benchmark_result.py 入口仅适配 Windows 权重路径。"""
import argparse
import runpy
import sys
from pathlib import Path

from capture_dattri import verify_repo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("vendor/dattri"))
    parser.add_argument("--data-root", type=Path, default=Path("cache/.dattri"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--method", choices=["TRAK-1", "TRAK-10"], default="TRAK-1")
    cfg = parser.parse_args()
    verify_repo(cfg.repo.resolve())
    import dattri.benchmark.load as loader

    original = loader.load_benchmark

    def load(**kwargs):
        details, gt = original(**kwargs, download_path=str(cfg.data_root.resolve()))
        for key in ("models_half", "models_full"):
            details[key] = [str(path) for path in details[key]]
        return details, gt

    entry = str(cfg.repo / "experiments" / "benchmark_result.py")
    args = sys.argv
    try:
        loader.load_benchmark = load
        sys.argv = [entry, "--dataset", "mnist", "--model", "mlp", "--metric", "lds",
                    "--method", cfg.method, "--device", cfg.device]
        result = runpy.run_path(entry, run_name="__main__")
        print("metric_score", float(result["metric_score"]))
    finally:
        loader.load_benchmark = original
        sys.argv = args


if __name__ == "__main__":
    main()
