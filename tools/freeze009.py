"""锁定 001 原始分数、009 规则与代码。下载前只读取本项目既有数据。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from capture002 import array_hash, read_idx
from capture_dattri import COMMIT, HF_REV, check, digest, verify_repo
from closeout009 import verify
from diagnose_lds import norm_ranks
from freeze007 import write
from metrics009 import LAGS, THRESHOLD, WIDTH
from prepare_mnist import CACHE, HF, ROOT, fetch
from summarize_001 import read, table
from swap import sums
from verify002 import OLD, PUBLIC, metadata

LOCK = Path("runs/frozen009/lock.json")
CLOSE = Path("runs/closeout009")
TASK = "3742e60bc5099d2e95c25716d49393fd8c4e6878f79d15076d76909df0266559"
SHA = {"indices_loo.pt": "ac3f64d7e8dee30cf11d22f5ebdff6d74019464da348f9fb65045a116739e8b3",
       "target_values_loo.pt": "f7082ed8e224536cdf4e483c7c95b65d9bb40505d5b0c982c8a82e8c99041697"}
LOO = CACHE/"loo009"
BASE = "62533e9e55bb29511050ea7cfaf12bf848fd1123"


def inputs():
    task = Path("reports/009/TASK.md")
    check(digest(task if task.exists() else "CODEX_NEXT.md") == TASK, "第九轮任务")
    check(digest(PUBLIC/"checks.json") == "370ed145500f5d9945a341de6a60313fa32608cfd23b01711100af03690dc543"
          and digest(PUBLIC/"summary.csv") == "dbd785352b69a3403da72e63d5dd13aee28ab117b779fcc5ce2904fb3f2976d8",
          "001 公开记录")
    verify_repo(Path("vendor/dattri").resolve())
    c = read(PUBLIC/"checks.json")
    proto = c["protocol"]
    path = OLD/"trained_10/cache.npz"
    check(digest(path) == c["runs"]["trained_10"]["cache_sha256"] ==
          "f2ae2b11720bd541df85d9ea2c99e44532ffe83305fcb201d8fb931927479871", "001 分数缓存")
    check(not proto["stable_logodds"] and proto["dim"] == 512 and proto["proj_seed"] == 0
          and proto["dattri_commit"] == COMMIT and proto["hf_lds_reference_revision"] == HF_REV, "001 配置")
    d = metadata(proto)
    with np.load(path, allow_pickle=False) as z:
        score, official = z["score"], z["official_lds"]
    check(score.shape == (5000, 299) and score.dtype == np.float32, "原始分数")
    pred = sums(score, d["indices"])
    rho = (norm_ranks(pred)[0]*norm_ranks(d["truth"])[0]).sum(0)
    ok = np.isfinite(rho)
    row, = [r for r in table(PUBLIC/"summary.csv") if r["method"] == "trained_10"]
    max_err = float(abs(rho[ok]-official[ok]).max())
    check(np.array_equal(ok, np.isfinite(official)) and ok.sum() == int(row["explore_valid"])
          and abs(rho[ok].mean()-float(row["explore_mean"])) < 1e-14
          and abs(max_err-float(row["max_error"])) < 1e-14, "001 LDS 回放")
    images = read_idx(ROOT/"dataset/MNIST/raw/train-images-idx3-ubyte", d["train_id"],
                      (2051, 60000, 28, 28), (28, 28))
    d.update(score=score, rho=rho, pixels=images.reshape(5000, -1))
    rules = dict(method="001 trained_10 original, 512, seed 0", loo="published Pearson by deletion ID",
                 width=WIDTH, lags=list(LAGS), primary="h=1 mean squared standardized midrank distance",
                 expected="whole rows without replacement by block and training label",
                 gate=dict(min_A=THRESHOLD, median_positive=True, all_omissions_positive=True,
                           above_shared_score=True, above_pixels=True, missing="pending"),
                 include="all finite nonconstant readouts regardless of score",
                 controls=["raw/255 pixels", "score midranks", "shared columns", "raw standardized LOO"])
    lock = dict(task_sha256=TASK, base=BASE, rules=rules, dattri=COMMIT, revision=HF_REV, files=SHA,
                checks001=digest(PUBLIC/"checks.json"), summary001=digest(PUBLIC/"summary.csv"),
                cache_sha256=digest(path), arrays={k: array_hash(v) for k, v in d.items()},
                script_sha256={p.name: digest(p) for p in Path("tools").glob("*009.py")},
                lds=dict(n=int(ok.sum()), mean=float(rho[ok].mean()), max_error=max_err,
                         constant_truth=int((np.ptp(d["truth"], 0) == 0).sum()),
                         zero_score=int((score == 0).all(0).sum())),
                closeout_sha256={f: digest(CLOSE/f) for f in ("check.json", "closeout008.csv")})
    return d, lock


def download():
    check(inputs()[1] == read(LOCK), "先核对冻结记录")
    LOO.mkdir(exist_ok=True)
    for name, sha in SHA.items():
        path = LOO/name
        if not path.exists():
            for root in (CACHE, Path("runs")):
                found = next((f for f in root.rglob(name) if digest(f) == sha), None)
                if found:
                    path.write_bytes(found.read_bytes())
                    break
        fetch(HF+"loo/"+name+"?download=true", "loo009/"+name, sha)
        print(name, path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    start = perf_counter()
    if parser.parse_args().download:
        download()
    else:
        verify()
        _, lock = inputs()
        LOCK.parent.mkdir(exist_ok=False)
        write(LOCK, lock)
        print(lock["lds"], digest(LOCK))
    print(perf_counter()-start)
