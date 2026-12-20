"""第 015 轮固定输入和抽样。只在显式 --download 时联网。"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "vendor/corrected-lds015"
BANK = ROOT / "runs/report015/cifar10"
CODE = "3cccdeab679bbcd5597ddecfb5be3ec04904e1c7"
DATA = "8aabc7644540c272f5c10d88df608de6774a0657"
FILES = {
    "pool.npz": "28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "pool_tda_ekfac.npz": "596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
}
PLANS = (
    "91f84ce41dbab451700031832fc07a2d3234b760f66b5b25022e6ceb6c50eb96",
    "9661ccabdefd83cfc03271a5b60ff59f7914a2f8671948584b933e15926efa9c",
)
KINDS = ("naive", "corrected")
B = 200


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    require(digest(path) == expected, path.name + " sha256")


def draws(split, flag):
    rng = np.random.default_rng([0, 5, 100, flag, 2, len("cifar10")])
    plan = []
    for b in range(B):
        ref, other = split(40, b, 20)
        require(len(ref) == len(other) == 20 and
                np.array_equal(np.sort(np.r_[ref, other]), np.arange(40)), "split")
        masks = rng.choice(300, size=100, replace=False)
        seeds = rng.choice(other, size=5, replace=False)
        require(len(set(masks)) == 100 and len(set(ref) | set(seeds)) == 25, "overlap")
        plan.append(np.r_[b, ref, masks, seeds])
    a = np.asarray(plan, dtype="<i8")
    require(a.shape == (B, 126), "draw shape")
    require(hashlib.sha256(a.tobytes()).hexdigest() == PLANS[flag], "draw digest")
    a.setflags(write=False)
    return a


def setup():
    def git(*args):
        return subprocess.check_output(["git", "-C", SRC, *args]).decode().strip()

    require(git("rev-parse", "HEAD") == CODE and not git("status", "--porcelain"), "source")
    plot = "paper/plotdata/fig2.json"
    manifest = "banks-manifest.json"
    d = json.loads(git("show", "HEAD:" + plot))
    p, panel = d["params"], d["rmse"]["cifar10"]
    require((p["B"], p["seed"], p["clip"], p["n_ref"]["cifar10"]) == (B, 0, 2., 20)
            and (panel["file"], panel["E"], panel["n_ref"], panel["n_est"])
            == ("pool_tda_ekfac", 1, 20, 20), "fig2")
    targets = {"reference": panel["reference"]}
    for k in KINDS:
        row, = [r for s in panel["series"] if s["kind"] == k and s["R"] == 5
                for r in s["rows"] if r["m"] == 100]
        require(row["N"] == 500 and row["n_defined"] == B, "target")
        targets[k] = row
    print("fig2", targets)
    sys.path[:0] = [str(SRC / "src"), str(SRC / "paper")]
    import _heldout
    import _rmse_corrected as base
    require((base.CLIP, base.SEED, base.B) == (2., 0, B), "constants")
    plans = tuple(draws(_heldout.split, i) for i in range(2))
    require(np.array_equal(plans[0][:, :21], plans[1][:, :21]), "shared reference")
    print("verified draws", PLANS)
    m = json.loads(git("show", "HEAD:" + manifest))
    require(m["url"] == "https://huggingface.co/datasets/corrected-lds/data/resolve/" + DATA
            and all(m["banks"]["cifar10"][f] == h for f, h in FILES.items()), "manifest")
    meta = dict(code=CODE, url=m["url"], expected_sha256=FILES,
                git_blob_sha256={f: hashlib.sha256(subprocess.check_output(
                    ["git", "-C", SRC, "show", "HEAD:" + f])).hexdigest() for f in (plot, manifest)},
                targets=targets, bank=d["banks"]["cifar10"], draws_sha256=PLANS,
                parameters=dict(B=B, m=100, R=5, E=1, member=0, clip=2., n_ref=20, seed=0))
    return meta, plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    meta, _ = setup()
    if args.download:
        from corrected_lds.banks.hub import download
        for file, pin in FILES.items():
            download(meta["url"] + "/cifar10/" + file, BANK / file, pin)
            verify(BANK / file, pin)
            print("verified", file)
