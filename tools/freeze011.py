"""重验 010、冻结当轮输入及完整运行顺序。"""
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np
import torch

import freeze010 as old
from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from metrics011 import EPS, LIMIT, panel
from summarize_001 import read

ROOT = Path("runs/frozen011")
LOCK = ROOT/"lock.json"
PREV = "93bae7ff3b6d2cef29b3a93c140b8ef04b0d8963711a6d690df2a371e453bf87"
TASK = "4eae021e0ac6c1ba9d84d99b35d4f7a45bf80a9e2f77e29cd78a0d0d0ce09291"
FILES = {
    "runs/expanded01/trained_10/cache.npz": "f2ae2b11720bd541df85d9ea2c99e44532ffe83305fcb201d8fb931927479871",
    "runs/capture002/feature_cos_10/cache.npz": "f74458f836720c50700bc011a6dab7fe405090056757c50f9f96988bf2860b70",
}


def initial(seed, factory):
    h = hashlib.sha256()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for p in factory("mnist").parameters():
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def aligned(data, ref):
    for k in ("train_id", "target_id", "train_label", "label", "group"):
        check(np.array_equal(data[k], ref[k]), k)


def design(labels):
    rng = np.random.Generator(np.random.PCG64(11000))
    ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == k), size=2, replace=False)
                                  for k in range(10)]))
    check(np.unique(ids).size == 20 and (np.bincount(labels[ids]) == 2).all(), "类别平衡")
    base = np.stack([np.random.Generator(np.random.PCG64(11100+r)).permutation(5000) for r in range(12)])
    positions = np.argsort(base, axis=1)[:, ids]
    orders = np.empty((12, 20, 2, 4999), dtype=base.dtype)
    for r, seq in enumerate(base):
        check(np.array_equal(np.sort(seq), np.arange(5000)), "全排列")
        for j, k in enumerate(positions[r]):
            check(seq[k] == ids[j], "定位")
            c, f = old.delete(seq, k)
            check(np.array_equal(np.insert(c, k, ids[j]), seq), "C 恢复")
            restored = np.append(f, ids[j])
            restored[k], restored[-1] = restored[-1], restored[k]
            check(np.array_equal(restored, seq), "F 恢复")
            orders[r, j] = c, f
    return dict(ids=ids, base=base, positions=positions, orders=orders)


def bind():
    old.configure()
    task = Path("reports/011/TASK.md")
    check(digest(task if task.exists() else "CODEX_NEXT.md") == TASK, "任务书")
    root = Path("reports/010")
    check(digest(root/"checks.json") == PREV, "010 检查")
    prev = read(root/"checks.json")
    for path, files in [(root, prev["csv_sha256"]), (Path("tools"), prev["frozen"]["scripts"])]:
        for file, expected in files.items():
            check(digest(path/file) == expected, file)
    orders, tensors, (d, _, _) = old.verified()
    snapshot = read(old.LOCK)
    snapshot["ordered_hashes_digest"] = array_hash(np.array(snapshot.pop("orders_sha256"), dtype="S64"))
    check(prev["frozen"] == snapshot and digest(old.LOCK) == prev["projection"]["lock"], "010 锁")
    check(np.array_equal(d["train_id"], np.arange(5000)) and
          np.array_equal(d["train_label"], tensors[1].numpy()) and
          np.array_equal(d["label"], tensors[3].numpy()), "行与标签")
    plan = design(d["train_label"])
    scores = []
    for file, h in FILES.items():
        check(digest(file) == h, file)
        with np.load(file, allow_pickle=False) as data:
            aligned(data, d)
            check(data["score"].shape == (5000, 299), "分数形状")
            scores.append(data["score"][plan["ids"]])
    a, b, mask, stats = panel(*scores)
    plan.update(a=a, b=b, mask=mask)
    from dattri.benchmark.models.mlp import create_mlp_model
    inits = [initial(21110+r, create_mlp_model) for r in range(12)]
    check(len(set(inits)) == 12, "种子")
    previous_ids = np.unique(sum(range(5000))-orders.sum(1))
    check(len(previous_ids) == 16, "010 身份数")
    hashes = {k: array_hash(v) for k, v in plan.items()}
    lock = dict(task_sha256=TASK, previous=PREV, base="d831768e529ae5104c984b9ebccb5c7fd56d770f",
                dattri=prev["frozen"]["dattri"], tensors=prev["frozen"]["tensors"], files=FILES,
                env=dict(python=platform.python_version(), torch=str(torch.__version__),
                         numpy=np.__version__, scipy=version("scipy"), torchvision=version("torchvision")),
                layout=dict(panel="PCG64(11000), two per class", permutations="PCG64(11100+r)",
                            overlap010=len(np.intersect1d(plan["ids"], previous_ids)),
                            run_order="r=0..11, ascending ID, C/F", conditions=480,
                            shared=int((plan["orders"][:, :, 0] == plan["orders"][:, :, 1]).all(2).sum())),
                metrics=dict(primary="negative true log odds", auxiliary="positive CE", score="A-B",
                             EPS=EPS, R="mean target Var(G_C) / mean target Var(G_F)", ddof=1,
                             threshold=LIMIT, reciprocal=True, omissions="all 12 strictly same side of 1",
                             confirm="both target delta variance and mean delta SD strictly lower"),
                hashes=hashes, panel_scores=[array_hash(z) for z in scores], columns=stats,
                train=dict(old.TRAIN, seed="21110+r"), init=inits,
                scripts={p.name: digest(p) for p in Path("tools").glob("*011.py")})
    return lock, plan, tensors


def verified():
    lock, plan, tensors = bind()
    check(lock == read(LOCK), "冻结记录")
    with np.load(ROOT/"plan.npz", allow_pickle=False) as data:
        check(set(data.files) == set(plan) and all(array_hash(data[k]) == h
              for k, h in lock["hashes"].items()), "冻结安排")
    return lock, plan, tensors


if __name__ == "__main__":
    lock, plan, _ = bind()
    ROOT.mkdir(exist_ok=False)
    np.savez(ROOT/"plan.npz", **plan)
    write(LOCK, lock)
    print(lock["columns"], lock["layout"], digest(LOCK))
