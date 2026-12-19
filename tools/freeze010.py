"""核验第九轮及探索数据，冻结两个分析与 64 个有序训练序列。"""
from itertools import product, combinations
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

import capture002
import freeze009
from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from metrics009 import pearson
from metrics010 import EDGES, EPS, MIN_J
from prepare_mnist import ROOT
from summarize_001 import read
from summarize009 import aligned

FROZEN = Path("runs/frozen010")
LOCK = FROZEN/"lock.json"
TASK = "e7198294a214fa22a303765e2af6e4e3cf48b5a10163259d64744cbd91cb4d03"
PREV = "c92655a6b5804dc9ad80efe69d42671e017444fe4afa527bb38fdd107ec8c9f8"
POSITIONS = (639, 1663, 2815, 4031)
CONFIGS = tuple(product(range(4), "PQ", "abcd", "CF"))
SIZES = [64]*78+[7]
TRAIN = dict(device="cpu", threads=1, interop=1, precision="float32", tf32=False, amp=False,
             deterministic=True, epochs=50, model="dattri mnist MLP", dropout=[.1, .1],
             optimizer="SGD", lr=.01, momentum=.9, loss="mean CE", shuffle=False,
             steps=3950, batch=64, tail=7, seed="20010+r", test=299)


def configure():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(not torch.is_autocast_enabled("cpu") and torch.get_default_dtype() == torch.float32
          and torch.get_num_interop_threads() == torch.get_num_threads() == 1, "设备与精度")


def delete(a, k):
    c = np.delete(a, k)
    f = a[:-1].copy()
    if k < len(f):
        f[k] = a[-1]
    check(np.array_equal(np.sort(c), np.sort(f)) and a[k] not in c, "删除集合")
    return c, f


def design(labels):
    sequences, chosen, counts = [], [], []
    for r, p in enumerate(POSITIONS):
        base = np.random.Generator(np.random.PCG64(10010+r)).permutation(5000)
        pos = [p, p+1, p+128, p+129]
        check(p % 64 == 63 and pos[-1] < 4999 and np.array_equal(np.sort(base), np.arange(5000)), "位置")
        ids = base[pos]
        chosen.append(ids)
        counts.append([sum(int(labels[ids[i]] == labels[ids[j]]) for i, j in edges) for edges in EDGES])
        for q in range(2):
            order = base.copy()
            if q:
                order[pos] = ids[[0, 2, 1, 3]]
            rows = [delete(order, int(np.flatnonzero(order == v)[0])) for v in ids]
            for group, edges in enumerate(EDGES):
                for i, j in edges:
                    for k, expected in enumerate((128 if q ^ group else 1, 2)):
                        check(np.count_nonzero(rows[i][k] != rows[j][k]) == expected, "位置差异")
            sequences.extend(row for pair in rows for row in pair)
    orders = np.stack(sequences)
    check(orders.shape == (64, 4999), "训练项")
    overlap = [len(set(a) & set(b)) for a, b in combinations(chosen, 2)]
    return orders, dict(unique=int(np.unique(chosen).size), overlap=overlap, same_label=counts,
                        unique_sequences=len(np.unique(orders, axis=0)))


def bind():
    path = Path("reports/010/TASK.md")
    check(digest(path if path.exists() else "CODEX_NEXT.md") == TASK, "任务")
    root = Path("reports/009")
    check(digest(root/"checks.json") == PREV, "009 摘要")
    c = read(root/"checks.json")
    d, frozen = freeze009.inputs()
    check(digest(freeze009.LOCK) == c["lock_sha256"] and frozen == c["frozen"] == read(freeze009.LOCK)
          and frozen["lds"]["n"] == 297, "009 绑定")
    for folder, files in ((root, c["csv_sha256"]), (Path("tools"), frozen["script_sha256"]),
                          (freeze009.LOO, frozen["files"])):
        for f, h in files.items():
            check(digest(folder/f) == h, f)
    y, _, _, meta = aligned(d["target_id"])
    check(all(c["loo"][k] == v for k, v in meta.items()), "009 读出绑定")
    rho = pearson(d["score"], y)
    good = np.isfinite(rho)
    check(good.sum() == 285 and abs(rho[good].mean()-.018760804241687294) < 1e-14, "009 Pearson")
    with np.load("runs/report009/local.npz", allow_pickle=False) as local:
        check(np.array_equal(local["independent"], rho, equal_nan=True), "009 独立逐列结果")
    raw, _, train, test = capture002.inputs(ROOT, Path("runs/expanded01"))
    check(all(array_hash(v) == frozen["arrays"][k] for k, v in raw.items()), "限定数据顺序")
    tensors = (*train.dataset.tensors, *test.dataset.tensors)
    check([len(v) for v in tensors] == [5000, 5000, 299, 299], "留出隔离")
    orders, info = design(raw["train_label"])
    lock = dict(task_sha256=TASK, base="7c5a581885a58d60d386290fcb6136aa9b912ec3",
                previous=PREV, dattri=frozen["dattri"], aligned=meta["aligned_sha256"],
                tensors=[array_hash(v.numpy()) for v in tensors], arrays=frozen["arrays"],
                pearson=array_hash(rho), train=TRAIN, torch=str(torch.__version__), numpy=np.__version__,
                layout=dict(generator="PCG64(10010+r)", positions=list(POSITIONS), distance=128,
                            order="r,P/Q,a/b/c/d,C/F", Q="swap b and c", **info),
                orders_sha256=[array_hash(v) for v in orders],
                metrics=dict(primary="log odds", auxiliary="positive CE", ratio="(far-near)/(far+near)",
                             zero=0, J="mean C minus mean F", min_J=MIN_J, positive_C=True,
                             positive_joint=3, all_omit_positive=True, projection="raw, label residual SVD",
                             width=250, epsilon=EPS, common=285),
                scripts={p.name: digest(p) for p in Path("tools").glob("*010.py")})
    return lock, orders, tensors, (d, y, rho)


def verified():
    lock, orders, tensors, previous = bind()
    check(lock == read(LOCK) and np.array_equal(np.load(FROZEN/"orders.npy"), orders), "冻结内容不符")
    return orders, tensors, previous


if __name__ == "__main__":
    configure()
    start = perf_counter()
    lock, orders, *_ = bind()
    FROZEN.mkdir(exist_ok=False)
    np.save(FROZEN/"orders.npy", orders)
    write(LOCK, lock)
    print(lock["layout"], digest(LOCK), perf_counter()-start)
