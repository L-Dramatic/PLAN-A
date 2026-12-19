"""第 012 轮。核验历史数据，冻结新面板和所有训练条件。"""
from pathlib import Path

import numpy as np

import freeze010
import freeze011
from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from metrics011 import EPS, LIMIT, panel
from summarize_001 import read

ROOT = Path("runs/frozen012")
LOCK = ROOT/"lock.json"
TASK = "d53e6d0af2eecade5638f0c75df0ac8cbe2c577713329dca05494bd72a53483d"
PREV = "641609628a361092e81f7896f71f228040c8c7b0e1a27e890676bdd71c04b6b3"
BUDGET = 480


def select(labels, excluded):
    rng = np.random.Generator(np.random.PCG64(12000))
    allowed = np.ones(len(labels), bool)
    allowed[excluded] = False
    ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(allowed & (labels == k)),
                                             size=2, replace=False) for k in range(10)]))
    check(len(np.unique(ids)) == 20 and np.all(np.bincount(labels[ids]) == 2)
          and not np.intersect1d(ids, excluded).size, "抽样或排除")
    return ids


def pair(seq, identity):
    k, = np.flatnonzero(seq == identity)
    c, f = freeze010.delete(seq, k)
    restored = np.append(f, identity)
    restored[k], restored[-1] = restored[-1], restored[k]
    check(np.array_equal(np.insert(c, k, identity), seq)
          and np.array_equal(restored, seq), "无法恢复原排列")
    return c, f


def previous():
    root = Path("reports/011")
    check(digest(root/"checks.json") == PREV, "011 摘要")
    meta = read(root/"checks.json")
    for folder, hashes in [(root, meta["csv_sha256"]), (Path("tools"), meta["frozen"]["scripts"])]:
        for name, h in hashes.items():
            check(digest(folder/name) == h, name)
    old, past, tensors = freeze011.verified()
    check(digest(freeze011.LOCK) == meta["lock_sha256"]
          and {k:v for k, v in old.items() if k != "init"} == meta["frozen"], "011 冻结")
    return old, past, tensors


def bind():
    task = Path("reports/012/TASK.md")
    check(digest(task if task.exists() else "CODEX_NEXT.md") == TASK, "任务")
    old, past, tensors = previous()
    labels = tensors[1].numpy()
    ids = select(labels, past["ids"])
    scores = []
    for path, expected in freeze011.FILES.items():
        check(digest(path) == expected, path)
        with np.load(path, allow_pickle=False) as data:
            check(data["score"].shape == (5000, 299)
                  and np.array_equal(data["train_id"], np.arange(5000))
                  and np.array_equal(data["train_label"], labels), "分数行绑定")
            scores.append(data["score"][ids])
    a, b, mask, stats = panel(*scores)
    base = np.stack([np.random.Generator(np.random.PCG64(12100+r)).permutation(5000)
                     for r in range(12)])
    check((np.sort(base, axis=1) == np.arange(5000)).all(), "全排列")
    orders = np.array([[pair(seq, i) for i in ids] for seq in base])
    check(orders.shape == (12, 20, 2, 4999), "训练项")
    plan = dict(ids=ids, labels=labels[ids], base=base, orders=orders, a=a, b=b, mask=mask)
    from dattri.benchmark.models.mlp import create_mlp_model
    init = [freeze011.initial(22110+r, create_mlp_model) for r in range(12)]
    check(len(set(init)) == 12 and not set(init).intersection(old["init"]), "初值")
    prev = np.load(freeze010.FROZEN/"orders.npy", allow_pickle=False)
    old_ids = np.unique(sum(range(5000))-prev.sum(1))
    lock = dict(task_sha256=TASK, previous=PREV, previous_lock=digest(freeze011.LOCK),
                base="705b24518f193310844e20428c2045eb8aae117e", files=freeze011.FILES,
                dattri=old["dattri"], tensors=old["tensors"], env=old["env"], init=init,
                panel_scores=[array_hash(x) for x in scores], columns=stats,
                hashes={k:array_hash(v) for k,v in plan.items()},
                layout=dict(panel="PCG64(12000), exclude 011, two per class", overlap011=0,
                            overlap010=len(np.intersect1d(ids, old_ids)), permutations="PCG64(12100+r)",
                            order="r=0..11, ascending ID, C/F", budget=BUDGET,
                            shared=int((orders[:, :, 0] == orders[:, :, 1]).all(2).sum())),
                train=dict(freeze010.TRAIN, seed="22110+r", fit_offset=2100),
                metrics=dict(old["metrics"], threshold=LIMIT, EPS=EPS,
                             replication="012 only: F linear and both P_F<P_C and S_F<S_C",
                             diagnostics="negative_log_odds; separate panels; 011 retrospective",
                             scores="z and u, uniform permutation expectation, all 1024 class swaps",
                             differences="all 190 ID pairs", covariance="P/n + off; NA if abs gap <= 1e-15",
                             omit="paired leave-one-repeat R, S ratio and D means, signs",
                             halves="462 complementary pairs; common columns; Y first and d first; S^2/6"),
                scripts={p.name:digest(p) for p in Path("tools").glob("*012.py")})
    return lock, plan, tensors, (old, past)


def verified():
    lock, plan, tensors, prior = bind()
    check(lock == read(LOCK), "012 锁")
    with np.load(ROOT/"plan.npz", allow_pickle=False) as data:
        check(set(data.files) == set(plan) and all(array_hash(data[k]) == h
              for k,h in lock["hashes"].items()), "012 计划")
    return lock, plan, tensors, prior


if __name__ == "__main__":
    lock, plan, *_ = bind()
    ROOT.mkdir(exist_ok=False)
    np.savez(ROOT/"plan.npz", **plan)
    write(LOCK, lock)
    print(lock["columns"], lock["layout"], digest(LOCK))
