"""只读核验第 003 轮使用的 002 缓存、配对、半集权重与训练子集。"""
import zipfile
from pathlib import Path

import numpy as np

from capture002 import FIELDS, array_hash
from capture_dattri import COMMIT, check, digest
from factorial002 import fixed_pairs
from prepare_mnist import BASE, CACHE, WEIGHTS
from summarize_001 import read
from summarize002 import PAIR_HASH
from verify002 import PROJECTION, compare_subsets, sha

# 9e0d277 的公开摘要同时锁定五张表、元数据、配对及各组归因缓存。
CHECKS = "d29b141fb5d038fbc2f351979ab8a0d6be8957d9596f854f27e40cbf682778a1"
PUBLIC = Path("reports/002")
VERIFIED = Path("runs/verify002")
CAPTURE = Path("runs/capture002")


def check_targets(ids, explore, expected):
    """列数和范围不足以排除留出目标，须核对已锁定的有序 ID。"""
    check(ids.shape == explore.shape == (299,) and ids.dtype.kind in "iu"
          and explore.dtype.kind == "b" and explore.all() and ids.min() >= 0
          and ids.max() < 500 and (ids[1:] > ids[:-1]).all()
          and array_hash(ids) == expected, "探索目标 ID、顺序或标记不符")


def check_run(arm, public):
    folder = CAPTURE / ("10_" + arm)
    record = read(folder / "run.json")
    pinned = public["capture"]["runs"][folder.name]
    check(all(record[k] == v for k, v in pinned.items()) and record["m"] == 10
          and record["arm"] == arm and record["projection"] == PROJECTION
          and record["train_batches_per_model"] == 10 and record["train_batch"] == [500, 1, 28, 28]
          and record["test_batch"] == [299, 1, 28, 28], arm + " 运行记录")
    path = folder / "cache.npz"
    check(digest(path) == record["cache_sha256"] == public["factorial"]["10"]["cache_sha256"][arm],
          arm + " 归因缓存")
    expected = public["previous"]["metadata_sha256"]
    with np.load(path, allow_pickle=False) as z:
        check_targets(z["target_id"], z["explore"], expected["target_id"])
        check({k: array_hash(z[k]) for k in FIELDS} == expected, arm + " 元数据")
        check(np.array_equal(z["train_id"], np.arange(5000)) and z["truth"].shape == (50, 299)
              and z["indices"].shape == (50, 2500), arm + " 训练 ID 或子集面板")
        tr, te, q, avg = z["train_flags"], z["test_flags"], z["q"], z["aggregate_q"]
        check(tr.shape == (10, 5000, 2) and te.shape == (10, 299, 2)
              and tr.dtype.kind == te.dtype.kind == "b" and q.shape == (10, 5000)
              and avg.shape == (5000,) and array_hash(q) == record["q_sha256"]
              and array_hash(avg) == record["aggregate_q_sha256"], arm + " 梯度标记或 Q")
        for side, flags in (("train", tr), ("test", te)):
            for j, attr in enumerate(("nonfinite", "zero")):
                check(np.array_equal(flags[:, :, j].sum(1), record[side + "_" + attr]),
                      arm + " 逐模型梯度计数")
        check(np.array_equal(te[:, :, 0].sum(0), z["grad_nonfinite_count"]), arm + " 目标异常数")
        return {k: z[k] for k in ("indices", "target_id", "label")}, tr, te[:, :, 0]


def references(indices, previous):
    """按压缩包编号核实两个模型组。集合坐标使用局部 ensemble_id 与面板行号。"""
    path = CACHE / "mnist_mlp_half.zip"
    check(digest(path) == WEIGHTS["half"] == previous["archive_sha256"], "半集压缩包")
    groups = {}
    with zipfile.ZipFile(path) as archive:
        for name, start in (("A", 0), ("B", 10)):
            ids = list(range(start, start + 10))
            weights, hashes, subsets = [], [], []
            for i in ids:
                for key, dst in (("model_weights_0.pt", weights), ("indices.txt", hashes)):
                    data = (BASE / "models_half" / str(i) / key).read_bytes()
                    check(data == archive.read(f"{i}/{key}"), f"模型 {i} 的 {key} 与压缩包不一致")
                    dst.append(sha(data))
                    if key == "indices.txt":
                        lines = data.decode("ascii").splitlines()
                        check(len(lines) == 2500 and all(x.isdecimal() for x in lines), "半集索引格式")
                        subsets.append([int(x) for x in lines])
            overlap = compare_subsets(np.asarray(subsets), indices)
            groups[name] = dict(model_ids=ids, checkpoints_sha256=weights, indices_sha256=hashes,
                                half_shape=[10, 2500], lds_shape=list(indices.shape),
                                archive_sha256=WEIGHTS["half"], **overlap)
    check(all(groups["A"][k] == v for k, v in previous.items()), "首组权重、索引或重合检查")
    check(len(set(groups["A"]["checkpoints_sha256"] + groups["B"]["checkpoints_sha256"])) == 20,
          "权重重复")
    return groups


def bind():
    check(digest(PUBLIC / "checks.json") == CHECKS, "002 公开摘要有变")
    public = read(PUBLIC / "checks.json")
    for name, expected in public["csv_sha256"].items():
        check(digest(PUBLIC / name) == expected, "002 公开表 " + name)
    old = public["previous"]
    check(read(VERIFIED / "checks.json") == old and old["projection"] == PROJECTION, "002 初核摘要")
    protocol = read(CAPTURE / "protocol.json")
    check(protocol == public["capture"]["protocol"] and protocol["refs"] == old["references"]["checkpoints_sha256"]
          and protocol["inputs"] == old["metadata_sha256"] and protocol["dattri_commit"] == COMMIT
          and protocol["script_sha256"] == digest(Path("tools/capture002.py")) and protocol["eval"]
          and protocol["dtype"] == "float32" and protocol["run_seed"] == protocol["regularization"] == 0,
          "002 采集协议、代码或权重顺序")
    data, train, bad = check_run("OO", public)
    _, other_train, stable_bad = check_run("OS", public)
    runs = {a: public["capture"]["runs"]["10_" + a] for a in ("OO", "OS")}
    check(np.array_equal(train, other_train) and all(runs["OO"][k] == runs["OS"][k]
          for k in ("q_sha256", "aggregate_q_sha256")), "OO 与 OS 训练侧不一致")
    r = bad.sum(0)
    counts = [int((r == 0).sum()), int(((r > 0) & (r < 10)).sum()), int((r == 10).sum())]
    check(counts == [260, 37, 2] and bad.sum() == 151 and not stable_bad.any(), "002 异常标记")
    pairs = old["pairs"]
    path = VERIFIED / "pairs.npy"
    check(digest(path) == pairs["npy_sha256"] and digest(Path("runs/diag01/swap/pairs.csv"))
          == pairs["source_sha256"], "配对文件有变")
    pair_ids = np.load(path, allow_pickle=False)
    check(pair_ids.shape == (105, 2) and array_hash(pair_ids) == pairs["pairs_sha256"] == PAIR_HASH,
          "配对方向或 ID 有变")
    i, j = fixed_pairs(data["target_id"], pair_ids).T
    check(np.array_equal(data["label"][i], data["label"][j]), "跨类配对")
    return dict(checks_002_sha256=CHECKS, csv_sha256=public["csv_sha256"], runs=runs,
                references=references(data["indices"], old["references"]),
                metadata_sha256=protocol["inputs"], dattri_commit=COMMIT, projection=PROJECTION,
                protocol_sha256=digest(CAPTURE / "protocol.json"), pairs_sha256=PAIR_HASH,
                pairs=len(pair_ids), endpoints=int(pair_ids.size), r_zero_partial_full=counts,
                oo_nonfinite=int(bad.sum()), os_nonfinite=int(stable_bad.sum()))
