"""第 002 轮 CPU 入口。只验证原探索缓存，冻结原有配对的目标 ID 和方向。"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from audit_lds import evaluate
from capture_dattri import COMMIT, HF_REV, SHA, check, digest, groups_of
from prepare_mnist import BASE, CACHE, ROOT, WEIGHTS
from summarize_001 import compare_stable, read, table
from swap import analyze, pair_stats, standardized, sums


OLD = Path("runs/expanded01")
STABLE = Path("runs/stable01")
DIAG = Path("runs/diag01")
PUBLIC = Path("reports/001")
METHODS = ("cosine", "init_1", "init_10", "trained_1", "trained_10")
FIELDS = ("train_id", "train_label", "target_id", "label", "group", "runner_up",
          "margin", "truth", "indices", "explore")
PROJECTION = dict(proj_dim=512, proj_type="normal", proj_seed=0, proj_max_batch_size=32)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def near(actual, expected, field, tol=1e-12):
    check(np.allclose(actual, np.asarray(expected, dtype=float), atol=tol, rtol=0),
          f"第 001 轮数值不一致 {field}")


def compare_subsets(half, indices, n=5000):
    """比较两组半集，检查完全相同与互补关系。n 必须为偶数。"""
    for a in (half, indices):
        check(a.ndim == 2 and a.shape[1] * 2 == n and a.dtype.kind in "iu", "子集长度或类型")
        check(a.min() >= 0 and a.max() < n, "训练 ID 越界")
        ordered = np.sort(a, axis=1)
        check((ordered[:, 1:] > ordered[:, :-1]).all(), "子集内重复")
        check(len(np.unique(ordered, axis=0)) == len(a), "重复子集")
    # 按集合比较，无需也不假定两组行号对齐。
    members = np.zeros((len(half), n), bool)
    members[np.arange(len(half))[:, None], half] = True
    counts = members[:, indices].sum(axis=2)
    return dict(comparisons=int(counts.size), min_intersection=int(counts.min()),
                max_intersection=int(counts.max()), equal=np.argwhere(counts == n // 2).tolist(),
                complementary=np.argwhere(counts == 0).tolist())


def references(indices, protocol):
    path = CACHE / "mnist_mlp_half.zip"
    check(digest(path) == WEIGHTS["half"], "半集压缩包哈希")
    check(digest(BASE/"models_full/0/model_weights_0.pt") == protocol["difficulty_checkpoint_sha256"],
          "间隔模型不一致")
    refs, idx, hashes = [], [], []
    with zipfile.ZipFile(path) as archive:
        for i in range(10):
            folder = BASE / "models_half" / str(i)
            for name in ("model_weights_0.pt", "indices.txt"):
                check((folder / name).read_bytes() == archive.read(f"{i}/{name}"),
                      f"半集 {i} 文件与压缩包不一致 {name}")
            refs.append(digest(folder / "model_weights_0.pt"))
            hashes.append(digest(folder / "indices.txt"))
            lines = (folder / "indices.txt").read_text(encoding="ascii").splitlines()
            check(len(lines) == 2500 and all(x.isdecimal() for x in lines), "每行应有一个十进制 ID")
            idx.append([int(x) for x in lines])
    check(indices.shape == (50, 2500), "LDS 子集形状")
    check(len(set(refs)) == 10, "重复权重")
    return dict(checkpoints_sha256=refs, indices_sha256=hashes, archive_sha256=WEIGHTS["half"],
                half_shape=[10, 2500], lds_shape=list(indices.shape),
                **compare_subsets(np.asarray(idx), indices))


def metadata(protocol):
    path = OLD/"trained_10/cache.npz"
    pinned = read(PUBLIC/"checks.json")["runs"]["trained_10"]["cache_sha256"]
    check(digest(path) == pinned, "须在读取测试图像前验证探索 ID 来源")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in FIELDS}
    ids = data["target_id"]
    check(ids.shape == (299,) and ids.dtype.kind in "iu" and (ids[1:] > ids[:-1]).all()
          and ids.min() >= 0 and ids.max() < 500 and data["explore"].all(), "探索 ID")
    check(np.array_equal(data["train_id"], np.arange(5000)), "训练 ID 顺序")
    check(data["truth"].shape == (50, 299) and len(np.unique(data["group"])) == 299, "探索集维度")
    raw = ROOT / "dataset/MNIST/raw"
    for key, select, label in (("train", data["train_id"], "train_label"), ("t10k", ids, "label")):
        # 只索引 001 保存的 ID，不读取其他测试图像或标签。
        images = np.memmap(raw / (key+"-images-idx3-ubyte"), mode="r", dtype="u1",
                           offset=16).reshape(-1, 28, 28)[select]
        labels = np.memmap(raw / (key+"-labels-idx1-ubyte"), mode="r", dtype="u1", offset=8)[select]
        check(np.array_equal(labels, data[label]), "标签不一致")
        groups = groups_of(images)
        if key == "train":
            check(sha(json.dumps(groups.tolist()).encode()) == protocol["train_group_digest"], "训练图片")
        else:
            check(np.array_equal(groups, data["group"]), "探索图片")
    return data


def frozen_pairs(rows, methods, n):
    """按 common=1 的首次出现次序去重，不排序端点、不重新匹配。"""
    picks = [r for r in rows if r["common"] == "1" and r["method"] in methods]
    pairs = [(int(r["i"]), int(r["j"])) for r in picks]
    unique = list(dict.fromkeys(pairs))
    check(len(unique) == n and len(set(np.ravel(unique))) == 2*n, "锁定端点数或复用错误")
    for method in methods:
        method_pairs = [p for p, row in zip(pairs, picks) if row["method"] == method]
        check(len(method_pairs) == n and set(method_pairs) == set(unique), "跨方法配对方向或数量不同")
    return np.asarray(unique, dtype="<i8")


def pair_summary(out, data, protocol, public):
    folder = DIAG / "swap"
    paths = {m: OLD/m/"cache.npz" for m in METHODS}
    fallback = not (folder/"pairs.csv").is_file()
    if fallback:
        folder = out / "rebuilt_swap"
        analyze(paths, folder)
    rows = table(folder / "pairs.csv")
    pairs = frozen_pairs(rows, METHODS, 105)
    swap = read(folder / "summary.json")
    positions = {tid: col for col, tid in enumerate(data["target_id"])}
    ij = np.array([[positions[i], positions[j]] for i, j in pairs])
    i, j = ij.T
    check((data["label"][i] == data["label"][j]).all(), "跨类配对")
    margin = data["margin"].astype(float)
    check((abs(margin[i] - margin[j]) <= protocol["max_gap"]).all(), "间隔超限")
    y = standardized(data["truth"])
    values = {}
    for method, path in paths.items():
        check(digest(path) == swap["hashes"][method] ==
              read(DIAG / ("original_" + method) / "summary.json")["input_sha256"], "旧诊断输入")
        with np.load(path, allow_pickle=False) as z:
            pred = standardized(sums(z["score"], data["indices"]))
        own = (pred*y).sum(axis=0)
        expected = public[method]
        near([np.isfinite(own).sum(), np.nanmean(own)],
             [expected["explore_valid"], expected["explore_mean"]], method)
        stats = pair_stats(y, pred, ij)
        records = {(int(r["i"]), int(r["j"])): r for r in rows if r["method"] == method}
        values[method] = {}
        for metric, field in (("own","pair_own"), ("swap","pair_swap"), ("D","D")):
            near(stats[metric], [records[tuple(p)][metric] for p in pairs], metric)
            values[method][metric] = float(stats[metric].mean())
            near(values[method][metric], expected[field], method + field)
        check(int(expected["pairs"]) == len(pairs), "公开表分母")
    np.save(out/"pairs.npy", pairs)
    return dict(rebuilt=fallback, source_sha256=digest(folder/"pairs.csv"), pairs=len(pairs),
                unique_endpoints=2*len(pairs), pairs_sha256=sha(pairs.tobytes()),
                encoding="C-order little-endian int64 target IDs", npy_sha256=digest(out/"pairs.npy"),
                methods=values)


def audit_cache(out, root, method, data, public, refs):
    path = root / method / "cache.npz"
    h = digest(path)
    with np.load(path, allow_pickle=False) as z:
        for key, old in data.items():
            check(z[key].dtype == old.dtype and np.array_equal(z[key], old), f"{method} {key}")
        check(z["score"].shape == (5000, 299), "归因矩阵形状")
        if method == "cosine":
            check(h == digest(OLD / method / "cache.npz"), "余弦缓存")
            return dict(cache_sha256=h)
        check(z["score"].dtype == np.float32, "TRAK 精度")
    stable = root == STABLE
    record = read(path.with_name("run.json"))
    mode, m = method.split("_")
    m = int(m)
    check(record["mode"] == mode and record["m"] == m and record["stable_logodds"] == stable
          and record["projection"] == PROJECTION and record["regularization"] == 0
          and record["cache_sha256"] == h, f"{method} 运行记录")
    seeds = list(range(41000, 41000+m))
    check(record["reference_sha256_or_init_seeds"] == (refs[:m] if mode == "trained" else seeds),
          "权重顺序或种子")
    if not stable:
        check(all(record[k] == v for k,v in public["runs"][method].items()), "公开检查记录")
    expected = public["stable_audit" if stable else "audit"][method]
    audit = read(root.with_name(root.name+"_audit") / "audit.json")[method]
    check(audit == expected, "旧审计和公开表不一致")
    replay = evaluate(path, out)
    for k,v in audit.items():
        near(replay[k], v, f"{method} 审计 {k}")
    return dict(cache_sha256=h, run_sha256=digest(path.with_name("run.json")),
                replay_sha256=sha(json.dumps(replay, sort_keys=True).encode()), valid=replay["valid"],
                rank_changed_columns=replay["rank_changed_columns"],
                max_torch_lds_error=replay["max_torch_lds_error"])


def stability():
    results = {}
    for row in table(PUBLIC/"stability.csv"):
        name = row["method"]
        result = compare_stable(OLD, STABLE, name)
        result.pop("method")
        for key, value in result.items():
            near(value, row[key], name + " " + key)
        with np.load(OLD/name/"cache.npz") as x, np.load(STABLE/name/"cache.npz") as y:
            a, b = x["official_lds"].astype(float), y["official_lds"].astype(float)
        gain = b[np.isfinite(b) & ~np.isfinite(a)]
        lost = a[np.isfinite(a) & ~np.isfinite(b)]
        results[name] = dict(**result, recovered=len(gain), lost=len(lost),
            recovered_mean=float(gain.mean()) if len(gain) else None,
            lost_mean=float(lost.mean()) if len(lost) else None,
            common_delta=float(result["stable_common"] - result["original_common"]))
    return results


def verify(out):
    public = read(PUBLIC/"checks.json")
    protocol, stable = read(OLD/"protocol.json"), read(STABLE/"protocol.json")
    check(protocol == public["protocol"] and protocol["dattri_commit"] == COMMIT
          and protocol["hf_lds_reference_revision"] == HF_REV and protocol["lds_sha256"] == SHA
          and protocol["run_seed"] == protocol["proj_seed"] == 0 and protocol["dim"] == 512
          and not protocol["stable_logodds"] and stable["stable_logodds"], "协议参数")
    for key in protocol.keys() - {"script_sha256", "with_init", "stable_logodds"}:
        check(protocol[key] == stable[key], "原式与稳定式协议不一致 " + key)
    data = metadata(protocol)
    subsets = references(data["indices"], protocol)
    caches = {}
    for root, methods in ((OLD, METHODS), (STABLE, ("cosine", "trained_1", "trained_10"))):
        dest = out / root.name
        dest.mkdir()
        caches[root.name] = {m: audit_cache(dest, root, m, data, public,
                                           subsets["checkpoints_sha256"]) for m in methods}
    summary = {r["method"]: r for r in table(PUBLIC/"summary.csv")}
    pairs = pair_summary(out, data, protocol, summary)
    scripts = dict(expanded=protocol["script_sha256"], stable=stable["script_sha256"],
                   reused_original_1=read(OLD/"trained_1/run.json").get("reused_from_script_sha256"))
    return dict(caches=caches, stability=stability(), pairs=pairs, references=subsets,
                history_script_sha256=scripts, old_test_batch={"expanded01":500, "stable01":299},
                projection=PROJECTION, run_seed=0, regularization=0, dattri_commit=COMMIT,
                metadata_sha256={k:sha(v.tobytes()) for k,v in data.items()},
                public_001_sha256={name:digest(PUBLIC/name) for name in
                                   ("summary.csv","checks.json","stability.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    start = time.monotonic()
    cfg.out.mkdir(exist_ok=False, parents=True)
    checks = verify(cfg.out)
    (cfg.out/"checks.json").write_bytes(
        (json.dumps(checks, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(f"CPU audit {time.monotonic()-start:.3f}s, pairs {checks['pairs']['pairs_sha256']}")
