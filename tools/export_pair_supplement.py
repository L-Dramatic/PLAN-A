"""011、012 的主读出补表。默认仅核对公开文件，--out 从本机缓存导出到新目录。"""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from math import fsum
from pathlib import Path

import numpy as np

ROOT = Path("reports/012/supplement")
PIN = {
    "012": "e3d0fe24b1f3f4497cee0c15c78606136e3ab65897550fba7027f1172f6510cf",
    "011": "641609628a361092e81f7896f71f228040c8c7b0e1a27e890676bdd71c04b6b3",
}
MAIN = "negative_log_odds"
PAIRS = list(combinations(range(12), 2))
COUNTS = ("V_C_gt_F", "V_C_eq_F", "V_C_lt_F")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def baseline(tag):
    root = Path("reports")/tag
    path = root/"checks.json"
    require(sha(path.read_bytes()) == PIN[tag], "历史核验记录")
    meta = read_json(path)
    for name, h in meta["csv_sha256"].items():
        require(sha((root/name).read_bytes()) == h, name)
    def selected(name):
        return [r for r in read_csv(root/name) if r.get("panel", tag) == tag and r["readout"] == MAIN]
    return meta, selected("summary.csv"), selected("repeat.csv")


def inputs(tag, meta):
    # 只读本轮冻结向量、已有探索标签与结果。无数据加载器或训练入口。
    root = Path("runs/frozen"+tag)
    require(sha((root/"lock.json").read_bytes()) == meta["lock_sha256"], "锁")
    frozen = meta["frozen"]
    with np.load(root/"plan.npz", allow_pickle=False) as data:
        a, b, mask = (data[k] for k in ("a", "b", "mask"))
    for name, x in (("a", a), ("b", b), ("mask", mask)):
        require(sha(x.tobytes()) == frozen["hashes"][name], name)
    require(mask.shape == (299,) and mask.dtype == bool and a.shape == b.shape == (20, mask.sum()),
            "冻结目标")
    file = "runs/expanded01/trained_10/cache.npz"
    require(sha(Path(file).read_bytes()) == frozen["files"][file], "探索缓存")
    with np.load(file, allow_pickle=False) as source:
        labels = source["label"]
    require(sha(labels.tobytes()) == frozen["tensors"][-1], "测试真值")
    origin = meta if tag == "011" else meta["panels"][tag]
    y = np.empty((2, 12, 20, 299), dtype=np.float64)
    hashes = []
    for i in range(480):
        r, rem = divmod(i, 40)
        j, side = divmod(rem, 2)
        folder = Path("runs/train"+tag)/f"{i:03}"
        rec = read_json(folder/"record.json")
        cfg = rec["config"]
        path = folder/"output.npz"
        require((cfg["r"], cfg["layout"], cfg["lock"]) == (r, "CF"[side], meta["lock_sha256"])
                and sha(path.read_bytes()) == rec["hash"], "输出绑定")
        with np.load(path, allow_pickle=False) as data:
            logits = data["logits"]
            hashes.append(sha(logits.tobytes()))
            require(logits.shape == (299, 10) and logits.dtype == np.float32
                    and hashes[-1] == rec["logits"], "logits")
            z = logits.astype(float)
            truth = z[np.arange(299), labels].copy()
            z[np.arange(299), labels] = -np.inf
            y[side, r, j] = -data["odds"]
            np.testing.assert_allclose(y[side, r, j], np.logaddexp.reduce(z, axis=1)-truth,
                                       atol=1e-12, rtol=0, equal_nan=False)
    require(sha(np.asarray(hashes, dtype="S64").tobytes()) == origin["training"]["logits_digest"],
            "历史输出顺序")
    return y[..., mask], a, b, labels[mask]


def contrasts(y, a, b):
    require(y.shape == (2, 12, *a.shape) and a.shape == b.shape and y.shape[-1] > 0
            and all(np.isfinite(x).all() for x in (y, a, b)), "不完整或非有限")
    g = ((a-b)*y).sum(2)
    z = y-y.mean(2, keepdims=True)
    norms = np.linalg.norm(z, axis=2)
    keep = (norms > 1e-12).all((0, 1))
    require(keep.any(), "Pearson 无共同列")
    u = z[..., keep]/norms[..., keep][:, :, None, :]
    d = (u*a[:, keep]).sum(2)-(u*b[:, keep]).sum(2)
    np.testing.assert_allclose(d, g[..., keep]/norms[..., keep], atol=1e-9, rtol=0)
    return g, d, keep


def tables(tag, g, d, labels, keep):
    require(labels.shape == keep.shape == (g.shape[-1],) and np.isin(labels, range(10)).all()
            and d.shape == (2, 12, int(keep.sum())) and g.shape[:2] == (2, 12), "列或分母")
    pairs = []
    for l, layout in enumerate("CF"):
        for r, s in PAIRS:
            pairs.append(dict(panel=tag, layout=layout, r=r, s=s, n_G=g.shape[2], n_d=d.shape[2],
                              half_sq_G=float(((g[l, r]-g[l, s])**2).mean()/2),
                              half_sq_d=float(((d[l, r]-d[l, s])**2).mean()/2)))
    v, p = (x.var(axis=1, ddof=1) for x in (g, d))
    digits = []
    for k in range(10):
        vg, pd = v[:, labels == k], p[:, labels[keep] == k]
        ng, nd = vg.shape[1], pd.shape[1]
        # 只遮一行仍可由总和倒推。出现单例时停止整表发布。
        require(1 not in (ng, nd), "单例风险，暂停分组发布")
        row = dict(panel=tag, digit=k, n_G=ng, n_d=nd)
        for key, values in (("V", vg), ("P", pd)):
            for side, x in zip("CF", values):
                row[key+"_"+side] = float(x.mean()) if len(x) else "NA"
        diff = vg[0]-vg[1]
        for key, flag in zip(COUNTS, (diff > 0, diff == 0, diff < 0)):
            row[key] = int(flag.sum()) if ng else "NA"
        digits.append(row)
    return pairs, digits


def verify(tag, folder, source, raw=None):
    meta, summary, repeats = source
    pairs, digits = [read_csv(folder/k) for k in ("repeat_pairs.csv", "by_digit.csv")]
    require(all(r["panel"] == tag for r in pairs+digits), "混入其他轮次")
    require(len(pairs) == 132 and [int(r["digit"]) for r in digits] == list(range(10)), "行数或分组")
    require(len(summary) == 2 and len(repeats) == 24, "原表")
    errors = {}
    def compare(key, x, ref):
        error = abs(x-float(ref))
        require(error < 1e-11, key)
        errors[key] = float(max(errors.get(key, 0.), error))
    estimates = {}
    for l, side in enumerate("CF"):
        main, = [r for r in summary if r["layout"] == side]
        part = [r for r in pairs if r["layout"] == side]
        require(sorted((int(r["r"]), int(r["s"])) for r in part) == PAIRS, "重复对")
        for i, (metric, den, column, target) in enumerate((
                ("V", "n_G", "half_sq_G", "targets"), ("P", "n_d", "half_sq_d", "pearson_n"))):
            n = int(main[target])
            require(all(int(r[den]) == n and float(r[column]) >= 0 for r in part), "配对分母")
            ref = main["V" if metric == "V" else "target_var"]
            weights = [int(r[den]) for r in digits]
            require(sum(weights) == n and all(w == 0 or w >= 2 for w in weights), "分组分母")
            total = 0.
            for row, w in zip(digits, weights):
                value = row[metric+"_"+side]
                require((w == 0 and value == "NA") or (w >= 2 and float(value) >= 0), "缺失")
                if w:
                    total += float(value)*w
            compare("weighted_"+metric, total/n, ref)
            for drop in [None, *range(12)]:
                values = [float(r[column]) for r in part if drop not in (int(r["r"]), int(r["s"]))]
                require(len(values) == (66 if drop is None else 55), "去一行数")
                avg = fsum(values)/len(values)
                estimates[side, metric, drop] = avg
                if drop is None:
                    compare("pairs_"+metric, avg, ref)
                elif raw is not None:
                    direct = np.delete(raw[i][l], drop, axis=0).var(0, ddof=1).mean()
                    compare("omit_"+metric, avg, direct)
    for row in digits:
        counts = [row[k] for k in COUNTS]
        require((all(x == "NA" for x in counts) if int(row["n_G"]) == 0 else
                 min(map(int, counts)) >= 0 and sum(map(int, counts)) == int(row["n_G"])), "胜负分母")
    result = meta["results"] if tag == "011" else meta["panels"][tag]
    for key, sign in zip(COUNTS, ("positive", "tie", "negative")):
        require(sum(int(r[key]) for r in digits if r[key] != "NA") == result[MAIN]["V_C_minus_F"][sign],
                "反例总数")
    for drop in range(12):
        rows = [r for r in repeats if int(r["r"]) == drop]
        require(sorted(r["layout"] for r in rows) == ["C", "F"], "去一配对")
        for i, metric in enumerate(("V", "P")):
            value = estimates["C", metric, drop]/estimates["F", metric, drop]
            if metric == "V":
                for row in rows:
                    compare("omit_R", value, row["omit_R"])
            if raw is not None:
                direct = np.delete(raw[i], drop, axis=1).var(1, ddof=1).mean(1)
                compare("omit_ratio_"+metric, value, direct[0]/direct[1])
    return errors


def main(out, panels):
    for tag in panels:
        source = baseline(tag)
        folder = (out or ROOT)/tag
        if out:
            y, a, b, labels = inputs(tag, source[0])
            g, d, keep = contrasts(y, a, b)
            pairs, digits = tables(tag, g, d, labels, keep)
            folder.mkdir(parents=True, exist_ok=False)
            write_csv(folder/"repeat_pairs.csv", pairs)
            write_csv(folder/"by_digit.csv", digits)
            errors = verify(tag, folder, source, (g, d))
            info = dict(panel=tag, analysis="post_hoc", readout=MAIN, source_sha256=PIN[tag],
                        n_G=g.shape[-1], n_d=d.shape[-1], pairs_per_layout=66, pairs_after_omit=55,
                        max_abs_error=errors, csv_sha256={p.name:sha(p.read_bytes()) for p in folder.glob("*.csv")})
            (folder/"checks.json").write_bytes((json.dumps(info, sort_keys=True, indent=2, allow_nan=False)
                                               +"\n").encode())
        info = read_json(folder/"checks.json")
        require(info["panel"] == tag and info["source_sha256"] == PIN[tag], "补表来源")
        for file in ("repeat_pairs.csv", "by_digit.csv"):
            require(sha((folder/file).read_bytes()) == info["csv_sha256"][file], file)
        errors = verify(tag, folder, source)
        require(all(info["max_abs_error"][k] == v for k, v in errors.items()), "公开核验记录")
        print(tag, "PASS", errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--panel", choices=PIN, action="append")
    args = parser.parse_args()
    main(args.out, args.panel or PIN)
