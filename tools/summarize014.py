"""014 离线收尾。默认只核对公开数据，指定 --out 新目录才读取冻结缓存。"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from signal014 import check, error, estimates, from_kernel, inner_rows, kernel, recover

REPORT = Path("reports/014")
OLD = Path("reports/013")
TAGS = ("011", "012")
TASK = "b7a6bdcdd63c21e3b9f5cc018ba4f07d5acdc8fc9d949f4bbac01566c6cb238f"
PREV = "80f12ee29d97199546ad27dfb5dbb10391a575e1f718260ade523103af8d655a"
MAIN = "negative_log_odds"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode()


def load_csv(path, tag=None):
    with path.open(encoding="utf8", newline="") as f:
        return [r for r in csv.DictReader(f) if tag is None or r["panel"] == tag]


def save_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def old_checks():
    check(digest(OLD/"checks.json") == PREV, "013 核验记录")
    meta = json.loads((OLD/"checks.json").read_bytes())
    check(not meta["recommend_new_confirmation"] and len(meta["csv_sha256"]) == 5, "013 判定或表数")
    for file, h in meta["csv_sha256"].items():
        check(digest(OLD/file) == h, file)
    return meta


def manifest():
    meta = old_checks()
    task = REPORT/"TASK.md"
    check(digest(task if task.exists() else Path("CODEX_NEXT.md")) == TASK, "014 任务")
    check(digest(OLD/"TASK.md") == meta["frozen"]["task_sha256"]
          and digest(Path("runs/frozen013/lock.json")) == meta["lock_sha256"], "013 任务或锁")
    for name, h in meta["frozen"]["scripts"].items():
        check(digest(Path("tools")/name) == h, name)
    environment = dict(meta["frozen"]["env"])
    check(environment["python"] == platform.python_version() and environment["numpy"] == np.__version__,
          "原环境")
    rules = dict(training=0, analysis="post hoc, separate 011 and 012", readout="negative true log odds",
                 X=["G", "z"], primary="Q_WW", sources=["CC", "FF", "CF"],
                 Q="ordered pairs of different repeats", V="sample variance summed over coordinates",
                 noise="V_C/6 and V_F/6", omit="synchronous paired leave-one",
                 targets=297, deletions=20, repeats=12, action="close, preserve 013")
    result = dict(base="2ed8757e200f0f0829c8c1d0c472468a87cd5483", task_sha256=TASK, previous=PREV,
                  input=meta["frozen"]["input"], order_digest=meta["frozen"]["target_order_sha256"],
                  lock013=meta["lock_sha256"], environment=environment, rules=rules,
                  scripts={p.name:digest(p) for p in Path("tools").glob("*014.py")})
    result["section_sha256"] = {k:hashlib.sha256(encode(result[k])).hexdigest()
                                for k in ("rules", "environment", "input", "scripts")}
    return result


def regression(tag):
    rows = [r for r in load_csv(Path("reports/012/repeat.csv"), tag) if r["readout"] == MAIN]
    g = np.array([[float(r["G"]) for r in sorted(rows, key=lambda x:int(x["r"]))
                   if r["layout"] == s] for s in "CF"])
    check(g.shape == (2, 12), "旧 G 行数")
    result = from_kernel(kernel(g[..., None, None]))["Q_WW"]
    check(abs(result-{"011":.00035740719841, "012":-.00024383431941}[tag]) < 1e-11, "单列回归")
    return result


def sensitivity(tag):
    groups = [r for r in load_csv(OLD/"digit_diagnostics.csv", tag) if r["group"].isdigit()]
    check(sorted(r["group"] for r in groups) == list("0123456789"), "十个互斥组")
    main, = [r for r in load_csv(OLD/"summary.csv", tag) if r["role"] == "primary"]
    leaves = load_csv(OLD/"leave_one.csv", tag)
    check(sorted(int(r["omit"]) for r in leaves) == list(range(12)), "013 去一行")
    b = float(main["B"])
    diff = error(np.mean([float(r["B"]) for r in leaves]), b)
    results = {}
    for key, den in (("B6", "n_G"), ("delta_obs", "n_d")):
        weights = np.array([int(r[den]) for r in groups])
        values = np.array([float(r[key]) for r in groups])
        check(weights.sum() == 297 and min(weights) > 1, "数字分母")
        full = float(np.average(values, weights=weights))
        omitted = {}
        for j, group in enumerate(groups):
            w = weights.copy()
            w[j] = 0
            omitted[group["group"]] = float(np.average(values, weights=w))
        results[key] = dict(full=full, zero_weight=omitted,
                            flips=[d for d,x in omitted.items() if x*full < 0])
    error(results["B6"]["full"], b)
    prev = [r for r in load_csv(Path("reports/012/summary.csv"), tag) if r["readout"] == MAIN]
    p = {r["layout"]:float(r["target_var"]) for r in prev}
    error(results["delta_obs"]["full"], p["F"]-p["C"])
    check(results["B6"]["flips"] == [{"011":"8", "012":"1"}[tag]]
          and not results["delta_obs"]["flips"], "临时权重回归")
    return dict(**results, leave_mean_error=diff, single_column_regression_only=regression(tag))


def historical(tag, g_kernel):
    pairs = load_csv(Path("reports/012/supplement")/tag/"repeat_pairs.csv", tag)
    summary = [r for r in load_csv(Path("reports/012/summary.csv"), tag) if r["readout"] == MAIN]
    errors = []
    for mat, l in zip(g_kernel, "CF"):
        i,j = np.triu_indices(12, 1)
        ref = {(int(r["r"]), int(r["s"])):float(r["half_sq_G"]) for r in pairs if r["layout"] == l}
        check(len(ref) == 66, "历史配对数")
        dist = (mat[i,i]+mat[j,j]-2*mat[i,j])/2
        errors.append(error(dist, [ref[p] for p in zip(i,j)]))
        row, = [r for r in summary if r["layout"] == l]
        errors.append(error(dist.mean(), float(row["V"])))
    return dict(pair=max(errors[::2]), V=max(errors[1::2]))


def cached(tag, y, a, b):
    from metrics013 import score
    check(y.shape == (2, 12, 20, 297) and a.shape == b.shape == (20, 297)
          and np.isfinite(y).all(), "固定面板")
    z = y-y.mean(2, keepdims=True)
    v = a-b
    g = (z*v).sum(2)
    projection = error(g, (v*y).sum(2))
    row, = [r for r in load_csv(OLD/"summary.csv", tag) if r["role"] == "primary"]
    b6 = score(g, 6, (y,a,b))[0]["B"]
    b_error = error(b6, float(row["B"]))
    # 仅核对旧全排列参照。以下权重不进入 z 的核或其方差。
    ref, = [r for r in load_csv(Path("reports/012/diagnostics.csv"), tag) if r["scope"] == "z_all"]
    weighted = (z.var(1, ddof=1).sum(1)*(v*v).sum(0)/19).mean(1)
    ref_error = error(weighted, [float(ref["ref_"+s]) for s in "CF"])
    return {"G":g[..., None], "z":z.transpose(0, 1, 3, 2)}, dict(
        projection=projection, B6=b6, B6_error=b_error, permutation_error=ref_error)


def build(out):
    from freeze013 import load
    frozen = manifest()
    out.mkdir(parents=True, exist_ok=False)
    (out/"lock.json").write_bytes(encode(frozen))
    folder = out/"public"
    folder.mkdir()
    tables = dict(repeat_inner=[], summary=[], leave_one=[])
    audit = {}
    for tag, _, y, a, b, *_ in load():
        quantities, stats = cached(tag, y, a, b)
        stats["public_regression"] = sensitivity(tag)
        for name, x in quantities.items():
            k = kernel(x)
            if name == "G":
                stats["history_errors"] = historical(tag, k)
            table = inner_rows(tag, name, k, 297)
            full, leave, errors = estimates(tag, name, k, 297, x)
            stats[name] = dict(kernel_vs_corrected=errors[0], kernel_vs_total=errors[1],
                               corrected_vs_total=errors[2])
            tables["repeat_inner"].extend(table)
            tables["summary"].append(full)
            tables["leave_one"].extend(leave)
        audit[tag] = stats
    check(set(audit) == set(TAGS) and frozen == manifest(), "缓存或记录变化")
    for name, rows in tables.items():
        save_csv(folder/(name+".csv"), rows)
    checks = dict(frozen=frozen, lock_sha256=digest(out/"lock.json"), panels=audit,
                  csv_sha256={p.name:digest(p) for p in folder.glob("*.csv")})
    (folder/"checks.json").write_bytes(encode(checks))
    return folder


def public(folder):
    old_checks()
    info = json.loads((folder/"checks.json").read_bytes())
    check(hashlib.sha256(encode(info["frozen"])).hexdigest() == info["lock_sha256"], "记录摘要")
    for file in ("summary.csv", "leave_one.csv", "repeat_inner.csv"):
        check(digest(folder/file) == info["csv_sha256"][file], file)
    tables = [load_csv(folder/file) for file in ("repeat_inner.csv", "summary.csv", "leave_one.csv")]
    check(list(map(len, tables)) == [576, 4, 48], "表长")
    for tag in TAGS:
        regression_result = sensitivity(tag)
        for key in ("B6", "delta_obs"):
            error(list(regression_result[key]["zero_weight"].values()),
                  [info["panels"][tag]["public_regression"][key]["zero_weight"][str(i)] for i in range(10)])
        for name in ("G", "z"):
            inner, summary, leave = [[r for r in table if r["panel"] == tag and r["X"] == name]
                                     for table in tables]
            k = recover(inner)
            if name == "G":
                historical(tag, k)
            main, omissions, _ = estimates(tag, name, k, 297)
            check(len(summary) == 1 and len(leave) == 12, "汇总或去一")
            for actual, expected in zip(summary+sorted(leave, key=lambda r:int(r["omit"])), [main]+omissions):
                check(set(actual) == set(expected), "字段")
                for key in expected.keys()-{"panel", "X"}:
                    error(float(actual[key]), expected[key])
            print(tag, name, "public PASS", main["Q_WW"], main["noise6_C"], main["noise6_F"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="新建本地目录，从冻结缓存导出")
    args = parser.parse_args()
    public(build(args.out) if args.out else REPORT)
