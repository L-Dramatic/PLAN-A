"""按测试目标的真值分组。所有分数换行均沿训练身份轴进行。"""
import numpy as np
from diagnostics012 import class_orders
from metrics013 import check, close, signs


def components(u, v, labels):
    check(u.shape == (2, 12, 20, v.shape[1]) and len(labels) == 20, "单位读出")
    obs = (u*v).sum(2).var(1, ddof=1)
    ref = (v*v).sum(0)*u.var(1, ddof=1).sum(1)/19
    swaps = np.array(list(class_orders(labels)))
    check(swaps.shape == (1024, 20) and np.array_equal(swaps[0], np.arange(20)), "类内配对")
    total = np.zeros_like(obs)
    for chunk in np.split(swaps, 32):
        dots = np.einsum("lrkt,bkt->blrt", u, v[chunk])
        values = dots.var(2, ddof=1)
        if np.array_equal(chunk[0], swaps[0]):
            close(obs, values[0])
        total += values.sum(0)
    return np.stack([obs, ref, total/len(swaps)])


def groups(labels):
    for digit in range(10):
        yield str(digit), labels == digit
    yield "0-1", labels < 2
    yield "2-9", labels >= 2
    yield "all", np.ones(len(labels), bool)


def weighted(rows, key, den):
    return sum(r[key]*r[den] for r in rows if r[den])/sum(r[den] for r in rows)


def digit_rows(bt, mismatch, test, keep, d, parts, original, reference):
    check(len(test) == len(bt) == len(keep) and d.shape[-1] == keep.sum(), "目标真值")
    check(np.isin(test, range(10)).all(), "测试数字")
    close(d.var(1, ddof=1), parts[0])
    omit = np.stack([np.delete(d, r, axis=1).var(1, ddof=1) for r in range(12)])
    rows = []
    for key, subset in groups(test):
        sub = subset[keep]
        ng, nd = int(subset.sum()), int(sub.sum())
        check(1 not in (ng, nd), "分组单例，停止公开")
        row = dict(group=key, n_G=ng, n_d=nd, B6=float(bt[subset].mean()) if ng else "NA",
                   different_rate=float(mismatch[subset].mean()) if ng else "NA")
        for name, z in zip(("obs", "all", "within"), parts):
            row[name+"_C"], row[name+"_F"] = z[:, sub].mean(1).tolist() if nd else ["NA"]*2
            row["delta_"+name] = row[name+"_F"]-row[name+"_C"] if nd else "NA"
        row["within_minus_all"] = row["delta_within"]-row["delta_all"] if nd else "NA"
        row["obs_minus_within"] = row["delta_obs"]-row["delta_within"] if nd else "NA"
        if nd:
            close(row["delta_obs"], row["delta_all"]+row["within_minus_all"]+row["obs_minus_within"])
            gaps = (omit[:, 1, sub]-omit[:, 0, sub]).mean(1)
            row.update(omit_min=float(gaps.min()), omit_max=float(gaps.max()),
                       **{"omit_"+k:v for k,v in signs(gaps).items()})
        else:
            row.update({k:"NA" for k in ("omit_min", "omit_max", "omit_positive", "omit_negative", "omit_tie")})
        if key.isdigit():
            base, = [r for r in original if r["digit"] == key]
            check((ng, nd) == (int(base["n_G"]), int(base["n_d"])), "旧数字分母")
            if nd:
                close([row["obs_C"], row["obs_F"]], [float(base["P_C"]), float(base["P_F"])])
        rows.append(row)
    errors = []
    for name, old in (("obs", "obs"), ("all", "ref"), ("within", "class")):
        for side in "CF":
            k = name+"_"+side
            x = weighted(rows[:10], k, "n_d")
            errors.extend([abs(rows[-1][k]-x), abs(float(reference[old+"_"+side])-x)])
    errors.extend([abs(weighted(rows[:10], k, "n_G")-rows[-1][k]) for k in ("B6", "different_rate")])
    check(max(errors) < 1e-11, "分组加权")
    return rows, max(errors)


def portions(data):
    # 两轮使用相同测试列。比较变化量，不合并训练重复。
    values = []
    for tag in ("011", "012"):
        rows = data[tag]
        digit, total = rows[-3], rows[-1]
        check(digit["group"] == "0-1" and total["group"] == "all", "合组")
        values.append((digit["delta_obs"]*digit["n_d"]/total["n_d"], total["delta_obs"]))
    a, b = np.array(values)
    def share(x):
        return float(x[0]/x[1]) if abs(x[1]) > 1e-12 else None
    return dict(net012=share(b), change=share(b-a))
