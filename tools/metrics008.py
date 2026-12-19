"""第 008 轮。在单独一个评价面板内计算样本协方差和整行删一 LDS。"""
import numpy as np

from capture_dattri import check
from diagnose_lds import norm_ranks
from freeze008 import half
from swap import sums
from weights007 import describe


def support(z, w, y, pairs):
    z, w, y = (np.asarray(a, float) for a in (z, w, y))
    p = np.asarray(pairs)
    check(z.ndim == w.ndim == 2 and z.shape[1] == w.shape[1] > 0 and len(z) >= 3
          and y.shape == (len(z), len(w)) and np.isin(z, [0, 1]).all()
          and (z.sum(1)*2 == z.shape[1]).all() and np.isfinite(w).all() and np.isfinite(y).all()
          and p.ndim == 2 and p.shape[1] == 2 and len(p) and p.dtype.kind in 'iu'
          and p.min() >= 0 and p.max() < len(w) and np.unique(p).size == p.size, "配对或面板")
    i, j = p.T
    c = z @ (w[i]-w[j]).T
    t = y[:, i]-y[:, j]
    prod = (c-c.mean(0))*(t-t.mean(0))
    m, total = len(z), prod.sum(0)
    return np.vstack([2*total/(m-1), 2*(total - m/(m-1)*prod)/(m-2)])


def ranked(pred, y):
    # 每次重新计算并列平均秩，第一层为全样本，其后为逐行同步删除。
    all_rows = np.arange(len(y))
    result = []
    for omit in range(-1, len(y)):
        keep = all_rows != omit
        y_rank = norm_ranks(y[keep])[0]
        x_rank = norm_ranks(pred[keep])[0]
        result.append(np.clip((x_rank*y_rank[:, None, :]).sum(0), -1, 1))
    return np.stack(result)


def masks(rho, p):
    valid = np.isfinite(rho).all(axis=1)
    ends = np.zeros(valid.shape[1], bool)
    ends[p] = True
    both = valid[:, p].all(2)
    complete = np.zeros_like(valid)
    complete[:, p] = both[:, :, None]
    return dict(all=valid, endpoints=valid & ends, complete=complete), both


def jk(values):
    full, vals = float(values[0]), np.asarray(values[1:], float)
    m = len(vals)
    check(np.isfinite(values).all() and m >= 3, "删一值")
    return dict(full=full, minimum=float(vals.min()), maximum=float(vals.max()),
                flips=int((vals*full < 0).sum()), zero=int((vals == 0).sum()),
                se=float(np.sqrt((m-1)/m * ((vals-vals.mean())**2).sum())))


def stats(panel, name, values, masks):
    return dict(panel=panel, statistic=name, rows=len(values)-1, n=int(masks[0].sum()),
                n_min=int(masks[1:].sum(1).min()), n_max=int(masks[1:].sum(1).max()),
                changed=int((masks[1:] != masks[0]).any(1).sum()), **jk(values))


def signed(v):
    return dict(describe(v), positive=int((v > 0).sum()), negative=int((v < 0).sum()),
                zero=int((v == 0).sum()))


def split():
    # 先按各法的实际运行数平均。细分时始终与相同组的 Out 比较。
    for g in ("AB", "A", "B"):
        for rep in (-1, 0, 1):
            a = [n for n in range(8) if "AB"[n//4] in g]
            b = [n+8*(r+1) for r in (0, 1) if rep in (-1, r) for n in a]
            yield g, rep, a, b


def contrasts(a, b):
    return dict(Out=float(a), D10=float(b), delta=float(b-a))


def analyze(name, x, indices, y):
    p, y = x["pairs"], np.asarray(y, float)
    z = half(indices, len(x["train_label"]))
    so, sd, diff = [support(z, x[k], y, p) for k in ("Out", "D10", "delta")]
    err = float(abs(sd-so-diff).max())
    check(err < 1e-12, "差权重与分算不符")
    # 同类均匀、整对交换、两法相同，覆盖全样本和每次删一。
    uniform = (x["train_label"][None, :] == x["label"][:, None]).astype(float)
    uniform *= 10/uniform.sum(1, keepdims=True)
    check(not support(z, uniform, y, p).any() and not support(z, x["Out"]-x["Out"], y, p).any(),
          "同类均匀或两法相同")
    for k, v in (("Out", so), ("D10", sd)):
        swap = x[k].copy()
        swap[p] = swap[p[:, ::-1]]
        check(np.array_equal(support(z, swap, y, p), -v), "整体互换")
    rows, jack, raw = [], [], dict(S_Out=so, S_D10=sd, delta_S=diff)
    summaries = {}
    labels = x["label"][p[:, 0]]
    for k, v in raw.items():
        jack.append(stats(name, k, v.mean(1), np.ones_like(v, bool)))
        summaries[k] = signed(v[0])
    for c in [-1, *np.unique(labels)]:
        for scope, keep in ([("all", labels >= 0)] if c < 0 else
                            [("class", labels == c), ("omit", labels != c)]):
            rows.append(dict(panel=name, metric="S", scope=scope, digit=int(c), group="AB", repeat=-1,
                             n=int(keep.sum()), **contrasts(so[0, keep].mean(), sd[0, keep].mean()),
                             median=float(np.median(diff[0, keep])), positive=int((diff[0, keep] > 0).sum()),
                             negative=int((diff[0, keep] < 0).sum()), zero=int((diff[0, keep] == 0).sum())))
    # 逐运行按入选 ID 求 C，交叉核查 W。LDS 则从完整分数求和。
    counts = np.stack([z[:, ls].sum(-1) for ls in x["lists"]])
    for w, runs in (("Out", counts[:8]), ("D10", counts[8:])):
        check(np.array_equal(z @ x[w].T, runs.mean(0)), "入选权重")
    marginal = 4*((counts-counts.mean(1, keepdims=True))*(y-y.mean(0))).sum(1)/(len(z)-1)
    raw.update(marginal=marginal)
    for g, r, a, b in split():
        rows.append(dict(panel=name, metric="4Cov", scope="all", digit=-1, group=g, repeat=r,
                         n=y.shape[1], **contrasts(marginal[a].mean(), marginal[b].mean())))
    pred = np.stack([sums(score, indices) for score in x["scores"]], axis=1)
    rho = ranked(pred, y)
    if name == "old":
        np.testing.assert_allclose(rho[0], x["rho"], rtol=0, atol=1e-13, equal_nan=True)
    scopes, both = masks(rho, p)
    raw.update(rho=rho, complete=both)
    check(both.all(0).any(), "无共同完整配对")
    for key, valid in scopes.items():
        for suffix, keep in (("", valid), ("_fixed", np.broadcast_to(valid.all(0), valid.shape))):
            totals = np.where(keep[:, None, :], rho, 0).sum(2)/keep.sum(1)[:, None]
            a, b = totals[:, :8].mean(1), totals[:, 8:].mean(1)
            jack.append(stats(name, "delta_LDS_"+key+suffix, b-a, keep))
            if not suffix:
                rows.append(dict(panel=name, metric="LDS", scope=key, digit=-1, group="AB",
                                 repeat=-1, n=int(keep[0].sum()), **contrasts(a[0], b[0])))
                summaries["LDS_"+key] = dict(contrasts(a[0], b[0]), n=int(keep[0].sum()),
                                             run_means=totals[0].tolist())
    rows.append(dict(panel=name, metric="S", scope="complete", digit=-1, group="AB", repeat=-1,
                     n=int(both[0].sum()), **contrasts(so[0, both[0]].mean(), sd[0, both[0]].mean())))
    summaries.update(complete=rows[-1], constants=int((np.ptp(y, axis=0) == 0).sum()),
                     uniform_zero=True, swapped_negative=True, same_zero=True, max_delta_error=err,
                     jackknife={r["statistic"]: r for r in jack})
    return rows, jack, summaries, raw


def decide(old, new):
    j = new["jackknife"]
    ld, ds = j["delta_LDS_all"], j["delta_S"]
    stable = ld["full"] > 2*ld["se"] and ld["minimum"] > 0
    negative = -ds["full"] > 2*ds["se"] and ds["maximum"] < 0
    positive = ds["full"] > 2*ds["se"] and ds["minimum"] > 0
    direction = new["LDS_complete"]["delta"] > 0 and new["complete"]["delta"] < 0
    if not stable:
        status = "LDS 选择不稳"
    elif max(new["S_Out"]["mean"], new["S_D10"]["mean"]) <= 0:
        status = "两法均未显示原配优势"
    elif negative and new["S_Out"]["mean"] > 0 and direction and old["delta_S"]["mean"] < 0:
        status = "存在值得直接删除验证的反向信号"
    elif positive:
        status = "支持一致"
    else:
        status = "分辨率不足或不一致"
    return dict(status=status, lds_stable=stable, negative_stable=negative,
                positive_stable=positive, complete_reverse=direction)


if __name__ == "__main__":
    from freeze008 import load, write, Path
    from time import perf_counter
    start = perf_counter()
    data, _ = load()
    _, _, report, _ = analyze("old", data, data["indices"], data["truth"])
    dest = Path("runs/old008")
    dest.mkdir(exist_ok=False)
    write(dest/"old.json", report)
    print(report["delta_S"], report["jackknife"]["delta_LDS_all"], perf_counter()-start)
