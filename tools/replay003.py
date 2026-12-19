"""从逐模型的 K 重建分数。用 CPU 复刻固定版 PyTorch CUDA 的标量除法。"""
import numpy as np
from scipy.stats import rankdata

from capture_dattri import check
from diagnose_lds import norm_ranks
from factorial002 import overlap, strata, topk
from swap import mean, sums


def running_mean(v, *, direct=False):
    v = np.asarray(v)
    check(v.dtype == np.float32 and v.shape[0] == 10, "需要十个 float32 输入")
    a = np.zeros_like(v[0])
    for j, x in enumerate(v):
        a *= j
        a += x
        if direct:  # 对照附件中的 NumPy 写法
            a /= j + 1
        else:       # torch CUDA 对 Python 标量先求倒数，转 float32 再乘
            a *= np.float32(1. / (j + 1))
    return a


def replay(k, q, *, direct=False):
    check(k.ndim == 3 and q.shape == (k.shape[2],) and q.dtype == k.dtype,
          "K 与平均 Q 不匹配")
    return (running_mean(k, direct=direct) * q).T


def panels(o, s, bad):
    """原式异常位置与其余位置分别替换，保留实际清洗值。"""
    check(o.shape == s.shape and o.shape[:2] == bad.shape and bad.dtype == bool,
          "异常掩码与贡献不匹配")
    b = bad[:, :, None]
    yield "OO", o
    yield "fix_bad", np.where(b, s, o)
    yield "fix_finite", np.where(b, o, s)
    yield "OS", s
    yield "zero", np.where(b, np.float32(0), s)


def evaluate(score, data):
    check(np.isfinite(score).all(), "分数非有限")
    lists, valid, ties = topk(score, data["train_id"], data["train_label"], data["label"])
    pred = sums(score, data["indices"])
    ranks = rankdata(pred, axis=0, method="average")
    y, p = (norm_ranks(x)[0] for x in (data["truth"], pred))
    rho = np.clip((y * p).sum(axis=0), -1., 1.)
    return dict(lists=lists, valid=valid, ties=ties, ranks=ranks, rho=rho,
                ok=np.isfinite(rho), score=score)


def alignment(x, ref, *, strict=True):
    """集合、次序和子集秩分别检查，常量列也参与有效性核对。"""
    change = np.abs(x["score"].astype(float) - ref["score"])
    both = x["valid"] & ref["valid"]
    ld = x["ok"] & ref["ok"]
    errors = dict(list_status=int((x["valid"] != ref["valid"]).sum()),
                  lds_status=int((x["ok"] != ref["ok"]).sum()),
                  different_sets=int((overlap(x["lists"][both], ref["lists"][both]) < 10).sum()),
                  different_order=int((x["lists"] != ref["lists"]).any(axis=1).sum()),
                  rank_columns=int((x["ranks"] != ref["ranks"]).any(axis=0).sum()))
    lds_diff = float(abs(x["rho"][ld] - ref["rho"][ld]).max(initial=0))
    if strict:
        check(not any(errors.values()) and lds_diff == 0, f"回放未通过 {errors}")
    return dict(elements=change.size, different=int(np.count_nonzero(change)),
                max_abs=float(change.max()), mean_abs=float(change.mean()),
                max_lds_error=lds_diff, **errors)


def compare(run, arm, ref, x, base, r):
    """逐层，所有差值按目标取交集；恢复不计作换图。"""
    for group, mask in strata(r, 10).items():
        v, w = x["valid"] & mask, base["valid"] & mask
        ok, other = x["ok"] & mask, base["ok"] & mask
        use, ld = v & w, ok & other
        # 全部异常只公开覆盖恢复，尤其不能单列唯一恢复目标的 LDS。
        coverage_only = group == "all_models"
        d = None if coverage_only or not use.any() else 10 - overlap(x["lists"][use], base["lists"][use])
        yield dict(run=run, arm=arm, ref=ref, group=group, targets=int(mask.sum()),
                   lists=int(v.sum()), recovered_lists=int((v & ~w).sum()),
                   lost_lists=int((w & ~v).sum()), common_lists=int(use.sum()),
                   ties=None if d is None else int((use & (x["ties"] | base["ties"])).sum()),
                   same=None if d is None else int((d == 0).sum()),
                   changed=None if d is None else int((d > 0).sum()),
                   replacements=None if d is None else int(d.sum()),
                   distance=None if d is None else mean(d),
                   lds_valid=int(ok.sum()), recovered_lds=int((ok & ~other).sum()),
                   lost_lds=int((~ok & other).sum()), common_lds=int(ld.sum()),
                   lds=None if coverage_only else mean(x["rho"][ld]),
                   ref_lds=None if coverage_only else mean(base["rho"][ld]),
                   delta_lds=None if coverage_only else mean(x["rho"][ld] - base["rho"][ld]))
