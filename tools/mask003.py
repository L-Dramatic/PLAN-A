"""第 003 轮。固定训练侧，逐目标穷举与实际异常等量的测试贡献屏蔽。"""
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from capture002 import array_hash
from diagnose_lds import check, norm_ranks
from factorial002 import overlap, topk
from swap import mean, sums, write_rows


def mask_panel(kernel, q_bar, bad):
    """第 0 行保留全部贡献，其后每个 r 元组合恰好一次，含实际位置。"""
    v, q, bad = map(np.asarray, (kernel, q_bar, bad))
    check(v.ndim == 2 and v.shape[0] == 10 and v.dtype in (np.float32, np.float64),
          "每个目标需要十行稳定版核贡献")
    m, n = v.shape
    check(q.shape == (n,) and q.dtype == v.dtype and bad.shape == (m,) and bad.dtype.kind == "b",
          "Q 或异常掩码未对齐")
    r = int(bad.sum())
    check(np.isfinite(v).all() and np.isfinite(q).all() and 0 < r < m,
          "仅对部分异常、稳定版输入有限的目标枚举")
    choices = np.array(list(combinations(range(m), r)))
    drop = np.zeros((comb(m, r) + 1, m), dtype=bool)
    drop[np.arange(1, len(drop))[:, None], choices] = True
    actual, = np.flatnonzero((drop == bad).all(axis=1))
    out = np.zeros((len(drop), n), dtype=v.dtype)
    for j in range(m):
        out *= j
        out += np.where(drop[:, j, None], v.dtype.type(0), v[j])
        # 本机 PyTorch CUDA 对 Python 整数除法采用工作精度的倒数相乘。
        # NumPy 的逐元素直接除法舍入路径不同，须逐列与实际 OS 及置零回放核对。
        out *= v.dtype.type(1.0 / (j + 1))
    out *= q
    if not np.isfinite(out).all():
        raise FloatingPointError("屏蔽回放出现非有限输出")
    return out, int(actual), drop


def evaluate(score, train_id, train_label, label, indices, truth):
    """同类名单和面板预测各自判定有效性。第一列始终是完整 OS。"""
    ids, valid, ties = topk(score, train_id, train_label, np.full(score.shape[1], label))
    distance = np.full(len(valid), np.nan)
    if valid[0]:
        distance[valid] = 10 - overlap(ids[valid], np.broadcast_to(ids[0], (valid.sum(), 10)))
    list_errors = np.full(len(valid), "", dtype=object)
    if not valid.all():
        selected = score[train_label == label]
        for i in np.flatnonzero(~valid):
            list_errors[i] = ("insufficient" if len(selected) < 10 else
                              "nonfinite" if not np.isfinite(selected[:, i]).all() else "constant")

    # 复用原 50 个子集，每个组合都用 float64 累加，真值和预测分别取平均秩。
    pred = sums(score, indices)
    p, vp = norm_ranks(pred)
    y, vy = norm_ranks(truth[:, None])
    rho = np.clip((y * p).sum(axis=0), -1., 1.)
    lds_errors = np.full(len(valid), "", dtype=object)
    lds_errors[~vp] = "constant_sum"
    lds_errors[~np.isfinite(pred).all(axis=0)] = "nonfinite_sum"
    lds_errors[~np.isfinite(score).all(axis=0)] = "nonfinite_score"
    if not vy[0]:
        lds_errors[:] = "constant_truth" if np.isfinite(truth).all() else "nonfinite_truth"
    rho[lds_errors != ""] = np.nan
    return distance, rho, ties, list_errors, lds_errors


def summarize(name, cases):
    """每个有效目标权重为一，组合数只作覆盖检查。任何组合并列时整目标退出敏感性分析。"""
    rows = []
    for r in ("all", *range(1, 10)):
        group = [c for c in cases if r == "all" or c["r"] == r]
        for metric in ("top10", "lds_loss"):
            valid = [c for c in group if c[metric + "_actual"] is not None]
            untied = [c for c in valid if c["ties"] == 0]
            for scope, subset in (("all", valid), ("untied", untied)):
                actual = np.array([c[metric + "_actual"] for c in subset])
                equal = np.array([c[metric + "_equal"] for c in subset])
                delta = actual - equal
                n = len(delta)
                loo = (delta.sum() - delta) / (n - 1) if n >= 2 else None
                # 名单差是整数和有理均值之差。LDS 计数忽略舍入尾差，统计量使用原值。
                eps = 0 if metric == "top10" else 1.e-12
                rows.append(dict(
                    run=name, r=r, metric=metric, scope=scope, targets=len(group),
                    combinations=sum(c["combinations"] for c in group),
                    n=n, invalid=len(group) - len(valid), tied_targets=len(valid) - len(untied),
                    actual=mean(actual), equal=mean(equal), delta=mean(delta),
                    median=float(np.median(delta)) if n else None,
                    positive=int((delta > eps).sum()), zero=int((abs(delta) <= eps).sum()),
                    negative=int((delta < -eps).sum()),
                    loo_min=float(loo.min()) if n >= 2 else None,
                    loo_max=float(loo.max()) if n >= 2 else None,
                    min_delta=float(delta.min()) if n else None,
                    max_delta=float(delta.max()) if n else None))
    return rows


def validate_inputs(kernel, q_bar, bad, data):
    """先核对 002 冻结的探索 ID、训练行顺序、标签、真值和子集。"""
    published = json.loads(Path("reports/002/checks.json").read_text(encoding="utf8"))
    expected = published["capture"]["protocol"]["inputs"]
    for key in ("target_id", "train_id", "train_label", "label", "indices", "truth"):
        check(array_hash(data[key]) == expected[key], f"002 输入或顺序改变 {key}")
    check(data["target_id"].shape == (299,) and data["train_id"].shape == (5000,)
          and data["indices"].shape == (50, 2500) and data["truth"].shape == (50, 299)
          and kernel.shape == (10, 299, 5000) and bad.shape == (10, 299) and bad.dtype.kind == "b"
          and q_bar.shape == (5000,) and data["score"].shape == data["zero"].shape == (5000, 299),
          "枚举只允许锁定的 299 个探索目标和原面板")


def analyze(name, kernel, q_bar, bad, data, out):
    """返回公开主表与检查摘要。含目标 ID 的两张明细表仅写在本地。"""
    validate_inputs(kernel, q_bar, bad, data)
    counts = bad.sum(axis=0)
    cases, panels = [], []
    errors = Counter()
    for t in np.flatnonzero((counts > 0) & (counts < 10)):
        scores, actual, drop = mask_panel(kernel[:, t], q_bar, bad[:, t])
        check(np.array_equal(scores[0], data["score"][:, t]), "完整 OS 枚举回放不符")
        check(np.array_equal(scores[actual], data["zero"][:, t]), "实际位置置零回放不符")
        distance, rho, ties, le, re = evaluate(
            scores.T, data["train_id"], data["train_label"], data["label"][t],
            data["indices"], data["truth"][:, t])
        # 仅作贡献大小的描述。各检查点都乘同一份平均 Q，未除共同常数 10。
        norms = np.linalg.norm(kernel[:, t].astype(np.float64) * q_bar, axis=1)
        case = dict(target_id=int(data["target_id"][t]), r=int(counts[t]),
                    combinations=len(drop)-1, ties=int(ties.sum()), actual_index=actual,
                    norm_bad=mean(norms[bad[:, t]]), norm_good=mean(norms[~bad[:, t]]))
        for key, values, reasons in (("top10", distance, le), ("lds_loss", rho[0]-rho, re)):
            ok = np.isfinite(values).all()
            check(ok == bool((reasons == "").all()), "未记录的无效原因")
            case[key + "_actual"] = float(values[actual]) if ok else None
            case[key + "_equal"] = float(values[1:].mean()) if ok else None
            case[key + "_delta"] = float(values[actual] - values[1:].mean()) if ok else None
            for i in np.flatnonzero(reasons != ""):
                source = "combination" if i else "reference"
                errors[f"{key}_{source}_{reasons[i]}"] += 1
        cases.append(case)
        for i, mask in enumerate(drop):
            panels.append(dict(target_id=case["target_id"], index=i, actual=int(i == actual),
                               dropped=" ".join(map(str, np.flatnonzero(mask))), tied=int(ties[i]),
                               distance=distance[i], lds=rho[i], list_error=le[i], lds_error=re[i]))
    if cases:
        write_rows(out / f"mask_{name}.csv", cases)
        write_rows(out / f"panel_{name}.csv", panels)
    audit = dict(
        targets_by_r=np.bincount(counts, minlength=11).tolist(), partial=len(cases),
        combinations=len(panels)-len(cases), exact_os_and_actual_targets=len(cases),
        invalid_reasons_by_row=dict(errors), boundary_ties=sum(c["ties"] for c in cases),
        tied_targets=sum(c["ties"] > 0 for c in cases), lds_sign_tolerance=1.e-12,
        norm_bad=mean([c["norm_bad"] for c in cases]), norm_good=mean([c["norm_good"] for c in cases]),
        norm_bad_smaller_targets=sum(c["norm_bad"] < c["norm_good"] for c in cases))
    return summarize(name, cases), audit
