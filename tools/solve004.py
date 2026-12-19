"""同一检查点内共享投影。求解用原 float32，谱和残差诊断用 float64。"""
from time import perf_counter

import numpy as np
from scipy.linalg import eigvalsh, solve, svdvals

from capture_dattri import check


def ridge_lambda(d, target):
    """只用训练 Gram 的谱，单调方程二分。"""
    d = np.asarray(d, dtype=np.float64)
    check(d.ndim == 1 and np.isfinite(d).all() and (d >= 0).all()
          and 0 < target < np.count_nonzero(d), "有效自由度不可达")
    lo, hi = 0., d.sum() / target
    for _ in range(64):
        mid = (lo + hi) / 2
        if (d / (d + mid)).sum() > target:
            lo = mid
        else:
            hi = mid
    lam = float((hi + lo) / 2)
    check(lam > 0 and abs((d / (d + lam)).sum() - target) < 1.e-9, "自由度误差")
    return lam


def spectrum(x):
    """从 float32 的 X 本身重建双精度 Gram，以 X 的奇异值定义数值秩。"""
    a = np.asarray(x, dtype=np.float64)
    g = a.T @ a
    d = eigvalsh(g)
    tol = float(max(a.shape) * np.finfo(np.float32).eps) * np.sqrt(max(0., d[-1]))
    audit = int((d > tol**2).sum()) != a.shape[1]
    if audit:
        d = svdvals(a)[::-1] ** 2
    rank = int((d > tol**2).sum())
    rank64 = int((d > d[-1] * (max(a.shape) * np.finfo(float).eps)**2).sum())
    check(rank64 == a.shape[1], "双精度复核仍缺秩，未改变正则化")
    info = dict(rank32=rank, rank64=rank64, tol=float(tol), svd_recheck=audit,
                min_eigen=float(d[0]), max_eigen=float(d[-1]))
    return g, d, info


def slices(x, z, width):
    check(x.ndim == z.ndim == 2 and x.shape[1] == z.shape[1] == width * 4
          and x.dtype == z.dtype and x.shape[0] >= x.shape[1] and width > 0, "投影块维度或类型")
    return [(x[:, i:i+width], z[:, i:i+width]) for i in range(0, width*4, width)]


def now():
    import torch
    torch.cuda.synchronize()
    return perf_counter()


def kernel(x, z, g64, info, lam=0.):
    """不求逆。相对残差相对于由 X64 重算的系统，含 float32 形成 Gram 的误差。"""
    import torch
    reg = float(np.float32(lam))
    start = now()
    g = x.T @ x
    g.diagonal().add_(reg)
    y = torch.linalg.solve(g, x.T)
    k = z @ y
    elapsed = now() - start
    check(torch.isfinite(k).all() and torch.isfinite(y).all(), "求解非有限")
    # 与上述求解计时分离。
    gd = torch.as_tensor(g64, device=x.device)
    gd.diagonal().add_(reg)
    yd, xd = y.double(), x.T.double()
    rel = float(torch.linalg.vector_norm(gd @ yd - xd) / torch.linalg.vector_norm(xd))
    trace = float((xd * yd).sum())
    check(np.isfinite(rel) and np.isfinite(trace), "残差或迹非有限")
    rec = dict(info, lambda64=lam, lambda32=reg, solve_s=elapsed, relative_residual=rel,
               fitted_trace=trace, cpu_check=None)
    # 只触发数值复核，不替换原结果，也不以评估指标选择计算路径。
    if info["svd_recheck"] or rel > 1.e-3:
        rhs = xd.cpu().numpy()
        lhs = gd.cpu().numpy()
        ref = solve(lhs, rhs, assume_a="pos")
        rec["cpu_check"] = dict(
            residual=float(np.linalg.norm(lhs @ ref - rhs) / np.linalg.norm(rhs)),
            max_kernel_abs=float(np.abs(z.cpu().numpy().astype(float) @ ref - k.cpu().numpy()).max()))
    return k, rec


def all_kernels(x, z):
    check(x.shape == (5000, 2048) and z.shape == (299, 2048), "X/Z 维数")
    chunks = slices(x, z, 512)
    begin = now()
    raw = x.cpu().numpy()
    g, d, info = spectrum(raw)
    lam = ridge_lambda(d, 512)
    info["spectrum_s"] = now() - begin
    joint, full = kernel(x, z, g, info)
    ridge, reg = kernel(x, z, g, info, lam)
    reg["df64"] = float((d / (d + lam)).sum())
    reg["df32_lambda"] = float((d / (d + reg["lambda32"])).sum())
    parts, blocks = [], []
    for i, (a, b) in enumerate(chunks):
        begin = now()
        matrix, _, meta = spectrum(raw[:, 512*i:512*(i+1)])
        meta["spectrum_s"] = now() - begin
        value, stats = kernel(a, b, matrix, meta)
        parts.append(value)
        blocks.append(stats)
    start = now()
    split = (parts[0] + parts[1] + parts[2] + parts[3]) / 4
    merge_s = now() - start
    return (dict(Joint=joint, Split=split, Single=parts[0], Ridge=ridge),
            dict(joint=full, ridge=reg, blocks=blocks, merge_s=merge_s))
