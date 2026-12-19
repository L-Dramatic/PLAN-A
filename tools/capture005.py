"""第 005 轮。一组投影只生成一次，先跑无谱 Fixed-A，再作 SI 校准和独立复核。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from basis004 import SEEDS, attributor, bound, check_q, protocol, source, verify_meta
from capture002 import array_hash
from capture_dattri import check, digest, verify_repo, write_json
from freeze005 import verify_lock
from replay003 import alignment, evaluate
from si005 import select
from solve004 import now
from summarize_001 import read

NEW = ("Fixed-A", "SI", "SI-fine")
RUNS = tuple(f"{g}{s}" for g in "AB" for s in SEEDS)


def projected(attr, train, test, j):
    import torch
    from dattri.func.projection import random_project
    from dattri.func.utils import _unflatten_params
    from dattri.params.projection import RandomProjectionParams
    start = now()
    params, _ = attr.task.get_param(ckpt_idx=j)
    model = attr.task.get_model()
    check(not model.training and attr.task.current_checkpoint_idx == j, "模型次序或模式")
    full = _unflatten_params(params, model)
    projector = None
    projection_s = 0.
    pieces, qs = [], []
    for loader, grad, n in ((train, attr.grad_loss_func, 500), (test, attr.grad_target_func, 299)):
        for batch in loader:
            batch = tuple(v.to("cuda") for v in batch)
            check(batch[0].shape == (n, 1, 28, 28) and batch[0].dtype == torch.float32, "批形状")
            v = grad(params, batch)
            check(torch.isfinite(v).all(), "SS 非有限梯度")
            v = torch.nan_to_num(v)
            v /= attr.norm_scaler
            t = now()
            if projector is None:
                config = RandomProjectionParams(feature_batch_size=n, device="cuda",
                                                **attr.proj_params.model_dump())
                projector = random_project(v, proj_params=config)
            p = projector(v, ensemble_id=j)
            projection_s += now() - t
            check(p.shape == (n, 2048) and p.dtype == torch.float32, "投影")
            pieces.append(p)
            if loader is train:
                qs.append(1 - attr.correct_probability_func(full, batch).flatten())
    check(len(pieces) == 11 and len(qs) == 10, "训练或测试批次")
    x, z, q = torch.cat(pieces[:-1]), pieces[-1], torch.cat(qs)
    return x, z, q, projection_s, now() - start - projection_s


def solve_k(x, z, gram, lam):
    import torch
    start = now()
    a = gram.clone()
    a.diagonal().add_(float(np.float32(lam)))
    y = torch.linalg.solve(a, x.T)
    k = z @ y
    return k, y, now() - start


def validate(y, k, x, z, g64, lam):
    import torch
    check(torch.isfinite(k).all() and torch.isfinite(y).all(), "解非有限")
    a = torch.as_tensor(g64, device=x.device)
    a.diagonal().add_(float(np.float32(lam)))
    xd = x.T.double()
    residual = float(torch.linalg.vector_norm(a @ y.double() - xd) / torch.linalg.vector_norm(xd))
    rec = dict(relative_residual=residual, cpu_check=None)
    if not np.isfinite(residual) or residual > .001:
        mat, rhs = a.cpu().numpy(), xd.cpu().numpy()
        ref = np.linalg.solve(mat, rhs)
        rec["cpu_check"] = dict(residual=float(np.linalg.norm(mat @ ref - rhs) / np.linalg.norm(rhs)),
                                max_K_abs=float(abs(z.cpu().numpy().astype(float) @ ref
                                                    - k.cpu().numpy()).max()))
    return rec


def chosen(rows):
    values = {(r["method"], r["calibration_fold"]): r["lambda_value"] for r in rows if r["selected"]}
    check(len(values) == 4 and len(rows) == 88 and sum(r["selected"] for r in rows) == 4, "SI 选择")
    return values


def assemble(method, selected, fold, kernels):
    """按评估目标原序拼行，所用 λ 来自另一折。可用 Tensor 或 NumPy。"""
    result = kernels[selected[method, 1]].clone() if hasattr(kernels[selected[method, 1]], "clone") \
        else kernels[selected[method, 1]].copy()
    idx = fold == 1
    result[idx] = kernels[selected[method, 0]][idx]
    return result


def checkpoint(attr, loaders, j, expected, fixed, fold, replay):
    import torch
    begin = now()
    x, z, q, proj_s, grad_s = projected(attr, *loaders, j)
    x_np, z_np = x.cpu().numpy(), z.cpu().numpy()
    check(x.shape == (5000, 2048) and z.shape == (299, 2048)
          and expected["ensemble_id"] == j and array_hash(x_np) == expected["x_sha256"]
          and array_hash(z_np) == expected["z_sha256"], f"检查点 {j} 的 X 或 Z 漂移")
    # Fixed-A 所需计算在形成任何双精度矩阵或选择 SI 之前完成。
    start = now()
    gram = x.T @ x
    gram_s = now() - start
    first, y, fixed_s = solve_k(x, z, gram, fixed)
    start = now()
    raw = x_np.astype(np.float64)
    g64 = raw.T @ raw
    d, vec = eigh(g64, driver="evd")
    tol = max(raw.shape) * float(np.finfo(np.float32).eps)
    rank = int(np.count_nonzero(d > d[-1] * tol**2))
    check(rank == 2048 and d[0] > 0, "双精度谱检查不通过")
    u = z_np.astype(np.float64) @ vec
    check(np.array_equal(u.any(1), z_np.any(1)), "零投影状态改变")
    rows = select(d, u, fold)
    selected = chosen(rows)
    select_s = now() - start
    # 校准只接收 d、zV 和折标。两个网格均已冻结，随后才按 λ 求解。
    solvers = [dict(lam=fixed, owner="Fixed-A", solve_s=fixed_s,
                    **validate(y, first, x, z, g64, fixed))]
    kernels = {fixed: first}
    old = {"Joint": 0., "DF512": expected["ridge"]["lambda64"]}
    df = float((d / (d + old["DF512"])).sum())
    check(abs(df - 512) < 1.e-8, "004 DF512 标定不符")
    for method in ("SI", "SI-fine", *old):
        if method in old and not replay:
            continue
        values = [old[method]] if method in old else [selected[method, f] for f in (0, 1)]
        for lam in values:
            if lam not in kernels:
                k, y, elapsed = solve_k(x, z, gram, lam)
                kernels[lam] = k
                solvers.append(dict(lam=lam, owner=method, solve_s=elapsed,
                                    **validate(y, k, x, z, g64, lam)))
    start = now()
    fold_tensor = torch.as_tensor(fold, device="cuda")
    result = {"Fixed-A": first}
    for method in ("SI", "SI-fine"):
        result[method] = assemble(method, selected, fold_tensor, kernels)
    if replay:
        result.update({method: kernels[lam] for method, lam in old.items()})
    scatter_s = now() - start
    elapsed = now() - begin
    audit_s = elapsed - (grad_s + proj_s + gram_s + select_s + scatter_s
                         + sum(item["solve_s"] for item in solvers))
    info = dict(ensemble_id=j, projection_s=proj_s, gradient_and_load_s=grad_s,
                gram_s=gram_s, selection_s=select_s, scatter_s=scatter_s,
                verification_s=audit_s, solvers=solvers, rank=rank,
                min_eigen=float(d.min()), df512=df, fixed_df=float((d/(d+fixed)).sum()),
                x_sha256=expected["x_sha256"], z_sha256=expected["z_sha256"])
    return result, q, rows, info


def capture(folder, name, binding, frozen):
    import torch
    start = perf_counter()
    group, seed = name[0], int(name[1:])
    folder.mkdir(parents=True, exist_ok=False)
    data, refs, train, test = source(group, binding)
    fold, lock = verify_lock(frozen, data)
    fixed = lock["fixed"]["lambda64"]
    attr = attributor(refs, 2048, seed)
    rec = protocol(group, attr, binding)
    verify_meta(rec, group, seed, 2048, binding)
    check(not torch.backends.cuda.matmul.allow_tf32, "TF32")
    old = Path("runs/capture004") / name
    pin = read(Path("reports/004/checks.json"))["groups"][group]["runs"][str(seed)]
    check(digest(old / "diagnostics.json") == pin["diagnostics_sha256"]
          and digest(old / "cache.npz") == pin["cache_sha256"], "004 诊断或缓存")
    expected = read(old / "diagnostics.json")
    records, selection, means, qs = [], [], {}, []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for j in range(10):
            result, q, rows, info = checkpoint(attr, (train, test), j, expected[j], fixed, fold, seed == 101)
            t = now()
            for m, v in result.items():
                means[m] = (means.get(m, 0) * j + v) / (j+1)
            del result, v
            qs.append(q)
            info["aggregate_s"] = now() - t
            records.append(info)
            selection.extend(dict(ensemble_id=j, **row) for row in rows)
            print(name, j, "X/Z ok", flush=True)
        q = torch.stack(qs)
        avg = 0
        for j, v in enumerate(q):
            avg = (avg*j + v) / (j+1)
        scores = {k: (a * avg).T.cpu().numpy() for k, a in means.items()}
    q, avg = q.cpu().numpy(), avg.cpu().numpy()
    rec.update(check_q(group, q, avg))
    check(rec["q_sha256"] == pin["q_sha256"] and rec["qbar_sha256"] == pin["qbar_sha256"],
          "Q 与 004 不同")
    compared = {}
    if seed == 101:
        with np.load(old / "cache.npz") as z:
            for method, key in (("Joint", "Joint"), ("DF512", "Ridge")):
                compared[method] = alignment(evaluate(scores[method], data), evaluate(z[key], data))
                check(compared[method]["different"] == 0, "回放分数漂移")
    check(all(np.isfinite(v).all() for v in scores.values()), "非有限分数")
    np.savez_compressed(folder / "cache.npz", group=group, seed=seed, q=q, qbar=avg,
                        train_id=data["train_id"], target_id=data["target_id"], fold=fold, **scores)
    write_json(folder / "selection.json", selection)
    write_json(folder / "diagnostics.json", records)
    files = ["cache.npz", "diagnostics.json", "selection.json"]
    rec.update(hashes={k: digest(folder / k) for k in files}, replay=compared, tf32=False,
               peak_MiB=torch.cuda.max_memory_allocated()/2**20, elapsed_s=perf_counter()-start,
               script_sha256=digest(__file__), si_sha256=digest("tools/si005.py"),
               lock_sha256=digest(frozen / "lock.json"))
    write_json(folder / "run.json", rec)
    print(name, rec["elapsed_s"], rec["peak_MiB"], compared, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, default=Path("runs/frozen005"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    cfg = p.parse_args()
    verify_repo(Path("vendor/dattri").resolve())
    binding = bound()
    for name in (RUNS[:1] if cfg.pilot else RUNS):
        folder = cfg.out / name
        if (folder / "run.json").exists():
            rec = read(folder / "run.json")
            verify_meta(rec, name[0], int(name[1:]), 2048, binding)
            check(all(digest(folder / k) == h for k, h in rec["hashes"].items())
                  and digest(__file__) == rec["script_sha256"]
                  and digest("tools/si005.py") == rec["si_sha256"]
                  and digest(cfg.frozen / "lock.json") == rec["lock_sha256"], "已有采集发生变化")
        else:
            capture(folder, name, binding, cfg.frozen)


if __name__ == "__main__":
    main()
