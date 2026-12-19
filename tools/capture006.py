"""第 006 轮。仅在 eval 下重建平均核，含原始 Q 为零的训练列。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import attributor, bound, check_q, protocol, source, verify_meta
from capture002 import array_hash
from capture005 import projected, solve_k
from capture_dattri import check, digest, verify_repo, write_json
from freeze006 import FIXED, LOCK, ORDER, verify
from replay003 import alignment, evaluate
from solve004 import now
from summarize_001 import read


def score(k, q):
    check(k.ndim == 2 and q.shape == (k.shape[1],) and k.dtype == q.dtype == np.float32
          and np.isfinite(k).all() and np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1,
          "K 与 Q 维度、精度或范围")
    return (k * q[None, :]).T


def replay(folder, name, binding, lock):
    import torch
    t0 = perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    g, s = name[0], int(name[1:])
    data, refs, train, test = source(g, binding)
    attr = attributor(refs, 2048, s)
    rec = protocol(g, attr, binding)
    verify_meta(rec, g, s, 2048, binding)
    check(not torch.backends.cuda.matmul.allow_tf32, "TF32")
    old = Path("runs/capture005") / name / "cache.npz"
    history = read(Path("reports/005/checks.json"))["history"]["groups"][g]["runs"][str(s)]
    path = Path("runs/capture004") / name / "diagnostics.json"
    check(digest(path) == history["diagnostics_sha256"]
          and digest(old) == lock["inputs"][name]["hashes"]["cache.npz"], "旧诊断或缓存有变")
    prior = read(path)
    check(len(prior) == 10, "模型个数")
    logs, qs = [], []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        avg = 0
        for j, pin in enumerate(prior):
            start = now()
            x, z, q, proj_s, grad_s = projected(attr, train, test, j)
            check(pin["ensemble_id"] == j and x.shape == (5000, 2048) and z.shape == (299, 2048)
                  and array_hash(x.cpu().numpy()) == pin["x_sha256"]
                  and array_hash(z.cpu().numpy()) == pin["z_sha256"], f"{name} {j} 投影漂移")
            t = now()
            gram = x.T @ x
            gram_s = now() - t
            k, y, solve_s = solve_k(x, z, gram, FIXED)
            # 复核正则方程。不求谱，不更换解。
            a = x.double().T @ x.double()
            a.diagonal().add_(float(np.float32(FIXED)))
            rel = float(torch.linalg.norm(a @ y.double() - x.T.double()) / torch.linalg.norm(x.double()))
            check(np.isfinite(rel) and rel <= .001 and torch.isfinite(k).all(), "核或残差异常")
            avg = (avg*j + k) / (j+1)
            qs.append(q)
            logs.append(dict(j=j, projection_s=proj_s, gradient_and_load_s=grad_s, gram_s=gram_s,
                             solve_s=solve_s, elapsed_s=now()-start, residual=rel,
                             x_sha256=pin["x_sha256"], z_sha256=pin["z_sha256"]))
            del k, y, z, x, gram, a
        kbar = avg.cpu().numpy()
        avg = 0
        for j, v in enumerate(qs):
            avg = (avg*j + v) / (j+1)
        q, qbar = torch.stack(qs).cpu().numpy(), avg.cpu().numpy()
    rec.update(check_q(g, q, qbar))
    with np.load(old, allow_pickle=False) as z:
        check(np.array_equal(q, z["q"]) and np.array_equal(qbar, z["qbar"])
              and all(np.array_equal(z[k], data[k]) for k in ("train_id", "target_id")), "Q 或 ID 漂移")
        same = alignment(evaluate(score(kbar, qbar), data), evaluate(z["Fixed-A"], data))
        check(same["different"] == 0, "对角原分不一致")
    file = folder / "cache.npz"
    np.savez_compressed(file, group=g, seed=s, kbar=kbar, qbar=qbar, q=q,
                        target_id=data["target_id"], train_id=data["train_id"])
    rec.update(tf32=False, fixed=FIXED, sha256=digest(file), k_sha256=array_hash(kbar),
               script_sha256=digest(__file__), lock_sha256=digest(LOCK), replay=same,
               peak_MiB=torch.cuda.max_memory_allocated()/2**20, elapsed_s=perf_counter()-t0,
               checkpoints=logs)
    write_json(folder / "run.json", rec)
    print(name, "X/Z 10/10, Q ok", rec["elapsed_s"], rec["peak_MiB"], same, flush=True)


def validate(folder, name, binding):
    rec = read(folder / "run.json")
    verify_meta(rec, name[0], int(name[1:]), 2048, binding)
    check(not rec["tf32"] and rec["fixed"] == FIXED and rec["sha256"] == digest(folder / "cache.npz")
          and rec["script_sha256"] == digest(__file__) and rec["lock_sha256"] == digest(LOCK)
          and rec["replay"]["different"] == 0, "已有核记录有变")
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    lock, binding = verify(), bound()
    verify_repo(Path("vendor/dattri").resolve())
    for name in ORDER[:2] if args.pilot else ORDER:
        folder = args.out / name
        if (folder / "run.json").exists():
            validate(folder, name, binding)
        else:
            replay(folder, name, binding, lock)
