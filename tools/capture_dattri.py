"""MNIST/MLP LDS capture using the pinned dattri implementation, not a new estimator.

Only exploration columns are exported. Default TRAK uses 512 dimensions,
models_half[:m] and the original benchmark's log odds. See CAPTURE.md.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

COMMIT = "ef50a35e6cdfa358ca104b7655ef15dcb9650afe"
HF_REV = "00fb060433b9106f62f91e1cbb21164d693f8ed5"
SHA = {
    "indices_lds.pt": "c2492e83c043d6acbd3441729a6b973d851a730747c6604576fc9f2dbbe9f2d3",
    "target_values_lds.pt": "dd024da209cf80a396c72dacdb63534e592a60ea3e29445ad1cb3240d2b49b57",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                               indent=2, sort_keys=True) + "\n", encoding="utf-8")


def as_np(x):
    return x.detach().cpu().numpy()


def groups_of(images):
    # Original uint8 pixels. Group identical test images before any split.
    return np.array([hashlib.sha256(img.tobytes()).hexdigest() for img in images])


def split_groups(groups, labels, salt):
    check(groups.shape == labels.shape and groups.ndim == 1, "Bad group shapes")
    seen = {}
    for group, label in zip(groups, labels):
        check(seen.setdefault(group, label) == label, "Duplicate image has conflicting labels")
    keep = set()
    for label in np.unique(labels):
        pool = sorted(set(groups[labels == label]),
                      key=lambda g: hashlib.sha256(f"{salt}|{label}|{g}".encode()).digest())
        check(len(pool) >= 2, "Each class needs at least two distinct groups")
        keep.update(pool[:(3 * len(pool) + 2) // 5])  # closest integer to 60%
    return np.isin(groups, sorted(keep))


def difficulty(logits, labels):
    check(logits.shape == (len(labels), 10) and np.isfinite(logits).all(), "Bad logits")
    rows = np.arange(len(labels))
    other = logits.copy()
    other[rows, labels] = -np.inf
    runner = np.argmax(other, axis=1)
    return logits[rows, labels] - other[rows, runner], runner


def check_panel(indices, truth):
    check(indices.shape == (50, 2500) and indices.dtype.kind in "iu", "Unexpected subset indices")
    check(truth.shape == (50, 500) and truth.dtype.kind == "f", "Unexpected truth panel")
    check(indices.min() >= 0 and indices.max() < 5000, "Out-of-range training row")
    ordered = np.sort(indices, axis=1)
    check((ordered[:, 1:] != ordered[:, :-1]).all(), "Duplicate within subset")
    check(len(np.unique(ordered, axis=0)) == 50, "Repeated subset")


def verify_repo(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    check(git("rev-parse", "HEAD") == COMMIT, f"Checkout dattri {COMMIT}")
    check(not git("status", "--porcelain", "--untracked-files=all", "--", "dattri",
                  "experiments/benchmark_result.py"), "Modified dattri source. Use a clean checkout.")
    sys.path.insert(0, str(repo))
    import dattri
    check(Path(dattri.__file__).resolve().parent == repo / "dattri", "Unexpected dattri import")


def pixel_baseline(train_x, query_x, train_y, query_y):
    def unit(x):
        x = x.reshape(len(x), -1).astype(np.float64)
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        check((lengths>0).all(), "All-zero image. Check pixels before cosine.")
        return x / lengths
    return (unit(train_x) @ unit(query_x).T) * (train_y[:,None] == query_y[None,:])


def audit_gradient(fn, counts):
    # Wrap the *result* of vmap/grad before dattri calls nan_to_num. Do not change it.
    def wrapped(*args, **kwargs):
        grad = fn(*args, **kwargs)
        with torch.no_grad():
            finite = torch.isfinite(grad).all(dim=1)
            zero = (grad == 0).all(dim=1)
            counts.append(as_np(torch.stack((~finite, zero), dim=1)))
        return grad
    return wrapped


def tasks(model, checkpoints, cfg, audit):
    from dattri.algorithm.trak import TRAKAttributor
    from dattri.params.projection import TRAKProjectionParams
    from dattri.task import AttributionTask

    def forward(params, data):
        x, y = data
        return torch.func.functional_call(model, params, x.unsqueeze(0)), y.unsqueeze(0).long()

    def loss_trak(params, data_target_pair):
        logits, y = forward(params, data_target_pair)
        if cfg.stable_logodds:
            # Algebraically equivalent log odds. Does not change ground truth or Q.
            mask = torch.arange(10, device=logits.device)[None, :] == y[:, None]
            others = torch.logsumexp(logits.masked_fill(mask, -torch.inf), dim=1)
            return (logits.gather(1, y[:, None]).flatten() - others).sum()
        logp = -torch.nn.functional.cross_entropy(logits, y)
        return logp - torch.log(1 - torch.exp(logp))

    def probability(params, image_label_pair):
        logits, y = forward(params, image_label_pair)
        return torch.exp(-torch.nn.functional.cross_entropy(logits, y))

    task = AttributionTask(model=model, loss_func=loss_trak, checkpoints=checkpoints)
    params = TRAKProjectionParams(proj_dim=cfg.dim, proj_seed=cfg.proj_seed)
    attr = TRAKAttributor(task=task, correct_probability_func=probability,
                          device=cfg.device, proj_params=params)
    attr.grad_loss_func = audit_gradient(attr.grad_loss_func, audit["train"])
    attr.grad_target_func = audit_gradient(attr.grad_target_func, audit["test"])
    return attr, params.model_dump()


def capture(out, mode, m, cfg, details, train, test, gt, extra, keep):
    from dattri.metric import lds
    from dattri.benchmark.models.mlp import create_mlp_model
    out.mkdir()
    start = time.monotonic()
    model = copy.deepcopy(details["model"]).to(cfg.device).eval()
    if mode == "trained":
        # str for cross-platform support, including WindowsPath in dattri.task
        ckpts = [str(p) for p in details["models_half"][:m]]
        identifiers = [digest(p) for p in ckpts]
    else:
        ckpts = []
        identifiers = [cfg.init_seed + j for j in range(m)]
        for seed in identifiers:
            torch.manual_seed(seed)
            fresh = create_mlp_model("mnist").eval()
            ckpts.append(copy.deepcopy(fresh.state_dict()))
    check(len(ckpts) == m, "Missing reference models")
    torch.manual_seed(cfg.run_seed)
    audit = {"train": [], "test": []}
    attr, params = tasks(model, ckpts, cfg, audit)
    attr.cache(train)
    # 数值稳定性诊断不需要完整基准，只对探索列求梯度、打分。
    if cfg.stable_logodds:
        test = torch.utils.data.DataLoader(test.dataset, batch_size=test.batch_size,
                                           sampler=np.flatnonzero(keep).tolist())
        gt = (gt[0][:, torch.from_numpy(keep)], gt[1])
        keep = np.ones(int(keep.sum()), dtype=bool)
    n = len(keep)
    with torch.no_grad():
        score = attr.attribute(test)
    check(tuple(score.shape) == (5000, n), "Unexpected TRAK score matrix")
    truth, indices = gt
    # Per-target computation is in memory. Never write holdout per-target values.
    official_tensor = lds(score, gt)[0]
    official = as_np(official_tensor)
    check(official.shape == (n,), "Unexpected LDS vector")
    finite = np.isfinite(official)
    grad_train = np.concatenate(audit["train"]).reshape(m, 5000, 2)
    grad_test = np.concatenate(audit["test"]).reshape(m, n, 2)[:, keep, :]
    w = as_np(score)[:, keep]
    path = out / "cache.npz"
    np.savez_compressed(path, score=w, truth=as_np(truth)[:, keep], indices=as_np(indices),
                        official_lds=official[keep], grad_nonfinite_count=grad_test[:, :, 0].sum(0),
                        grad_zero_count=grad_test[:, :, 1].sum(0), **extra)
    scope = "explore_baseline" if cfg.stable_logodds else "full_baseline"
    aggregate = {
        "mode": mode, "m": m, "projection": params, "regularization": float(attr.regularization),
        "reference_sha256_or_init_seeds": identifiers, "stable_logodds": cfg.stable_logodds,
        scope: {"n": n, "valid": int(finite.sum()),
                          "mean": float(official_tensor[torch.isfinite(official_tensor)].mean())
                          if finite.any() else None},
        "train_nonfinite_and_zero_grad_counts_per_model": grad_train.sum(1).tolist(),
        "explore_nonfinite_and_zero_grad_counts_per_model": grad_test.sum(1).tolist(),
        "explore_zero_score_columns": int(np.all(w == 0, axis=0).sum()),
        "explore_nonfinite_score_columns": int((~np.isfinite(w).all(axis=0)).sum()),
        "cache_sha256": digest(path), "elapsed_s": time.monotonic() - start,
    }
    write_json(out / "run.json", aggregate)
    print(out.name, scope, aggregate[scope], flush=True)


def main(cfg):
    global torch
    import torch
    import torchvision
    verify_repo(cfg.repo.resolve())
    from dattri.benchmark.load import load_benchmark

    check(not cfg.out.exists(), "Use a new output directory")
    if cfg.device == "cuda":
        check(torch.cuda.is_available(), "No CUDA device. Use --device cpu for a CPU run.")
    check(len(set(cfg.counts)) == len(cfg.counts), "Repeated model count")
    torch.manual_seed(cfg.run_seed)
    root = cfg.data_root.expanduser().resolve()
    details, panel = load_benchmark(model="mlp", dataset="mnist", metric="lds",
                                    download_path=str(root))
    hashes = {f: digest(root / "benchmark" / "mnist_mlp" / "lds" / f) for f in SHA}
    check(hashes == SHA, "LDS data hash differs from pinned Hugging Face files")
    gt = tuple(x.detach().cpu() for x in panel)
    check_panel(as_np(gt[1]), as_np(gt[0]))
    paths = details["models_half"][:max(cfg.counts)]
    check(len(paths) == max(cfg.counts) and all(Path(p).is_file() for p in paths),
          "Incomplete half checkpoints")
    margin_path = details["models_full"][0]
    check(len({digest(p) for p in [*paths, margin_path]}) == len(paths) + 1,
          "Duplicate checkpoint bytes in selected references")

    def loader(name, n):
        dataset, sampler = details[name + "_dataset"], details[name + "_sampler"]
        ids = np.asarray(list(sampler))
        check(np.array_equal(ids, np.arange(n)), "Unexpected " + name + " sampler")
        images, labels = as_np(dataset.data)[ids], as_np(dataset.targets)[ids]
        dl = torch.utils.data.DataLoader(dataset, batch_size=500, sampler=sampler, shuffle=False)
        # Verify all emitted examples against the expected raw images and transforms.
        pos, batches = 0, []
        for x, y in dl:
            end = pos + len(x)
            ref = (torch.from_numpy(images[pos:end]).float().unsqueeze(1) / 255.0 - 0.1307) / 0.3081
            check(torch.allclose(x, ref, atol=2e-6, rtol=1e-6), name + " image/order mismatch")
            check(np.array_equal(as_np(y), labels[pos:end]), name + " label/order mismatch")
            pos = end
            if name == "test":
                batches.append(x)
        check(pos == n, "Incomplete sampler")
        return dl, ids, labels, groups_of(images), batches

    train, train_id, train_label, tr_groups, _ = loader("train", 5000)
    test, ids, labels, groups, batches = loader("test", 500)
    keep = split_groups(groups, labels, cfg.salt)
    check(not set(groups) & set(tr_groups), "Exact train/test duplicate. Audit before proceeding.")
    with torch.no_grad():
        margin_model = copy.deepcopy(details["model"]).cpu().eval()
        margin_model.load_state_dict(torch.load(margin_path, map_location="cpu", weights_only=True))
        logits = as_np(margin_model(torch.cat(batches)[torch.from_numpy(keep)]))
    margin, runner = difficulty(logits, labels[keep])
    # For identical images with repeated IDs, count a group once for the IQR.
    first = np.unique(groups[keep], return_index=True)[1]
    q1, q3 = np.quantile(margin[first].astype(np.float64), [0.25, 0.75])
    check(q3 > q1, "Zero IQR on exploration targets")
    extra = dict(train_id=train_id, train_label=train_label, target_id=ids[keep],
                 label=labels[keep], group=groups[keep], margin=margin, runner_up=runner,
                 explore=np.ones(int(keep.sum()), dtype=bool))
    protocol = {
        "dattri_commit": COMMIT, "script_sha256": digest(__file__), "python": platform.python_version(),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "scipy": importlib.metadata.version("scipy"), "numpy": np.__version__,
        "device": cfg.device, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if cfg.device == "cuda" else None,
        "counts": cfg.counts, "with_init": cfg.with_init, "run_seed": cfg.run_seed,
        "proj_seed": cfg.proj_seed, "init_seed": cfg.init_seed, "stable_logodds": cfg.stable_logodds,
        "dim": cfg.dim, "salt": cfg.salt, "hf_lds_reference_revision": HF_REV,
        "lds_sha256": hashes, "difficulty_checkpoint_sha256": digest(margin_path),
        "train_range": [0, 5000], "test_range": [0, 500], "batch_size": 500,
        "full_manifest_digest": hashlib.sha256(json.dumps(
            [ids.tolist(), groups.tolist(), labels.tolist(), keep.tolist()]).encode()).hexdigest(),
        "train_group_digest": hashlib.sha256(json.dumps(tr_groups.tolist()).encode()).hexdigest(),
        "explore_groups": len(first), "explore_columns": int(keep.sum()),
        "q1": float(q1), "q3": float(q3), "max_gap": float((q3 - q1) * 0.1),
    }
    cfg.out.mkdir(parents=True, exist_ok=False)
    write_json(cfg.out / "protocol.json", protocol)
    pixel = pixel_baseline(as_np(details["train_dataset"].data)[train_id],
                           as_np(details["test_dataset"].data)[ids[keep]], train_label, labels[keep])
    (cfg.out / "cosine").mkdir()
    np.savez_compressed(cfg.out / "cosine" / "cache.npz", score=pixel, truth=as_np(gt[0])[:,keep],
                        indices=as_np(gt[1]), **extra)
    for m in cfg.counts:
        for mode in (["trained", "init"] if cfg.with_init else ["trained"]):
            if cfg.reuse_one and m == 1 and mode == "trained":
                previous = json.loads((cfg.reuse_one / "protocol.json").read_text(encoding="utf-8"))
                for key in protocol.keys() - {"counts", "with_init", "script_sha256"}:
                    check(previous[key] == protocol[key], f"Incompatible cached protocol: {key}")
                src = cfg.reuse_one / "trained_1"
                record = json.loads((src / "run.json").read_text(encoding="utf-8"))
                check(record["reference_sha256_or_init_seeds"] == [digest(paths[0])]
                      and digest(src / "cache.npz") == record["cache_sha256"], "Cache mismatch")
                dest = cfg.out / "trained_1"
                dest.mkdir()
                shutil.copyfile(src / "cache.npz", dest / "cache.npz")
                record["reused_from_script_sha256"] = previous["script_sha256"]
                write_json(dest / "run.json", record)
                continue
            capture(cfg.out / f"{mode}_{m}", mode, m, cfg, details, train, test, gt, extra, keep)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("~/.dattri"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--counts", nargs="+", type=int, choices=[1, 10, 20, 50], default=[1, 10])
    p.add_argument("--with-init", action="store_true")
    p.add_argument("--reuse-one", type=Path, help="Reuse a verified trained_1 from this capture root")
    p.add_argument("--stable-logodds", action="store_true")
    p.add_argument("--dim", choices=[512, 2048], type=int, default=512)
    p.add_argument("--salt", default="dattri-mnist-A-20261219-v1")
    p.add_argument("--run-seed", type=int, default=0)
    p.add_argument("--proj-seed", type=int, default=0)
    p.add_argument("--init-seed", type=int, default=41000)
    main(p.parse_args())
