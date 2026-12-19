"""第 002 轮。只在首轮已锁定的探索 ID 上计算梯度和隐藏表示。"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import struct
import time
from pathlib import Path

import numpy as np

from capture_dattri import COMMIT, check, digest, groups_of, verify_repo, write_json

ARMS = ("OO", "repeat", "SO", "OS", "SS")
FIELDS = "truth indices train_id train_label target_id label group margin runner_up explore".split()


def switches(arm):
    check(arm in ARMS, "Unknown arm")
    code = "OO" if arm == "repeat" else arm
    return code[0] == "S", code[1] == "S"


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read_idx(path, ids, header, shape):
    # 直接按冻结 ID 读取 IDX，绝不让其余测试目标进入 dataset 或模型。
    with path.open("rb") as f:
        check(struct.unpack(">" + "I" * len(header), f.read(4 * len(header))) == header,
              "Unexpected IDX header")
    return np.memmap(path, dtype="u1", mode="r", offset=4 * len(header),
                     shape=(header[1], *shape))[ids].copy()


def inputs(data, old):
    import torch

    public = json.loads(Path("reports/001/checks.json").read_text(encoding="utf8"))
    proto = public["protocol"]
    expected = public["runs"]["trained_10"]
    path = old / "trained_10/cache.npz"
    check(digest(path) == expected["cache_sha256"], "001 training cache differs from public record")
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in FIELDS}
    check(np.array_equal(d["train_id"], np.arange(5000)), "training row order")
    ids = d["target_id"]
    check(ids.shape == (299,) and (np.diff(ids) > 0).all() and ids[0] >= 0 and ids[-1] < 500
          and d["explore"].all() and d["truth"].shape == (50, 299), "exploration IDs")
    base = data / "benchmark/mnist_mlp/models_half"
    refs = [base / str(i) / "model_weights_0.pt" for i in range(10)]
    hashes = [digest(p) for p in refs]
    check(hashes == expected["reference_sha256_or_init_seeds"], "weight order or bytes")
    raw = data / "dataset/MNIST/raw"

    def loader(training):
        prefix, n, selected, key = (("train", 60000, d["train_id"], "train_label") if training
                                    else ("t10k", 10000, ids, "label"))
        images = read_idx(raw / (prefix + "-images-idx3-ubyte"), selected,
                          (2051, n, 28, 28), (28, 28))
        labels = read_idx(raw / (prefix + "-labels-idx1-ubyte"), selected, (2049, n), ())
        check(np.array_equal(labels, d[key]), "label order")
        groups = groups_of(images)
        if training:
            check(hashlib.sha256(json.dumps(groups.tolist()).encode()).hexdigest() ==
                  proto["train_group_digest"], "training pixels")
        else:
            check(np.array_equal(groups, d["group"]), "exploration pixels")
        x = torch.from_numpy(images).float().unsqueeze(1).div_(255).sub_(0.1307).div_(0.3081)
        dataset = torch.utils.data.TensorDataset(x, torch.from_numpy(labels).long())
        return torch.utils.data.DataLoader(dataset, batch_size=500 if training else 299,
                                           shuffle=False)
    return d, refs, loader(True), loader(False)


def log_odds(logits, y, stable):
    import torch
    if stable:
        mask = torch.arange(10, device=logits.device)[None, :] == y[:, None]
        others = torch.logsumexp(logits.masked_fill(mask, -torch.inf), dim=1)
        return (logits.gather(1, y[:, None]).flatten() - others).sum()
    logp = -torch.nn.functional.cross_entropy(logits, y)
    return logp - torch.log(1 - torch.exp(logp))


def functions(model, arm):
    import torch

    def forward(params, data):
        x, y = data
        return torch.func.functional_call(model, params, x.unsqueeze(0)), y.unsqueeze(0).long()

    def make(stable):
        def objective(params, data_target_pair):
            return log_odds(*forward(params, data_target_pair), stable)
        return objective

    def probability(params, image_label_pair):
        logits, y = forward(params, image_label_pair)
        return torch.exp(-torch.nn.functional.cross_entropy(logits, y))

    train_s, test_s = switches(arm)
    return make(train_s), make(test_s), probability


def probe(device):
    import torch
    result = {}
    for label, val in (("ordinary", 1.), ("extreme", 100.)):
        logits = torch.tensor([[val] + [0.] * 9], device=device, dtype=torch.float32, requires_grad=True)
        y = torch.zeros(1, dtype=torch.long, device=device)
        a, b = [torch.autograd.grad(log_odds(logits, y, s), logits)[0] for s in (False, True)]
        valid = bool(torch.isfinite(a).all())
        check(torch.isfinite(b).all() and valid == (label == "ordinary"), "logit probe")
        if valid:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        result[label] = dict(original_finite=valid, stable_finite=True,
                             max_diff=float((a-b).abs().max()) if valid else None,
                             stable_correct_class=float(b[0, 0]))
    return result


def capture(folder, arm, refs, train, test, d, device):
    import torch
    from dattri.algorithm.trak import TRAKAttributor
    from dattri.benchmark.models.mlp import create_mlp_model
    from dattri.metric import lds
    from dattri.params.projection import TRAKProjectionParams
    from dattri.task import AttributionTask

    start = time.monotonic()
    folder.mkdir()
    m = len(refs)
    model = create_mlp_model("mnist").to(device).eval()
    torch.manual_seed(0)
    loss, target, prob = functions(model, arm)
    task = AttributionTask(model=model, loss_func=loss, target_func=target,
                           checkpoints=[str(p) for p in refs])
    projection = TRAKProjectionParams(proj_dim=512, proj_seed=0)
    attr = TRAKAttributor(task=task, correct_probability_func=prob, device=device,
                          proj_params=projection, regularization=0.)
    batches = {"train": [], "test": []}
    stats = {"train": [], "test": []}
    qs = []

    def trace(fn, name):
        def wrapped(params, batch):
            check(not model.training and batch[0].dtype == torch.float32, "expected float32 eval")
            batches[name].append(list(batch[0].shape))
            g = fn(params, batch)
            with torch.no_grad():
                bad = ~torch.isfinite(g).all(dim=1)
                zero = (g == 0).all(dim=1)
                stats[name].append(torch.stack((bad, zero), 1))
            return g
        return wrapped

    probability = attr.correct_probability_func

    def observed(params, batch):
        p = probability(params, batch)
        q = torch.ones(len(batch[0]), device=device) - p.detach().flatten()
        check(q.dtype == torch.float32, "wrong Q precision")
        qs.append(q)
        return p

    attr.grad_loss_func = trace(attr.grad_loss_func, "train")
    attr.grad_target_func = trace(attr.grad_target_func, "test")
    attr.correct_probability_func = observed
    attr.cache(train)
    with torch.no_grad():
        score = attr.attribute(test)
    check(tuple(score.shape) == (5000, 299) and score.dtype == torch.float32, "score shape/dtype")
    check(batches["train"] == [[500, 1, 28, 28]] * (m * 10) and
          batches["test"] == [[299, 1, 28, 28]] * m, "wrong batch shape")
    q = torch.cat(qs).reshape(m, 5000)
    avg = 0
    for i, v in enumerate(q):
        avg = (avg * i + v) / (i+1)
    check(torch.equal(avg, attr.Q) and torch.isfinite(q).all(), "Q aggregation")
    q = q.cpu().numpy()
    avg = avg.cpu().numpy()
    tr, te = [torch.cat(stats[k]).reshape(m, -1, 2).cpu().numpy() for k in ("train", "test")]
    gt = (torch.from_numpy(d["truth"]), torch.from_numpy(d["indices"]))
    official = lds(score, gt)[0].cpu().numpy()
    path = folder / "cache.npz"
    np.savez_compressed(path, **d, score=score.cpu().numpy(), official_lds=official,
                        grad_nonfinite_count=te[:, :, 0].sum(0), grad_zero_count=te[:, :, 1].sum(0),
                        q=q, aggregate_q=avg, train_flags=tr, test_flags=te)
    record = dict(m=m, arm=arm, projection=projection.model_dump(), train_batches_per_model=10,
                  train_batch=batches["train"][0], test_batch=batches["test"][0],
                  q_sha256=array_hash(q), aggregate_q_sha256=array_hash(avg),
                  aggregate_q_zero=int((avg == 0).sum()), cache_sha256=digest(path),
                  valid=int(np.isfinite(official).sum()), elapsed_s=time.monotonic()-start,
                  train_nonfinite=tr[:, :, 0].sum(1).tolist(), train_zero=tr[:, :, 1].sum(1).tolist(),
                  test_nonfinite=te[:, :, 0].sum(1).tolist(), test_zero=te[:, :, 1].sum(1).tolist(),
                  q_zero=(q == 0).sum(1).tolist(),
                  q_zero_nonfinite=((q == 0) & tr[:, :, 0]).sum(1).tolist())
    write_json(folder / "run.json", record)
    print(folder.name, record["valid"], "Q=0", record["aggregate_q_zero"], flush=True)
    return record


def features(folder, refs, train, test, d, device):
    import torch
    from dattri.benchmark.models.mlp import create_mlp_model
    start = time.monotonic()
    folder.mkdir()
    model = create_mlp_model("mnist").to(device).eval()
    avg = np.zeros((5000, 299), dtype=np.float64)
    checks = []
    with torch.no_grad():
        for path in refs:
            model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
            vectors = []
            errors = []
            zeros = []
            for loader in (train, test):
                parts = []
                for x, _ in loader:
                    captured = []
                    hook = model.fc3.register_forward_pre_hook(
                        lambda mod, args: captured.append(args[0].detach().clone()))
                    try:
                        logits = model(x.to(device))
                    finally:
                        hook.remove()
                    h, = captured
                    check(h.shape == (len(x), 64) and not model.training, "feature shape")
                    reconstructed = model.fc3(h)
                    torch.testing.assert_close(reconstructed, logits, rtol=0., atol=0.)
                    errors.append(float((reconstructed-logits).abs().max()))
                    parts.append(h.cpu().double().numpy())
                z = np.concatenate(parts)
                check(np.isfinite(z).all(), "nonfinite hidden representation")
                norm = np.linalg.norm(z, axis=1, keepdims=True)
                zeros.append(int((norm == 0).sum()))
                vectors.append(z / np.where(norm == 0, np.nan, norm))
            avg += vectors[0] @ vectors[1].T
            checks.append(dict(zero_norm_train=zeros[0], zero_norm_test=zeros[1],
                               max_logit_error=max(errors)))
    path = folder / "cache.npz"
    np.savez_compressed(path, score=avg/len(refs), **d)
    record = dict(per_model=checks, cache_sha256=digest(path), elapsed_s=time.monotonic()-start)
    write_json(folder / "run.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path("vendor/dattri"))
    p.add_argument("--data", type=Path, default=Path("cache/.dattri"))
    p.add_argument("--old", type=Path, default=Path("runs/expanded01"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--feature-only", action="store_true")
    cfg = p.parse_args()
    start = time.monotonic()
    import torch
    verify_repo(cfg.repo.resolve())
    check(cfg.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    cfg.out.mkdir(parents=True, exist_ok=False)
    d, refs, train, test = inputs(cfg.data, cfg.old)
    protocol = dict(script_sha256=digest(__file__), dattri_commit=COMMIT, device=cfg.device,
                    gpu=torch.cuda.get_device_name() if cfg.device == "cuda" else None,
                    cuda=torch.version.cuda, python=platform.python_version(), torch=str(torch.__version__),
                    scipy=importlib.metadata.version("scipy"), numpy=np.__version__, run_seed=0,
                    regularization=0., dtype="float32", eval=True, gradient_probe=probe(cfg.device),
                    refs=[digest(path) for path in refs], inputs={k: array_hash(v) for k,v in d.items()})
    write_json(cfg.out / "protocol.json", protocol)
    if not cfg.feature_only:
        for m in (1, 10):
            group = []
            for arm in ARMS:
                rec = capture(cfg.out / f"{m}_{arm}", arm, refs[:m], train, test, d, cfg.device)
                group.append((rec["q_sha256"], rec["aggregate_q_sha256"]))
            check(len(set(group)) == 1, f"Q changed at m={m}")
    features(cfg.out / "feature_cos_10", refs, train, test, d, cfg.device)
    print("elapsed_s", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    main()
