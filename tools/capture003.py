"""第 003 轮。保留 dattri 的 cache/attribute，旁路记录每次测试核乘法。"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from capture002 import array_hash, functions, inputs
from capture_dattri import COMMIT, check, digest, verify_repo, write_json
from replay003 import alignment, evaluate, replay, running_mean

RUNS = {"A0": (0, 0), "A1": (0, 1), "A2": (0, 2), "B0": (10, 0)}
STAGES = ("raw_nonfinite", "raw_zero", "clean_nonfinite", "clean_zero",
          "projected_zero", "kernel_zero")


class ObserveKernel:
    """TRAKAttributor.attribute 中右操作数的透明包装，保留原来的一次矩阵乘法。"""
    def __init__(self, j, matrix, kernels, flags):
        self.j = j
        self.matrix = matrix
        self.kernels = kernels
        self.flags = flags

    def __rmatmul__(self, projected):
        import torch
        check(len(self.kernels) == self.j and projected.shape == (299, 512), "投影顺序或形状")
        result = projected @ self.matrix
        check(result.shape == (299, 5000) and result.dtype == torch.float32
              and torch.isfinite(result).all(), "K 异常")
        self.flags.append(torch.stack([(v == 0).all(1) for v in (projected, result)], 1))
        self.kernels.append(result.cpu().numpy())
        return result


def grad_flags(g):
    import torch
    return [~torch.isfinite(g).all(1), (g == 0).all(1)]


def collect_train(attr, loader):
    import torch
    train_grad, prob = attr.grad_loss_func, attr.correct_probability_func
    flags, qs = [], []

    def observe(params, batch):
        check(not attr.task.get_model().training and batch[0].shape == (500, 1, 28, 28)
              and batch[0].dtype == torch.float32, "训练批")
        g = train_grad(params, batch)
        flags.append(torch.stack(grad_flags(g.detach()), 1))
        return g

    def observe_p(params, batch):
        p = prob(params, batch)
        qs.append(1 - p.detach().flatten())
        return p

    attr.grad_loss_func, attr.correct_probability_func = observe, observe_p
    attr.cache(loader)
    q = torch.cat(qs).reshape(10, 5000).cpu().numpy()
    qbar = attr.Q.cpu().numpy()
    check(np.isfinite(q).all() and np.array_equal(running_mean(q), qbar), "平均 Q 不符")
    return dict(q=q, qbar=qbar, train_flags=torch.cat(flags).reshape(10, 5000, 2).cpu().numpy())


def collect_test(attr, base, loader):
    import torch
    kernels, post, flags, margins, saturated = [], [], [], [], []
    grad = attr.grad_target_func
    model = attr.task.get_model()

    def observe(params, batch):
        x, y = batch
        check(not model.training and x.shape == (299, 1, 28, 28)
              and x.dtype == torch.float32 and attr.task.current_checkpoint_idx == len(flags),
              "测试批或模型顺序")
        g = grad(params, batch)
        flags.append(torch.stack(grad_flags(g) + grad_flags(torch.nan_to_num(g)), 1))
        # 复用相同的单样本前向与 vmap 批形状，不把测试概率用作训练 Q。
        def diagnostics(a, b):
            logits = model(a.unsqueeze(0))
            cls = b.unsqueeze(0).long()
            mask = torch.arange(10, device=x.device)[None, :] == cls[:, None]
            margin = logits.gather(1, cls[:, None]).sum() - torch.logsumexp(
                logits.masked_fill(mask, -torch.inf), 1).sum()
            return margin, torch.exp(-torch.nn.functional.cross_entropy(logits, cls)) == 1
        gap, sat = torch.vmap(diagnostics)(x, y)
        margins.append(gap)
        saturated.append(sat)
        return g

    attr.grad_target_func = observe
    attr.Q = base.Q
    attr.full_train_dataloader = base.full_train_dataloader
    attr.inv_XTX_XT_list = [ObserveKernel(i, m, kernels, post)
                            for i, m in enumerate(base.inv_XTX_XT_list)]
    with torch.no_grad():
        score = attr.attribute(loader)
    check(len(kernels) == len(flags) == 10, "检查点数")
    return dict(score=score.cpu().numpy(), K=np.stack(kernels),
                flags=torch.cat((torch.stack(flags), torch.stack(post)), 2).cpu().numpy(),
                margin=torch.stack(margins).cpu().numpy(), sat=torch.stack(saturated).cpu().numpy())


def capture(name, root, binding):
    import torch
    from dattri.algorithm.trak import TRAKAttributor
    from dattri.benchmark.models.mlp import create_mlp_model
    from dattri.params.projection import TRAKProjectionParams
    from dattri.task import AttributionTask

    start = time.monotonic()
    offset, seed = RUNS[name]
    folder = root / name
    folder.mkdir(parents=True)
    d, first, train, test = inputs(Path("cache/.dattri"), Path("runs/expanded01"))
    ids = list(range(offset, offset + 10))
    refs = [first[0].parents[1] / str(i) / first[0].name for i in ids]
    hashes = [digest(p) for p in refs]
    check(hashes == binding["references"][name[0]]["checkpoints_sha256"], "权重或次序")
    model = create_mlp_model("mnist").to("cuda").eval()
    torch.manual_seed(0)
    projection = TRAKProjectionParams(proj_dim=512, proj_seed=seed)

    def make(arm):
        loss, target, prob = functions(model, arm)
        task = AttributionTask(model=model, loss_func=loss, target_func=target,
                               checkpoints=list(map(str, refs)))
        return TRAKAttributor(task=task, correct_probability_func=prob, device="cuda",
                              proj_params=projection, regularization=0.)

    base = make("OO")
    cache = collect_train(base, train)
    cache.update(target_id=d["target_id"], train_id=d["train_id"])
    comparisons = {}
    for arm in ("OO", "OS"):
        z = collect_test(make(arm), base, test)
        score = replay(z["K"], cache["qbar"])
        cache.update({arm + "_" + k: v for k, v in z.items()})
        check(np.array_equal(score, z["score"]), f"{arm} K 回放与 CUDA 不同")
        if name == "A0":
            with np.load(f"runs/capture002/10_{arm}/cache.npz") as old:
                for field in ("target_id", "train_id", "q", "train_flags"):
                    check(np.array_equal(old[field], cache[field]), field)
                check(np.array_equal(old["aggregate_q"], cache["qbar"])
                      and np.array_equal(old["test_flags"], z["flags"][:, :, :2]), "002 标记或 Q")
                comparisons[arm] = alignment(evaluate(score, d), evaluate(old["score"], d))
        print(name, arm, "异常", int(z["flags"][:, :, 0].sum()), "K 回放通过", flush=True)
    path = folder / "cache.npz"
    np.savez_compressed(path, **cache)
    rec = dict(name=name, weights=ids, ensemble_id=list(range(10)), refs=hashes,
               projection=projection.model_dump(), device="cuda", run_seed=0, regularization=0.,
               dtype="float32", eval=True, train_batch=[500, 1, 28, 28], train_batches=10,
               test_batch=[299, 1, 28, 28], test_batches=1, stages=STAGES,
               inputs={k: array_hash(v) for k, v in d.items()}, comparison_002=comparisons,
               cache_sha256=digest(path), script_sha256=digest(__file__), dattri=COMMIT,
               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
               python=platform.python_version(), numpy=np.__version__, elapsed_s=time.monotonic()-start)
    write_json(folder / "run.json", rec)
    print(name, "耗时", rec["elapsed_s"], "秒", comparisons, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    cfg = p.parse_args()
    import torch
    from bind003 import bind
    verify_repo(Path("vendor/dattri").resolve())
    check(torch.cuda.is_available(), "需要 CUDA")
    binding = bind()
    for name in cfg.runs:
        if name != "A0":
            path = cfg.out / "A0"
            record = json.loads((path / "run.json").read_bytes())
            check(record["cache_sha256"] == digest(path / "cache.npz")
                  and set(record["comparison_002"]) == {"OO", "OS"}, "请先通过 A0 回放")
        capture(name, cfg.out, binding)


if __name__ == "__main__":
    main()
