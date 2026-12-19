"""仅对原训练图重算 Q。独立进程，不把核或测试图交给 Dropout。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import attributor, bound, source
from capture002 import array_hash
from capture006 import validate
from capture_dattri import check, digest, verify_repo, write_json
from freeze006 import LOCK, ORDER, mask_seed, verify
from replay003 import running_mean
from solve004 import now


def aggregate(draws):
    """输入 [重复, 全局模型编号, 掩码, 训练行]，每个输出对四个投影共用。"""
    check(draws.ndim == 4 and draws.shape[:3] == (2, 20, 10) and draws.dtype == np.float32
          and np.isfinite(draws).all() and draws.min() >= 0 and draws.max() <= 1, "前向 Q")
    result = {(r, d): {} for r in range(2) for d in range(11)}
    for r in range(2):
        for g, start in (("A", 0), ("B", 10)):
            group = draws[r, start:start+10]
            for d in range(10):
                result[r, d][g] = running_mean(group[:, d])
            result[r, 10][g] = running_mean(np.stack([running_mean(m) for m in group]))
    return result


def kernel_hashes(root, binding):
    return {name: validate(root / name, name, binding)["k_sha256"] for name in ORDER}


def batches_q(probability, params, batches, seed=None):
    import torch
    # 同一模型同一次前向只在首批前设种子。vmap 的 randomness="different" 使样本独立。
    if seed is None:
        return torch.cat([1 - probability(params, batch).flatten() for batch in batches])
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(seed)
        return batches_q(probability, params, batches)


def parameters(attr, j):
    from dattri.func.utils import _unflatten_params
    param, _ = attr.task.get_param(ckpt_idx=j)
    model = attr.task.get_model().eval()
    check(attr.task.current_checkpoint_idx == j, "模型次序")
    return model, _unflatten_params(param, model)


def activate(model):
    from dattri.model_util.dropout import activate_dropout
    names = ["dropout1", "dropout2"]
    activate_dropout(model, names, dropout_prob=.1)
    check([name for name, layer in model.named_modules() if layer.training] == names
          and all(model.get_submodule(name).p == .1 for name in names), "激活层或概率")


def main(root, out):
    import torch
    begin = perf_counter()
    verify_repo(Path("vendor/dattri").resolve())
    check(not torch.backends.cuda.matmul.allow_tf32, "TF32")
    lock, binding = verify(), bound()
    before = kernel_hashes(root, binding)
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    sources, original, eval_times = {}, {}, {}
    with torch.no_grad():
        # 先用全部 20 份权重核验无掩码 Q，逐元素吻合才允许开始采样。
        for g in "AB":
            data, refs, train, _ = source(g, binding)
            attr = attributor(refs, 2048, 101)
            batches = [tuple(t.to("cuda") for t in batch) for batch in train]
            check(len(batches) == 10 and all(b[0].shape == (500, 1, 28, 28) for b in batches),
                  "训练批次")
            sources[g] = (attr, batches)
            plain, elapsed = [], 0.
            for j in range(10):
                model, params = parameters(attr, j)
                check(not any(m.training for m in model.modules()), "无掩码校验模式")
                t = now()
                plain.append(batches_q(attr.correct_probability_func, params, batches))
                elapsed += now()-t
            q = torch.stack(plain).cpu().numpy()
            check(q.shape == (10, 5000) and array_hash(q) == lock["inputs"][g+"101"]["q_sha256"],
                  "无掩码 Q 与 005 不同")
            eval_times[g], original[g] = elapsed, q
            print(g, "eval Q ok", elapsed, flush=True)
        draws = np.empty((2, 20, 10, 5000), np.float32)
        times, hashes = {}, []
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        for r in range(2):
            for g in "AB":
                attr, batches = sources[g]
                elapsed = 0.
                for j, model_id in enumerate(lock["groups"][g]):
                    model, params = parameters(attr, j)
                    activate(model)
                    t = now()
                    output = torch.stack([batches_q(attr.correct_probability_func, params, batches,
                                                    mask_seed(r, model_id, d)) for d in range(10)])
                    elapsed += now()-t
                    model.eval()
                    block = draws[r, model_id] = output.cpu().numpy()
                    hashes.extend(array_hash(y) for y in block)
                times[f"{g}{r}"] = elapsed
                print(g, r, "forward ok", elapsed, flush=True)
        check(torch.equal(cpu, torch.get_rng_state()) and all(
            torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all())), "RNG 未还原")
    check(len(set(hashes)) == len(hashes) == 400, "重复的掩码输出")
    check(kernel_hashes(root, binding) == before, "Dropout 前后核发生改变")
    averaged = aggregate(draws)
    file = out / "cache.npz"
    np.savez_compressed(file, draws=draws, train_id=data["train_id"], **original)
    write_json(out / "hashes.json", hashes)
    rec = dict(lock_sha256=digest(LOCK), kernels=before, script_sha256=digest(__file__),
               raw_sha256=array_hash(draws), cache_sha256=digest(file), unique=len(set(hashes)),
               hashes_sha256=digest(out / "hashes.json"), rng_restored=True, tf32=False,
               eval_sha256={g: array_hash(x) for g, x in original.items()},
               averaged_sha256={f"{g}_{r}_{d}": array_hash(x)
                                for (r, d), z in averaged.items() for g, x in z.items()},
               eval_s=eval_times, forward_s=times, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
               elapsed_s=perf_counter()-begin)
    write_json(out / "run.json", rec)
    print("done", rec["elapsed_s"], rec["peak_MiB"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=Path("runs/capture006"))
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    main(cfg.captures, cfg.out)
