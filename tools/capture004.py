"""第四轮。旁路读取作者未拆分路径中的投影，每个检查点完成四种 K 后释放 X、Z。"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from basis004 import (METHODS, SEEDS, attributor, bound, check_q, protocol, source, verify_meta)
from capture002 import array_hash
from capture_dattri import check, digest, verify_repo, write_json
from replay003 import alignment, evaluate
from solve004 import all_kernels, now


class Observe:
    """只观察传给投影的规范化梯度和作者返回值，原返回值原样送回作者求解。"""
    def __init__(self, attr):
        from dattri.algorithm import trak
        self.attr = attr
        self.factory = trak.random_project
        self.prob = attr.correct_probability_func
        self.rows = []
        self.q = []
        self.records = []
        self.avg = dict.fromkeys(METHODS, 0)
        self.proj_s = 0.
        self.grad_counts = {"train": 0, "test": 0}

    def gradient(self, side, fn):
        import torch

        def observe(params, batch):
            n = 500 if side == "train" else 299
            check(not self.attr.task.get_model().training and batch[0].dtype == torch.float32
                  and batch[0].shape == (n, 1, 28, 28), "批次、精度或模式")
            g = fn(params, batch)
            check(torch.isfinite(g).all() and (g != 0).any(1).all(), "SS 梯度异常")
            self.grad_counts[side] += 1
            return g
        return observe

    def probability(self, params, batch):
        p = self.prob(params, batch)
        check(p.shape == (500,), "作者未缓存路径需要标量概率")
        self.q.append(1 - p.detach())
        return p

    def project(self, grad, *, proj_params):
        import torch
        start = now()
        project = self.factory(grad, proj_params=proj_params)

        def observer(g, ensemble_id):
            p = project(g, ensemble_id=ensemble_id)
            self.proj_s += now() - start
            check(ensemble_id == len(self.records) == self.attr.task.current_checkpoint_idx
                  and proj_params.proj_seed == self.attr.proj_params.proj_seed
                  and proj_params.proj_dim == 2048 and proj_params.proj_type == "normal"
                  and p.dtype == torch.float32 and torch.isfinite(p).all(), "投影参数或顺序")
            if len(self.rows) < 10:
                check(p.shape == (500, 2048), "训练投影形状")
                self.rows.append(p.detach())
            else:
                check(p.shape == (299, 2048), "测试投影形状")
                x = torch.cat(self.rows)
                self.rows.clear()
                kernels, meta = all_kernels(x, p)
                for method, v in kernels.items():
                    self.avg[method] = (self.avg[method] * ensemble_id + v) / (ensemble_id + 1)
                meta.update(ensemble_id=ensemble_id, projection_s=self.proj_s,
                            x_sha256=array_hash(x.cpu().numpy()), z_sha256=array_hash(p.cpu().numpy()))
                self.records.append(meta)
                self.proj_s = 0.
                print("checkpoint", ensemble_id, "rank", meta["joint"]["rank32"],
                      "residual", meta["joint"]["relative_residual"],
                      "lambda", meta["ridge"]["lambda64"], flush=True)
            return p
        return observer

    def run(self, train, test):
        import torch
        from dattri.algorithm import trak
        attr = self.attr
        attr.correct_probability_func = self.probability
        attr.grad_loss_func = self.gradient("train", attr.grad_loss_func)
        attr.grad_target_func = self.gradient("test", attr.grad_target_func)
        # 仅在调用期间拦截投影输出。作者路径独立执行 Joint 求解与 Q、K 聚合。
        with patch.object(trak, "random_project", self.project), torch.no_grad():
            reference = attr.attribute(test, train_dataloader=train).cpu().numpy()
        check(not self.rows and len(self.records) == 10
              and self.grad_counts == dict(train=100, test=10), "批次计数")
        q = torch.cat(self.q).reshape(10, 5000)
        avg = 0
        for j, item in enumerate(q):
            avg = (avg * j + item) / (j + 1)
        scores = {key: (value * avg).T.cpu().numpy() for key, value in self.avg.items()}
        return scores, q.cpu().numpy(), avg.cpu().numpy(), reference


def capture(root, group, seed, binding):
    import torch
    start = perf_counter()
    folder = root / f"{group}{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    d, refs, train, test = source(group, binding)
    attr = attributor(refs, 2048, seed)
    rec = protocol(group, attr, binding)
    verify_meta(rec, group, seed, 2048, binding)
    check(not torch.backends.cuda.matmul.allow_tf32, "需保持原 float32 精度")
    torch.cuda.reset_peak_memory_stats()
    audit = Observe(attr)
    scores, q, avg, author = audit.run(train, test)
    rec.update(check_q(group, q, avg))
    rec.update(peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
               projection_s=sum(v["projection_s"] for v in audit.records),
               grad_batches=audit.grad_counts, tf32=False)
    rec["author"] = alignment(evaluate(scores["Joint"], d), evaluate(author, d))
    check(all(np.isfinite(x).all() for x in scores.values()), "非有限分数")
    path = folder / "cache.npz"
    np.savez_compressed(path, seed=seed, group=group, target_id=d["target_id"], train_id=d["train_id"],
                        q=q, qbar=avg, author=author, **scores)
    write_json(folder / "diagnostics.json", audit.records)
    rec.update(cache_sha256=digest(path), diagnostics_sha256=digest(folder / "diagnostics.json"),
               script_sha256=digest(__file__), solver_sha256=digest(Path("tools/solve004.py")),
               elapsed_s=perf_counter()-start)
    write_json(folder / "run.json", rec)
    print(group, seed, "elapsed_s", rec["elapsed_s"], "peak_MiB", rec["peak_MiB"],
          "author", rec["author"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=Path, default=Path("runs/basis004"))
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    import torch
    verify_repo(Path("vendor/dattri").resolve())
    check(torch.cuda.is_available(), "CUDA")
    binding = bound()
    for seed in range(3):
        folder = cfg.basis / f"SS{seed}"
        record = json.loads((folder / "run.json").read_bytes())
        verify_meta(record, "A", seed, 512, binding)
        check(digest(folder / "cache.npz") == record["cache_sha256"], "SS-512 缓存")
        if not seed:
            check(not record["vs_002"]["rank_columns"] and not record["vs_002"]["different_sets"],
                  "未通过 002 对照")
    for group in ("A", "B"):
        for seed in SEEDS:
            folder = cfg.out / f"{group}{seed}"
            if (folder / "run.json").exists():
                rec = json.loads((folder / "run.json").read_bytes())
                verify_meta(rec, group, seed, 2048, binding)
                check(digest(folder / "cache.npz") == rec["cache_sha256"]
                      and digest(folder / "diagnostics.json") == rec["diagnostics_sha256"]
                      and rec["script_sha256"] == digest(__file__)
                      and rec["solver_sha256"] == digest(Path("tools/solve004.py")), "已运行内容有变")
                continue
            capture(cfg.out, group, seed, binding)


if __name__ == "__main__":
    main()
