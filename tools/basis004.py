"""第四轮输入与作者路径。先独立复现 SS-512，保持原探索集、模型次序和 Q。"""
import argparse
import json
import platform
from pathlib import Path
import time

import numpy as np

from bind003 import bind, check_run
from capture002 import array_hash, functions, inputs
from capture003 import collect_train
from capture_dattri import COMMIT, check, digest, verify_repo, write_json
from replay003 import alignment, evaluate, running_mean

SEEDS = (101, 102, 103, 104)
METHODS = ("Joint", "Split", "Single", "Ridge")
SS = Path("runs/capture002/10_SS/cache.npz")
OLD = Path("reports/003/checks.json")


def bound():
    b = bind()
    check(digest(OLD) == "08cab8ddf33170b508681552dfcee9654d3f4c363993586de61b3a866ea356e5",
          "第三轮摘要变化")
    c = json.loads(OLD.read_bytes())
    public = json.loads(Path("reports/002/checks.json").read_bytes())
    check_run("SS", public)
    rec = public["capture"]["runs"]["10_SS"]
    check(b == c["inputs"] and digest(SS) == rec["cache_sha256"], "旧实验输入不符")
    for name in ("A0", "B0"):
        p = Path("runs/capture003") / name / "cache.npz"
        check(digest(p) == c["runs"][name]["capture"]["cache_sha256"], name)
    return b


def source(group, binding):
    check(group in ("A", "B"), "权重组")
    d, first, train, test = inputs(Path("cache/.dattri"), Path("runs/expanded01"))
    check({k: array_hash(v) for k, v in d.items()} == binding["metadata_sha256"], "元数据")
    ref = binding["references"][group]
    refs = [first[0].parents[1] / str(i) / first[0].name for i in ref["model_ids"]]
    check([digest(p) for p in refs] == ref["checkpoints_sha256"], "权重顺序")
    return d, refs, train, test


def attributor(refs, width, seed):
    import torch
    from dattri.algorithm.trak import TRAKAttributor
    from dattri.benchmark.models.mlp import create_mlp_model
    from dattri.params.projection import TRAKProjectionParams
    from dattri.task import AttributionTask
    model = create_mlp_model("mnist").to("cuda").eval()
    torch.manual_seed(0)
    loss, target, prob = functions(model, "SS")
    task = AttributionTask(model=model, loss_func=loss, target_func=target,
                           checkpoints=list(map(str, refs)))
    return TRAKAttributor(task=task, correct_probability_func=prob, device="cuda",
                          proj_params=TRAKProjectionParams(proj_dim=width, proj_seed=seed),
                          regularization=0.)


def protocol(group, attr, binding):
    import torch
    refs = binding["references"][group]["checkpoints_sha256"]
    return dict(group=group, projection=attr.proj_params.model_dump(), refs=refs,
                ensemble_id=list(range(10)), formula="SS", run_seed=0,
                train_batches=[500] * 10, test_batches=[299], device="cuda", dtype="float32",
                norm_scaler=attr.norm_scaler, eval=True, metadata=binding["metadata_sha256"],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                python=platform.python_version(), numpy=np.__version__, dattri=COMMIT)


def check_q(group, q, avg):
    check(q.shape == (10, 5000) and np.array_equal(running_mean(q), avg), "Q 聚合次序")
    with np.load(f"runs/capture003/{group}0/cache.npz") as z:
        check(np.array_equal(q, z["q"]) and np.array_equal(avg, z["qbar"]), "Q 与历史不同")
    if group == "A":
        with np.load(SS) as z:
            check(np.array_equal(q, z["q"]) and np.array_equal(avg, z["aggregate_q"]), "SS Q")
    return dict(q_sha256=array_hash(q), qbar_sha256=array_hash(avg), qbar_zeros=int((avg == 0).sum()))


def verify_meta(record, group, seed, width, binding):
    check(record["group"] == group and record["refs"] == binding["references"][group]["checkpoints_sha256"]
          and record["ensemble_id"] == list(range(10)) and record["metadata"] == binding["metadata_sha256"]
          and record["projection"] == dict(binding["projection"], proj_dim=width, proj_seed=seed)
          and record["run_seed"] == 0 and record["train_batches"] == [500] * 10
          and record["test_batches"] == [299] and record["dtype"] == "float32"
          and record["formula"] == "SS" and record["eval"] and record["dattri"] == COMMIT,
          "种子、维度、权重、批次或输入不符")


def author_scores(attr, train, test):
    import torch
    cache = collect_train(attr, train)
    check(not cache["train_flags"].any(), "SS 训练梯度异常")
    with torch.no_grad():
        score = attr.attribute(test).cpu().numpy()
    check(score.shape == (5000, 299) and score.dtype == np.float32 and np.isfinite(score).all(),
          "作者分数")
    return score, cache["q"], cache["qbar"]


def baseline(root):
    import torch
    verify_repo(Path("vendor/dattri").resolve())
    check(torch.cuda.is_available(), "需要原 CUDA 环境")
    b = bound()
    d, refs, train, test = source("A", b)
    root.mkdir(parents=True, exist_ok=False)
    for seed in range(3):
        start = time.monotonic()
        folder = root / f"SS{seed}"
        folder.mkdir()
        attr = attributor(refs, 512, seed)
        rec = protocol("A", attr, b)
        verify_meta(rec, "A", seed, 512, b)
        score, q, avg = author_scores(attr, train, test)
        rec.update(check_q("A", q, avg))
        if seed == 0:
            with np.load(SS) as z:
                rec["vs_002"] = alignment(evaluate(score, d), evaluate(z["score"], d))
        path = folder / "cache.npz"
        np.savez_compressed(path, target_id=d["target_id"], train_id=d["train_id"],
                            score=score, q=q, qbar=avg, seed=seed)
        rec.update(cache_sha256=digest(path), elapsed_s=time.monotonic()-start,
                   script_sha256=digest(__file__))
        write_json(folder / "run.json", rec)
        print("SS", seed, rec["elapsed_s"], rec.get("vs_002"), flush=True)
        del attr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    baseline(parser.parse_args().out)
