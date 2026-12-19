"""固定顺序逐个执行。先 --pilot 计时，随后运行时校验并跳过已有结果。"""
import argparse
import random
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from freeze010 import CONFIGS, LOCK, SIZES, TRAIN, configure, verified
from metrics010 import readouts
from summarize_001 import read

RUN = Path("runs/train010")
PROJ = Path("runs/project010")


def state():
    return array_hash(torch.get_rng_state().numpy())


def fresh(r, factory):
    seed = 20010+r
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = factory("mnist").float().cpu().train()
    check([m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)] == TRAIN["dropout"], "Dropout")
    init = array_hash(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy())
    opt = torch.optim.SGD(model.parameters(), lr=TRAIN["lr"], momentum=TRAIN["momentum"])
    check(not opt.state, "优化器")
    return model, opt, init


def batches(tx, ty, order):
    ix = torch.from_numpy(order)
    return tuple(zip(tx.index_select(0, ix).split(64), ty.index_select(0, ix).split(64), strict=True))


def targets(images, labels):
    check(images.shape == (299, 1, 28, 28) and labels.shape == (299,), "限定测试批")


def fit(r, order, tensors):
    from dattri.benchmark.models.mlp import create_mlp_model
    tx, ty, image, label = tensors
    targets(image, label)
    steps = batches(tx, ty, order)
    model, opt, init = fresh(r, create_mlp_model)
    criterion = torch.nn.CrossEntropyLoss(reduction="mean")
    trace, sizes = [state()], []
    for epoch in range(TRAIN["epochs"]):
        for j, (x, y) in enumerate(steps):
            sizes.append(len(x))
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            if j in (0, 78):
                trace.append(state())
    check(sizes == SIZES*50 and len(trace) == 101, "训练日程")
    model.eval()
    with torch.inference_mode():
        logits = model(image).numpy()
    check(logits.dtype == np.float32 and state() == trace[-1], "评估精度或随机状态")
    odds, ce, err = readouts(logits, label.numpy())
    return dict(logits=logits, odds=odds, ce=ce, sizes=np.array(sizes, np.uint8),
                trace=np.array(trace, dtype="S64")), init, err


def checked(folder, i, order, label):
    rec = read(folder/"record.json")
    path = folder/"output.npz"
    check(rec["lock"] == digest(LOCK) and rec["hash"] == digest(path)
          and rec["config"] == list(CONFIGS[i]) and rec["order"] == array_hash(order), "训练记录或顺序")
    with np.load(path, allow_pickle=False) as z:
        odds, ce, err = readouts(z["logits"], label)
        check(np.array_equal(z["odds"], odds) and np.array_equal(z["ce"], ce) and err == rec["error"]
              and np.array_equal(z["sizes"], SIZES*50) and z["trace"].shape == (101,)
              and rec["trace"] == array_hash(z["trace"]) and rec["logits"] == array_hash(z["logits"]),
              "缓存或训练步骤")
        return rec, z["logits"]


def verify_repeat(recs):
    check(len({(v["init"], v["trace"]) for v in recs}) == 1, "同重复初始化或随机状态不一致")


def main(pilot):
    configure()
    start = perf_counter()
    orders, tensors, _ = verified()
    check((PROJ/"record.json").exists() and read(PROJ/"record.json")["lock"] == digest(LOCK), "先完成旧分解")
    RUN.mkdir(exist_ok=True)
    records = []
    for i, cfg in enumerate(CONFIGS):
        folder = RUN/f"{i:02}"
        if not folder.exists():
            check(pilot or i >= 3, "先执行 --pilot")
            folder.mkdir()
            begin = perf_counter()
            write(folder/"start.json", dict(config=cfg, lock=digest(LOCK)))
            try:
                data, init, err = fit(cfg[0], orders[i], tensors)
                path = folder/"output.npz"
                np.savez(path, **data)
                record = dict(config=cfg, order=array_hash(orders[i]), lock=digest(LOCK),
                              init=init, error=err, trace=array_hash(data["trace"]),
                              logits=array_hash(data["logits"]), hash=digest(path), seconds=perf_counter()-begin)
                write(folder/"record.json", record)
            except Exception as exc:
                write(folder/"failure.json", dict(kind=type(exc).__name__, message=str(exc)))
                raise
        rec, _ = checked(folder, i, orders[i], tensors[-1].numpy())
        records.append(rec)
        verify_repeat(records[16*cfg[0]:])
        print("已核验", i+1, "耗时", round(rec["seconds"], 3), flush=True)
        if pilot and i == 2:
            print("余下 61 项估计秒", sum(a["seconds"] for a in records)*61/3)
            break
    print("进程内部秒", perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
