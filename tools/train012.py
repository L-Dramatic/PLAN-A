"""只执行 012 的固定顺序。单次记录对应至多一次训练尝试，异常保留现场。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from freeze012 import BUDGET, LOCK, verified
from summarize_001 import read
from train010 import fit, verify_repeat
from train011 import checked

RUN = Path("runs/train012")


def execute(folder, config, order, tensors, prior):
    folder.mkdir()
    write(folder/"start.json", config)
    try:
        begin = perf_counter()
        if config["reuse"]:
            with np.load(prior/"output.npz", allow_pickle=False) as src:
                data = dict(src)
            rec = read(prior/"record.json")
            init, err = rec["init"], rec["error"]
        else:
            check(0 <= config["r"] < 12 and config["seed"] == 22110+config["r"], "种子")
            data, init, err = fit(2100+config["r"], order, tensors)
        path = folder/"output.npz"
        np.savez(path, **data)
        write(folder/"record.json", dict(config=config, init=init, hash=digest(path), error=err,
              trace=array_hash(data["trace"]), logits=array_hash(data["logits"]), seconds=perf_counter()-begin))
    except BaseException as exc:
        write(folder/"failure.json", dict(kind=type(exc).__name__, message=str(exc)))
        raise


def collect(lock, plan, tensors, mode="read"):
    check(mode in ("read", "pilot", "finish"), "运行模式")
    key = digest(LOCK)
    if mode != "read":
        RUN.mkdir(exist_ok=True)
    existing = sorted(p.name for p in RUN.iterdir() if p.is_dir())
    check(len(existing) <= BUDGET and existing == [f"{i:03}" for i in range(len(existing))], "断点顺序")
    if mode == "read":
        check(len(existing) == BUDGET and all((RUN/i/"record.json").exists() for i in existing),
              "未完成，禁止汇总")
    logs, values = [], []
    for i, order in enumerate(plan["orders"].reshape(BUDGET, 4999)):
        r, rem = divmod(i, 40)
        j, side = divmod(rem, 2)
        reuse = side == 1 and np.array_equal(order, plan["orders"][r, j, 0])
        folder = RUN/f"{i:03}"
        config = dict(r=r, seed=22110+r, identity=int(plan["ids"][j]), layout="CF"[side],
                      lock=key, order=array_hash(order), expected_init=lock["init"][r], reuse=reuse)
        if i >= len(existing):
            check(mode == "pilot" or (mode == "finish" and i >= 3), "先完成计时")
            execute(folder, config, order, tensors, RUN/f"{i-1:03}")
        rec, result = checked(folder, config, tensors[-1].numpy())
        if reuse:
            check(rec["logits"] == logs[-1]["logits"], "复用输出")
        logs.append(rec)
        verify_repeat(logs[40*r:])
        if mode == "read":
            values.append(result)
        elif i < 3 or (i+1) % 10 == 0:
            print("核验", i+1, "累计秒", round(sum(v["seconds"] for v in logs), 3), flush=True)
        if mode == "pilot" and sum(not v["config"]["reuse"] for v in logs) == 3:
            print("预计剩余秒", sum(v["seconds"] for v in logs)*(BUDGET-lock["layout"]["shared"]-3)/3)
            return
    check(len({v["init"] for v in logs}) == 12 and len(logs) == BUDGET, "重复或数量")
    if mode == "read":
        return logs, np.stack(values).reshape(12, 20, 2, 2, 299).transpose(3, 2, 0, 1, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    lock, plan, tensors, _ = verified()
    collect(lock, plan, tensors, "pilot" if parser.parse_args().pilot else "finish")
