"""顺序执行并逐条校验断点。无 --pilot 时必须已有前三次正式训练。"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from freeze011 import LOCK, verified
from metrics010 import readouts
from summarize_001 import read
from train010 import SIZES, fit, verify_repeat

RUN = Path("runs/train011")


def checked(folder, config, label):
    rec = read(folder/"record.json")
    path = folder/"output.npz"
    check(read(folder/"start.json") == rec["config"] == config and rec["hash"] == digest(path)
          and rec["init"] == config["expected_init"], "配置、顺序或初值")
    with np.load(path, allow_pickle=False) as z:
        logits = z["logits"]
        odds, ce, err = readouts(logits, label)
        check(logits.dtype == np.float32 and np.array_equal(odds, z["odds"])
              and np.array_equal(ce, z["ce"]) and rec["error"] == err
              and np.array_equal(z["sizes"], SIZES*50) and z["trace"].shape == (101,)
              and rec["trace"] == array_hash(z["trace"]) and rec["logits"] == array_hash(logits),
              "读出或训练步骤")
    return rec, np.stack([-odds, ce])


def execute(folder, config, order, tensors, prior):
    folder.mkdir()
    write(folder/"start.json", config)
    try:
        begin = perf_counter()
        if config["reuse"]:
            with np.load(prior/"output.npz", allow_pickle=False) as source:
                data = dict(source)
            rec = read(prior/"record.json")
            init, err = rec["init"], rec["error"]
        else:
            data, init, err = fit(1100+config["r"], order, tensors)
        path = folder/"output.npz"
        np.savez(path, **data)
        record = dict(config=config, init=init, hash=digest(path), error=err,
                      trace=array_hash(data["trace"]), logits=array_hash(data["logits"]),
                      seconds=perf_counter()-begin)
        write(folder/"record.json", record)
    except BaseException as exc:
        write(folder/"failure.json", dict(kind=type(exc).__name__, message=str(exc)))
        raise


def collect(lock, plan, tensors, mode="read"):
    check(mode in ("pilot", "finish", "read"), "运行模式")
    key = digest(LOCK)
    logs, values = [], []
    if mode == "read":
        check(all((RUN/f"{i:03}"/"record.json").exists() for i in range(480)), "未完成，不汇总")
    else:
        RUN.mkdir(exist_ok=True)
    for i, order in enumerate(plan["orders"].reshape(480, 4999)):
        r, rem = divmod(i, 40)
        j, side = divmod(rem, 2)
        reuse = side == 1 and np.array_equal(order, plan["orders"][r, j, 0])
        folder = RUN/f"{i:03}"
        config = dict(r=r, seed=21110+r, identity=int(plan["ids"][j]), layout="CF"[side],
                      lock=key, order=array_hash(order), expected_init=lock["init"][r], reuse=reuse)
        if not folder.exists():
            check(mode == "pilot" or (mode == "finish" and i >= 3), "先执行 --pilot")
            execute(folder, config, order, tensors, RUN/f"{i-1:03}")
        rec, result = checked(folder, config, tensors[-1].numpy())
        if reuse:
            check(rec["logits"] == logs[-1]["logits"], "复用")
        logs.append(rec)
        verify_repeat(logs[40*r:])
        if mode == "read":
            values.append(result)
        elif i < 3 or (i+1) % 10 == 0:
            print("核验", i+1, "累计秒", round(sum(v["seconds"] for v in logs), 3), flush=True)
        if mode == "pilot" and i == 2:
            print("预计剩余秒", sum(v["seconds"] for v in logs)*(477-lock["layout"]["shared"])/3)
            return
    check(len({rec["init"] for rec in logs}) == 12 and len(logs) == 480, "重复完整性")
    if mode == "read":
        return logs, np.stack(values).reshape(12, 20, 2, 2, 299).transpose(3, 2, 0, 1, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    collect(*verified(), mode="pilot" if args.pilot else "finish")
