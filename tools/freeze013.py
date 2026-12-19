"""013 离线核验与分析记录。只读历史缓存，不构造新训练任务。"""
from pathlib import Path
import platform
import numpy as np

import freeze012
import train011
import train012
from capture002 import array_hash
from capture_dattri import digest
from export_pair_supplement import PIN, baseline, verify
from freeze007 import write
from metrics013 import check
from summarize_001 import read

LOCK = Path("runs/frozen013/lock.json")
TASK = "682d5169a6d0c8b8a905c41e839c037ee9b65f8bb8992adabe300bfc786945bc"
TAGS = ("011", "012")
SUP = Path("reports/012/supplement")


def bind():
    task = Path("reports/013/TASK.md")
    check(digest(task if task.exists() else "CODEX_NEXT.md") == TASK, "任务书")
    lock, plan, tensors, prior = freeze012.verified()
    check(np.array_equal(plan["mask"], prior[1]["mask"]) and array_hash(plan["mask"]).startswith("6bee0240"),
          "两轮完整掩码")
    records, sources = {}, {}
    orders = []
    for tag, (cfg, panel) in zip(TAGS, (prior, (lock, plan))):
        source = baseline(tag)
        meta = source[0]
        root = Path("reports")/tag
        check(meta["lock_sha256"] == digest(Path("runs/frozen"+tag)/"lock.json") and
              meta["frozen"] == {k:v for k,v in cfg.items() if k != "init"}, "历史锁")
        check(digest(root/"TASK.md") == cfg["task_sha256"], "旧任务")
        for name, h in cfg["scripts"].items():
            check(digest(Path("tools")/name) == h, name)
        for name, h in cfg["files"].items():
            check(digest(name) == h, "分数哈希")
            with np.load(name, allow_pickle=False) as data:
                orders.append(data["target_id"])
                check(np.array_equal(data["label"], tensors[-1].numpy()), "探索真值顺序")
        sup = SUP/tag
        checks = read(sup/"checks.json")
        check(checks["source_sha256"] == PIN[tag] and all(
            digest(sup/name) == h for name,h in checks["csv_sha256"].items()), "补表哈希")
        verify(tag, sup, source)
        records[tag] = dict(source_sha256=PIN[tag], lock_sha256=meta["lock_sha256"],
                            supplement_sha256=digest(sup/"checks.json"), mask=array_hash(panel["mask"]),
                            logits_digest=(meta if tag == "011" else meta["panels"][tag])["training"]["logits_digest"])
        sources[tag] = source
    check(all(np.array_equal(x, orders[0]) for x in orders)
          and array_hash(orders[0]) == read(Path("reports/010/checks.json"))["frozen"]["arrays"]["target_id"],
          "目标顺序及绑定")
    freeze = dict(task_sha256=TASK, base="9ef60af78bb6ed7ffd5fe1e0b14b9f35c11bede6",
                  experiments="c595b7425bfd28ead98d0c22c9de92011928d18f",
                  supplement="90ec5bb5a176682cb3846d793123db62dbbe35b7",
                  input=records, env=dict(lock["env"], system=platform.system()),
                  target_order_sha256=array_hash(orders[0]), scripts={p.name:digest(p) for p in
                  [*Path("tools").glob("*013.py"), Path("tools/export_pair_supplement.py")]},
                  rules=dict(training=0, analysis="post hoc; separate panels", readout="negative true log odds",
                             primary="B6=U_F-U_C; sign of mean G per target; pooled complementary validation",
                             ties="exact zero; constant prediction zero", sensitivity=[1, 3],
                             omit="paired, m=6, validate on all remaining 5",
                             gate="both B6, all 24 omissions and both single scorers per panel strictly positive",
                             concentration="top 5/10 absolute mass and minimum count to offset net direction",
                             split="462 paired halves, midpoint and half-gap, Y first and d first",
                             digits="true test digit, 0-1, 2-9, all; 1024 training-class swaps",
                             subsets="all k=2..12; sample variance; F lower iff C-F positive"))
    return freeze, (lock, plan, tensors, prior), sources


def load():
    freeze, args, sources = bind()
    check(freeze == read(LOCK), "013 记录不符")
    lock, plan, tensors, prior = args
    for tag in TAGS:
        if tag == "012":
            logs, values = train012.collect(lock, plan, tensors, mode="read")
            p = plan
        else:
            logs, values = train011.collect(*prior, tensors, mode="read")
            p = prior[1]
        hashes = np.array([v["logits"] for v in logs], dtype="S64")
        check(len(logs) == 480 and array_hash(hashes) == freeze["input"][tag]["logits_digest"],
              "读出记录")
        mask = p["mask"]
        y = values[0][..., mask]
        check(y.shape == (2, 12, 20, int(mask.sum())) and np.isfinite(y).all(), "主读出")
        yield tag, sources[tag], y, p["a"], p["b"], tensors[-1].numpy()[mask], tensors[1].numpy()[p["ids"]]


if __name__ == "__main__":
    freeze, *_ = bind()
    LOCK.parent.mkdir(exist_ok=False)
    write(LOCK, freeze)
    print(digest(LOCK), freeze["env"])
