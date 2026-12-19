"""从完整断点重建两轮结果，复验只用 012。"""
import argparse
from pathlib import Path

import numpy as np

import train011
import train012
from capture002 import array_hash
from capture_dattri import check, digest
from diagnostics012 import close, diagnose
from freeze007 import write
from freeze012 import BUDGET, LOCK, verified
from summarize_001 import read
from summarize011 import analyze
from swap import write_rows

MAIN = "negative_log_odds"


def verdict(primary):
    flag = primary["decision"]
    side = flag["lower_variance"]
    return dict(linear=side, all_three=side == "F" and flag["recommend_independent_panel"])


def regression(rows, audit):
    c, f = rows[:2]
    diag = audit["diagnostics"]
    drop = diag["leave"][2]
    values = [c["R"], c["target_var"]/f["target_var"], (c["delta_sd"]/f["delta_sd"])**2,
              diag["target_cov"]["share"]["off"], audit[MAIN]["omit"][2],
              drop["omit_S_ratio"], drop["C"]["omit_D"]]
    np.testing.assert_allclose(values, [5.00493065, 1.03306184, 1.71019120, .97805,
                                       5.10544120, 1.03527191, -.00055774], atol=5e-6, rtol=0)
    h = diag["halves"]["d_first_original"]
    check(h["targets"] == 297 and [h[k]["opposite"] for k in "CF"] == [258, 175], "011 分半")


def rebuild(tag, lock, plan, tensors):
    engine = train011 if tag == "011" else train012
    logs, values = engine.collect(lock, plan, tensors, mode="read")
    check(np.isfinite(values).all(), "异常读出，待定")
    fits = [v for v in logs if not v["config"]["reuse"]]
    training = dict(completed=len(logs), fits=len(fits), failures=len(list(engine.RUN.glob("*/failure.json"))),
                    attempts=sum(not read(p)["reuse"] for p in engine.RUN.glob("*/start.json")),
                    initializations=len(set(v["init"] for v in logs)), within_repeat_verified=True,
                    pilot_seconds=[v["seconds"] for v in fits[:3]], seconds=sum(v["seconds"] for v in logs),
                    ce_error=max(v["error"] for v in logs),
                    logits_digest=array_hash(np.array([v["logits"] for v in logs], dtype="S64")))
    check(training["attempts"] == len(fits) == BUDGET-lock["layout"]["shared"], "训练预算")
    rows, repeats, audit = [], [], dict(training=training)
    for name, y in zip((MAIN, "CE"), values, strict=True):
        sub, detail, audit[name] = analyze(name, y[..., plan["mask"]], plan["a"], plan["b"])
        rows.extend(sub)
        repeats.extend(detail)
    if tag == "011":
        old = read(Path("reports/011/checks.json"))
        check(all(training[k] == v for k,v in old["training"].items()) and
              all(audit[k] == v for k,v in old["results"].items()), "011 读出或汇总")
    labels = tensors[1].numpy()[plan["ids"]]
    refs, diag = diagnose(values[0][..., plan["mask"]], plan["a"], plan["b"], labels)
    audit["diagnostics"] = diag
    for side, row in zip("CF", rows[:2]):
        close(refs[0]["obs_"+side], row["V"])
        check(diag["pearson_n"] == row["pearson_n"], "共同分母")
        if diag["pearson_n"]:
            close(refs[-1]["obs_"+side], row["target_var"])
            close(diag["target_cov"][side]["S2"], row["delta_sd"]**2)
    if tag == "011":
        regression(rows, audit)
    for x in repeats:
        omit = diag["leave"][x["r"]] if x["readout"] == MAIN and diag["pearson_n"] else {}
        item = omit.get(x["layout"], {})
        x.update(omit_S_ratio=omit.get("omit_S_ratio"), omit_D=item.get("omit_D"),
                 omit_winner=item.get("winner"), omit_positive=item.get("positive"),
                 omit_negative=item.get("negative"), omit_tie=item.get("tie"))
    return [[dict(panel=tag, **r) for r in records] for records in (rows, repeats, refs)], audit


def main(out):
    lock, plan, tensors, prior = verified()
    new, current = rebuild("012", lock, plan, tensors)
    decision = verdict(current[MAIN])
    old, previous_audit = rebuild("011", *prior, tensors)
    out.mkdir(parents=True, exist_ok=False)
    for name, a, b in zip(("summary", "repeat", "diagnostics"), old, new, strict=True):
        write_rows(out/(name+".csv"), a+b)
    public = {k:v for k,v in lock.items() if k != "init"}
    write(out/"checks.json", dict(frozen=public, lock_sha256=digest(LOCK), decision012=decision,
          panels={"011":previous_audit, "012":current},
          csv_sha256={p.name:digest(p) for p in out.glob("*.csv")}))
    print(decision, digest(out/"checks.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
