"""核验锁定版半集包，仅读 299 个探索目标，CPU 每模型单批一次。"""
import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp

from capture002 import inputs, array_hash
from capture_dattri import check, digest, verify_repo, COMMIT, HF_REV
from freeze007 import write
from freeze008 import FROZEN, half, load
from prepare_mnist import CACHE, BASE, ROOT, WEIGHTS
from summarize_001 import read
from weights007 import describe

PANEL = Path("runs/panel008")
PIN = "39a9be9a3ff0843afb1f970049503d71cc5a4cd3b381e2f5e8da09454f7a2961"


def targets(ids, expected):
    check(ids.shape == (299,) and np.array_equal(ids, expected)
          and ids.min() >= 0 and ids.max() < 500 and (np.diff(ids) > 0).all(), "目标错位或越界")


def audit(x):
    archive = CACHE/"mnist_mlp_half.zip"
    check(digest(archive) == WEIGHTS["half"], "半集包")
    files, ids, hashes = [], [], []
    with ZipFile(archive) as z:
        names = z.namelist()
        for i in range(50):
            folder = BASE/"models_half"/str(i)
            idx, model = folder/"indices.txt", folder/"model_weights_0.pt"
            for path in (idx, model):
                name = f"{i}/{path.name}"
                check(names.count(name) == 1 and z.read(name) == path.read_bytes(), "归档条目")
            ids.append(np.array([int(k) for k in idx.read_bytes().splitlines()]))
            files.append(model)
            hashes.append([digest(idx), digest(model)])
    check(len(set(pair[1] for pair in hashes)) == 50, "重复权重，先核对出处")
    z = half(ids, 5000)
    check(np.array_equal(z[:20], x["reference"]), "选图组入样错位")
    panels = np.vstack([z, half(x["indices"], 5000)]).astype(np.int32)
    gram = panels @ panels.T
    intersections = {}
    for name, values in (("reference", gram[20:50, :20]), ("old", gram[20:50, 50:]),
                         ("internal", gram[20:50, 20:50][np.triu_indices(30, 1)])):
        check(values.min() > 0 and values.max() < 2500, "重合或互补，请审查来源")
        intersections[name] = describe(values)
    record = dict(archive=WEIGHTS["half"], commit=COMMIT, revision=HF_REV, exact_files=100,
                  unique_weights=50, intersections=intersections, metadata_yml="metadata.yml" in names,
                  ordered_bindings=array_hash(np.asarray(hashes, dtype="S64")))
    return files[20:], np.asarray(ids[20:]), hashes[20:], record


def readouts(logits, labels):
    import torch
    check(logits.dtype == np.float32 and np.isfinite(logits).all(), "logits 精度")
    v = torch.from_numpy(logits).double()
    y = torch.log_softmax(v, -1)[:, torch.arange(len(labels)), labels].numpy()
    a = v.numpy()
    truth = a[:, np.arange(len(labels)), labels]
    odds = truth-logsumexp(np.where(np.arange(10) == labels[:, None], -np.inf, a), axis=2)
    ce = truth-logsumexp(a, axis=2)
    error = max(float(abs(y-ce).max()), float(abs(y+np.logaddexp(0, -odds)).max()))
    check(error < 1e-12 and np.isfinite(odds).all() and y.max() <= 0, "主读出核对")
    return y, odds, error


def capture(dest):
    start = perf_counter()
    check(digest(FROZEN/"lock.json") == PIN and Path("runs/old008/old.json").is_file(), "先冻结并完成旧面板")
    x, lock = load()
    files, indices, bindings, record = audit(x)
    verify_repo(Path("vendor/dattri").resolve())
    import torch
    from dattri.benchmark.models.mlp import create_mlp_model
    data, _, _, test = inputs(ROOT, Path("runs/expanded01"))
    targets(data["target_id"], x["target_id"])
    check({k: array_hash(v) for k, v in data.items()} == lock["inputs"]["metadata"], "元数据")
    check(len(test) == 1, "探索单批")
    image, label = next(iter(test))
    check(image.shape == (299, 1, 28, 28)
          and np.array_equal(label.numpy(), x["label"]), "单批或标签")
    model = create_mlp_model("mnist").cpu().eval()
    check(not any(m.training for m in model.modules()), "必须 eval")
    dest.mkdir(parents=True, exist_ok=False)
    write(dest/"audit.json", record)
    raw = []
    begin = perf_counter()
    with torch.inference_mode():
        for i, (file, pair) in enumerate(zip(files, bindings, strict=True), 20):
            check(digest(file) == pair[1] and digest(file.with_name("indices.txt")) == pair[0], "文件配对")
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
            raw.append(model(image).numpy())
            np.save(dest/f"logits{i}.npy", raw[-1])
    elapsed = perf_counter()-begin
    logits = np.stack(raw)
    check(logits.shape == (30, 299, 10), "前向形状")
    y, odds, err = readouts(logits, x["label"])
    arr = dict(indices=indices, target_id=x["target_id"], logits=logits, Y=y, log_odds=odds)
    np.savez(dest/"panel.npz", **arr)
    result = dict(record, lock_sha256=PIN, script_sha256=digest(__file__),
                  arrays={k: array_hash(v) for k, v in arr.items()}, error=err,
                  log_odds=describe(odds), Y=describe(y), n_forward=len(raw))
    write(dest/"record.json", result)
    print(record["intersections"], err, elapsed, perf_counter()-start)


def verified(x):
    rec = read(PANEL/"record.json")
    _, indices, _, info = audit(x)
    check(digest(FROZEN/"lock.json") == rec["lock_sha256"] == PIN and digest(__file__) == rec["script_sha256"]
          and all(rec[k] == v for k, v in info.items()), "面板记录")
    with np.load(PANEL/"panel.npz", allow_pickle=False) as z:
        targets(z["target_id"], x["target_id"])
        check(np.array_equal(indices, z["indices"]) and
              {k: array_hash(z[k]) for k in z.files} == rec["arrays"], "面板数组")
        y, odds, _ = readouts(z["logits"], x["label"])
        check(np.array_equal(y, z["Y"]) and np.array_equal(odds, z["log_odds"]), "读出")
    return indices, y, rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PANEL)
    capture(parser.parse_args().out)
