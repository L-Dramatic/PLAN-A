"""在临时目录复算并破坏副本。原表和发布文件只读。"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CMD = [sys.executable, "-I", "-S", "-B", "evidence043.py"]


def main(work):
    shutil.copyfile(ROOT / "tools/evidence043.py", work / "evidence043.py")
    files = subprocess.check_output(CMD + ["--list-inputs"], cwd=work).decode().splitlines()
    for name in files:
        target = work / "reports" / name
        if not target.resolve().is_relative_to(work / "reports"):
            raise ValueError("invalid relative input")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "reports" / name, target)

    def run(out, marker=None):
        res = subprocess.run(CMD + ["--reports", "reports", "--out", out], cwd=work, stdout=subprocess.PIPE)
        audit = json.loads((work / out / "checks.json").read_bytes())
        if res.returncode != int(marker is not None):
            raise AssertionError(out)
        if marker:
            # 要求实际配对核对拦截，不能只靠文件散列。
            if not any(marker in e["detail"] for e in audit["errors"]):
                raise AssertionError(audit["errors"])
        return dict(exit=res.returncode, errors=audit["errors"])

    record = dict(files=len(files), clean=run("clean"))
    output = (work / "clean/summary.csv").read_bytes()
    if output != (ROOT / "reports/043/summary.csv").read_bytes():
        raise AssertionError("summary changed")
    record.update(identical=True, summary_sha256=hashlib.sha256(output).hexdigest())
    path = work / "reports/042/repeat.csv"
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:2] + lines[1:]))
    record["duplicate"] = run("duplicate", "duplicate key")
    path.write_bytes(raw)
    with path.open(encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    col = header.index("loss_Orig")
    rows[0][col] = str(float(rows[0][col]) + 0.0001)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    record["loss_plus_0.0001"] = run("loss", "delta:")
    print(json.dumps(record, ensure_ascii=True))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="public043-") as directory:
        main(Path(directory).resolve())
