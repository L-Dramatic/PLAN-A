"""Independent checks against the original CSVs, rendered geometry and a clean rebuild."""

import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf

BASE = Path(__file__).resolve().parents[1]
REPORTS = BASE / "reports"
OUT = REPORTS / "044"
ORIGINAL = ["043/summary.csv", "041/predictions.csv"]
FILES = ["summary.csv", "table1.tex", "table1.csv", "fig1.svg", "fig2.svg", "fig1.pdf", "fig2.pdf"]


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def one(items):
    (item,) = items
    return item


def require(truth, label):
    if not truth:
        raise ValueError(label)


def inspect():
    index, forecast = [read(REPORTS / n) for n in ORIGINAL]
    plotted = read(OUT / "summary.csv")
    keys = "round claim_id contrast bank attr k m reference metric rule".split()
    require(len(plotted) == 61, "panel size")
    for t in plotted:
        if t["source"] == ORIGINAL[0]:
            r = one(s for s in index if all(s[k] == t[k] for k in keys))
            require(
                t["raw"] == r["rebuilt"] and all(t[j] == r[j] for j in ["unit", "n", "lo", "hi"]),
                "source fields",
            )
            require(
                r["status"] == "PASS"
                and abs(float(r["source_value"]) - float(t["raw"]))
                <= 1e-11 + 1e-9 * abs(float(r["source_value"])),
                "evidence",
            )
        else:
            require(
                t["source"] == ORIGINAL[1] and t["metric"] == "main" and t["panel"] == "1a", "forecast source"
            )
            r = one(s for s in forecast if s["bank"] == "cifar10" and s["attr"] == "P" and s["k"] == t["k"])
            require(t["raw"] == r["main"], "forecast")
        require(int(t["scale"]) == (10**6 if t["unit"] == "MSE" else 1), "units")

    def row(claim, k, metric="delta", pair="C-A", m=48, q="Orig", bank="cifar10", attr="P"):
        return one(
            t
            for t in index
            if (t["bank"], t["attr"], t["claim_id"], t["k"], t["metric"], t["contrast"], t["rule"], t["m"])
            == (bank, attr, claim, str(k), metric, pair, q, str(m))
        )

    def number(t):
        return float(t["rebuilt"])

    def micro(t, col="rebuilt"):
        return 1e6 * float(t[col])

    def ascii_text(s):
        return s.replace("−", "-")

    texts = []
    xml = []
    fonts = []
    for i in [1, 2]:
        svg = ET.parse(OUT / f"fig{i}.svg").getroot()
        require(not svg.findall(".//{*}image") and svg.findall(".//{*}text"), "editable SVG")
        xml.append(svg)
        with pymupdf.open(OUT / f"fig{i}.pdf") as doc:
            page = doc[0]
            require(len(doc) == 1 and not page.get_images() and not doc.metadata["author"], "PDF")
            for font in page.get_fonts():
                require(font[2] == "TrueType" and doc.extract_font(font[0])[-1], "font")
                fonts.append(font[3])
            texts.append(ascii_text(page.get_text()))
            if i == 1:
                path = one(
                    d for d in page.get_drawings() if len(d["items"]) == 9 and d["dashes"].startswith("[ 3.6")
                )
                points = [path["items"][0][1]] + [seg[2] for seg in path["items"]]

    def tags(i, tag):
        return xml[i - 1].findall(".//{*}" + tag)

    def coords(e):
        return [tuple(map(float, p.split(","))) for p in e.get("points").split()]

    def centers(i):
        return [(float(e.get("cx")), float(e.get("cy"))) for e in tags(i, "circle")]

    def line(i, pts):
        require(
            any(all(math.dist(p, q) < 1e-8 for p, q in zip(coords(e), pts)) for e in tags(i, "polyline")),
            "interval geometry",
        )

    grid = [64, 128, 160, 192, 224, 256, 384, 512, 1024, 2000]
    deviations = []
    obs = centers(1)[:-1]
    for k, (x, y), (u, v) in zip(grid, obs, points, strict=True):
        t = row("E2", k)
        p = one(s for s in forecast if (s["bank"], s["attr"], s["k"]) == ("cifar10", "P", str(k)))
        px = 34 + 194 * math.log2(k / 64) / math.log2(2000 / 64)
        py = lambda value: 52 + (70 - value) * 13 / 21
        deviations.extend([abs(px - u), abs(py(micro(p, "main")) - v), abs(x - px), abs(y - py(micro(t)))])
        line(1, [(x, py(micro(t, j))) for j in ("lo", "hi")])
        require(f"{float(p['root']):.2f}" in texts[0], "root")
    # This tolerance is in PDF points, for the serialized vector coordinates only.
    require(max(deviations) < 0.0002, "curve coordinates")
    bars = [e for e in tags(1, "rect") if float(e.get("width")) == 18]
    require(len(bars) == 6, "six bars")
    for i, k in enumerate([64, 2000]):
        o = number(row("E3", k, "rmse_right", "A-O", "48/32"))
        a = number(row("E3", k, "rmse_left", "A-O", "48/32"))
        b = number(row("E3", k, "rmse_left", "B-O", 32))
        for e, x in zip(bars[3 * i : 3 * i + 3], [o, a, b], strict=True):
            require(abs(float(e.get("height")) * 0.045 / 130 - x) < 1e-12 and f"{x:.4f}" in texts[0], "RMSE")
        require(f"{(a/b-1)*100:.2f}%" in texts[0], "denominator")
    total = centers(2)[1:]
    polys = tags(2, "polygon")[2:]
    require(len(total) == 8 and len(polys) == 8, "mechanism markers")
    for i, (m, rule) in enumerate([(50, "Orig"), (50, "Plug"), (200, "Orig"), (200, "Plug")]):
        for j, k in enumerate([64, 2000]):
            t, v, c = [
                row("E6", k, f, "3-2", m, rule, attr="EK-FAC30") for f in ["delta", "delta_Vq", "delta_C"]
            ]
            require(abs(number(t) - number(v) - number(c)) < 1e-11, "sum")
            x = lambda d: 306 + (d + 30) * 137 / 90 if j else 68 + (d + 250) * 173 / 320
            y = 68 + 33 * i
            require(
                math.dist(total[i + 4 * j], (x(micro(t)), y)) < 1e-8 and f"{micro(t):+.2f}" in texts[1],
                "total",
            )
            line(2, [(x(micro(t, f)), y) for f in ("lo", "hi")])
            if j:
                require(number(v) == 0 and number(c) == number(t), "full")
            else:
                for n, r in enumerate([v, c]):
                    xs = [u for u, _ in coords(polys[2 * i + n])]
                    require(abs((min(xs) + max(xs)) / 2 - x(micro(r))) < 1e-8, "component")
    latex = (OUT / "table1.tex").read_text(encoding="utf8")
    methods = [
        ("cifar10", "P", "CIFAR-10 TRAK-10"),
        ("cifar10", "E", "CIFAR-10 EK-FAC"),
        ("qnli", "P", "QNLI TRAK-5"),
        ("qnli", "Tn", "QNLI TracIn"),
    ]
    for i, ((bank, attr, label), t) in enumerate(zip(methods, read(OUT / "table1.csv"), strict=True)):
        tex = one(s for s in latex.splitlines() if s.startswith(label + " & ")).split(" & ")
        require(t["Dataset and method"] == label and t["Unit"] == "1e-6", "label")
        for j, k in enumerate((64, 2000)):
            a = row("E4" if i else "E2", k, bank=bank, attr=attr)
            s = "{:.2f} [{:.2f}, {:.2f}]".format(*(micro(a, f) for f in ["rebuilt", "lo", "hi"]))
            require(t[f"Delta MSE at {k}"] == s == tex[j + 1].strip("$").replace(r"\;", " "), "bounds")
        maes = [
            row("E4", "small", metric, bank=bank, attr=attr) for metric in ["mae_main", "mae_Orig_direct"]
        ]
        for j, field in enumerate(["Main MAE", "Direct MAE"]):
            s = f"{micro(maes[j]):.4f}"
            require(maes[j]["n"] == "9" and t[field] == s and s in tex[j + 3], "MAE")
            require(("textbf" in tex[j + 3]) == (number(maes[j]) < number(maes[1 - j])), "bold")
    return dict(
        max_coordinate_error_pt=max(deviations),
        geometry="PASS",
        table="PASS",
        embedded_fonts=sorted(set(fonts)),
        pymupdf=pymupdf.__version__,
    )


def clean():
    with tempfile.TemporaryDirectory(prefix="public044-") as tmp:
        p = Path(tmp)
        shutil.copyfile(BASE / "tools/figures044.py", p / "figures044.py")
        for f in ORIGINAL:
            target = p / "reports" / f
            target.parent.mkdir(parents=True)
            shutil.copyfile(REPORTS / f, target)
        cmd = [sys.executable, "-B", "figures044.py", "--reports", "reports", "--out"]
        subprocess.run(cmd + ["result"], cwd=p, check=True)
        same = {f: (p / "result" / f).read_bytes() == (OUT / f).read_bytes() for f in FILES}
        require(all(same[f] for f in FILES[:3]), "clean numerical output")
        s = p / "reports" / ORIGINAL[0]
        raw = s.read_bytes()
        duplicate = next(t for t in raw.splitlines(keepends=True) if t.startswith(b"E2,041,"))
        s.write_bytes(raw + duplicate)
        proc = subprocess.run(cmd + ["invalid"], cwd=p, capture_output=True)
        require(
            proc.returncode != 0
            and b"duplicate evidence key" in proc.stderr
            and not (p / "invalid").exists(),
            "duplicate",
        )
        return dict(byte_equal=same, duplicate_rejected=True, duplicate_exit=proc.returncode)


if __name__ == "__main__":
    print(json.dumps(dict(independent=inspect(), clean=clean())))
