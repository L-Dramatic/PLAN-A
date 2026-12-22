"""Build two vector figures and an editable table from two pinned public CSVs."""

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

INDEX = "043/summary.csv"
FORECAST = "041/predictions.csv"
PINS = {
    INDEX: "36adb61cc310c89a3b2693a258a4c3b5f022d1601f38d233940176a30383a8e2",
    FORECAST: "2524615c8f10cbf16e98a8df731d0854d02b6f074edc412b74f2128fb04532e8",
}
KEY = "claim_id round bank attr reference m k rule contrast metric".split()
GRID = (64, 128, 160, 192, 224, 256, 384, 512, 1024, 2000)
ENDS = (64, 2000)
ROWS = [(m, rule) for m in (50, 200) for rule in ("Orig", "Plug")]
METHODS = [
    ("cifar10", "P", "CIFAR-10 TRAK-10"),
    ("cifar10", "E", "CIFAR-10 EK-FAC"),
    ("qnli", "P", "QNLI TRAK-5"),
    ("qnli", "Tn", "QNLI TracIn"),
]
NA = "NA"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(x, y, errors):
    a, b = float(x), float(y)
    d = abs(a - b)
    need(math.isfinite(d) and d <= 1e-11 + 1e-9 * abs(a), f"{a} != {b}")
    errors.append(d)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def val(t):
    return float(t["rebuilt"])


def load(root):
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in PINS}
    src = read(root / INDEX)
    idx = {}
    errors = []
    for t in src:
        key = tuple(t[k] for k in KEY)
        need(key not in idx, "duplicate evidence key " + str(key))
        idx[key] = t
        need(t["status"] == "PASS", "status")
        if t["metric"] in ("intervals", "last_negative", "next_positive") or t["unit"] == "b":
            need(t["source_value"] == t["rebuilt"], "integer or grid")
        else:
            close(t["source_value"], val(t), errors)
        if t["lo"] != NA:
            n = int(t["n"])
            need(n in (496, 512) and sum(int(t[f]) for f in ("neg", "pos", "tie")) == n, "counts")
            a, b, se = map(float, (t["lo"], t["hi"], t["mcse"]))
            need(a <= val(t) <= b and se >= 0, "bounds")
            close(a, val(t) - 3 * se, errors)
            close(b, val(t) + 3 * se, errors)
            need(
                t["direction"] == ("negative" if b < 0 else "positive" if a > 0 else "uncertain"), "direction"
            )
        else:
            need(t["hi"] == t["mcse"] == t["direction"] == NA, "partial interval")
    need(
        len(src) == 310
        and Counter(t["claim_id"] for t in src)
        == dict(E1=29, E2=48, E3=33, E4=14, E5=89, E6=73, E7=22, X1=2),
        "coverage",
    )
    shared = 0
    for key, t in idx.items():
        other = idx.get(("E6", *key[1:]))
        if key[0] == "E5" and other:
            need(
                all(t[c] == other[c] for c in ("rebuilt", "source_value", "lo", "hi", "n", "direction")),
                "reuse",
            )
            shared += 1
    need(shared == 16, "overlap")
    preds = {}
    for t in read(root / FORECAST):
        if (t["bank"], t["attr"]) == ("cifar10", "P"):
            need(t["k"] not in preds, "duplicate forecast")
            preds[t["k"]] = t
    need(set(preds) == set(map(str, GRID)), "forecast grid")
    need(hashes == PINS, "input SHA-256 mismatch")
    audit = dict(inputs=hashes, records=len(idx), shared_E5_E6=shared, max_index_error=max(errors))
    return idx, preds, audit


def collect(root):
    idx, preds, audit = load(root)
    rows = []
    errors = []

    def get(claim, k, metric="delta", pair="C-A", m=48, rule="Orig", bank="cifar10", attr="P"):
        is42 = claim == "E6"
        key = (
            claim,
            "042" if is42 else "041",
            bank,
            "EK-FAC30" if is42 else attr,
            "Hseed" if is42 else "Hout",
            str(m),
            str(k),
            rule,
            pair,
            metric,
        )
        t = idx[key]
        n = "9" if k == "small" else "1" if k == NA else "512"
        need(t["n"] == n, "denominator")
        return t

    def add(panel, name, t, visible=True):
        fields = {k: t[k] for k in KEY}
        rows.append(
            dict(
                panel=panel,
                series=name,
                source=INDEX,
                **fields,
                n=t["n"],
                raw=t["rebuilt"],
                lo=t["lo"],
                hi=t["hi"],
                unit=t["unit"],
                scale=1000000 if t["unit"] == "MSE" else 1,
                interval_shown=int(visible and t["lo"] != NA),
            )
        )
        return t

    rootrow = add("1a", "Forecast root", get("E2", NA, "frozen_root", "3-2"))
    observed = {}
    forecast = {}
    for k in GRID:
        observed[k] = add("1a", "Observed", get("E2", k))
        f = preds[str(k)]
        close(val(rootrow), f["root"], errors)
        forecast[k] = float(f["main"])
        need(math.isfinite(forecast[k]), "forecast value")
        rows.append(
            dict(
                panel="1a",
                series="Frozen forecast",
                source=FORECAST,
                claim_id=NA,
                round="041",
                bank=f["bank"],
                attr=f["attr"],
                reference="Hout",
                m="48",
                k=str(k),
                rule="Orig",
                contrast="C-A",
                metric="main",
                n=NA,
                raw=f["main"],
                lo=NA,
                hi=NA,
                unit="MSE",
                scale=1000000,
                interval_shown=0,
            )
        )
    need(
        val(observed[192]) < 0 < val(observed[224])
        and [observed[k]["direction"] for k in (160, 192, 224, 256)]
        == ["negative", "uncertain", "uncertain", "positive"],
        "grid signs",
    )
    budget = {}
    for k in ENDS:

        def budgetrow(pair, metric):
            return get("E3", k, metric, pair, {"B-O": "32", "B-A": "32/48", "A-O": "48/32"}[pair])

        o = val(add("1b", "O", budgetrow("B-O", "rmse_right")))
        a = val(add("1b", "A", budgetrow("B-A", "rmse_right")))
        b = val(add("1b", "B", budgetrow("B-A", "rmse_left")))
        for v, pair, field in [(o, "A-O", "rmse_right"), (a, "A-O", "rmse_left"), (b, "B-O", "rmse_left")]:
            close(v, val(budgetrow(pair, field)), errors)
        pct = val(add("1b", "A vs. B", budgetrow("B-A", "right_vs_left_pct")))
        close(pct, 100 * (a / b - 1), errors)
        need(0 < a < b < o if k == 64 else 0 < a < o < b, "RMSE ordering")
        budget[k] = (o, a, b, pct)
    cells = {}

    def e6(m, q, k, metric, pair="3-2"):
        return get("E6", k, metric, pair, m, q)

    for m, q in ROWS:
        for k in ENDS:
            total, v, c = [e6(m, q, k, n) for n in ("delta", "delta_Vq", "delta_C")]
            close(val(total), val(v) + val(c), errors)
            add("2a" if k == 64 else "2b", "Total", total)
            if k == 64:
                add("2a", "Query variance", v, False)
                add("2a", "Squared conditional mean error", c, False)
            else:
                need(
                    all(float(v[j]) == 0 and total[j] == c[j] for j in ("rebuilt", "lo", "hi")),
                    "structural zero",
                )
            need(
                total["direction"] == ("positive" if (m, q, k) == (50, "Orig", 2000) else "negative"),
                "total direction",
            )
            cells[m, q, k] = (total, v, c)
    fixed = val(e6(50, "Plug/Orig", 2000, "fixed_pct", "r=3"))
    extra = val(e6(50, "Plug", 2000, "pct"))
    num = val(e6(50, "Plug", 2000, "rmse3"))
    close(fixed, 100 * (num / val(e6(50, "Orig", 2000, "rmse3")) - 1), errors)
    close(extra, 100 * (num / val(e6(50, "Plug", 2000, "rmse2")) - 1), errors)
    for rule, term, m, k, sign in [
        ("Plug-Orig", "P2", 50, 2000, "uncertain"),
        ("Plug-Orig", "P3", 50, 2000, "negative"),
        *[("Orig-Plug", "J", 200, k, "uncertain") for k in ENDS],
    ]:
        need(e6(m, rule, k, term, term)["direction"] == sign, term)
    methods = []
    for i, (bank, attr, label) in enumerate(METHODS):
        endpoints = [add("T1", label, get("E4" if i else "E2", k, bank=bank, attr=attr)) for k in ENDS]
        maes = [
            val(add("T1", label, get("E4", "small", metric, bank=bank, attr=attr)))
            for metric in ("mae_main", "mae_Orig_direct")
        ]
        need(
            endpoints[0]["direction"] == "negative"
            and endpoints[1]["direction"] == ["positive", "uncertain", "negative", "negative"][i],
            "table signs",
        )
        need((maes[0] < maes[1]) == (i < 2), "MAE ordering")
        methods.append((label, *endpoints, *maes))
    audit.update(
        max_cross_error=max(errors),
        forecast_pairs=len(observed),
        absolute_RMSE=6,
        decompositions=len(cells),
        fixed_three_pct=fixed,
        extra_replica_Plug_pct=extra,
        table_rows=len(methods),
        series={
            p: dict(Counter(t["series"] for t in rows if t["panel"] == p))
            for p in ("1a", "1b", "2a", "2b", "T1")
        },
    )
    return rows, audit, (observed, forecast, val(rootrow), budget), cells, methods


# Both vector backends use the same top-left coordinate system in points.
W = 482.4
INK = "#152B41"
NAVY = "#153F6B"
TEAL = "#00796F"
RUST = "#BC4C12"
GRAY = "#526476"
GRIDLINE = "#D9E1E7"
WHITE = "#FFFFFF"
UNIT = "ΔMSE (×10⁻⁶)"


class Figure:
    def __init__(self, path, h, title):
        self.path, self.h = path, h
        for name, suffix in [("Regular", ""), ("Bold", "-Bold")]:
            font = Path(matplotlib.get_data_path()) / "fonts/ttf" / ("DejaVuSans" + suffix + ".ttf")
            pdfmetrics.registerFont(TTFont(name, str(font)))
        self.pdf = canvas.Canvas(
            str(path.with_suffix(".pdf")), pagesize=(W, h), invariant=1, initialFontName="Regular"
        )
        self.pdf.setAuthor("")
        self.pdf.setCreator("ReportLab")
        self.pdf.setTitle(title)
        self.xml = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{h}pt" viewBox="0 0 {W} {h}">',
            "<title>" + escape(title) + "</title>",
        ]
        self.box(0, 0, W, h, WHITE)

    def text(self, x, y, s, size=8, color=INK, bold=False, anchor="start"):
        name = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(s, name, size)
        left = x - width * {"start": 0, "middle": 0.5, "end": 1}[anchor]
        need(
            left >= 0 and left + width <= W and y - size >= 0 and y + size * 0.25 <= self.h,
            "text outside: " + s,
        )
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(name, size)
        self.pdf.drawString(left, self.h - y, s)
        self.xml.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>'
        )

    def box(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, self.h - y - h, w, h, stroke=0, fill=1)
        self.xml.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def pathline(self, pts, color, width=0.6, dash=False, fill=None):
        p = self.pdf
        p.setStrokeColor(HexColor(color))
        p.setLineWidth(width)
        p.setDash([3.6, 2.4] if dash else [])
        curve = p.beginPath()
        curve.moveTo(pts[0][0], self.h - pts[0][1])
        for x, y in pts[1:]:
            curve.lineTo(x, self.h - y)
        if fill:
            p.setFillColor(HexColor(fill))
            curve.close()
        p.drawPath(curve, stroke=1, fill=int(bool(fill)))
        # Explicit dash geometry also works in SVG readers that ignore stroke-dasharray.
        if dash:
            pieces = []
            distance = 0
            for (x, y), (u, v) in zip(pts, pts[1:]):
                length = math.hypot(u - x, v - y)
                for i in range(math.floor(distance / 6), math.ceil((distance + length) / 6)):
                    a, b = max(0, 6 * i - distance), min(length, 6 * i + 3.6 - distance)
                    if a < b:
                        for op, s in (("M", a), ("L", b)):
                            pieces.append(f"{op}{x+(u-x)*s/length},{y+(v-y)*s/length}")
                distance += length
            self.xml.append(
                f'<path d="{" ".join(pieces)}" fill="none" stroke="{color}" stroke-width="{width}"/>'
            )
            return
        tag = "polygon" if fill else "polyline"
        if fill:
            pts = [*pts, pts[0]]
        points = " ".join(f"{x},{y}" for x, y in pts)
        self.xml.append(
            f'<{tag} points="{points}" fill="{fill or "none"}" stroke="{color}" stroke-width="{width}"/>'
        )

    def line(self, x, y, u, v, color=GRIDLINE, width=0.55):
        self.pathline([(x, y), (u, v)], color, width)

    def dot(self, x, y, r, color=NAVY):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, self.h - y, r, stroke=0, fill=1)
        self.xml.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def symbol(self, x, y, j):
        if j == 0:
            self.dot(x, y, 2.45)
        if j == 1:
            self.pathline(
                [(x - 2, y - 2), (x + 2, y - 2), (x + 2, y + 2), (x - 2, y + 2)], TEAL, 1.05, fill=WHITE
            )
        if j == 2:
            self.pathline([(x - 2.65, y + 2), (x + 2.65, y + 2), (x, y - 2.6)], RUST, 0.55, fill=RUST)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        self.path.with_suffix(".svg").write_text(
            "\n".join(self.xml + ["</svg>", ""]), encoding="utf8", newline="\n"
        )


def minus(s):
    return str(s).replace("-", "−")


def figure1(out, obs, pred, root, budget):
    f = Figure(out / "fig1", 247, "Replica effects and allocation at equal readout counts")
    f.text(3, 12, "(a)  Adding a third replica", 10.3, INK, True)
    f.text(258, 12, "(b)  Allocating 32 more readouts", 10.3, INK, True)
    f.text(3, 26, "48 subsets  ·  2 → 3 replicas  ·  96 → 144 readouts", 8.1, GRAY)
    f.text(258, 26, "O  32 × 2", 8.2, GRAY, True)
    f.text(326, 26, "A  48 × 2", 8.2, TEAL, True)
    f.text(396, 26, "B  32 × 3", 8.2, NAVY, True)
    f.line(247, 3, 247, 220)
    f.text(31, 44, UNIT, 8.3, INK, True)
    f.text(290, 44, "RMSE", 8.3, INK, True)
    y = lambda v: 52 + (70 - v) * 130 / 210
    x = lambda k: 34 + 194 * math.log(k / 64) / math.log(2000 / 64)
    for v in range(-120, 61, 30):
        f.line(28, y(v), 234, y(v), GRIDLINE if v else GRAY, 0.5 if v else 0.85)
        f.text(24, y(v) + 2.6, minus(v), 7.7, GRAY, anchor="end")
    f.line(28, 182, 234, 182, GRAY)
    for k in (64, 128, 256, 512, 1024, 2000):
        f.line(x(k), 182, x(k), 185, GRAY)
        f.text(x(k), 195, str(k), 7.6, GRAY, anchor="middle")
    f.text(131, 209, "Queries (log scale)", 8.1, INK, True, "middle")
    f.text(131, 219, "Intervals include zero at 192 and 224.", 7.7, GRAY, anchor="middle")
    f.pathline([(x(k), y(pred[k] * 1e6)) for k in GRID], RUST, 1.15, True)
    for k, t in obs.items():
        l, h = [y(float(t[j]) * 1e6) for j in ("lo", "hi")]
        f.line(x(k), l, x(k), h, NAVY, 1)
        for yy in (l, h):
            f.line(x(k) - 2.25, yy, x(k) + 2.25, yy, NAVY, 1)
        f.dot(x(k), y(val(t) * 1e6), 2.45)
    f.box(94, 129, 124, 43, WHITE)
    f.dot(105, 137, 2.45)
    f.text(118, 139.7, "Observed ± 3 MCSE", 8.1, NAVY)
    f.pathline([(98, 151), (113, 151)], RUST, 1.15, True)
    f.text(118, 153.7, "Frozen forecast", 8.1, RUST)
    f.text(118, 167.5, f"Forecast root ≈ {root:.2f}", 7.9, GRAY)
    yr = lambda v: 182 - v * 130 / 0.045
    for i in range(5):
        v = i / 100
        f.line(286, yr(v), 479, yr(v), GRIDLINE if i else GRAY)
        f.text(281, yr(v) + 2.6, f"{v:.2f}", 7.7, GRAY, anchor="end")
    for k, cx in zip(ENDS, (333, 433)):
        o, a, b, pct = budget[k]
        for dx, v, label, color in zip((-30, 0, 30), (o, a, b), "OAB", ("#758390", TEAL, NAVY)):
            u = cx + dx
            f.box(u - 9, yr(v), 18, 182 - yr(v), color)
            f.box(u - 13, yr(v) - 11, 26, 9, WHITE)
            f.text(u, yr(v) - 4, f"{v:.4f}", 7.35, INK, anchor="middle")
            f.text(u, 194, label, 8, INK, True, "middle")
        f.text(cx, 207, f"{k:,} queries", 8.1, INK, True, "middle")
        f.text(cx, 219, minus(f"A vs. B  {pct:.2f}%"), 7.9, TEAL, True, "middle")
    f.line(3, 226, 479, 226)
    f.text(3, 239, "CIFAR-10 / ResNet-9  ·  TRAK-10  ·  Hout  ·  Orig", 7.6, GRAY)
    f.text(479, 239, "512 paired draws  ·  Lower error is better", 7.6, GRAY, anchor="end")
    f.save()


def figure2(out, cells):
    f = Figure(out / "fig2", 233, "MSE change from two to three replicas at two query counts")
    f.text(3, 12, "(a)  64 queries", 10.3, INK, True)
    f.text(297, 12, "(b)  2,000 queries", 10.3, INK, True)
    f.text(3, 26, "MSE change from 2 to 3 replicas per subset", 8, GRAY)
    f.text(297, 26, "Query variance is zero by design", 8, GRAY)
    for x, j, s in [
        (6, 0, "Total ± 3 MCSE"),
        (111, 1, "Query variance"),
        (221, 2, "Squared conditional mean error"),
    ]:
        if j == 0:
            f.line(x - 5, 41, x + 5, 41, NAVY, 1)
        f.symbol(x, 41, j)
        f.text(x + 9, 43.8, s, 8.2, INK)
    f.box(379, 35, 100, 12, "#F3F6F8")
    f.text(429, 43.8, "200 subsets (control)", 7.65, GRAY, True, "middle")
    f.line(3, 51, 479, 51)
    f.box(3, 119, 476, 66, "#F3F6F8")
    f.line(290, 53, 290, 207)
    for k, l, r, low, high, ticks, edge in [
        (64, 68, 241, -250, 70, range(-250, 51, 50), 284),
        (2000, 306, 443, -30, 60, range(-30, 61, 15), 479),
    ]:
        x = lambda v: l + (r - l) * (v - low) / (high - low)
        for v in ticks:
            f.line(x(v), 55, x(v), 185, GRIDLINE if v else GRAY, 0.5 if v else 0.85)
            f.text(x(v), 196, minus(v), 7.65, GRAY, anchor="middle")
        f.text((l + r) / 2, 208, UNIT, 8.1, INK, True, "middle")
        for i, (m, q) in enumerate(ROWS):
            y = 68 + 33 * i
            if k == 64:
                f.text(6, y + 1, f"{m} subsets", 7.55, INK, True)
                f.text(6, y + 11, q, 8.1, GRAY)
            t, v, c = cells[m, q, k]
            a, b = (x(float(t[j]) * 1e6) for j in ("lo", "hi"))
            f.line(a, y, b, y, NAVY, 1.05)
            for xx in (a, b):
                f.line(xx, y - 2.8, xx, y + 2.8, NAVY, 1)
            f.symbol(x(val(t) * 1e6), y, 0)
            f.text(edge, y + 2.8, minus(f"{val(t)*1e6:+.2f}"), 7.9, NAVY, True, "end")
            if k == 64:
                for j, term in enumerate((v, c), 1):
                    f.symbol(x(val(term) * 1e6), y + 8, j)
    f.line(3, 214, 479, 214)
    f.text(3, 226, "CIFAR-10 / ResNet-9  ·  EK-FAC (30-model mean)  ·  Hseed", 7.55, GRAY)
    f.text(479, 226, "512 paired draws  ·  Negative favors three", 7.55, GRAY, anchor="end")
    f.save()


def table1(out, methods):
    cols = ["Dataset and method", "Delta MSE at 64", "Delta MSE at 2000", "Main MAE", "Direct MAE"]
    lines = [
        r"% Requires booktabs. Use inside a full-width table or table*.",
        r"\begingroup\footnotesize",
        r"\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{$\Delta$MSE [mean $\pm\,3$ MCSE]} & \multicolumn{2}{c}{Forecast MAE} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Dataset and method & 64 queries & 2,000 queries & Main & Direct \\",
        r"\midrule",
    ]
    csvrows = []
    for name, a, b, main, direct in methods:
        values = []
        for t in (a, b):
            d, l, h = (float(t[key]) * 1e6 for key in ("rebuilt", "lo", "hi"))
            values.append(f"{d:.2f} [{l:.2f}, {h:.2f}]")
        vals = [f"{v*1e6:.4f}" for v in (main, direct)]
        csvrows.append(dict(zip(cols + ["Unit"], [name, *values, *vals, "1e-6"], strict=True)))
        tex = [name, *["$" + v.replace(" [", r"\;[") + "$" for v in values]]
        for x, s in zip((main, direct), vals):
            tex.append(r"\textbf{" + s + "}" if x < max(main, direct) else s)
        lines.append(" & ".join(tex) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}\par\smallskip\raggedright",
            r"\noindent All entries in $10^{-6}$. Orig, 48 subsets, three minus two replicas. Intervals use 512 paired draws.\par",
            r"\noindent MAE averages absolute forecast errors over nine query counts below 2,000. Direct interpolates earlier observations.\par",
            r"\noindent Bold marks the smaller MAE in each row. CIFAR-10 EK-FAC scores each attribution unit separately.\par",
            r"\endgroup",
        ]
    )
    write(out / "table1.csv", csvrows)
    (out / "table1.tex").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows, audit, first, cells, methods = collect(args.reports)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    figure1(out, *first)
    figure2(out, cells)
    table1(out, methods)
    write(out / "summary.csv", rows)
    audit.update(
        python=platform.python_version(),
        reportlab=reportlab.Version,
        matplotlib=matplotlib.__version__,
        summary_rows=len(rows),
        width_pt=W,
        errors=[],
    )
    (out / "checks.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
