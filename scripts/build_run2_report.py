"""Build the Run 2 final report: figures (SVG) from docs/run2/source, then the PDF.

Usage (macOS, WeasyPrint needs Homebrew's GLib/Pango):
    DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib python3 scripts/build_run2_report.py

Inputs are the result tables copied from the Run 2 repository (see docs/run2/source/provenance.json)
and the Run 1 results in docs/final_results.json. Nothing here re-runs or re-grades the model.
"""
import csv
import html
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/run2/source"
FIG = ROOT / "docs/run2/figures"
HTML_IN = ROOT / "docs/run2/report.html"
PDF_OUT = ROOT / "output/pdf/NLP_Project_Final_Report_Run2.pdf"

# Palette: validated categorical slots 1-3 (all-pairs pass), plus a context gray.
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
FT, BASE, BASE_S1, CONTEXT = "#257de0", "#f47230", "#00b894", "#a3a3a3"
FULL_W = 6.69  # inches: A4 minus 19 mm margins

def register_fonts():
    """Matplotlib indexes only the first face of a .ttc; extract Regular/Medium/Bold Helvetica Neue."""
    from matplotlib import font_manager
    ttc = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if not ttc.exists():
        return "DejaVu Sans"
    out = ROOT / "tmp/fonts"
    out.mkdir(parents=True, exist_ok=True)
    from fontTools.ttLib import TTCollection
    faces = None
    for index, name in ((0, "Regular"), (10, "Medium"), (1, "Bold")):
        path = out / f"HelveticaNeue-{name}.ttf"
        if not path.exists():
            faces = faces or TTCollection(str(ttc))
            faces.fonts[index].save(str(path))
        font_manager.fontManager.addfont(str(path))
    return "Helvetica Neue"


plt.rcParams.update({
    "font.family": [register_fonts(), "Arial Unicode MS"], "font.size": 8.5, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.75,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 4, "ytick.major.pad": 4, "axes.labelsize": 8.5,
    "svg.fonttype": "path", "figure.dpi": 150, "savefig.dpi": 300,
})


# ----------------------------------------------------------------------------- data
def load():
    rows = {r["condition"]: r for r in csv.DictReader(open(SRC / "table1.csv"))}
    pairs = list(csv.DictReader(open(SRC / "table2.csv")))
    epochs = list(csv.DictReader(open(SRC / "per-epoch.csv")))
    stats = json.load(open(SRC / "statistics.json"))
    energy = json.load(open(SRC / "time-cost-energy.json"))
    subjects = json.load(open(SRC / "subject_accuracy.json"))
    run1 = json.load(open(ROOT / "docs/final_results.json"))
    return rows, pairs, epochs, stats, energy, subjects, run1


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


# ----------------------------------------------------------------------------- helpers
def style_axes(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def rbar(ax, y, w, h, color, r_pt=2.6):
    """Horizontal bar from x=0, rounded at the data end, square at the baseline."""
    if w <= 0:
        return
    fig = ax.figure
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    sx, sy = bb.width / (x1 - x0), bb.height / abs(y1 - y0)
    rp = r_pt * fig.dpi / 72
    rx, ry = min(rp / sx, w / 2), min(rp / sy, h / 2)
    ax.add_patch(FancyBboxPatch((0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, fc=color, ec="none", lw=0, zorder=2))
    ax.add_patch(Rectangle((0, y - h / 2), min(rx, w), h, fc=color, ec="none", lw=0, zorder=2))


def dot(ax, x, y, color, size=6.2, marker="o", hollow=False, z=4):
    ax.scatter([x], [y], s=size ** 2, marker=marker, zorder=z, linewidths=1.3 if not hollow else 1.5,
               facecolors=SURFACE if hollow else color, edgecolors=color if hollow else SURFACE)
    if hollow:  # outer surface ring so hollow markers stay legible on lines
        ax.scatter([x], [y], s=(size + 2.4) ** 2, marker=marker, zorder=z - 0.5, facecolors="none",
                   edgecolors=SURFACE, linewidths=1.2)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.svg", facecolor=SURFACE)
    fig.savefig(FIG / f"{name}.png", facecolor=SURFACE)
    plt.close(fig)


def panel_title(fig, x, y, text):
    fig.text(x, y, text, fontsize=9, fontweight="bold", color=INK, ha="left", va="bottom")


# ----------------------------------------------------------------------------- figures
def fig_training(epochs):
    e = [int(r["epoch"]) for r in epochs]
    train = [float(r["train_loss"]) for r in epochs]
    dev = [float(r["dev_nll"]) for r in epochs]
    nat = [100 * float(r["natural_delimiter_fraction"]) for r in epochs]
    ext = [100 * float(r["extractable_fraction"]) for r in epochs]
    ceil_ = [100 * float(r["safety_ceiling_fraction"]) for r in epochs]

    fig = plt.figure(figsize=(FULL_W, 2.55))
    a1 = fig.add_axes([0.07, 0.15, 0.30, 0.68])
    a2 = fig.add_axes([0.555, 0.15, 0.25, 0.68])
    panel_title(fig, 0.01, 0.9, "Loss per epoch (token-mean NLL)")
    panel_title(fig, 0.505, 0.9, "Dev behaviour of condition C (100 held-out questions)")

    for ax in (a1, a2):
        style_axes(ax, "y")
        ax.set_xlim(0.75, 5.25)
        ax.set_xticks(e)
        ax.set_xticklabels([str(i) for i in e])
        ax.set_xlabel("Epoch")
        ax.spines["left"].set_visible(False)
        ax.axvline(5, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)

    a1.set_ylim(0.30, 0.45)
    a1.set_yticks([0.30, 0.35, 0.40, 0.45])
    a1.set_yticklabels(["0.30", "0.35", "0.40", "0.45"])
    for ys, c in ((train, FT), (dev, BASE)):
        a1.plot(e, ys, color=c, lw=1.5, solid_capstyle="round", zorder=3)
        for x, y in zip(e, ys):
            dot(a1, x, y, c, size=5.2)
    a1.annotate("Train 0.323", (5, train[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK, annotation_clip=False)
    a1.annotate("Dev 0.415", (5, dev[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK, annotation_clip=False)
    a1.annotate("lowest: 0.406", (2, dev[1]), xytext=(3, 6), textcoords="offset points",
                ha="left", va="bottom", fontsize=7.4, color=INK2)
    a1.text(5, 0.449, "primary", ha="center", va="top", fontsize=7, color=INK2,
            bbox=dict(fc=SURFACE, ec="none", pad=1.2))

    a2.set_ylim(0, 100)
    a2.set_yticks([0, 25, 50, 75, 100])
    a2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    a2.text(5, 99, "primary", ha="center", va="top", fontsize=7, color=INK2, bbox=dict(fc=SURFACE, ec="none", pad=1.2))
    for ys, c, lab in ((ceil_, BASE_S1, "Hit ceiling 90%"),
                       (ext, BASE, "Extractable 35%"),
                       (nat, FT, "Natural delimiter 9%")):
        a2.plot(e, ys, color=c, lw=1.5, zorder=3)
        for x, y in zip(e, ys):
            dot(a2, x, y, c, size=5.2)
        a2.annotate(lab, (5, ys[-1]), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK, annotation_clip=False)
    save(fig, "fig2_training")


CONDS = [
    ("Base model, standard prompts", BASE, [("A", "Direct answer"), ("B", "Step-by-step prompt")]),
    ("Base model, s1 think/answer format", BASE_S1, [("B2_C", "Natural stop"), ("B2_D1024", "Cap at 1,024")]),
    ("Fine-tuned (LoRA, epoch 5), s1 format", FT, [
        ("C", "Natural stop (reference)"), ("D256", "Cap at 256"), ("D512", "Cap at 512"),
        ("D1024", "Cap at 1,024"), ("D2048", "Cap at 2,048"), ("E1", "Up to 1 “Wait”"),
        ("E2", "Up to 2 “Wait”")]),
]


def fig_accuracy(rows):
    layout, y = [], 0.0
    for gname, color, items in CONDS:
        layout.append(("header", y, gname, color))
        y += 0.95
        for code, desc in items:
            layout.append(("row", y, code, desc, color))
            y += 1.0
        y += 0.35
    ymax = y - 0.35

    fig = plt.figure(figsize=(FULL_W, 3.6))
    ax = fig.add_axes([0.36, 0.09, 0.585, 0.89])
    style_axes(ax, "x")
    ax.set_xlim(0, 70)
    ax.set_ylim(ymax - 0.3, -0.6)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(range(0, 71, 10))
    ax.set_xticklabels([f"{v}%" for v in range(0, 71, 10)])
    ax.xaxis.set_ticks_position("bottom")
    fig.canvas.draw()
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for item in layout:
        if item[0] == "header":
            _, yy, gname, color = item
            # legend swatch: a small rounded square in the group colour, beside the group name
            ax.add_patch(FancyBboxPatch((-0.61, yy - 0.2), 0.017, 0.4, boxstyle="round,pad=0,rounding_size=0.004",
                                        transform=tr, fc=color, ec="none", clip_on=False, zorder=5))
            ax.text(-0.582, yy, gname, transform=tr, fontsize=8.5, fontweight="bold", color=INK, va="center", ha="left")
            continue
        _, yy, code, desc, color = item
        k = int(rows[code]["correct"])
        acc = 100 * k / 500
        lo, hi = wilson(k, 500)
        rbar(ax, yy, acc, 0.5, color)
        ax.plot([lo, hi], [yy, yy], color=INK, lw=0.8, zorder=3, solid_capstyle="butt")
        ax.text(hi + 0.9, yy, f"{acc:.1f}%", va="center", fontsize=8, color=INK)
        ax.text(-0.582, yy, code, transform=tr, fontsize=8.5, color=INK, va="center", ha="left",
                fontweight="bold" if code in ("B", "C") else "normal")
        ax.text(-0.41, yy, desc, transform=tr, fontsize=8.5, color=INK2, va="center", ha="left")
    save(fig, "fig3_accuracy")


def fig_cost(rows):
    def pt(code):
        r = rows[code]
        return float(r["mean_total_generated_tokens"]), 100 * int(r["correct"]) / 500

    fig = plt.figure(figsize=(FULL_W, 3.35))
    ax = fig.add_axes([0.085, 0.15, 0.885, 0.80])
    style_axes(ax, "both")
    ax.set_xscale("log")
    ax.set_xlim(250, 11000)
    ax.set_ylim(27, 61)
    ticks = [300, 500, 1000, 2000, 5000, 10000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["300", "500", "1,000", "2,000", "5,000", "10,000"])
    ax.minorticks_off()
    ax.set_yticks(range(30, 61, 5))
    ax.set_yticklabels([f"{v}%" for v in range(30, 61, 5)])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean generated tokens per question (log scale; D and E include the reused C reasoning)")
    ax.set_ylabel("MATH-500 accuracy")

    curve = ["D256", "D512", "D1024", "D2048", "C"]
    xs, ys = zip(*[pt(c) for c in curve])
    ax.plot(xs, ys, color=FT, lw=1.5, zorder=3)
    ax.plot(*zip(*[pt("B2_D1024"), pt("B2_C")]), color=BASE_S1, lw=1.5, zorder=3)
    for c in curve:
        dot(ax, *pt(c), FT)
    for c in ("E1", "E2"):
        dot(ax, *pt(c), FT, marker="^", hollow=True, size=6.4)
    for c in ("B2_C", "B2_D1024"):
        dot(ax, *pt(c), BASE_S1)
    for c in ("A", "B"):
        dot(ax, *pt(c), BASE)

    labels = {  # code: (dx pt, dy pt, ha)
        "A": (8, 0, "left"), "B": (8, 0, "left"), "B2_D1024": (-7, 7, "right"), "B2_C": (2, 9, "center"),
        "D256": (8, -1, "left"), "D512": (-8, 2, "right"), "D1024": (4, -11, "left"), "D2048": (0, 9, "center"),
        "C": (-6, -11, "center"), "E1": (9, 6, "left"), "E2": (9, -6, "left"),
    }
    for code, (dx, dy, ha) in labels.items():
        ax.annotate(code, pt(code), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=8, color=INK, fontweight="bold" if code in ("B", "C") else "normal")

    (xc, yc), (xd, yd) = pt("C"), pt("D1024")
    ax.annotate("", xy=(xd * 1.05, 45.4), xytext=(xc * 0.97, 45.4),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=INK2, lw=0.9))
    ax.text(math.sqrt(xc * xd), 46.4, "Same accuracy with 72% fewer tokens (C → D1024)",
            ha="center", va="bottom", fontsize=7.8, color=INK2)

    handles = [
        Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=BASE, markeredgecolor=SURFACE, label="Base, standard prompts (A, B)"),
        Line2D([], [], marker="o", ls="-", lw=1.5, color=BASE_S1, markersize=6, markeredgecolor=SURFACE, label="Base, s1 format (B2_D1024, B2_C)"),
        Line2D([], [], marker="o", ls="-", lw=1.5, color=FT, markersize=6, markeredgecolor=SURFACE, label="Fine-tuned: cap D256 → D2048, then natural C"),
        Line2D([], [], marker="^", ls="", markersize=6.5, markerfacecolor=SURFACE, markeredgecolor=FT, markeredgewidth=1.4, label="Fine-tuned + “Wait” (E1, E2)"),
    ]
    leg = ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=7.8, handletextpad=0.5,
                    borderaxespad=0.2, labelspacing=0.45)
    for t in leg.get_texts():
        t.set_color(INK)
    save(fig, "fig4_cost")


PAIR_LAYOUT = [
    ("Effect of fine-tuning (matched s1 format)", [
        ("B2_C", "C", "C − B2_C   natural stop"), ("B2_D1024", "D1024", "D1024 − B2_D1024   1,024 cap")]),
    ("Budget forcing vs natural stop C", [
        ("C", "D256", "D256 − C"), ("C", "D512", "D512 − C"), ("C", "D1024", "D1024 − C"),
        ("C", "D2048", "D2048 − C"), ("C", "E1", "E1 − C   (+1 Wait)"), ("C", "E2", "E2 − C   (+2 Wait)")]),
    ("Base-model prompting vs C", [
        ("C", "B", "B − C   step-by-step prompt"), ("C", "A", "A − C   direct answer")]),
]


def pair_lookup(pairs):
    return {(p["reference"], p["condition"]): p for p in pairs}


def fig_forest(pairs):
    look = pair_lookup(pairs)
    fig = plt.figure(figsize=(FULL_W, 3.05))
    ax = fig.add_axes([0.37, 0.135, 0.6, 0.85])
    style_axes(ax, "x")
    y, items = 0.0, []
    for g, rows in PAIR_LAYOUT:
        items.append(("h", y, g))
        y += 0.9
        for ref, cond, lab in rows:
            items.append(("r", y, ref, cond, lab))
            y += 0.85
        y += 0.3
    ax.set_ylim(y - 0.2, -0.55)
    ax.set_xlim(-18, 22)
    ax.set_xticks(range(-15, 21, 5))
    ax.set_xticklabels([f"{v:+d}".replace("-", "−") if v else "0" for v in range(-15, 21, 5)])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Paired accuracy difference, percentage points (95% bootstrap CI)")
    ax.axvline(0, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for it in items:
        if it[0] == "h":
            ax.text(-0.6, it[1], it[2], transform=tr, fontsize=8.5, fontweight="bold", color=INK, va="center")
            continue
        _, yy, ref, cond, lab = it
        p = look[(ref, cond)]
        d, lo, hi = float(p["difference_pp"]), float(p["ci_low_pp"]), float(p["ci_high_pp"])
        excl = lo > 0 or hi < 0
        ax.plot([lo, hi], [yy, yy], color=FT, lw=1.5, zorder=3, solid_capstyle="round")
        dot(ax, d, yy, FT, size=6.2, hollow=not excl)
        ax.text(-0.58, yy, lab, transform=tr, fontsize=8.3, color=INK2, va="center")
    handles = [Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=FT, markeredgecolor=SURFACE, label="CI excludes 0"),
               Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=SURFACE, markeredgecolor=FT, markeredgewidth=1.4, label="CI includes 0")]
    leg = ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7.8, handletextpad=0.3)
    for t in leg.get_texts():
        t.set_color(INK)
    save(fig, "fig5_paired")


def fig_subjects(subjects):
    n, corr = subjects["subject_n"], subjects["correct"]
    acc = {c: {s: 100 * corr[c][s] / n[s] for s in n} for c in corr}
    order = sorted(n, key=lambda s: -acc["B"][s])
    fig = plt.figure(figsize=(FULL_W, 2.85))
    ax = fig.add_axes([0.25, 0.14, 0.72, 0.74])
    style_axes(ax, "x")
    ax.set_xlim(0, 85)
    ax.set_xticks(range(0, 81, 20))
    ax.set_xticklabels([f"{v}%" for v in range(0, 81, 20)])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{s}  (n={n[s]})" for s in order], color=INK, fontsize=8.3)
    ax.spines["left"].set_visible(False)
    for i, s in enumerate(order):
        vals = [acc[c][s] for c in ("B", "B2_C", "C")]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=3.2, solid_capstyle="round", zorder=2)
        for c, col in (("B2_C", BASE_S1), ("C", FT), ("B", BASE)):
            dot(ax, acc[c][s], i, col, size=6.6)
    handles = [Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=col, markeredgecolor=SURFACE, label=lab)
               for col, lab in ((BASE, "Base, step-by-step prompt (B)"), (BASE_S1, "Base, s1 format (B2_C)"), (FT, "Fine-tuned (C)"))]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.995), ncol=3, frameon=False,
                     fontsize=8, handletextpad=0.3, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(INK)
    save(fig, "fig6_subjects")


RUN_ROWS = [
    ("Base model (no fine-tuning)", [("A", "Direct answer"), ("B", "Step-by-step prompt")]),
    ("Fine-tuned model", [("C", "Natural stop"), ("D256", "Cap 256"), ("D512", "Cap 512"), ("D1024", "Cap 1,024"),
                          ("D2048", "Cap 2,048"), ("E1", "+1 Wait"), ("E2", "+2 Wait")]),
]


def fig_runs(rows, run1):
    r1 = {c: 100 * v["correct"] / 500 for c, v in run1["conditions"].items()}
    fig = plt.figure(figsize=(FULL_W, 3.2))
    ax = fig.add_axes([0.30, 0.13, 0.6, 0.75])
    style_axes(ax, "x")
    y, items = 0.0, []
    for g, codes in RUN_ROWS:
        items.append(("h", y, g))
        y += 0.9
        for code, desc in codes:
            items.append(("r", y, code, desc))
            y += 0.82
        y += 0.3
    ax.set_ylim(y - 0.25, -0.55)
    ax.set_xlim(10, 62)
    ax.set_xticks(range(10, 61, 10))
    ax.set_xticklabels([f"{v}%" for v in range(10, 61, 10)])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("MATH-500 accuracy (500 questions)")
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for it in items:
        if it[0] == "h":
            ax.text(-0.48, it[1], it[2], transform=tr, fontsize=8.5, fontweight="bold", color=INK, va="center")
            continue
        _, yy, code, desc = it
        a, b = r1[code], 100 * int(rows[code]["correct"]) / 500
        ax.plot([a, b], [yy, yy], color=GRID, lw=3.2, solid_capstyle="round", zorder=2)
        dot(ax, a, yy, CONTEXT, size=6.4)
        dot(ax, b, yy, FT, size=6.4)
        ax.text(-0.48, yy, code, transform=tr, fontsize=8.3, color=INK, va="center")
        ax.text(-0.36, yy, desc, transform=tr, fontsize=8.3, color=INK2, va="center")
        ax.text(1.02, yy, f"{b - a:+.1f} pp", transform=tr, fontsize=8, color=INK2, va="center")
    ax.text(1.02, 0.0, "Change", transform=tr, fontsize=8.5, fontweight="bold", color=INK, va="center")
    handles = [Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=CONTEXT, markeredgecolor=SURFACE,
                      label="Run 1: 1 epoch, Apple M1, 4-bit base"),
               Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=FT, markeredgecolor=SURFACE,
                      label="Run 2: 5 epochs, RTX A2000, BF16 base")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.995), ncol=2, frameon=False,
                     fontsize=8, handletextpad=0.3, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(INK)
    save(fig, "fig7_runs")


# ----------------------------------------------------------------------------- tables
def esc(s):
    return html.escape(str(s))


def fmt_int(x):
    return f"{int(round(float(x))):,}"


def table_main(rows):
    setup = {"A": "Base, direct answer", "B": "Base, step-by-step prompt", "B2_C": "Base, s1 format, natural stop",
             "B2_D1024": "Base, s1 format, cap 1,024", "C": "Fine-tuned, natural stop", "D256": "Fine-tuned, cap 256",
             "D512": "Fine-tuned, cap 512", "D1024": "Fine-tuned, cap 1,024", "D2048": "Fine-tuned, cap 2,048",
             "E1": "Fine-tuned, up to 1 “Wait”", "E2": "Fine-tuned, up to 2 “Wait”s"}
    out = ['<table class="num"><thead><tr><th>Condition</th><th class="l">Setup</th><th>Correct</th>'
           '<th>Accuracy</th><th>95% CI</th><th>Mean tokens</th><th>Median tokens</th><th>No answer</th>'
           '<th>Mean latency (s)</th></tr></thead><tbody>']
    order = ["A", "B", "B2_C", "B2_D1024", "C", "D256", "D512", "D1024", "D2048", "E1", "E2"]
    for c in order:
        r = rows[c]
        k = int(r["correct"])
        lo, hi = wilson(k, 500)
        cls = {"B": ' class="hl"', "B2_C": ' class="sep"', "C": ' class="hl sep"'}.get(c, "")
        out.append(
            f'<tr{cls}><td><b>{esc(c)}</b></td><td class="l">{esc(setup[c])}</td>'
            f'<td>{k}</td><td><b>{100 * k / 500:.1f}%</b></td><td>{lo:.1f}–{hi:.1f}</td>'
            f'<td>{fmt_int(r["mean_total_generated_tokens"])}</td><td>{fmt_int(r["median_total_generated_tokens"])}</td>'
            f'<td>{100 * float(r["extraction_failure_rate"]):.1f}%</td><td>{float(r["mean_latency_seconds"]):.1f}</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


def table_paired(pairs):
    look = pair_lookup(pairs)
    out = ['<table class="num"><thead><tr><th>Comparison</th><th>Question it answers</th><th>Difference</th>'
           '<th>95% CI (pp)</th><th>Rescued</th><th>Spoiled</th></tr></thead><tbody>']
    qs = {
        ("B2_C", "C"): "Does training help at natural stop?",
        ("B2_D1024", "D1024"): "Does training help at a 1,024 cap?",
        ("C", "D256"): "Cost of a 256-token cap", ("C", "D512"): "Cost of a 512-token cap",
        ("C", "D1024"): "Cost of a 1,024-token cap", ("C", "D2048"): "Cost of a 2,048-token cap",
        ("C", "E1"): "Does one “Wait” help?", ("C", "E2"): "Do two “Wait”s help?",
        ("C", "B"): "Base CoT prompt vs fine-tuned", ("C", "A"): "Base direct answer vs fine-tuned",
    }
    first = True
    for g, rows_ in PAIR_LAYOUT:
        for j, (ref, cond, lab) in enumerate(rows_):
            p = look[(ref, cond)]
            d, lo, hi = float(p["difference_pp"]), float(p["ci_low_pp"]), float(p["ci_high_pp"])
            excl = lo > 0 or hi < 0
            sep = ' class="sep"' if (j == 0 and not first) else ""
            dtxt = f"{d:+.1f} pp".replace("-", "−")
            out.append(f'<tr{sep}><td class="l">{esc(cond)} − {esc(ref)}</td><td class="l">{esc(qs[(ref, cond)])}</td>'
                       f'<td>{"<b>" + dtxt + "</b>" if excl else dtxt}</td>'
                       f'<td>[{lo:+.1f}, {hi:+.1f}]</td><td>{p["rescued"]}</td><td>{p["spoiled"]}</td></tr>'.replace("[-", "[−").replace(", -", ", −"))
            first = False
    out.append("</tbody></table>")
    return "\n".join(out)


def table_epochs(epochs):
    out = ['<table class="num"><thead><tr><th>Epoch</th><th>Updates</th><th>Train loss</th><th>Dev NLL</th>'
           '<th>Natural delimiter</th><th>Extractable answer</th><th>Hit 8,192 ceiling</th><th>Train time (h)</th>'
           '<th>Tokens/s</th></tr></thead><tbody>']
    for r in epochs:
        e = int(r["epoch"])
        cls = ' class="hl"' if e == 5 else ""
        dev = f'{float(r["dev_nll"]):.3f}'
        if e == 2:
            dev = f"<b>{dev}</b>"
        out.append(f'<tr{cls}><td>{e}{" (primary)" if e == 5 else ""}</td><td>{int(r["updates"])}</td>'
                   f'<td>{float(r["train_loss"]):.3f}</td><td>{dev}</td>'
                   f'<td>{100 * float(r["natural_delimiter_fraction"]):.0f}%</td><td>{100 * float(r["extractable_fraction"]):.0f}%</td>'
                   f'<td>{100 * float(r["safety_ceiling_fraction"]):.0f}%</td><td>{float(r["training_seconds"]) / 3600:.2f}</td>'
                   f'<td>{float(r["training_tokens_per_second"]):.0f}</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


def table_subjects(subjects):
    n, corr = subjects["subject_n"], subjects["correct"]
    order = sorted(n, key=lambda s: -corr["B"][s] / n[s])
    out = ['<table class="num"><thead><tr><th>Subject</th><th>n</th><th>B: base, step-by-step</th>'
           '<th>B2_C: base, s1 format</th><th>C: fine-tuned</th><th>C − B2_C</th></tr></thead><tbody>']
    for s in order:
        a = {c: 100 * corr[c][s] / n[s] for c in corr}
        d = a["C"] - a["B2_C"]
        out.append(f'<tr><td class="l">{esc(s)}</td><td>{n[s]}</td><td>{a["B"]:.1f}%</td><td>{a["B2_C"]:.1f}%</td>'
                   f'<td>{a["C"]:.1f}%</td><td>{d:+.1f} pp</td></tr>'.replace("-", "−"))
    out.append(f'<tr class="sep"><td class="l"><b>All</b></td><td>500</td><td><b>56.6%</b></td><td><b>41.8%</b></td>'
               f'<td><b>41.2%</b></td><td>−0.6 pp</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


def table_runs(rows, run1):
    out = ['<table class="num"><thead><tr><th>Condition</th><th>Run 1 accuracy</th><th>Run 2 accuracy</th>'
           '<th>Change</th><th>Run 1 mean tokens</th><th>Run 2 mean tokens</th><th>Run 1 no answer</th>'
           '<th>Run 2 no answer</th></tr></thead><tbody>']
    for g, codes in RUN_ROWS:
        for j, (code, desc) in enumerate(codes):
            a = run1["conditions"][code]
            b = rows[code]
            ra, rb = 100 * a["correct"] / 500, 100 * int(b["correct"]) / 500
            sep = ' class="sep"' if (j == 0 and code == "C") else ""
            out.append(f'<tr{sep}><td class="l"><b>{code}</b> {esc(desc)}</td><td>{ra:.1f}%</td><td>{rb:.1f}%</td>'
                       f'<td>{f'{rb - ra:+.1f}'.replace('-', '−')} pp</td><td>{a["mean_total_generated_tokens"]:,.0f}</td>'
                       f'<td>{float(b["mean_total_generated_tokens"]):,.0f}</td><td>{a["extraction_failures"]}</td>'
                       f'<td>{b["extraction_failures"]}</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


# ----------------------------------------------------------------------------- build
def main():
    rows, pairs, epochs, stats, energy, subjects, run1 = load()
    # Integrity checks on the inputs the prose relies on.
    assert stats["denominator"] == 500 and all(int(r["planned"]) == 500 for r in rows.values())
    for c in ("B", "B2_C", "C"):
        assert sum(subjects["correct"][c].values()) == int(rows[c]["correct"]), c
    assert abs(energy["gpu_energy_kwh"] - 1.0931741258229968) < 1e-9

    fig_training(epochs)
    fig_accuracy(rows)
    fig_cost(rows)
    fig_forest(pairs)
    fig_subjects(subjects)
    fig_runs(rows, run1)
    print("figures written to", FIG)
    if "--figures-only" in sys.argv:
        return

    text = HTML_IN.read_text()
    for key, value in {
        "TABLE_MAIN": table_main(rows), "TABLE_PAIRED": table_paired(pairs), "TABLE_EPOCHS": table_epochs(epochs),
        "TABLE_SUBJECTS": table_subjects(subjects), "TABLE_RUNS": table_runs(rows, run1),
    }.items():
        text = text.replace(f"<!--{key}-->", value)
    left = re.findall(r"<!--TABLE_[A-Z_]+-->", text)
    assert not left, left

    from weasyprint import HTML  # imported late: needs DYLD_FALLBACK_LIBRARY_PATH on macOS

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=text, base_url=str(HTML_IN.parent)).write_pdf(PDF_OUT)
    print("PDF written to", PDF_OUT)


if __name__ == "__main__":
    main()
