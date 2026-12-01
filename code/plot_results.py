"""Vẽ biểu đồ kết quả thực nghiệm GVE-Louvain từ các tệp CSV trong results/.

Cách dùng:  python plot_results.py results results/figures
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/figures")
OUT.mkdir(parents=True, exist_ok=True)

GRAPHS = [  # (tên tệp, nhãn hiển thị, màu, marker) - màu theo thứ tự cố định
    ("asia_osm", "asia_osm (đường bộ)", "#257de0", "o"),
    ("com-LiveJournal", "com-LiveJournal (xã hội)", "#f47230", "s"),
    ("indochina-2004", "indochina-2004 (web)", "#00b894", "^"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
})


def load(name):
    p = RES / f"{name}.csv"
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        return [{k: float(v) if k != "Graph" else v for k, v in r.items()} for r in csv.DictReader(f)]


data = {g: load(g) for g, *_ in GRAPHS}
data = {g: d for g, d in data.items() if d}

# ---------------- Hình 1: tăng tốc theo số luồng ----------------
fig, ax = plt.subplots(figsize=(6.0, 3.4))
threads = [1, 2, 4, 8]
ax.plot(threads, threads, color="#c8c8c8", lw=1.2, ls="--", zorder=1)
ax.text(5.2, 5.9, "lý tưởng", color=TEXT2, fontsize=8.5, rotation=0)
paper = [1.6 ** math.log2(t) for t in threads]
ax.plot(threads, paper, color="#888888", lw=1.4, ls=":", zorder=1)
ax.text(8.25, paper[-1], "bài báo\n(≈1,6×/nhân đôi)", color=TEXT2, fontsize=8.5, va="center")
for g, label, color, mk in GRAPHS:
    if g not in data:
        continue
    rows = data[g]
    x = [int(r["Threads"]) for r in rows]
    y = [r["Speedup_All"] for r in rows]
    ax.plot(x, y, color=color, lw=2, marker=mk, ms=6.5, mec="white", mew=1.2, zorder=3, label=label)
ax.set_xscale("log", base=2)
ax.set_xticks(threads, [str(t) for t in threads])
ax.set_xlim(0.85, 8.6)
ax.set_ylim(0.8, 8.4)
ax.set_xlabel("Số luồng")
ax.set_ylabel("Hệ số tăng tốc $S_p$")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.axvspan(4.15, 8.6, color="#f3f3f3", zorder=0)
ax.text(5.9, 7.9, "siêu phân luồng (HT)", color=TEXT2, fontsize=8, ha="center")
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "speedup.pdf")
plt.close(fig)

# ---------------- Hình 2: tăng tốc theo pha ở 8 luồng ----------------
fig, ax = plt.subplots(figsize=(6.0, 2.9))
phases = [("Speedup_Move", "Di chuyển"), ("Speedup_Agg", "Tổng hợp"), ("Speedup_Others", "Khác")]
present = [g for g in GRAPHS if g[0] in data]
w = 0.8 / max(1, len(present))
for gi, (g, label, color, _) in enumerate(present):
    row = [r for r in data[g] if int(r["Threads"]) == 8][0]
    xs = [pi + (gi - (len(present) - 1) / 2) * w for pi in range(len(phases))]
    vals = [row[k] for k, _ in phases]
    ax.bar(xs, vals, width=w - 0.03, color=color, label=label, zorder=2)
    for xx, v in zip(xs, vals):
        ax.text(xx, v + 0.06, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8, color=TEXT)
ax.set_xticks(range(len(phases)), [n for _, n in phases])
ax.set_ylabel("Tăng tốc ở 8 luồng")
ax.set_ylim(0, 4.3)
ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
ax.legend(frameon=False, fontsize=8.5, ncol=len(present), loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "phase_speedup.pdf")
plt.close(fig)

# ---------------- Hình 3: tỷ trọng thời gian theo pha ----------------
PH = [("Move(%)", "Di chuyển", "#257de0"), ("Agg(%)", "Tổng hợp", "#f47230"), ("Others(%)", "Khác", "#9a9a9a")]
rows_lbl, rows_val = [], []
for g, label, *_ in present:
    for t in (1, 8):
        r = [x for x in data[g] if int(x["Threads"]) == t][0]
        rows_lbl.append(f"{g}, {t} luồng")
        rows_val.append([r[k] for k, *_ in PH])
fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(rows_lbl) + 0.9))
y = list(range(len(rows_lbl)))[::-1]
left = [0.0] * len(rows_lbl)
for pi, (_, name, color) in enumerate(PH):
    vals = [rv[pi] for rv in rows_val]
    ax.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.66, label=name)
    for yy, l, v in zip(y, left, vals):
        if v >= 8:
            ax.text(l + v / 2, yy, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
    left = [a + b for a, b in zip(left, vals)]
ax.set_yticks(y, rows_lbl, fontsize=8.5)
ax.set_xlim(0, 100)
ax.set_xlabel("Tỷ trọng thời gian (%)")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(OUT / "phases.pdf")
plt.close(fig)
print("saved to", OUT)
