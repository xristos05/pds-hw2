#!/usr/bin/env python3
"""plots.py -- the figures and tables of the report, from times.csv only.

    python3 scripts/plots.py            (pip install pandas matplotlib)

Writes figures/*.pdf and *.png, and figures/tables.md. Where a case ran more
than once, the tables give the median and the figures show every run.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

# one color per part, everywhere; validated categorical slots 1-3
COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
MARK = {1: "o", 2: "s", 3: "^"}  # identity is never color alone
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAISS = {"mnist": 1.9, "sift1m": 171, "gist1m": 381}  # README, 128 cores

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})

t = pd.read_csv(os.path.join(ROOT, "times.csv"))
real = t[t["mode"] == "overlap"]          # the runs that compute the answer
md = []                                   # tables.md, in markdown


def table(title, df, note=""):
    df = df.copy()
    for c in df.columns:   # counts stay whole numbers
        if c in ("p", "runs", "part") or str(c).endswith("(MB)"):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{int(x)}")
    md.append(f"## {title}\n\n{df.to_markdown(index=False, floatfmt='.2f')}\n")
    if note:
        md.append(note + "\n")


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


# The main configuration: the largest p that ran the main data sets with the
# thread on (64 as planned; 32 when only single-node jobs worked).
P = int(real[(real.thread == 1) & (real.data != "personal")].p.max()
        if (real.data != "personal").any() else real.p.max())
CORES = 2 * P

# ---- 1. the main runs: p = P, thread on --------------------------------
m = real[(real.p == P) & (real.thread == 1)]
main = (m.groupby(["data", "part"]).agg(total=("total", "median"), runs=("total", "size"),
                                         peak_mb=("peak_mb", "max"))
        .reset_index())
wide = main.pivot(index="data", columns="part", values="total")
wide.columns = [f"part {c} (s)" for c in wide.columns]
order = [d for d in ["mnist", "sift1m", "personal", "gist1m"] if d in wide.index]
wide = wide.loc[order]
if {"part 1 (s)", "part 2 (s)"} <= set(wide.columns):
    wide["part1/part2"] = wide["part 1 (s)"] / wide["part 2 (s)"]
if {"part 1 (s)", "part 3 (s)"} <= set(wide.columns):
    wide["part1/part3"] = wide["part 1 (s)"] / wide["part 3 (s)"]
wide["FAISS, 128 cores (s)"] = [FAISS.get(d, float("nan")) for d in wide.index]
table(f"Total time, {P} processes x 2 cores, progress thread on (median)",
      wide.reset_index(), "Total: from the start of the computation to the last process "
      "finishing, without reading the data.")
mem = main.pivot(index="data", columns="part", values="peak_mb").loc[order]
mem.columns = [f"part {c} (MB)" for c in mem.columns]
table("Peak memory of the largest process, before the output (VmHWM)",
      mem.reset_index())

# ---- 2. scaling with p: personal, thread on ------------------------------
s = real[(real.data == "personal") & (real.thread == 1)]
s = s[s.p.isin([8, 16, 32, 64])]
if not s.empty:
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for part, g in s.groupby("part"):
        med = g.groupby("p")["total"].median()
        ax.plot(med.index, med.values, color=COLOR[part], marker=MARK[part],
                markersize=6, label=f"Part {part}")
        ax.scatter(g.p, g.total, color=COLOR[part], s=10, alpha=0.5, zorder=3)
        # ideal: the smallest p's time, divided evenly
        p0 = med.index.min()
        ax.plot(med.index, med[p0] * p0 / med.index, color=COLOR[part],
                linewidth=1, linestyle=":")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ps = sorted(s.p.unique())
    ax.set_xticks(ps); ax.set_xticklabels([str(p) for p in ps])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_xlabel("processes p (2 cores each)"); ax.set_ylabel("total time (s)")
    ax.set_title("Personal data set: time as p grows (dotted: ideal)", color=INK,
                 fontsize=9, loc="left")
    ax.legend()
    save(fig, "scaling")

    sc = s.groupby(["part", "p"])["total"].median().unstack("part")
    eff = sc.copy()
    for c in sc.columns:
        p0 = sc.index.min()
        eff[c] = sc.loc[p0, c] * p0 / (sc[c] * sc.index)
    out = sc.add_prefix("part ").add_suffix(" (s)").join(
        eff.add_prefix("part ").add_suffix(" efficiency"))
    table("Personal data set as p grows (median; efficiency relative to the smallest p)",
          out.reset_index())

# ---- 3. Part 1: how much communication is hidden -----------------------------
h = t[(t.data == "personal") & (t.part == 1)]
cfg = []
for p, th, name in [(P, 1, f"{P} x 2 cores, thread on"), (P, 0, f"{P} x 2 cores, thread off"),
                    (2 * P, 0, f"{2 * P} x 1 core, thread off")]:
    g = h[(h.p == p) & (h.thread == th)].groupby("mode")
    med = g.median(numeric_only=True)
    if not {"overlap", "blocking", "comm"} <= set(med.index):
        continue
    comm_alone = med.loc["comm", "comm_avg"]          # communicate only
    left = med.loc["overlap", "comm_avg"]             # in MPI, while overlapping
    cfg.append({
        "configuration": name,
        "overlap (s)": med.loc["overlap", "total"],
        "blocking (s)": med.loc["blocking", "total"],
        "compute (s)": med.loc["blocking", "compute_avg"],
        "comm alone (s)": comm_alone,
        "in MPI, overlap (s)": left,
        "hidden": max(0.0, 1 - left / comm_alone) if comm_alone > 0 else float("nan"),
    })
if cfg:
    cfg = pd.DataFrame(cfg)
    table(f"Part 1, personal data set, same {CORES} cores: communication hidden",
          cfg, "compute: time in the kernel (blocking run); comm alone: the ring with no "
          "computation; in MPI, overlap: posting + waiting in the real run; hidden = "
          "1 - (in MPI, overlap) / (comm alone).")
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    y = range(len(cfg))
    ax.barh([i + 0.2 for i in y], cfg["compute (s)"], height=0.36, color=COLOR[1],
            label="compute")
    ax.barh([i + 0.2 for i in y], cfg["in MPI, overlap (s)"], left=cfg["compute (s)"],
            height=0.36, color=COLOR[2], label="in MPI (not hidden)")
    ax.barh([i - 0.2 for i in y], cfg["comm alone (s)"], height=0.36, color=INK2,
            label="communication alone")
    ax.set_yticks(list(y)); ax.set_yticklabels(cfg["configuration"])
    ax.invert_yaxis(); ax.set_xlabel("time per process (s)")
    ax.set_title("Part 1: where the time goes (personal data set)", color=INK,
                 fontsize=9, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.28), ncol=3, fontsize=8)
    save(fig, "hiding")

# ---- 4. variation on a shared cluster ------------------------------------------
v = real[(real.data == "personal") & (real.part == 3) & (real.p == P) & (real.thread == 1)]
if len(v) >= 2:
    table(f"Part 3, personal, {P} x 2 cores: the same run, repeated",
          pd.DataFrame([{"runs": len(v), "min (s)": v.total.min(), "median (s)": v.total.median(),
                         "max (s)": v.total.max(), "std (s)": v.total.std(),
                         "std / mean": v.total.std() / v.total.mean()}]))

with open(os.path.join(OUT, "tables.md"), "w") as f:
    f.write("# Tables (made by scripts/plots.py from times.csv)\n\n" + "\n".join(md))
print(f"wrote {OUT}/tables.md and the figures", file=sys.stderr)
