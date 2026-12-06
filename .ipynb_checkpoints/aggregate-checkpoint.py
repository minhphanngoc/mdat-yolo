#!/usr/bin/env python3
"""Aggregate the headline numbers of every results_paper_* folder into tables and a figure.

Usage (project root):  python3 aggregate.py [--root .] [--out aggregate_out]

Folder naming:  results_paper_<cond>            seed 42, patience 10
                results_paper_<cond>_seed<s>    seed s,  patience 10
                results_paper_<cond>_seed<s>_p30 / _p50   patience 30 / 50
Reads the first 'Baseline YOLOv5' and 'MDAT-YOLO (full)' rows of each report.md:
columns 3 and 4 are mAP@0.5 and mAP@[.5:.95] (x100).
Writes: runs.csv, summary.md, gap_vs_patience.png (if matplotlib is installed).
"""
import argparse, csv, re, statistics as st
from pathlib import Path

CONDS = ["fog", "dark", "rain"]
PAT_RE = re.compile(r"^results_paper_(fog|dark|rain)(?:_seed(\d+))?(?:_p(\d+))?$")


def headline(report):
    base = full = None
    for line in report.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        try:
            if cells[0].startswith("Baseline YOLOv5") and base is None:
                base = (float(cells[2]), float(cells[3]))
            elif cells[0].startswith("MDAT-YOLO (full)") and full is None:
                full = (float(cells[2]), float(cells[3]))
        except ValueError:
            continue  # per-class tables have 0-1 values in other positions
    return base, full


def collect(root):
    rows = []
    for d in sorted(Path(root).glob("results_paper_*")):
        m = PAT_RE.match(d.name)
        rep = d / "report.md"
        if not m or not rep.exists():
            continue
        cond, seed, pat = m.group(1), int(m.group(2) or 42), int(m.group(3) or 10)
        b, f = headline(rep)
        if b and f:
            rows.append(dict(cond=cond, seed=seed, patience=pat, b50=b[0], b5095=b[1], f50=f[0], f5095=f[1],
                             gap50=round(f[0] - b[0], 2), gap5095=round(f[1] - b[1], 2), folder=d.name))
    return rows


def ms(v):
    return f"{st.mean(v):.1f} ± {st.stdev(v) if len(v) > 1 else 0:.1f}"


def summary(rows):
    out = []
    pats = sorted({r["patience"] for r in rows})
    out.append("| Patience | Condition | Runs | Baseline mAP@0.5 | Full mAP@0.5 | Gap mAP@0.5 | Full below baseline | Gap mAP@[.5:.95] |")
    out.append("|---|---|---|---|---|---|---|---|")
    for p in pats:
        for c in CONDS + ["all"]:
            sel = [r for r in rows if r["patience"] == p and (c == "all" or r["cond"] == c)]
            if not sel:
                continue
            g = [r["gap50"] for r in sel]
            out.append(f"| {p} | {c} | {len(sel)} | {ms([r['b50'] for r in sel])} | {ms([r['f50'] for r in sel])} | "
                       f"{st.mean(g):+.2f} | {sum(x < 0 for x in g)}/{len(g)} | {st.mean([r['gap5095'] for r in sel]):+.2f} |")
    return "\n".join(out)


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pats = sorted({r["patience"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    colors = {"fog": "#2F6FB0", "dark": "#8A94A3", "rain": "#C9501C"}
    for ax, key, title in ((axes[0], "gap50", "mAP@0.5"), (axes[1], "gap5095", "mAP@[.5:.95]")):
        for i, c in enumerate(CONDS):
            for j, p in enumerate(pats):
                v = [r[key] for r in rows if r["cond"] == c and r["patience"] == p]
                x = j + (i - 1) * 0.18
                ax.scatter([x] * len(v), v, s=22, color=colors[c], alpha=0.55)
                if v:
                    ax.scatter([x], [st.mean(v)], marker="_", s=420, color=colors[c], linewidths=2.5,
                               label=c if j == 0 else None)
        allm = [st.mean([r[key] for r in rows if r["patience"] == p]) for p in pats]
        ax.plot(range(len(pats)), allm, color="black", lw=1.5, marker="o", label="mean of all runs")
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(pats)), [str(p) for p in pats])
        ax.set_xlabel("early-stopping patience (epochs)")
        ax.set_ylabel(f"full − baseline, {title}")
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("MDAT-YOLO gap to the baseline vs. training patience (dots: seeds, bars: condition means)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="aggregate_out")
    a = ap.parse_args()
    rows = collect(a.root)
    if not rows:
        raise SystemExit("no results_paper_*/report.md found under " + a.root)
    out = Path(a.out); out.mkdir(exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "summary.md").write_text(summary(rows) + "\n")
    print(summary(rows))
    try:
        figure(rows, out / "gap_vs_patience.png"); print("figure ->", out / "gap_vs_patience.png")
    except ImportError:
        print("matplotlib not installed: tables only")
