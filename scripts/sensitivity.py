#!/usr/bin/env python3
"""Parameter-sensitivity analysis for the confidence gate: threshold and weights.

The paper filters users at confidence >= 0.3, with confidence = 0.5*volume +
0.3*recency + 0.2*lifespan. Neither number was tuned, and a reviewer is entitled to ask
whether the results depend on them. This script answers that by re-running the whole
scoring pipeline -- gate, pooled fit, prevalence, significance test -- across a grid of
thresholds and weightings, from the per-window dumps written by scripts/dump_windows.py.

Because confidence is only an inclusion gate and never enters the archetype scores, the
sweep needs no archive pass: for every (weights, threshold) it re-selects users, refits the
pooled embedding on the retained users exactly as make_figures does, and recomputes the
headline statistic of the paper, the pre- to first-post-window change in prevalence
(accounts per 100k above the common bar), per event and axis, with its two-proportion test.

What "stable" means here
------------------------
The paper's claim is comparative: coordinated prevalence rises far more at the abrupt
shocks (E1, E3) than at the diffuse policy events (E2, E4), and E1 is the largest response
on every axis. The sweep reports, for each configuration, the fold change per event and
whether that ordering holds. If the ordering and the significance pattern survive every
configuration, the conclusion does not rest on the chosen numbers, whatever the exact
magnitudes do. Magnitudes are reported too, honestly: they are expected to move with the
threshold, since a looser gate admits barely-observed newcomers.

Outputs
-------
    sensitivity.csv      long format: one row per (weights, threshold, event, axis)
    sensitivity_summary.txt   ordering / significance stability across the grid
    fig_sensitivity.pdf  coordinated fold change vs threshold, per event, with the
                         spread across weightings shown as a band

Usage
-----
    python scripts/sensitivity.py figures/dump --out figures/
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from arles.embedding import AXES, fit_pooled  # noqa: E402
from arles.features import combine_confidence, DEFAULT_CONFIDENCE_WEIGHTS  # noqa: E402
from arles.prevalence import COMMON_BAR  # noqa: E402

import importlib.util  # noqa: E402

_PT = Path(__file__).resolve().parent / "prevalence_test.py"
_spec = importlib.util.spec_from_file_location("prevalence_test", _PT)
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)

#: The grid. Thresholds bracket the paper's 0.3 on both sides, including no gate at all.
DEFAULT_THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)

#: Weightings to compare against the paper's (0.5, 0.3, 0.2). Each moves the emphasis to
#: a different ingredient; "volume only" is the simplest possible gate.
WEIGHT_CONFIGS = {
    "default (0.5, 0.3, 0.2)": DEFAULT_CONFIDENCE_WEIGHTS,
    "volume only (1, 0, 0)": (1.0, 0.0, 0.0),
    "uniform (1/3, 1/3, 1/3)": (1 / 3, 1 / 3, 1 / 3),
    "recency-heavy (0.2, 0.6, 0.2)": (0.2, 0.6, 0.2),
    "lifespan-heavy (0.2, 0.2, 0.6)": (0.2, 0.2, 0.6),
}

#: The paper's event ordering claim: abrupt shocks respond more than diffuse events.
ABRUPT = ("E1", "E3")
DIFFUSE = ("E2", "E4")


def load_dump(dump_dir):
    """All windows from a dump directory, in manifest order."""
    dump_dir = Path(dump_dir)
    manifest = json.loads((dump_dir / "manifest.json").read_text())
    windows = []
    for m in manifest:
        z = np.load(dump_dir / m["file"])
        windows.append({
            "event": m["event"], "window": m["window"],
            "X": z["X"].astype(np.float64),
            "volume": z["volume"].astype(np.float64),
            "recency": z["recency"].astype(np.float64),
            "lifespan": z["lifespan"].astype(np.float64),
        })
    return windows


def evaluate(windows, weights, threshold, bar=COMMON_BAR, post_window=2):
    """One configuration: gate, pooled fit, prevalence pre vs post, per event and axis.

    Returns (rows, retained_fraction). Each row is a dict for one (event, axis).
    """
    kept = []
    n_total = n_kept = 0
    for w in windows:
        conf = combine_confidence(w["volume"], w["recency"], w["lifespan"], weights)
        mask = conf >= threshold
        kept.append(w["X"][mask])
        n_total += mask.size
        n_kept += int(mask.sum())

    nonempty = [X for X in kept if X.shape[0]]
    if not nonempty:
        return [], 0.0
    emb = fit_pooled(nonempty)
    Zs = [emb.transform(X) if X.shape[0] else np.zeros((0, 3)) for X in kept]

    by_key = {(w["event"], w["window"]): Z for w, Z in zip(windows, Zs)}
    events = []
    for w in windows:
        if w["event"] not in events:
            events.append(w["event"])

    rows = []
    for ev in events:
        Zpre, Zpost = by_key.get((ev, 1)), by_key.get((ev, post_window))
        if Zpre is None or Zpost is None:
            continue
        for a, axis in enumerate(AXES):
            c1 = int((Zpre[:, a] >= bar).sum())
            c2 = int((Zpost[:, a] >= bar).sum())
            z, p, r1, r2 = pt.two_proportion(c1, Zpre.shape[0], c2, Zpost.shape[0])
            rows.append({
                "event": ev, "axis": axis,
                "n_pre": Zpre.shape[0], "n_post": Zpost.shape[0],
                "rate_pre_per_100k": r1, "rate_post_per_100k": r2,
                "fold": (r2 / r1) if r1 > 0 else float("nan"),
                "z": z, "p_value": p,
            })
    return rows, (n_kept / n_total if n_total else 0.0)


def sweep(windows, thresholds=DEFAULT_THRESHOLDS, weight_configs=WEIGHT_CONFIGS,
          bar=COMMON_BAR):
    """Every (weights, threshold) on the grid. Returns a flat list of row dicts."""
    out = []
    for wname, weights in weight_configs.items():
        for thr in thresholds:
            rows, retained = evaluate(windows, weights, thr, bar)
            for r in rows:
                r.update({
                    "weights": wname, "w_volume": weights[0], "w_recency": weights[1],
                    "w_lifespan": weights[2], "threshold": thr,
                    "retained_fraction": retained,
                })
                out.append(r)
    return out


def ordering_holds(rows_one_config, axis="coordinated", alpha=0.001):
    """Does this configuration reproduce the paper's coordinated-axis pattern?

    Every abrupt event's fold must exceed every diffuse event's fold, and the abrupt
    events must be significant. That is the claim, stated as a testable predicate.
    """
    fold = {r["event"]: r["fold"] for r in rows_one_config if r["axis"] == axis}
    pval = {r["event"]: r["p_value"] for r in rows_one_config if r["axis"] == axis}
    if not all(e in fold for e in ABRUPT + DIFFUSE):
        return False
    order = all(fold[a] > fold[d] for a in ABRUPT for d in DIFFUSE)
    sig = all(pval[a] < alpha for a in ABRUPT)
    return bool(order and sig and np.isfinite(list(fold.values())).all())


def summarise(all_rows, thresholds, weight_configs):
    """Stability of the ordering and the spread of the folds across the grid."""
    lines = []
    configs = [(w, t) for w in weight_configs for t in thresholds]
    held = 0
    for w, t in configs:
        sub = [r for r in all_rows if r["weights"] == w and r["threshold"] == t]
        if ordering_holds(sub):
            held += 1
    lines.append(f"Coordinated-axis ordering (E1, E3 > E2, E4; E1, E3 significant) "
                 f"holds in {held}/{len(configs)} configurations.")

    lines.append("")
    lines.append("Coordinated fold change (pre -> first post window), by event:")
    for ev in ("E1", "E2", "E3", "E4"):
        folds = [r["fold"] for r in all_rows
                 if r["event"] == ev and r["axis"] == "coordinated"
                 and np.isfinite(r["fold"])]
        if not folds:
            continue
        f = np.array(folds)
        default = [r["fold"] for r in all_rows
                   if r["event"] == ev and r["axis"] == "coordinated"
                   and r["weights"].startswith("default") and r["threshold"] == 0.3]
        d = f"{default[0]:.2f}" if default else "n/a"
        lines.append(f"  {ev}: paper (0.3, default weights) = {d}x; across grid "
                     f"min {f.min():.2f}x, max {f.max():.2f}x, "
                     f"CV {f.std() / f.mean():.2f}")

    lines.append("")
    lines.append("Retained fraction of users by threshold (default weights):")
    for t in thresholds:
        rf = [r["retained_fraction"] for r in all_rows
              if r["weights"].startswith("default") and r["threshold"] == t]
        if rf:
            lines.append(f"  threshold {t:.1f}: {100 * rf[0]:.1f}% retained")
    return "\n".join(lines)


def _fold_cell(rows, event, alpha=0.001):
    r = next((x for x in rows if x["event"] == event and x["axis"] == "coordinated"),
             None)
    if r is None or not np.isfinite(r["fold"]):
        return "--"
    star = "$^{*}$" if r["p_value"] < alpha else ""
    return f"{r['fold']:.1f}{star}"


def write_latex_table(all_rows, thresholds, weight_configs, path):
    """The appendix table, in the paper's own tabular style, generated from the sweep so
    that nothing is transcribed by hand.

    Two blocks: the threshold sweep at the paper's weights, and the weight sweep at the
    paper's threshold. Cells are the coordinated prevalence fold (pre to first post
    window); a star marks p < 0.001 on the two-proportion test.
    """
    default_name = next(n for n in weight_configs if n.startswith("default"))
    lines = []
    lines.append(r"\begin{table}[!h]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{|l|r|r|r|r|r|}")
    lines.append(r"\hline")
    lines.append(r"Configuration & Kept & E1 & E2 & E3 & E4 \\ \hline \hline")

    lines.append(r"\multicolumn{6}{|l|}{\emph{Threshold, at weights (0.5, 0.3, 0.2)}} \\ \hline")
    for t in thresholds:
        sub = [r for r in all_rows if r["weights"] == default_name and r["threshold"] == t]
        if not sub:
            continue
        kept = f"{100 * sub[0]['retained_fraction']:.0f}\\%"
        mark = r" $\leftarrow$" if abs(t - 0.3) < 1e-9 else ""
        lines.append(
            f"$\\mathrm{{conf}} \\ge {t:.1f}${mark} & {kept} & "
            + " & ".join(_fold_cell(sub, e) for e in ("E1", "E2", "E3", "E4"))
            + r" \\ \hline"
        )

    lines.append(r"\hline")
    lines.append(r"\multicolumn{6}{|l|}{\emph{Weights $(v, r, \ell)$, at threshold 0.3}} \\ \hline")
    for wname, w in weight_configs.items():
        sub = [r for r in all_rows if r["weights"] == wname and abs(r["threshold"] - 0.3) < 1e-9]
        if not sub:
            continue
        kept = f"{100 * sub[0]['retained_fraction']:.0f}\\%"
        label = f"({w[0]:.2g}, {w[1]:.2g}, {w[2]:.2g})"
        mark = r" $\leftarrow$" if wname == default_name else ""
        lines.append(
            f"{label}{mark} & {kept} & "
            + " & ".join(_fold_cell(sub, e) for e in ("E1", "E2", "E3", "E4"))
            + r" \\ \hline"
        )

    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Sensitivity of the coordinated-prevalence result to the confidence "
        r"gate. Cells give the fold change in coordinated prevalence from the pre-event "
        r"to the first post-event window; $^{*}$ marks $p<0.001$ (two-proportion test). "
        r"``Kept'' is the share of observed users retained by the gate. The arrow marks "
        r"the configuration used in the paper.}"
    )
    lines.append(r"\label{tab:sensitivity}")
    lines.append(r"\end{table}")
    Path(path).write_text("\n".join(lines) + "\n")


def plot(all_rows, thresholds, weight_configs, path):
    """Coordinated fold vs threshold, one line per event (default weights), with the
    min-max spread across weightings as a band. The paper's threshold is marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"E1": "#0173B2", "E2": "#DE8F05", "E3": "#029E73", "E4": "#D55E00"}
    marker = {"E1": "o", "E2": "s", "E3": "^", "E4": "D"}
    style = {"figure.dpi": 300, "savefig.dpi": 300, "font.size": 10,
             "axes.facecolor": "white", "axes.edgecolor": "#b0b0b0",
             "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#d7d7d7",
             "grid.linestyle": "-", "grid.linewidth": 0.5, "grid.alpha": 0.7}

    def folds(ev, wname):
        return [next((r["fold"] for r in all_rows
                      if r["event"] == ev and r["axis"] == "coordinated"
                      and r["weights"] == wname and r["threshold"] == t), np.nan)
                for t in thresholds]

    default_name = next(n for n in weight_configs if n.startswith("default"))
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(4.6, 3.1))
        xs = list(thresholds)
        for ev in ("E1", "E2", "E3", "E4"):
            per_w = np.array([folds(ev, w) for w in weight_configs])  # (n_w, n_t)
            lo, hi = np.nanmin(per_w, axis=0), np.nanmax(per_w, axis=0)
            ax.fill_between(xs, lo, hi, color=colour[ev], alpha=0.15, linewidth=0)
            ax.plot(xs, folds(ev, default_name), color=colour[ev], marker=marker[ev],
                    label=ev, linewidth=1.8, markersize=5, markeredgewidth=0, zorder=3)
        ax.axvline(0.3, color="#666666", linestyle=":", linewidth=1.1, zorder=1)
        ax.axhline(1.0, color="#999999", linewidth=0.8, zorder=1)
        ax.set_yscale("log")
        ax.set_xlabel("confidence threshold")
        ax.set_ylabel("coordinated prevalence fold\n(pre to first post window)")
        ax.set_xticks(xs)
        ax.set_axisbelow(True)
        # Legend above the axes, as in the paper's main figure, so it never sits on a
        # line whatever the real folds turn out to be.
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
                  frameon=False, fontsize=9, columnspacing=1.6, handletextpad=0.4)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dump", help="directory written by scripts/dump_windows.py")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    args = ap.parse_args()

    thresholds = tuple(float(t) for t in args.thresholds.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    windows = load_dump(args.dump)
    print(f"loaded {len(windows)} windows from {args.dump}")

    rows = sweep(windows, thresholds, WEIGHT_CONFIGS)

    fields = ["weights", "w_volume", "w_recency", "w_lifespan", "threshold",
              "retained_fraction", "event", "axis", "n_pre", "n_post",
              "rate_pre_per_100k", "rate_post_per_100k", "fold", "z", "p_value"]
    with open(out / "sensitivity.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r[k] for k in fields})

    summary = summarise(rows, thresholds, WEIGHT_CONFIGS)
    (out / "sensitivity_summary.txt").write_text(summary + "\n")
    print("\n" + summary)

    plot(rows, thresholds, WEIGHT_CONFIGS, out / "fig_sensitivity.pdf")
    write_latex_table(rows, thresholds, WEIGHT_CONFIGS, out / "sensitivity_table.tex")
    print(f"\nwritten: {out / 'sensitivity.csv'}, {out / 'sensitivity_summary.txt'}, "
          f"{out / 'fig_sensitivity.pdf'}, {out / 'sensitivity_table.tex'}")


if __name__ == "__main__":
    main()
