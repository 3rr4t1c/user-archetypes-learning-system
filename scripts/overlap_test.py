#!/usr/bin/env python3
"""Does the pre/post prevalence test depend on the users present in both windows?

scripts/prevalence_test.py compares the pre-event window with the first post-event window
by a two-proportion z-test on two cross-sections. Users who pass the confidence gate in
both windows are counted in both samples, so the samples are not fully independent. This
script quantifies that overlap and repeats the comparison in three ways that do not rely
on the independence assumption:

    full         the published test: all gated users of each window (reference)
    adjusted     the same two rates, but the standard error includes the covariance
                 contributed by the common users (z-test for partially overlapping
                 samples, Derrick et al. 2015; unpooled variance)
    disjoint     common users removed from both windows: users only in the pre window
                 against users only in the post window (independent samples)
    incumbents   common users only, each paired with itself (McNemar test on the
                 above-bar indicator)

It needs only the per-window dumps written by scripts/dump_windows.py and the frozen fit
(figures/archetype_fit.json), so no archive pass is required.

Outputs
-------
    overlap_test.csv     one row per (event, axis), all four comparisons
    overlap_table.tex    the appendix table (coordinated axis), generated from the same
                         rows so that nothing is transcribed by hand

Usage
-----
    python scripts/overlap_test.py figures/dump --fit figures/archetype_fit.json \
        --out figures/overlap_test.csv --tex figures/overlap_table.tex
"""

import argparse
import csv
import sys
from math import erf, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from arles.embedding import AXES, ArchetypeEmbedder  # noqa: E402
from arles.features import combine_confidence, DEFAULT_CONFIDENCE_WEIGHTS  # noqa: E402
from arles.prevalence import COMMON_BAR  # noqa: E402


def _p_two_sided(z):
    return 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2))))


def pooled_z(c1, n1, c2, n2):
    """The published pooled two-proportion z-test. Returns (z, p)."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    pool = (c1 + c2) / (n1 + n2)
    se = sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    z = (c2 / n2 - c1 / n1) / se if se > 0 else 0.0
    return z, _p_two_sided(z)


def overlap_adjusted_z(c1, n1, c2, n2, n12, both, pre_c, post_c):
    """z-test for two proportions from partially overlapping samples.

    Var(p2 - p1) = p1 q1 / n1 + p2 q2 / n2 - 2 n12 cov / (n1 n2), where cov is the
    covariance of the pre and post indicators among the n12 common users. Returns
    (z_unpooled_independent, z_adjusted, p_adjusted): the first ignores the overlap but
    uses the same unpooled variance, so the two are directly comparable.
    """
    p1, p2 = c1 / n1, c2 / n2
    v_ind = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
    cov = both / n12 - (pre_c / n12) * (post_c / n12) if n12 else 0.0
    v_adj = v_ind - 2.0 * n12 * cov / (n1 * n2)
    z_ind = (p2 - p1) / sqrt(v_ind) if v_ind > 0 else 0.0
    z_adj = (p2 - p1) / sqrt(v_adj) if v_adj > 0 else 0.0
    return z_ind, z_adj, _p_two_sided(z_adj)


def mcnemar(b, c):
    """McNemar z (no continuity correction) for b = below->above, c = above->below."""
    if b + c == 0:
        return 0.0, 1.0
    z = (b - c) / sqrt(b + c)
    return z, _p_two_sided(z)


def load_window(dump_dir, event, window, emb, threshold, weights, bar):
    """(ids, above) for the gated users of one window; above is (n, 3) bool."""
    z = np.load(Path(dump_dir) / f"{event}_w{window}.npz")
    conf = combine_confidence(
        z["volume"].astype(np.float64), z["recency"].astype(np.float64),
        z["lifespan"].astype(np.float64), weights,
    )
    mask = conf >= threshold
    ids = z["ids"][mask]
    Z = emb.transform(z["X"][mask].astype(np.float64))
    return ids, Z >= bar


def run(dump_dir, emb, events=("E1", "E2", "E3", "E4"), post_window=2,
        threshold=0.3, weights=DEFAULT_CONFIDENCE_WEIGHTS, bar=COMMON_BAR, verbose=True):
    rows = []
    for ev in events:
        if verbose:
            print(f"[{ev}] loading window 1 and window {post_window} ...", flush=True)
        ids1, a1 = load_window(dump_dir, ev, 1, emb, threshold, weights, bar)
        ids2, a2 = load_window(dump_dir, ev, post_window, emb, threshold, weights, bar)
        _, i1, i2 = np.intersect1d(ids1, ids2, assume_unique=True, return_indices=True)
        only1 = np.ones(ids1.size, dtype=bool); only1[i1] = False
        only2 = np.ones(ids2.size, dtype=bool); only2[i2] = False
        n1, n2, n12 = ids1.size, ids2.size, i1.size
        if verbose:
            print(f"[{ev}] pre {n1:,}  post {n2:,}  common {n12:,} "
                  f"({100 * n12 / n1:.1f}% of pre, {100 * n12 / n2:.1f}% of post)",
                  flush=True)
        for a, axis in enumerate(AXES):
            x1, x2 = a1[:, a], a2[:, a]
            c1, c2 = int(x1.sum()), int(x2.sum())
            p1c, p2c = x1[i1], x2[i2]
            both = int((p1c & p2c).sum())
            pre_c, post_c = int(p1c.sum()), int(p2c.sum())
            z_full, p_full = pooled_z(c1, n1, c2, n2)
            z_ind, z_adj, p_adj = overlap_adjusted_z(
                c1, n1, c2, n2, n12, both, pre_c, post_c)
            d1, m1 = int(x1[only1].sum()), int(only1.sum())
            d2, m2 = int(x2[only2].sum()), int(only2.sum())
            z_dis, p_dis = pooled_z(d1, m1, d2, m2)
            z_mc, p_mc = mcnemar(post_c - both, pre_c - both)
            r = lambda c, n: 1e5 * c / n if n else float("nan")
            fold = lambda u, v: (v / u) if u else float("nan")
            rows.append({
                "event": ev, "axis": axis,
                "n_pre": n1, "n_post": n2, "n_common": n12,
                "common_share_pre": n12 / n1, "common_share_post": n12 / n2,
                "full_pre_per_100k": r(c1, n1), "full_post_per_100k": r(c2, n2),
                "full_fold": fold(r(c1, n1), r(c2, n2)),
                "full_z": z_full, "full_p": p_full,
                "unpooled_z_ignoring_overlap": z_ind,
                "adjusted_z": z_adj, "adjusted_p": p_adj,
                "disjoint_n_pre": m1, "disjoint_n_post": m2,
                "disjoint_pre_per_100k": r(d1, m1), "disjoint_post_per_100k": r(d2, m2),
                "disjoint_fold": fold(r(d1, m1), r(d2, m2)),
                "disjoint_z": z_dis, "disjoint_p": p_dis,
                "incumbent_pre_per_100k": r(pre_c, n12),
                "incumbent_post_per_100k": r(post_c, n12),
                "incumbent_fold": fold(r(pre_c, n12), r(post_c, n12)),
                "incumbent_became_above": post_c - both,
                "incumbent_became_below": pre_c - both,
                "mcnemar_z": z_mc, "mcnemar_p": p_mc,
            })
    return rows


def _cell(fold, z, p, alpha=0.001):
    """'fold (z)' with a star when p < alpha; '--' when the fold is undefined."""
    if fold != fold:  # NaN: nothing above the bar in the pre sample
        return "--"
    star = "$^{*}$" if p < alpha else ""
    return f"{fold:.1f}{star} ({z:.1f})"


def write_latex_table(rows, path, axis="coordinated"):
    """The appendix table for one axis, in the style of sensitivity_table.tex.

    One line per event: the share of common users, then fold change and z for the
    published test, the overlap-adjusted z, the comparison with common users removed,
    and the comparison on common users only.
    """
    sub = [r for r in rows if r["axis"] == axis]
    z_ind = ", ".join(f"{r['unpooled_z_ignoring_overlap']:.1f}" for r in sub)
    lines = [
        r"\begin{table}[!h]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{|l|r|r|r|r|r|}",
        r"\hline",
        r"Event & Common & All users & $z_{\mathrm{adj}}$ & Removed & Common only "
        r"\\ \hline \hline",
    ]
    for r in sub:
        share = (f"{100 * r['common_share_pre']:.0f}\\% / "
                 f"{100 * r['common_share_post']:.0f}\\%")
        lines.append(
            f"\\emph{{{r['event']}}} & {share} & "
            f"{_cell(r['full_fold'], r['full_z'], r['full_p'])} & "
            f"{r['adjusted_z']:.1f} & "
            f"{_cell(r['disjoint_fold'], r['disjoint_z'], r['disjoint_p'])} & "
            f"{_cell(r['incumbent_fold'], r['mcnemar_z'], r['mcnemar_p'])} "
            r"\\ \hline"
        )
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Effect of the accounts common to both windows on the pre/post "
        f"comparison of {axis} prevalence. "
        r"``Common'' is the share of the pre-event / post-event sample observed in both "
        r"windows. Cells give the fold change with the test statistic in parentheses; "
        r"$^{*}$ marks $p<0.001$. ``All users'' is the test of the main text; "
        r"$z_{\mathrm{adj}}$ is the same comparison with the variance corrected for the "
        r"overlap (unpooled variance; without the correction the same statistic is "
        f"{z_ind}); "
        r"``Removed'' compares accounts observed only before with accounts observed only "
        r"after; ``Common only'' compares the common accounts with themselves (McNemar "
        r"test).}"
    )
    lines.append(r"\label{tab:overlap}")
    lines.append(r"\end{table}")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", nargs="?", default="figures/dump")
    ap.add_argument("--fit", default="figures/archetype_fit.json",
                    help="frozen pooled fit written by make_figures")
    ap.add_argument("--out", default="figures/overlap_test.csv")
    ap.add_argument("--tex", default="figures/overlap_table.tex",
                    help="appendix table (coordinated axis); empty string to skip")
    ap.add_argument("--post-window", type=int, default=2)
    ap.add_argument("--min-confidence", type=float, default=0.3)
    args = ap.parse_args()

    emb = ArchetypeEmbedder.from_json(Path(args.fit).read_text())
    rows = run(args.dump, emb, post_window=args.post_window,
               threshold=args.min_confidence)

    print()
    print(f"{'event':6}{'axis':15}{'full':>9}{'z':>8}{'adj z':>8}"
          f"{'disjoint':>10}{'z':>8}{'incumb.':>9}{'McN z':>8}")
    for r in rows:
        print(f"{r['event']:6}{r['axis']:15}{r['full_fold']:>8.2f}x{r['full_z']:>8.1f}"
              f"{r['adjusted_z']:>8.1f}{r['disjoint_fold']:>9.2f}x{r['disjoint_z']:>8.1f}"
              f"{r['incumbent_fold']:>8.2f}x{r['mcnemar_z']:>8.1f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwritten to {args.out}")
    if args.tex:
        write_latex_table(rows, args.tex)
        print(f"written to {args.tex}")


if __name__ == "__main__":
    main()
