"""Tests for the overlap robustness check of the pre/post prevalence test.

The published test treats the two windows as independent cross-sections, although users
seen in both windows are counted in both. scripts/overlap_test.py repeats the comparison
without that assumption. What is pinned here is its arithmetic: that the reference column
is the published test, that the overlap correction reduces to the known special cases,
that removing the common users leaves two disjoint samples, and that outputs are written.
"""

import importlib.util
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from arles.embedding import AXES, fit_pooled
from arles.features import FEATURE_NAMES

_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ov = _load("overlap_test")
pvt = _load("prevalence_test")


# ------------------------------------------------------------------ statistics


def test_reference_column_is_the_published_test():
    z, p = ov.pooled_z(84, 66146, 2314, 180289)
    z_pub, p_pub, _, _ = pvt.two_proportion(84, 66146, 2314, 180289)
    assert z == pytest.approx(z_pub)
    assert p == pytest.approx(p_pub)


def test_without_common_users_the_adjustment_changes_nothing():
    z_ind, z_adj, _ = ov.overlap_adjusted_z(50, 1000, 90, 1200, 0, 0, 0, 0)
    assert z_adj == pytest.approx(z_ind)


def test_with_full_overlap_the_adjustment_is_the_paired_test():
    """Every user in both windows: the variance must be that of a paired difference,
    (b + c - (b - c)^2 / n) / n^2, with b and c the discordant counts."""
    n, both, pre_c, post_c = 2000, 30, 50, 90
    b, c = post_c - both, pre_c - both
    _, z_adj, _ = ov.overlap_adjusted_z(pre_c, n, post_c, n, n, both, pre_c, post_c)
    expected = (b - c) / sqrt(b + c - (b - c) ** 2 / n)
    assert z_adj == pytest.approx(expected)


def test_positive_dependence_among_common_users_raises_z():
    """Users above the bar in both windows are positively correlated observations, so
    correcting for them shrinks the variance of the difference."""
    z_ind, z_adj, _ = ov.overlap_adjusted_z(50, 1000, 90, 1200, 600, 25, 30, 45)
    assert z_adj > z_ind > 0


def test_mcnemar():
    z, p = ov.mcnemar(72, 46)
    assert z == pytest.approx((72 - 46) / sqrt(72 + 46))
    assert 0.01 < p < 0.05
    assert ov.mcnemar(0, 0) == (0.0, 1.0)
    assert ov.mcnemar(10, 10)[1] == pytest.approx(1.0)


# ------------------------------------------------------------------ on a dump


def make_dump(tmp_path, seed=0):
    """One event, two windows sharing half their users. The coordinated head grows
    after the event, among newcomers only."""
    rng = np.random.default_rng(seed)
    coord = [FEATURE_NAMES.index(f) for f in
             ("co_action_rate", "co_action_size", "co_action_latency", "niche_co_action")]
    n = 2000
    ids = {1: [f"u{i}" for i in range(n)],                  # u0 .. u1999
           2: [f"u{i}" for i in range(n // 2, n // 2 + n)]}  # u1000 .. u2999
    Xs = {}
    for w in (1, 2):
        X = np.abs(rng.normal(1.0, 0.3, size=(n, len(FEATURE_NAMES))))
        if w == 1:
            X[:20, coord] = rng.uniform(20, 60, size=(20, len(coord)))      # leavers
        else:
            X[-300:, coord] = rng.uniform(20, 60, size=(300, len(coord)))   # newcomers
        Xs[w] = X
        conf = np.ones(n, dtype=np.float32)
        conf[::10] = 0.0  # every tenth user fails any positive gate
        np.savez_compressed(
            tmp_path / f"E1_w{w}.npz", ids=np.array(ids[w]), X=X.astype(np.float32),
            volume=conf, recency=conf, lifespan=conf)
    emb = fit_pooled([Xs[1], Xs[2]])
    return tmp_path, emb


def test_run_partitions_users_and_keeps_the_reference(tmp_path):
    dump, emb = make_dump(tmp_path)
    rows = ov.run(dump, emb, events=("E1",), verbose=False)
    assert [r["axis"] for r in rows] == list(AXES)
    r = next(x for x in rows if x["axis"] == "coordinated")

    # gate: one user in ten is dropped from each window
    assert r["n_pre"] == 1800 and r["n_post"] == 1800
    # common users: u1000..u1999 minus the hundred gated out (the same in both windows)
    assert r["n_common"] == 900
    assert r["disjoint_n_pre"] == r["n_pre"] - r["n_common"]
    assert r["disjoint_n_post"] == r["n_post"] - r["n_common"]

    # the reference column is the plain two-proportion test on the same counts
    c1 = round(r["full_pre_per_100k"] * r["n_pre"] / 1e5)
    c2 = round(r["full_post_per_100k"] * r["n_post"] / 1e5)
    z_pub, _, _, _ = pvt.two_proportion(c1, r["n_pre"], c2, r["n_post"])
    assert r["full_z"] == pytest.approx(z_pub)

    # the rise is carried by newcomers: it survives removing the common users and is
    # absent among them
    assert r["full_fold"] > 5 and r["full_p"] < 0.001
    assert r["disjoint_fold"] > 5 and r["disjoint_p"] < 0.001
    assert r["incumbent_became_above"] == 0 and r["incumbent_became_below"] == 0
    assert r["mcnemar_p"] == pytest.approx(1.0)


def test_no_gate_keeps_everyone(tmp_path):
    dump, emb = make_dump(tmp_path)
    rows = ov.run(dump, emb, events=("E1",), threshold=0.0, verbose=False)
    assert rows[0]["n_pre"] == 2000 and rows[0]["n_common"] == 1000


def test_latex_table_is_written_from_the_rows(tmp_path):
    dump, emb = make_dump(tmp_path)
    rows = ov.run(dump, emb, events=("E1",), verbose=False)
    out = tmp_path / "overlap_table.tex"
    ov.write_latex_table(rows, out)
    tex = out.read_text()
    assert r"\label{tab:overlap}" in tex
    assert tex.count(r"\emph{E1}") == 1          # one line per event, one axis
    assert r"50\% / 50\%" in tex                 # 900 common of 1800 in each window
    assert ov._cell(float("nan"), 0.0, 1.0) == "--"
    assert ov._cell(10.11, 25.9, 0.0) == "10.1$^{*}$ (25.9)"
    assert ov._cell(1.13, 1.35, 0.18) == "1.1 (1.4)"
