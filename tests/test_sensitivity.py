"""Tests for the confidence-gate sensitivity sweep.

The archive cannot run here, so a synthetic dump stands in for it: windows with a
feature matrix and the three confidence ingredients, shaped so that E1 responds and the
others do not. What is pinned is the machinery the appendix will rest on -- that the gate
selects by threshold and weights, that the sweep covers the grid, that the ordering
predicate says what the paper claims, and that outputs are written.
"""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from arles.features import FEATURE_NAMES

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "sensitivity.py"
_spec = importlib.util.spec_from_file_location("sensitivity", _SCRIPT)
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)


def make_dump(tmp_path, seed=0):
    """Four events x 2 windows. E1 and E3 gain a coordinated head after the event."""
    rng = np.random.default_rng(seed)
    coord_cols = [FEATURE_NAMES.index(f) for f in
                  ("co_action_rate", "co_action_size", "co_action_latency",
                   "niche_co_action")]
    manifest = []
    for ev in ("E1", "E2", "E3", "E4"):
        for w in (1, 2):
            n = 3000
            X = np.abs(rng.normal(1.0, 0.5, size=(n, len(FEATURE_NAMES))))
            # a coordinated head that grows after the abrupt events only
            head = 30 if w == 1 else (400 if ev in ("E1", "E3") else 35)
            X[:head, coord_cols] = rng.uniform(20, 60, size=(head, len(coord_cols)))
            volume = rng.uniform(0, 1, n)
            recency = rng.uniform(0, 1, n)
            lifespan = rng.uniform(0, 1, n)
            name = f"{ev}_w{w}.npz"
            np.savez_compressed(tmp_path / name, ids=np.array([f"u{i}" for i in range(n)]),
                                X=X.astype(np.float32), volume=volume.astype(np.float32),
                                recency=recency.astype(np.float32),
                                lifespan=lifespan.astype(np.float32))
            manifest.append({"file": name, "event": ev, "window": w,
                             "start": "2024-01-01", "n_users": n, "n_reposts": n * 3})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


# ------------------------------------------------------------------ loading


def test_dump_loads_in_manifest_order(tmp_path):
    windows = sv.load_dump(make_dump(tmp_path))
    assert [(w["event"], w["window"]) for w in windows][:3] == [
        ("E1", 1), ("E1", 2), ("E2", 1)]
    assert windows[0]["X"].shape == (3000, len(FEATURE_NAMES))
    for k in ("volume", "recency", "lifespan"):
        assert windows[0][k].shape == (3000,)


# ------------------------------------------------------------------ the gate


def test_a_higher_threshold_retains_fewer_users(tmp_path):
    windows = sv.load_dump(make_dump(tmp_path))
    _, r_low = sv.evaluate(windows, (0.5, 0.3, 0.2), 0.1)
    _, r_high = sv.evaluate(windows, (0.5, 0.3, 0.2), 0.5)
    assert 0 < r_high < r_low <= 1.0


def test_threshold_zero_retains_everyone(tmp_path):
    windows = sv.load_dump(make_dump(tmp_path))
    _, retained = sv.evaluate(windows, (0.5, 0.3, 0.2), 0.0)
    assert retained == pytest.approx(1.0)


def test_weights_change_who_is_retained(tmp_path):
    """The whole reason weights are swept: the same threshold admits different users
    under different weightings."""
    windows = sv.load_dump(make_dump(tmp_path))
    _, r_default = sv.evaluate(windows, (0.5, 0.3, 0.2), 0.4)
    _, r_volume = sv.evaluate(windows, (1.0, 0.0, 0.0), 0.4)
    assert r_default != pytest.approx(r_volume)


# ------------------------------------------------------------------ the sweep


def test_sweep_covers_the_full_grid(tmp_path):
    windows = sv.load_dump(make_dump(tmp_path))
    thresholds = (0.0, 0.3)
    rows = sv.sweep(windows, thresholds, sv.WEIGHT_CONFIGS)
    # every (weights, threshold, event, axis)
    expected = len(sv.WEIGHT_CONFIGS) * len(thresholds) * 4 * 3
    assert len(rows) == expected
    for r in rows:
        assert set(("weights", "threshold", "event", "axis", "fold", "p_value",
                    "retained_fraction")) <= set(r)


def test_the_synthetic_ordering_is_recovered(tmp_path):
    """E1 and E3 were built to respond; the predicate must say so."""
    windows = sv.load_dump(make_dump(tmp_path))
    rows, _ = sv.evaluate(windows, (0.5, 0.3, 0.2), 0.3)
    assert sv.ordering_holds(rows)


def test_ordering_predicate_rejects_a_flat_pattern():
    """If a diffuse event's fold matched an abrupt one's, the claim would not hold."""
    rows = []
    for ev, fold, p in (("E1", 5.0, 1e-9), ("E3", 3.0, 1e-9),
                        ("E2", 4.0, 1e-9), ("E4", 1.1, 0.3)):  # E2 beats E3
        rows.append({"event": ev, "axis": "coordinated", "fold": fold, "p_value": p})
    assert not sv.ordering_holds(rows)


def test_ordering_predicate_requires_significance():
    rows = []
    for ev, fold, p in (("E1", 10.0, 1e-9), ("E3", 3.0, 0.5),  # E3 not significant
                        ("E2", 1.1, 0.3), ("E4", 1.2, 0.2)):
        rows.append({"event": ev, "axis": "coordinated", "fold": fold, "p_value": p})
    assert not sv.ordering_holds(rows)


# ------------------------------------------------------------------ outputs


def test_summary_and_figure_are_produced(tmp_path):
    pytest.importorskip("matplotlib")
    windows = sv.load_dump(make_dump(tmp_path))
    thresholds = (0.0, 0.3, 0.5)
    rows = sv.sweep(windows, thresholds, sv.WEIGHT_CONFIGS)
    text = sv.summarise(rows, thresholds, sv.WEIGHT_CONFIGS)
    assert "holds in" in text and "Retained fraction" in text
    out = tmp_path / "fig.pdf"
    sv.plot(rows, thresholds, sv.WEIGHT_CONFIGS, out)
    assert out.stat().st_size > 1000


def test_default_weights_are_the_papers():
    assert sv.WEIGHT_CONFIGS["default (0.5, 0.3, 0.2)"] == (0.5, 0.3, 0.2)
    assert 0.3 in sv.DEFAULT_THRESHOLDS


def test_latex_table_is_generated_from_the_sweep(tmp_path):
    """The appendix table must come from the numbers, never from hand transcription."""
    windows = sv.load_dump(make_dump(tmp_path))
    thresholds = (0.0, 0.3, 0.5)
    rows = sv.sweep(windows, thresholds, sv.WEIGHT_CONFIGS)
    out = tmp_path / "t.tex"
    sv.write_latex_table(rows, thresholds, sv.WEIGHT_CONFIGS, out)
    tex = out.read_text()
    assert r"\begin{table}" in tex and r"\label{tab:sensitivity}" in tex
    assert tex.count(r"\leftarrow") == 2          # paper's threshold and paper's weights
    assert "E1 & E2 & E3 & E4" in tex
    # one row per threshold plus one per weighting
    assert tex.count(r"\mathrm{conf} \ge") == len(thresholds)
    assert tex.count("(0.5, 0.3, 0.2)") >= 1
