#!/usr/bin/env python3
"""Dump per-user features and confidence components, once, for the sensitivity sweep.

Confidence is only an inclusion gate: it never enters the archetype scores. So the
question "do the results depend on the confidence threshold or weights?" can be answered
without touching the archive again, provided we save, per window, every user's twelve
features and the three unweighted confidence ingredients (volume, recency, lifespan).
scripts/sensitivity.py then re-weights, re-thresholds, re-fits and re-scores from these
files in seconds.

This script does the one expensive pass. It uses the same window loader and cache as
make_figures.py, so the dumped features are byte-identical to those behind the paper's
figure. With a warm window cache it is a few minutes per window.

Output: one .npz per window in --out, each holding
    ids        (n,)     user ids
    X          (n, 12)  feature matrix, columns in FEATURE_NAMES order
    volume     (n,)     confidence ingredient, unweighted
    recency    (n,)
    lifespan   (n,)
plus a manifest.json listing event, window index, start date and reposts per file.

Usage
-----
    python scripts/dump_windows.py /Volumes/Uniform/bluesky_full --out figures/dump
"""

import argparse
import json
import sys
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from arles.streaming import build_index, discover_files  # noqa: E402

import importlib.util  # noqa: E402

_MF = Path(__file__).resolve().parent / "make_figures.py"
_spec = importlib.util.spec_from_file_location("make_figures", _MF)
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


def dump_one(files, spans, cache_dir, ev, w, out_dir):
    """Load one window, finish it, and write its npz. Returns the manifest entry."""
    first = mf._date(ev["start"])
    start = first + timedelta(days=mf.WINDOW_DAYS * w)
    end = start + timedelta(days=mf.WINDOW_DAYS)
    fx, index = mf.load_window(files, spans, start, end, cache_dir)
    ids, X = fx.finish()
    cids, v, r, l = fx.confidence_components()
    assert cids == ids, "confidence components must align with the feature rows"

    name = f"{ev['id']}_w{w + 1}.npz"
    np.savez_compressed(
        out_dir / name,
        ids=np.asarray(ids, dtype="U40"),
        X=X.astype(np.float32),
        volume=v.astype(np.float32),
        recency=r.astype(np.float32),
        lifespan=l.astype(np.float32),
    )
    return {
        "file": name, "event": ev["id"], "window": w + 1,
        "start": start.date().isoformat(), "n_users": len(ids),
        "n_reposts": index.n_reposts,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("path", help="a CSV file, or a directory of sequential CSVs")
    ap.add_argument("--out", default="figures/dump", help="directory for the .npz files")
    ap.add_argument("--cache-dir", default=".arles_windows")
    ap.add_argument("--events", default="", help="comma-separated ids; default all")
    args = ap.parse_args()

    events = mf.EVENTS
    if args.events:
        wanted = {e.strip().upper() for e in args.events.split(",")}
        events = [e for e in mf.EVENTS if e["id"] in wanted]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = discover_files(args.path)
    cache = str(Path(args.path) / ".arles_index.json") if Path(args.path).is_dir() else None
    spans = build_index(files, cache_path=cache, verbose=True)

    t0 = time.time()
    manifest = []
    for ev in events:
        for w in range(ev.get("n_windows", mf.N_WINDOWS)):
            t = time.time()
            entry = dump_one(files, spans, args.cache_dir or None, ev, w, out_dir)
            manifest.append(entry)
            print(f"  {entry['file']:<12} {entry['n_users']:>9,} users  "
                  f"({time.time() - t:.0f}s)")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\n{len(manifest)} windows written to {out_dir}/  "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
