"""Train the AI censor (training-data selection) from examples saved by
``car_stap_lab.py --collect-dir``.

Each example is one learning snapshot (frame, range bin) of contaminated data: features from the
received data only (radar_stap.censor.snapshot_features) and the label "an injected car is in it".
One recording is held back (the last one by default): the model never trains on it; it is used to
set the threshold (at most --max-carfree-removed of car-free snapshots removed) and to report how
well the AI and the classical GIP rule find the cars.

    python scripts/censor_train.py --collect-dir outputs/censor/examples --out outputs/censor/censor_model.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radar_stap.censor import FEATURE_VERSION, GipCensor  # noqa: E402


def load(rec_dir: Path) -> dict:
    parts = [np.load(p) for p in sorted(rec_dir.glob("chunk*.npz"))]
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect-dir", default="outputs/censor/examples")
    ap.add_argument("--out", default="outputs/censor/censor_model.pkl")
    ap.add_argument("--recordings", nargs="+", default=None,
                    help="recordings to train on (folder names in --collect-dir, globs allowed; default: all). "
                         "The model must never be evaluated on these (car_stap_lab.py refuses to)")
    ap.add_argument("--validation", default=None, help="recording held back for threshold + report (default: last)")
    ap.add_argument("--max-carfree-removed", type=float, default=0.05,
                    help="threshold: remove at most this fraction of car-free learning snapshots")
    ap.add_argument("--dimension", type=int, default=64, help="STAP dimension D (for the GIP comparison)")
    ap.add_argument("--max-iter", type=int, default=300)
    a = ap.parse_args(argv)
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        raise SystemExit("scikit-learn is needed: python -m pip install -e \".[ai]\"")

    import fnmatch

    dirs = [d for d in sorted(Path(a.collect_dir).iterdir(), key=lambda d: (len(d.name), d.name)) if d.is_dir()]
    if a.recordings:
        dirs = [d for d in dirs if any(fnmatch.fnmatch(d.name, p) for p in a.recordings)]
    recs = {d.name: load(d) for d in dirs}
    recs = {k: v for k, v in recs.items() if v}
    if len(recs) < 2:
        raise SystemExit(f"need examples from at least 2 recordings in {a.collect_dir}, found {list(recs)}")
    val = a.validation or list(recs)[-1]
    if val not in recs:
        raise SystemExit(f"--validation {val} not among {list(recs)}")
    tr = [k for k in recs if k != val]
    Xtr = np.concatenate([recs[k]["X"] for k in tr]).astype(np.float32)
    ytr = np.concatenate([recs[k]["y"] for k in tr])
    V = recs[val]
    Xv, yv = V["X"].astype(np.float32), V["y"]
    print(f"training on {tr}: {len(ytr)} examples ({int(ytr.sum())} with a car); "
          f"held back {val}: {len(yv)} ({int(yv.sum())} with a car); {Xtr.shape[1]} features", flush=True)

    t0 = time.time()
    model = HistGradientBoostingClassifier(max_iter=a.max_iter, learning_rate=0.1, max_leaf_nodes=63,
                                           l2_regularization=1.0, early_stopping=True, random_state=0)
    model.fit(Xtr, ytr)
    print(f"trained in {time.time() - t0:.0f} s ({model.n_iter_} rounds)", flush=True)

    p = model.predict_proba(Xv)[:, 1]
    thr = float(np.quantile(p[~yv], 1.0 - a.max_carfree_removed))
    J = Xv.shape[1] - 3
    gip_ratio_db = Xv[:, J + 1].astype(float)
    gip_flag = gip_ratio_db > 10 * np.log10(GipCensor(a.dimension).threshold)  # textbook threshold
    gip_thr_db = float(np.quantile(gip_ratio_db[~yv], 1.0 - a.max_carfree_removed))  # same rule as the AI's
    gipt_flag = gip_ratio_db > gip_thr_db
    ai_flag = p >= thr

    def rates(flag, mask=None):
        m = np.ones_like(yv, bool) if mask is None else mask
        return {"cars_caught": float(flag[yv & m].mean()) if (yv & m).any() else None,
                "carfree_removed": float(flag[~yv & m].mean()) if (~yv & m).any() else None}

    flags = {"ai": ai_flag, "gip_tuned": gipt_flag, "gip": gip_flag}
    metrics = {"held_back": val, "threshold": thr, "gip_threshold_db": gip_thr_db,
               **{k: rates(v) for k, v in flags.items()}, "by_car_strength": {}, "by_scenario": {}}
    for s in np.unique(V["car_db"]):
        m = V["car_db"] == s
        metrics["by_car_strength"][f"{float(s):g}"] = {k: rates(v, m) for k, v in flags.items()}
    for s in np.unique(V["scenario"]):
        m = V["scenario"] == s
        metrics["by_scenario"][str(s)] = {k: rates(v, m) for k, v in flags.items()}

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump({"model": model, "threshold": thr, "gip_threshold": float(10 ** (gip_thr_db / 10)),
                     "feature_version": FEATURE_VERSION, "half_window": 16,
                     "metrics": metrics, "trained_on": list(recs)}, f)  # incl. the held-back one
    out.with_suffix(".json").write_text(json.dumps(metrics, indent=1))

    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}%"

    print(f"\nheld-back recording {val} (never trained on):")
    names = {"ai": "AI", "gip_tuned": "GIP tuned", "gip": "GIP textbook"}
    print(f"{'':24s}" + "".join(f"{names[k] + ' cars caught':>24s}{names[k] + ' car-free removed':>29s}" for k in flags))
    rows = [("all", metrics)]
    rows += [(f"car strength {k} dB", v) for k, v in metrics["by_car_strength"].items()]
    rows += [(f"road {k}", v) for k, v in metrics["by_scenario"].items()]
    for n, r in rows:
        print(f"{n:24s}" + "".join(f"{pct(r[k]['cars_caught']):>24s}{pct(r[k]['carfree_removed']):>29s}" for k in flags))
    print(f"\nsaved {out} (and {out.with_suffix('.json')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
