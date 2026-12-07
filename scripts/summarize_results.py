"""Summarize car_stap_lab results over ALL recordings.

Combined numbers merge every recording's running totals (progress.json) exactly, i.e. the result one
run over all frames of all files would give. Per-recording numbers (results.json) show the spread.

Usage (from the repo root):
    python scripts/summarize_results.py
    python scripts/summarize_results.py --dir outputs/car_stap_lab --out outputs/car_stap_lab/summary.md
Writes summary.md (paste this back) and all_conditions.csv (every condition x method).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radar_stap.capture import load_capture_config  # noqa: E402
from radar_stap.stap_lab import EvalAccumulator, capture_model  # noqa: E402

ADD = {"P_int", "P_c", "weight_seconds", "target_samples", "empty_cells", "roc_pd", "roc_pfa", "croc_pd",
       "croc_pfa", "target_power_j", "target_frames", "notch_frac", "real_frac", "n"}
ADD_PREFIX = ("pd_", "fa_", "fanotch_", "real_", "ghost_")
METHOD_ORDER = ["nonadaptive", "efa", "jdl", "pc", "mvdr", "nscm"]
SCHEMA = 10  # = car_stap_lab.RESULTS_SCHEMA (checked in tests)


def _add(a, b):
    return (np.asarray(a, float) + np.asarray(b, float)).tolist()


def merge_states(a: dict | None, b: dict) -> dict:
    """Sum two EvalAccumulator states (from different recordings) into one."""
    if a is None:
        return copy.deepcopy(b)
    out = copy.deepcopy(a)
    for k in ("n", "sig_n", "sig_c"):
        out[k] += b[k]
    for name, mb in b["methods"].items():
        if name not in out["methods"]:
            out["methods"][name] = copy.deepcopy(mb)
            continue
        ma = out["methods"][name]
        for k, v in mb.items():
            if k == "errors":
                ma[k] = ma.get(k, []) + v
            elif k == "pfas":
                ma[k] = sorted(set(ma.get(k, [])) | set(v))
            elif k not in ma:
                ma[k] = copy.deepcopy(v)
            elif k in ADD or k.startswith(ADD_PREFIX):
                ma[k] = _add(ma[k], v)
            elif k == "cells" and ma[k] != v:
                raise SystemExit(f"{name}: fake-car cells differ between recordings, cannot merge exactly")
    return out


def metrics(m: dict) -> dict:
    c = m.get("cfar", {}).get("0.001", {})
    return {"fair_pd": c.get("matched_pd"), "mdv_mps": m["mdv_mps"]["5db"], "ghost_rate": c.get("ghost_rate"),
            "real_objects": c.get("real_object_detections"), "pd_nominal": c.get("pd"),
            "pfa_nominal": c.get("pfa_empirical"), "ms_per_bin": 1e3 * m["weight_seconds_per_bin"]}


def fmt(x, spec):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def table(title, rows, cols, note=""):
    out = [f"\n### {title}\n"] + ([note + "\n"] if note else [])
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "---|" * len(cols))
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="outputs/car_stap_lab")
    ap.add_argument("--out", default=None, help="summary markdown (default: <dir>/summary.md)")
    a = ap.parse_args(argv)
    root = Path(a.dir)
    files = sorted(p for p in root.glob("*/results.json"))
    if not files:
        raise SystemExit(f"no */results.json under {root}")
    per_file, merged, info, skipped = {}, {}, {}, []
    D = cfar_ref = None
    for rp in files:
        R = json.loads(rp.read_text())
        pp = rp.parent / "progress.json"
        if R.get("schema") != SCHEMA or not pp.exists():
            skipped.append(f"{rp.parent.name} (schema {R.get('schema')}, progress.json {'found' if pp.exists() else 'missing'})")
            continue
        P = json.loads(pp.read_text())
        if D is None:
            cc = load_capture_config(R["args"]["config"])
            model = capture_model(cc)
            D, cfar_ref = model.num_channels * model.num_loops, int(R["args"]["cfar_ref"])
        per_file[rp.parent.name] = R
        for key, st in P["acc"].items():
            merged[key] = merge_states(merged.get(key), st)
            info.setdefault(key, R["runs"][key])
    if not per_file:
        raise SystemExit(f"no complete schema-{SCHEMA} results found (older schemas used the flawed fake road)")

    pooled = {k: EvalAccumulator(D, cfar_ref, state=s).result() for k, s in merged.items()}
    methods = [m for m in METHOD_ORDER if any(m in ev["methods"] for ev in pooled.values())]
    rows_csv = []
    for key, ev in pooled.items():
        i = info[key]
        for m in methods:
            e = ev["methods"].get(m, {})
            if "mdv_mps" not in e:
                continue
            per = [metrics(R["runs"][key]["evaluation"]["methods"][m])["fair_pd"] for R in per_file.values()
                   if key in R["runs"] and "mdv_mps" in R["runs"][key]["evaluation"]["methods"].get(m, {})]
            per = [p for p in per if p is not None]
            rows_csv.append({"key": key, "scenario": key.split("_cnr")[0], "cnr_db": i["cnr_db"],
                             "car_strength_db": i["target_snr_db"], "training": i["training_policy"], "method": m,
                             **metrics(e), "fair_pd_min_recording": min(per) if per else None,
                             "fair_pd_max_recording": max(per) if per else None,
                             "fair_pd_std_recordings": float(np.std(per)) if len(per) > 1 else None})
    out_csv = root / "all_conditions.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    def avg(m, field, **flt):
        v = [r[field] for r in rows_csv if r["method"] == m and r[field] is not None
             and all(r[k] == x for k, x in flt.items())]
        return float(np.mean(v)) if v else None

    frames = sum(R["frames_tested"] for R in per_file.values())
    corrupt = sum(R["frames_corrupt_left_out"] for R in per_file.values())
    L = ["# STAP results summary", "",
         f"* Recordings combined: {len(per_file)} ({', '.join(per_file)})",
         f"* Frames tested: {frames} (corrupt frames left out: {corrupt})",
         f"* Test conditions: {len(pooled)}; methods: {', '.join(methods)}",
         "* fair Pd = fraction of fake cars found when every method is held to the SAME false-alarm rate (1e-3)",
         "* MDV = slowest speed difference from the road a method can still see (5 dB rule; lower is better)",
         "* ghost rate = false detections at a fake car's distance but the wrong speed (lower is better)"]
    if skipped:
        L.append(f"* Skipped (not finished or old format): {', '.join(skipped)}")

    L += table("1. Overall (average over all conditions, all recordings combined)",
               [[m, fmt(avg(m, "fair_pd"), ".2f"), fmt(avg(m, "mdv_mps"), ".1f"), fmt(avg(m, "ghost_rate"), ".4f"),
                 fmt(avg(m, "fair_pd_std_recordings"), ".3f"), fmt(avg(m, "ms_per_bin"), ".2f")] for m in methods],
               ["method", "fair Pd", "MDV (m/s)", "ghost rate", "Pd spread between recordings (std)", "ms per bin"])
    for title, field, levels in (("2. Fair Pd by training data", "training", sorted({r["training"] for r in rows_csv})),
                                 ("3. Fair Pd by road type", "scenario", sorted({r["scenario"] for r in rows_csv})),
                                 ("4. Fair Pd by clutter strength (dB)", "cnr_db", sorted({r["cnr_db"] for r in rows_csv})),
                                 ("5. Fair Pd by fake-car strength (dB)", "car_strength_db",
                                  sorted({r["car_strength_db"] for r in rows_csv}))):
        L += table(title, [[m] + [fmt(avg(m, "fair_pd", **{field: lv}), ".2f") for lv in levels] for m in methods],
                   ["method"] + [("real only" if isinstance(lv, float) and np.isinf(lv) else str(lv)) for lv in levels])
    L += table("6. Training data x car strength (fair Pd)",
               [[m] + [fmt(avg(m, "fair_pd", training=t, car_strength_db=s), ".2f")
                       for t in sorted({r["training"] for r in rows_csv}) for s in sorted({r["car_strength_db"] for r in rows_csv})]
                for m in methods],
               ["method"] + [f"{t} {s:g}" for t in sorted({r["training"] for r in rows_csv})
                             for s in sorted({r["car_strength_db"] for r in rows_csv})])
    L += table("7. MDV (m/s) by road type",
               [[m] + [fmt(avg(m, "mdv_mps", scenario=s), ".1f") for s in sorted({r["scenario"] for r in rows_csv})]
                for m in methods], ["method"] + sorted({r["scenario"] for r in rows_csv}))
    L += table("8. Ghost rate by training data",
               [[m] + [fmt(avg(m, "ghost_rate", training=t), ".4f") for t in sorted({r["training"] for r in rows_csv})]
                for m in methods], ["method"] + sorted({r["training"] for r in rows_csv}))
    wins = {m: 0 for m in methods}
    for key in pooled:
        for R in per_file.values():
            ms = R["runs"].get(key, {}).get("evaluation", {}).get("methods", {})
            sc = {m: metrics(ms[m])["fair_pd"] for m in methods if "mdv_mps" in ms.get(m, {})}
            sc = {m: v for m, v in sc.items() if v is not None}
            if sc:
                wins[max(sc, key=sc.get)] += 1
    total = max(sum(wins.values()), 1)
    L += table("9. How often each method is best (fair Pd), per recording and condition",
               [[m, f"{wins[m]}", f"{100 * wins[m] / total:.0f}%"] for m in methods], ["method", "wins", "share"])
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else root / "summary.md"
    out.write_text(text)
    print(text)
    print(f"written: {out} and {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
