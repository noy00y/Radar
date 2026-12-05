"""Compare training-data selection (censoring) on the held-out recordings.

Four versions of every method, all recordings combined exactly (EvalAccumulator):
  clean            learning data without the fake cars (perfect selection: the ceiling)   [old run]
  contaminated     cars left in the learning data (no selection: the floor)               [old run]
  contaminated_gip classical GIP selection                                                [new run]
  contaminated_ai  AI selection                                                           [new run]
gap closed = (selected - floor) / (ceiling - floor). The old and new runs must use the same
injection settings (same seed, scenarios, strengths, ...) so they see identical data; checked below.

    python scripts/compare_censoring.py --old "outputs/bin*_results.json" --new "outputs/censor_eval/*/results.json"
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radar_stap.capture import load_capture_config  # noqa: E402
from radar_stap.stap_lab import EvalAccumulator, capture_model  # noqa: E402

POLICIES = ["clean", "contaminated", "contaminated_gip", "contaminated_gip_tuned", "contaminated_ai"]
LABEL = {"clean": "perfect (ceiling)", "contaminated": "none (floor)", "contaminated_gip": "GIP textbook",
         "contaminated_gip_tuned": "GIP tuned", "contaminated_ai": "AI"}
METHOD_ORDER = ["nonadaptive", "efa", "jdl", "pc", "mvdr", "nscm"]
SAME_ARGS = ("seed", "scenarios", "spiky_nu", "cnr_db", "target_snr_db", "deltas", "scatterers", "speed",
             "radar_height", "tilt_up_deg", "test_range", "doppler_hypotheses", "chunk_frames", "texture_cell_deg",
             "clutter_range_max", "frame_period", "max_frames")


def rec_name(R):
    return re.split(r"[\\/]", str(R["input"]))[-1]


def split_key(key):
    m = re.match(r"^(.*_nt\d+)_(.+)$", key)
    return m.group(1), m.group(2)


def cells_of(run):
    return {g: [(i, int(c["doppler_index"])) for i, c in enumerate(run["target_cells"][g])] for g in ("main", "jdl")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default="outputs/bin*_results.json", help="results of the earlier run (clean + contaminated)")
    ap.add_argument("--new", default="outputs/censor_eval/*/results.json", help="results with the censors")
    ap.add_argument("--out", default="outputs/censor_eval/comparison.md")
    ap.add_argument("--pfa", default="0.001")
    a = ap.parse_args(argv)
    old = {rec_name(R): R for R in (json.loads(Path(p).read_text()) for p in glob.glob(a.old))}
    new = {rec_name(R): R for R in (json.loads(Path(p).read_text()) for p in glob.glob(a.new))}
    recs = sorted(set(new), key=lambda n: (len(n), n))
    if not recs:
        raise SystemExit(f"no new results match {a.new}")
    missing = [r for r in recs if r not in old]
    if missing:
        raise SystemExit(f"no old results for {missing} (looked in {a.old})")
    warn = [f"{r}: {k} old {old[r]['args'].get(k)} != new {new[r]['args'].get(k)}" for r in recs for k in SAME_ARGS
            if old[r]["args"].get(k) != new[r]["args"].get(k)]
    R0 = new[recs[0]]
    cc = load_capture_config(R0["args"]["config"])
    model = capture_model(cc)
    D, cref = model.num_channels * model.num_loops, int(R0["args"]["cfar_ref"])

    runs = {}  # (base key, policy) -> merged evaluation; censor stats
    cstats = {}
    for r in recs:
        for src in (old[r], new[r]):
            for key, run in src["runs"].items():
                base, pol = split_key(key)
                if pol not in POLICIES or (src is old[r] and key in new[r]["runs"]):
                    continue  # the new run wins if it has the same condition
                acc = runs.setdefault((base, pol), EvalAccumulator(D, cref))
                cg = cells_of(run)
                ev = run["evaluation"]
                acc.add(ev, ev["frames"], {m: cg["jdl"] if m == "jdl" else cg["main"] for m in ev["methods"]})
                if "censor" in run:
                    cstats.setdefault(pol, []).append(run["censor"])
    merged = {k: acc.result() for k, acc in runs.items()}
    bases = sorted({b for b, _ in merged})
    pols = [p for p in POLICIES if any((b, p) in merged for b in bases)]
    methods = [m for m in METHOD_ORDER if any(m in ev["methods"] for ev in merged.values())]

    def val(base, pol, m, what="fair_pd"):
        ev = merged.get((base, pol))
        e = ev["methods"].get(m, {}) if ev else {}
        if "cfar" not in e:
            return None
        if what == "fair_pd":
            return e["cfar"][a.pfa]["matched_pd"]
        if what == "ghost":
            return e["cfar"][a.pfa]["ghost_rate"]
        return e["mdv_mps"]["5db"]

    def avg(m, pol, what="fair_pd", sel=lambda b: True):
        v = [val(b, pol, m, what) for b in bases if sel(b)]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None

    def f2(x, spec=".2f"):
        return "-" if x is None else format(x, spec)

    def gap(m, pol, sel=lambda b: True):
        c, n, s = avg(m, "clean", sel=sel), avg(m, "contaminated", sel=sel), avg(m, pol, sel=sel)
        if None in (c, n, s) or abs(c - n) < 0.01:
            return "-"
        return f"{100 * (s - n) / (c - n):.0f}%"

    L = ["# Training-data selection: does it help?", "",
         f"* Held-out recordings combined: {len(recs)} ({', '.join(recs)})",
         f"* Conditions: {len(bases)}; fair Pd = cars found at the same false-alarm rate ({a.pfa}) for everyone",
         "* gap closed = how much of the drop from 'cars in the learning data' is recovered",
         "  (0% = no help, 100% = as good as perfect selection, below 0% = it made things worse)"]
    if warn:
        L += ["", "**WARNING: old and new runs used different settings, so they did not see identical data:**"]
        L += [f"* {w}" for w in warn[:20]]
    head = ["method"] + [LABEL[p] for p in pols]
    gp = [p for p in pols if p.startswith("contaminated_")]
    head += [f"{LABEL[p]} gap closed" for p in gp]

    def block(title, what="fair_pd", sel=lambda b: True, with_gap=True, spec=".2f"):
        out = ["", f"### {title}", "", "| " + " | ".join(head if with_gap else head[:1 + len(pols)]) + " |",
               "|" + "---|" * (len(head) if with_gap else 1 + len(pols))]
        for m in methods:
            row = [m] + [f2(avg(m, p, what, sel), spec) for p in pols]
            if with_gap:
                row += [gap(m, p, sel) for p in gp]
            out.append("| " + " | ".join(row) + " |")
        return out

    L += block("1. Fair Pd, all conditions")
    for s in sorted({float(re.search(r"_snr(-?[\d.]+)_", b).group(1)) for b in bases}):
        L += block(f"2. Fair Pd, fake-car strength {s:g} dB", sel=lambda b, s=s: f"_snr{s:g}_" in b)
    for sc in sorted({b.split("_cnr")[0] for b in bases}):
        L += block(f"3. Fair Pd, road {sc}", sel=lambda b, sc=sc: b.split("_cnr")[0] == sc)
    L += block("4. MDV (m/s, lower is better)", "mdv", with_gap=False, spec=".1f")
    L += block("5. Ghost rate (lower is better)", "ghost", with_gap=False, spec=".4f")
    if cstats:
        L += ["", "### 6. What the selection removed (test frames, average)", "",
              "| selection | learning snapshots removed | car snapshots removed | car-free snapshots removed |",
              "|---|---|---|---|"]
        for p in gp:
            s = cstats.get(p, [])
            if s:
                L.append(f"| {LABEL[p]} | " + " | ".join(
                    f"{100 * np.mean([x[k] for x in s]):.1f}%" for k in
                    ("removed", "car_snapshots_removed", "carfree_snapshots_removed")) + " |")
    text = "\n".join(L) + "\n"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
