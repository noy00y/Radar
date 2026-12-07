"""Fit the "highway world" (fake clutter shaped like your real recordings) to the survey.

    python scripts/build_highway_world.py

Loop: build a fake highway on white noise -> run the SAME survey on it (scripts/survey.py measures) ->
compare with the real recordings -> adjust -> repeat. Matched (speed-free, every frame):
  * echo vs noise by range (section 0)       -> the range profile
  * % of cells >= 10 dB by range (section 0)  -> patchiness of the ground + strength of the barrier
The median barrier (~7 m left), a weaker right guard rail, poles and the real speed (30 m/s, above
the 29 m/s wrap) come from sections 3-4 and the drive. Fake strength at the real level = "realistic";
the lab's --cnr-db dial then turns the SAME world up for stress tests.

Targets: outputs/survey/survey.json if present (median over recordings), else the numbers of the
Dec 2026 survey of the 12 highway recordings (embedded below). Writes configs/highway_world.yaml and
outputs/highway_world/calibration.md (real vs fake). Real cars count in the real percentages, the fake
world has none, so its patchiness is an upper bound.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from radar_stap.capture import load_capture_config  # noqa: E402
from radar_stap.highway_world import world_impairments  # noqa: E402
from radar_stap.inject import inject  # noqa: E402
from radar_stap.stap_lab import to_snapshots  # noqa: E402
from radar_stap.survey import Survey, db  # noqa: E402

BINS = [f"{r}-{r + 10} m" for r in range(0, 120, 10)]
FIT = BINS[:7]  # 8-70 m: where the real echo is measurable
NONE_DB = -20.0  # real: nothing measurable beyond 70 m -> the fake must stay below this there
# Dec 2026 survey (v2), median over the 12 highway recordings
FALLBACK = {
    "source": "embedded: survey v2 of bin0-bin11 (Dec 2026), median over recordings",
    "enr_db_median": -9.5,
    "enr_db_by_range": dict(zip(FIT, [-6.6, -6.2, -7.0, -5.5, -7.9, -12.0, -15.1])),
    "occ10_pct_by_range": dict(zip(BINS, [1.04, 0.73, 0.69, 0.88, 0.59, 0.24, 0.10, 0.065, 0.04, 0.025, 0.02, 0.01])),
    "strong_per_frame": 2.2, "strong_snr_db_p50": 19.0, "main_lateral_m": -7.0,
}


def targets(path) -> dict:
    p = Path(path)
    if not p.exists():
        return FALLBACK
    recs = list(json.loads(p.read_text())["recordings"].values())
    med = lambda xs: float(statistics.median(xs)) if xs else None  # noqa: E731
    enr = {b: med([r["all_echoes"]["enr_db_by_range"].get(b) for r in recs
                   if r.get("all_echoes", {}).get("enr_db_by_range", {}).get(b, -999) > -100]) for b in FIT}
    occ = {b: med([r["all_echoes"]["occupancy_10db_pct_by_range"][b] for r in recs
                   if b in r.get("all_echoes", {}).get("occupancy_10db_pct_by_range", {})]) for b in BINS}
    so = [r["stationary_objects"] for r in recs if "stationary_objects" in r]
    return {"source": f"{p} (median over {len(recs)} recordings)",
            "enr_db_median": med([r["all_echoes"]["enr_db_median"] for r in recs]),
            "enr_db_by_range": {b: v for b, v in enr.items() if v is not None},
            "occ10_pct_by_range": {b: v for b, v in occ.items() if v is not None},
            "strong_per_frame": med([s["per_frame"] for s in so]),
            "strong_snr_db_p50": med([s["snr_db_p10_p50_p90"][1] for s in so if "snr_db_p10_p50_p90" in s]),
            "main_lateral_m": FALLBACK["main_lateral_m"]}


def initial_world(t: dict, speed: float) -> dict:
    knots = [[5.0 + 10 * i, float(t["enr_db_by_range"].get(b, NONE_DB))] for i, b in enumerate(FIT)]
    knots += [[75.0, -30.0], [125.0, -30.0]]
    return {"speed_mps": speed, "impairments": {
        "range_profile_db": knots, "range_power_exponent": 0.0,
        "barriers": [[-7.0, 0.8, 20.0], [9.0, 0.6, 14.0]], "barrier_spacing_m": 0.25,
        "pole_spacing_m": 50.0, "pole_lateral_m": [-7.5, 9.5], "pole_height_m": 3.0, "pole_db": 15.0,
        "patch_sigma_db": 4.0, "patch_size_m": 5.0, "patch_size_deg": 10.0,
        "edge_range_m": None, "num_discretes": 0, "texture_shape": None,
        "crab_deg": 0.5, "speed_jitter_mps": 0.3, "vibration_amp_mm": 0.05, "vibration_hz": 30.0,
        "phase_noise_mm": 0.0, "icm_std_mps": 0.05}}


class Fitter:
    def __init__(self, cc, frames, scatterers, speed, seed, gpu, test_range):
        self.cc, self.F, self.speed, self.gpu, self.test_range = cc, frames, speed, gpu, test_range
        f = cc.adc_format
        rng = np.random.default_rng(seed)
        shape = (frames, f.chirps_per_frame, f.num_rx, f.num_adc_samples)
        self.noise = rng.normal(0, 40, shape) + 1j * rng.normal(0, 40, shape)
        self.common = dict(platform_speed_mps=speed, platform_height_m=1.13, depression_deg=-1.5, range_min_m=5.0,
                           range_max_m=125.0, frame_period_s=0.02, cnr_db=30.0, motion="forward",
                           azimuth_min_deg=-80.0, azimuth_max_deg=80.0, num_scatterers=scatterers, seed=seed)
        self.sn, ra = to_snapshots(self.noise, cc, None)
        self.r_m = ra.range_m
        self.evals = 0

    def measure(self, world, seed, t):
        imp = world_impairments(world, **{**self.common, "seed": seed})
        comp = inject(self.cc, self.noise, imp, [], static_removal=False, log=lambda *x: None, xp=self.gpu)
        sc, _ = to_snapshots(comp["clutter"], self.cc, None)  # read like the survey: no calibration
        self.evals += 1

        def run(kdb):
            S = Survey(self.cc, self.r_m)
            S.add_all(self.sn + 10 ** (kdb / 20) * sc, list(range(self.F)))
            return S

        def mean_err(S):  # mean (fake - real) echo over the fitted range bins, dB
            e = S.summary_all()["enr_db_by_range"]
            return float(np.mean([e[b] - t["enr_db_by_range"][b] for b in FIT if b in t["enr_db_by_range"]]))

        lo, hi = -60.0, 20.0  # overall level: the range profile matches on average (monotonic in kdb)
        for _ in range(14):
            mid = (lo + hi) / 2
            if mean_err(run(mid)) < 0:
                lo = mid
            else:
                hi = mid
        kdb = (lo + hi) / 2
        S = run(kdb)
        S.add(self.sn + 10 ** (kdb / 20) * sc, list(range(self.F)), [self.speed] * self.F)
        tb = (self.r_m >= self.test_range[0]) & (self.r_m <= self.test_range[1])
        lab = float(db(np.mean(np.abs(10 ** (kdb / 20) * sc[:, tb]) ** 2) / np.mean(np.abs(self.sn[:, tb]) ** 2)))
        out = S.summary()
        return {"kdb": kdb, "cnr_db_raw": imp.cnr_db + kdb, "lab_cnr_db": lab, "all": out["all_echoes"],
                "objects": out.get("stationary_objects", {})}


def errors(m, t):
    e = m["all"]["enr_db_by_range"]
    prof = [e[b] - t["enr_db_by_range"][b] for b in FIT if b in t["enr_db_by_range"] and b in e]
    beyond = [max(0.0, e[b] - NONE_DB) for b in BINS[7:] if b in e]
    o = m["all"]["occupancy_10db_pct_by_range"]
    occ = [math.log10(max(o[b], 1e-3) / max(t["occ10_pct_by_range"][b], 1e-3)) for b in BINS[:7]
           if b in o and b in t["occ10_pct_by_range"]]
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if x else 0.0  # noqa: E731
    return {"profile_db_rms": rms(prof + beyond), "occupancy_decades_rms": rms(occ), "profile": dict(zip(FIT, prof))}


def fit_profile(fit, world, t, seed, iters, log):
    m = None
    for _ in range(iters):
        m = fit.measure(world, seed, t)
        e = errors(m, t)
        knots = world["impairments"]["range_profile_db"]
        for i, b in enumerate(FIT):
            if b in e["profile"]:
                knots[i][1] = float(knots[i][1] - np.clip(e["profile"][b], -10, 10))
        log(f"  profile pass: echo error {e['profile_db_rms']:.2f} dB rms, patchiness {e['occupancy_decades_rms']:.2f} decades rms")
    return m


def report(t, m, world, seconds) -> str:
    e = errors(m, t)
    L = ["# Highway world: fake vs real", "",
         f"Targets: {t['source']}. Fit took {seconds / 60:.0f} min.", "",
         f"Fit quality: echo by range {e['profile_db_rms']:.2f} dB rms; % of strong cells by range "
         f"{e['occupancy_decades_rms']:.2f} decades rms (0.30 = a factor of 2).", "",
         "| range | real echo dB | fake echo dB | real % cells >= 10 dB | fake % cells >= 10 dB |", "|---|---|---|---|---|"]
    for b in BINS:
        re_, fe = t["enr_db_by_range"].get(b), m["all"]["enr_db_by_range"].get(b)
        ro, fo = t["occ10_pct_by_range"].get(b), m["all"]["occupancy_10db_pct_by_range"].get(b)
        fmt = lambda x, s: "none" if x is None or x <= -100 else format(x, s)  # noqa: E731
        L.append(f"| {b} | {fmt(re_, '.1f')} | {fmt(fe, '.1f')} | {fmt(ro, '.2f')} | {fmt(fo, '.2f')} |")
    ob = m["objects"]
    L += ["", f"Strong stationary objects per frame: real {t['strong_per_frame']}, fake {ob.get('per_frame', 0):.1f}; "
          f"strength p50 real {t['strong_snr_db_p50']} dB, fake {(ob.get('snr_db_p10_p50_p90') or [None, None])[1]} dB; "
          f"fake main lateral offsets {[o['offset_m'] for o in ob.get('lateral_offset_m_top', [])[:3]]} m "
          f"(real: {t['main_lateral_m']} m).", "",
          f"Realistic level: lab --cnr-db {m['lab_cnr_db']:.1f} (clutter / real power per element over the test range)."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/radar_capture_vehicle_highway.yaml")
    ap.add_argument("--survey", default="outputs/survey/survey.json")
    ap.add_argument("--out", default="configs/highway_world.yaml")
    ap.add_argument("--report", default="outputs/highway_world/calibration.md")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--scatterers", type=int, default=20000)
    ap.add_argument("--speed", type=float, default=30.0, help="m/s; the drive was ~105-115 km/h")
    ap.add_argument("--test-range", type=float, nargs=2, default=[10.0, 100.0])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--patch-sigma-db", type=float, nargs="+", default=[0.0, 4.0, 8.0])
    ap.add_argument("--barrier-db", type=float, nargs="+", default=[10.0, 20.0, 30.0])
    ap.add_argument("--backend", choices=["auto", "numpy", "cupy"], default="auto")
    ap.add_argument("--check-only", action="store_true", help="survey the SAVED world, with and without traffic, on new seeds; no refitting or config writes")
    ap.add_argument("--check-seeds", type=int, nargs="+", default=[101, 102, 103])
    ap.add_argument("--check-out", default="outputs/highway_world/realism_check")
    a = ap.parse_args(argv)
    gpu = None
    if a.backend != "numpy":
        try:
            import cupy

            cupy.zeros(1)
            gpu = cupy
        except Exception:
            if a.backend == "cupy":
                raise
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    t0 = time.time()
    cc = load_capture_config(a.config)
    t = targets(a.survey)
    log(f"[highway world] targets: {t['source']}; {'GPU' if gpu else 'CPU'}")
    fit = Fitter(cc, a.frames, a.scatterers, a.speed, a.seed, gpu, a.test_range)
    if a.check_only:
        return check_saved_world(a, cc, t, gpu)
    world = initial_world(t, a.speed)
    log("[1/3] range profile")
    fit_profile(fit, world, t, a.seed, 3, log)
    log("[2/3] patchiness x barrier strength")
    best = None
    for ps in a.patch_sigma_db:
        for bd in a.barrier_db:
            w = copy.deepcopy(world)
            w["impairments"]["patch_sigma_db"] = ps
            w["impairments"]["barriers"] = [[-7.0, 0.8, bd], [9.0, 0.6, bd - 6.0]]
            m = fit.measure(w, a.seed, t)
            e = errors(m, t)
            score = e["occupancy_decades_rms"] + 0.05 * e["profile_db_rms"]
            log(f"  patch sigma {ps:g} dB, barrier {bd:g} dB: patchiness {e['occupancy_decades_rms']:.2f} decades, "
                f"echo {e['profile_db_rms']:.2f} dB")
            if best is None or score < best[0]:
                best = (score, w)
    world = best[1]
    log("[3/3] final profile touch-up + check on a NEW random road (seed + 1)")
    fit_profile(fit, world, t, a.seed, 2, log)
    m = fit.measure(world, a.seed + 1, t)
    world["realistic"] = {"cnr_db_raw": round(m["cnr_db_raw"], 2), "lab_cnr_db": round(m["lab_cnr_db"], 2),
                          "lab_test_range_m": list(a.test_range)}
    world["stress_lab_cnr_db"] = [round(m["lab_cnr_db"], 1), 20.0, 35.0, 50.0]
    world["impairments"]["cnr_db"] = round(m["cnr_db_raw"], 2)
    world["fit"] = {**errors(m, t), "targets": t["source"], "evaluations": fit.evals, "frames": a.frames,
                    "scatterers": a.scatterers}
    world["fit"].pop("profile")
    header = ("# Highway world: fake clutter shaped like the real recordings (scripts/build_highway_world.py).\n"
              "# Lab: --scenarios highway --cnr-db <stress_lab_cnr_db>; the first value is the real level.\n")
    Path(a.out).write_text(header + yaml.safe_dump(world, sort_keys=False))
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    text = report(t, m, world, time.time() - t0)
    Path(a.report).write_text(text)
    log(text)
    log(f"written: {a.out}, {a.report}")
    return 0


def check_saved_world(a, cc, reference, gpu=None):
    """Independent simulator seeds, NOT independent real-world validation. Reports discrepancies;
    never refits to make them pass. Counts all echoes together, just like the real survey."""
    from radar_stap.highway_world import load_world
    from radar_stap.traffic import make_traffic, frame_targets

    world = load_world(a.out)
    rows = []
    speed = float(world["speed_mps"])
    for seed in a.check_seeds:
        f = Fitter(cc, a.frames, a.scatterers, speed, seed, gpu, a.test_range)
        for kind in ("highway", "highway_hard"):
            imp = world_impairments(world, hard=kind == "highway_hard", **f.common)
            for with_cars in (False, True):
                cars = make_traffic(np.random.default_rng(seed + 7), speed, a.frames, 0.02, a.test_range, -18.)
                targets_fn = (lambda fr, pos, vel: frame_targets(cars, fr, 0.02, pos, vel)) if with_cars else None
                comp = inject(cc, f.noise, imp, [], static_removal=False, log=lambda *x: None,
                              xp=gpu, targets_fn=targets_fn)
                X, ra = to_snapshots(comp["real"] + comp["clutter"] + comp["targets"], cc, None)
                S = Survey(cc, ra.range_m)
                S.add_all(X, list(range(a.frames)))
                S.add(X, list(range(a.frames)), [speed] * a.frames)
                summary = S.summary()
                m = {"all": summary["all_echoes"]}
                rows.append({"seed": seed, "scenario": kind, "cars": with_cars, "frames": a.frames,
                             "errors": errors(m, reference), "survey": summary})
    prefix = Path(a.check_out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    (prefix.with_suffix(".json")).write_text(json.dumps({"reference": reference, "runs": rows,
        "limitations": "new simulator seeds only; real reference was used for fitting; hard-world knobs are stress assumptions, not measured joint distributions"}, indent=1))
    lines = ["# Saved highway world: independent-seed survey check", "", f"Reference: {reference['source']}", "",
             "No refit. All echoes counted together. Hard highway is deliberately harder, not a match target.",
             "This checks summary statistics, not proof that synthetic scenes reproduce every real interaction.", "",
             "| Seed | Scenario | Cars | Profile RMS error dB | Occupancy RMS log10 error |",
             "| --- | --- | --- | --- | --- |"]
    for row in rows:
        e = row["errors"]
        lines.append(f"| {row['seed']} | {row['scenario']} | {row['cars']} | {e['profile_db_rms']:.2f} | {e['occupancy_decades_rms']:.2f} |")
    text = "\n".join(lines) + "\n"
    prefix.with_suffix(".md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
