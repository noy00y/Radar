"""ONE BUTTON: survey the REAL recordings -- what is actually in them (no injection, no STAP).

    python scripts/survey.py

Needs outputs/highway/frame_manifest.json (scripts/select_frames.py: corrupt frames + ego speed per
frame). Section 0 (all echoes together vs noise) uses EVERY non-corrupt frame and needs no speed. The
later sections split stationary from moving, which needs the ego speed, so they use only the frames
whose speed could be read (above ~104 km/h the radar's speed range wraps and it often can't). The data are read WITHOUT
the YAML rx_calibration; the calibration check compares none / YAML / estimated-in-the-car itself.
Measurements and their accuracy (checked on synthetic recordings with known answers): see
src/radar_stap/survey.py and tests/test_survey.py.

Outputs (re-running skips finished recordings; --force redoes them):
  outputs/survey/<recording>.json   all numbers for one recording
  outputs/survey/survey.md          the tables to read / paste back
  outputs/survey/survey.json        everything, plus the calibration over all recordings
  <storage.root>/radar_stap/survey/<recording>.npz   detail arrays (stationary image, detections)
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from radar_stap.adc_loader import load_capture_file  # noqa: E402
from radar_stap.capture import load_capture_config  # noqa: E402
from radar_stap.stap_lab import to_snapshots  # noqa: E402
from radar_stap.storage import check_storage, storage_root  # noqa: E402
from radar_stap.survey import SURVEY_VERSION, Survey  # noqa: E402

USABLE_LABELS = ("moving", "near_wrap")


def survey_file(path, entry, cc, chunk_frames, details_dir, log=print) -> dict:
    import dataclasses

    fmt = dataclasses.replace(cc.adc_format, num_frames=None)
    cube, _ = load_capture_file(str(path), fmt, cc.allow_partial_final_frame, None)
    F = cube.shape[0]
    lost = np.zeros(F, bool)
    lost[:len(entry["lost_chirp"])] = np.asarray(entry["lost_chirp"], bool)[:F]
    label = np.asarray(entry["label"])[:F]
    speed = np.asarray(entry["speed_smooth_mps"], float)[:F]
    unrel = np.asarray(entry.get("speed_unreliable", np.zeros(F, bool)), bool)[:F]
    usable = ~lost & np.isin(label, USABLE_LABELS) & ~unrel
    _, raxis = to_snapshots(cube[:1], cc, None)
    S = Survey(cc, raxis.range_m)
    t0 = time.time()
    for c0 in range(0, F, chunk_frames):
        c1 = min(F, c0 + chunk_frames)
        S.add_raw(cube[c0:c1])
        ok = np.flatnonzero(~lost[c0:c1]) + c0  # every non-corrupt frame
        if ok.size:
            Xa, _ = to_snapshots(cube[ok], cc, None)
            S.add_all(Xa, ok.tolist())
        idx = np.flatnonzero(usable[c0:c1]) + c0
        if idx.size:
            X, _ = to_snapshots(cube[idx], cc, None)  # no calibration: the survey judges it
            S.add(X, idx.tolist(), speed[idx].tolist())
    out = S.summary()
    vals, cnt = np.unique(label, return_counts=True)
    out["recording"] = Path(path).name
    out["frames"] = {"total": int(F), "usable": int(usable.sum()), "not_corrupt": int((~lost).sum()), "corrupt": int(lost.sum()),
                     "labels": {str(v): int(c) for v, c in zip(vals, cnt)}}
    det = S.details()
    st = S.acc["strong"]
    det["strong_frames"] = np.array([s[0] for s in st], np.int32)
    det["strong_cells"] = np.stack([s[1] for s in st]) if st else np.zeros((0, S.C), np.complex64)
    details_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(details_dir / f"{Path(path).stem}.npz", **det)
    log(f"[survey] {Path(path).name}: {usable.sum()}/{F} frames used, {time.time() - t0:.0f} s")
    return out


def pooled_calibration(cc, details_dir, names) -> dict:
    """The calibration check over the strong returns of ALL recordings (more cells, one answer)."""
    cells, frames = [], []
    for n in names:
        p = details_dir / f"{Path(n).stem}.npz"
        if p.exists():
            z = np.load(p)
            cells.append(z["strong_cells"])
            frames.append(z["strong_frames"])
    if not cells:
        return {"note": "no detail files found"}
    P = Survey(cc, np.arange(4.0))
    P.acc["strong"] = list(zip(np.concatenate(frames).tolist(), np.concatenate(cells)))
    return P.calibration()


def fmt(x, spec=".1f"):
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)):
        return " / ".join(fmt(v, spec) for v in x)
    if isinstance(x, float) and x <= -100.0:
        return "none"  # nothing measurable above the noise
    return format(x, spec)


def report(results: dict, pooled: dict) -> str:
    names = list(results)
    g = lambda r, *ks: _get(results[r], ks)  # noqa: E731
    L = ["# Survey of the real recordings", "",
         "All levels are per receive channel, in dB relative to the measured noise of one (range, speed) cell.",
         "'none' = nothing measurable above the noise.", "",
         "## 0. ALL echoes together vs noise (every non-corrupt frame, no speed needed)", "",
         "Everything that reflects (road, barriers, poles, signs, cars, windshield leakage) counted as one. "
         "'Echo' = its power per receive channel over the noise. 'Cells' = (range, speed, beam) cells where a "
         "car could be; the % of them where echoes stand >= 6 / 10 dB over the noise (noise alone: 1.8% / 0.005%). "
         "May read up to ~1 dB low (see survey.py).", "",
         "| recording | frames used / total | noise dB | echo median dB | echo p10 / p90 dB | cells >= 6 dB | cells >= 10 dB |",
         "|---|---|---|---|---|---|---|"]
    for r in names:
        ae = g(r, "all_echoes") or {}
        oc = ae.get("occupancy_pct", {})
        L.append(f"| {r} | {ae.get('frames_used', 0)} / {g(r, 'frames', 'total')} | {fmt(ae.get('noise_db'))} | "
                 f"{fmt(ae.get('enr_db_median'))} | {fmt(ae.get('enr_db_p10_p90'))} | {fmt(oc.get('>= 6 dB'), '.2f')}% | "
                 f"{fmt(oc.get('>= 10 dB'), '.2f')}% |")
    prof0 = (g(names[0], "all_echoes", "enr_db_by_range") or {})
    if prof0:
        L += ["", "Echo by range (dB over noise):", "", "| recording | " + " | ".join(prof0) + " |", "|" + "---|" * (1 + len(prof0))]
        for r in names:
            p = g(r, "all_echoes", "enr_db_by_range") or {}
            L.append(f"| {r} | " + " | ".join(fmt(p.get(k)) for k in prof0) + " |")
        L += ["", "% of cells >= 10 dB over noise, by range:", "", "| recording | " + " | ".join(prof0) + " |",
              "|" + "---|" * (1 + len(prof0))]
        for r in names:
            p = g(r, "all_echoes", "occupancy_10db_pct_by_range") or {}
            L.append(f"| {r} | " + " | ".join(fmt(p.get(k), '.2f') for k in prof0) + " |")
    L += ["", "## 1. Frames whose car speed could be read (needed only for sections 2-4)", "",
          "Stationary = everything that stands still in the world (road, barriers, poles, signs, bridges).", "",
          "| recording | speed-readable frames / total | corrupt | ego speed median (min-max) m/s | noise dB (cross-check of section 0) | ADC clipped |",
          "|---|---|---|---|---|---|"]
    for r in names:
        e = g(r, "ego_speed_mps") or {}
        L.append(f"| {r} | {g(r, 'frames', 'usable')} / {g(r, 'frames', 'total')} | {g(r, 'frames', 'corrupt')} | "
                 f"{fmt(e.get('median'))} ({fmt(e.get('min'))}-{fmt(e.get('max'))}) | {fmt(g(r, 'noise_db'))} | "
                 f"{fmt(100 * (g(r, 'adc', 'clipped_fraction') or 0), '.3f')}% |")
    L += ["", "## 2. Stationary clutter (what STAP has to cancel)", "",
          "CNR = stationary power over noise. Spikiness E[tau^2]: 1 = smooth; higher = spikier "
          "(K-distribution nu = 1/(E-1)).", "",
          "| recording | CNR median dB | CNR p10 / p90 dB | spikiness E[tau^2] (nu) | strongest angle |",
          "|---|---|---|---|---|"]
    for r in names:
        pa = g(r, "stationary", "power_by_angle_db") or {}
        best = max(pa, key=pa.get) if pa else None
        L.append(f"| {r} | {fmt(g(r, 'stationary', 'cnr_db_median'))} | {fmt(g(r, 'stationary', 'cnr_db_p10_p90'))} | "
                 f"{fmt(g(r, 'stationary', 'spikiness_E_tau2'), '.2f')} ({fmt(g(r, 'stationary', 'spikiness_equivalent_nu'), '.2f')}) | "
                 f"{best + ' deg' if best else '-'} |")
    r0 = names[0]
    prof = g(r0, "stationary", "cnr_db_by_range") or {}
    if prof:
        L += ["", "CNR by range (dB), every recording:", "", "| recording | " + " | ".join(prof) + " |",
              "|" + "---|" * (1 + len(prof))]
        for r in names:
            p = g(r, "stationary", "cnr_db_by_range") or {}
            L.append(f"| {r} | " + " | ".join(fmt(p.get(k)) for k in prof) + " |")
    L += ["", "## 3. Strong stationary objects (poles, rails, signs: >= 15 dB over noise and >= 10 dB over the "
          "local stationary level)", "",
          "'smooth reference' = about what smooth clutter alone produces. Well above it = discrete objects OR very "
          "spiky clutter (compare with the spikiness in section 2; regular lateral offsets / spacing point to objects).", "",
          "| recording | per frame | smooth reference | strength p10/p50/p90 dB | main lateral offsets m (share) | "
          "along-track spacing p25/p50/p75 m |", "|---|---|---|---|---|---|"]
    for r in names:
        so = g(r, "stationary_objects") or {}
        lat = ", ".join(f"{o['offset_m']:+.0f} ({100 * o['share']:.0f}%)" for o in so.get("lateral_offset_m_top", [])[:3])
        L.append(f"| {r} | {fmt(so.get('per_frame'))} | {fmt(so.get('smooth_clutter_reference_per_frame'))} | "
                 f"{fmt(so.get('snr_db_p10_p50_p90'))} | {lat or '-'} | {fmt(so.get('along_track_spacing_m_p25_p50_p75'))} |")
    L += ["", "## 4. Movers visible without STAP (outside the stationary speeds)", "",
          "| recording | per frame | strength p10/p50/p90 dB | strength vs range (dB per decade) | extent m | "
          "flicker std dB | track frames p50/p90 | top radial speeds m/s |", "|---|---|---|---|---|---|---|---|"]
    for r in names:
        mv = g(r, "movers_outside_stationary_band") or {}
        top = ", ".join(f"{o['v_mps']:+.1f}" for o in mv.get("radial_speed_mps_top", [])[:3])
        L.append(f"| {r} | {fmt(mv.get('per_frame'))} | {fmt(mv.get('snr_db_p10_p50_p90'))} | "
                 f"{fmt(mv.get('snr_vs_range_slope_db_per_decade'))} | {fmt(mv.get('range_extent_m_p50'))} | "
                 f"{fmt(mv.get('flicker_db_std'))} | {fmt(mv.get('track_frames_p50_p90'), '.0f')} | {top or '-'} |")
    L += ["", "Free-space radar equation: a point target's power falls 40 dB per decade of range.", "",
          "## 5. Windshield / near range", "",
          "| recording | 0 m/s power below 1.5 m (dB over noise) | 0 m/s leakage in 8-40 m: max dB (at m) | mean dB |",
          "|---|---|---|---|"]
    for r in names:
        w = g(r, "windshield") or {}
        L.append(f"| {r} | {fmt(w.get('near_0mps_db_above_noise'))} | {fmt(w.get('leak_0mps_db_above_noise_max'))} "
                 f"({fmt(w.get('leak_at_m'), '.0f')}) | {fmt(w.get('leak_0mps_db_above_noise_mean'))} |")
    L += ["", "## 6. RX calibration (focus = how point-like strong returns look; 1 = perfect)", "",
          "| recording | cells | none | YAML (living room) | estimated in the car | best |", "|---|---|---|---|---|---|"]
    for r in names:
        c = g(r, "calibration") or {}
        f_ = c.get("focus", {})
        L.append(f"| {r} | {c.get('cells', 0)} | {fmt(f_.get('none', {}).get('mean'), '.3f')} | "
                 f"{fmt(f_.get('yaml', {}).get('mean'), '.3f')} | {fmt(f_.get('in_car', {}).get('mean'), '.3f')} | "
                 f"{c.get('best', '-')} |")
    f_ = pooled.get("focus", {})
    L += ["", f"**All recordings together** ({pooled.get('cells', 0)} cells; estimated on even frames, scored on odd): "
          f"none {fmt(f_.get('none', {}).get('mean'), '.3f')}, YAML {fmt(f_.get('yaml', {}).get('mean'), '.3f')}, "
          f"in-car {fmt(f_.get('in_car', {}).get('mean'), '.3f')} -> best: **{pooled.get('best', '-')}**"]
    ic = pooled.get("in_car_estimate")
    if ic:
        L += ["", f"In-car estimate: gain {ic['gain']}, phase {ic['phase_deg']} deg "
              f"(living-room YAML: gain {pooled.get('yaml_calibration', {}).get('gain')}, "
              f"phase {pooled.get('yaml_calibration', {}).get('phase_deg')} deg).",
              f"As YAML: `rx_calibration: {ic['as_yaml']}`"]
    return "\n".join(L) + "\n"


def _get(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/radar_capture_vehicle_highway.yaml")
    ap.add_argument("--inputs", nargs="+", default=["outputs/highway/bin*_Raw_0.bin"])
    ap.add_argument("--manifest", default="outputs/highway/frame_manifest.json")
    ap.add_argument("--out", default="outputs/survey")
    ap.add_argument("--storage-root", default=None, help="folder for the detail arrays (default: storage.root in the "
                                                          "config; 'none' = <out>/details)")
    ap.add_argument("--chunk-frames", type=int, default=200)
    ap.add_argument("--force", action="store_true", help="redo recordings that are already done")
    a = ap.parse_args(argv)
    cc = load_capture_config(a.config)
    files = sorted({p for g in a.inputs for p in glob.glob(g)}, key=lambda p: (len(Path(p).name), Path(p).name))
    if not files:
        raise SystemExit(f"no recordings match {a.inputs}")
    make = (f'python scripts/select_frames.py --config {a.config} --inputs "{" ".join(a.inputs)}" '
            f"--output {a.manifest}")
    if not Path(a.manifest).exists():
        raise SystemExit(f"{a.manifest} not found. Make it with:\n  {make}")
    try:
        man = {Path(e["file"]).name: e for e in json.loads(Path(a.manifest).read_text())["files"]}
    except (ValueError, KeyError, TypeError):
        raise SystemExit(f"{a.manifest} is empty or not a frame manifest. Delete it and make it with:\n  {make}")
    missing = [Path(f).name for f in files if Path(f).name not in man]
    if missing:
        raise SystemExit(f"{missing} not in {a.manifest}: re-run scripts/select_frames.py on them")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = storage_root(a.config, a.storage_root)
    if root is not None:
        check_storage(root, need_gb=0.2 * len(files))
    details = (root / "radar_stap" / "survey") if root is not None else out / "details"
    print(f"[survey] {len(files)} recordings; summaries -> {out}; detail arrays -> {details}", flush=True)
    results = {}
    for f in files:
        j = out / f"{Path(f).stem}.json"
        if j.exists() and (details / f"{Path(f).stem}.npz").exists() and not a.force:
            old = json.loads(j.read_text())
            if old.get("survey_version") == SURVEY_VERSION:  # older survey versions are redone automatically
                results[Path(f).name] = old
                continue
        r = survey_file(f, man[Path(f).name], cc, a.chunk_frames, details)
        j.write_text(json.dumps(r, indent=1))
        results[Path(f).name] = r
    pooled = pooled_calibration(cc, details, list(results))
    (out / "survey.json").write_text(json.dumps({"recordings": results, "calibration_all": pooled}, indent=1))
    text = report(results, pooled)
    (out / "survey.md").write_text(text)
    print(text)
    print(f"written: {out / 'survey.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
