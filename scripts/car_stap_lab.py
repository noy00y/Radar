"""Car STAP lab: real dashboard captures + injected forward-looking road clutter + injected targets.

    python scripts/car_stap_lab.py --config configs/radar_capture_vehicle_highway.yaml \
        --inputs "outputs/highway/bin*_Raw_0.bin"

EVERY frame of EVERY file is processed. The only frames left out are corrupt ones (a lost chirp,
flagged per frame in the manifest, which is built automatically if missing); a clean frame next to
a corrupt one is still tested and trains on its clean neighbours only. Frames are processed in
chunks (--chunk-frames; memory and resume step only), each chunk with its own random clutter field,
and the results of all chunks are merged exactly into one result per test condition.
Backend auto = GPU (CuPy) for the clutter synthesis and every adaptive method incl. JDL.

Why hybrid: the real road clutter in the dashboard captures is ~ -4 dB per element (noise
limited), so STAP has nothing to cancel. The real recording supplies the real receiver noise,
real cars and the board's real channel errors; known road clutter (for the dashboard mount and
speed) and known targets are added on top, so the ground truth is exact.

Per scenario (clean / impaired) the clutter is synthesised ONCE and then scaled (linear) to each
requested CNR, measured in the snapshot domain over the TEST range (clutter / real power per
element, the same definition evaluate() reports), so "CNR 30 dB" means exactly that.
Scenarios: clean (smooth Gaussian road), impaired (patches, discretes, edge, vibration), spiky
(clean + K-distributed texture of shape nu per resolution cell, one run per --spiky-nu; isolates
the effect of spikiness). Every run records the measured spikiness of the injected clutter at
the radar output (per-range-bin power 2nd moment; 1.0 = no spikes).
JDL needs one Doppler hypothesis per chirp, so it is evaluated on its own (unpadded) Doppler grid. Targets sit at boresight at known radial speeds
relative to the boresight clutter (delta_v), so Pd vs delta_v gives the minimum detectable velocity.
Results: <output-dir>/<input stem>/results.json (written after every run, resumable) + truth +
PNG plots.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar_stap.adc_loader import load_capture_file  # noqa: E402
from radar_stap.angle_processing import direction_from_angles  # noqa: E402
from radar_stap.capture import load_capture_config  # noqa: E402
from radar_stap.frame_select import scan_file, to_json  # noqa: E402
from radar_stap.highway_world import HARD, WORLD_SCENARIOS, load_world, world_impairments  # noqa: E402
from radar_stap.inject import Impairments, inject  # noqa: E402
from radar_stap.traffic import COMPOSITION, frame_targets, make_traffic, traffic_cells  # noqa: E402
from radar_stap.stap import build_method  # noqa: E402
from radar_stap.stap_lab import (EvalAccumulator, JointDomainLocalized, capture_model, evaluate,  # noqa: E402
                                 to_snapshots)

# fake-car speeds relative to the road, in RANGE order (6 m apart). Range neighbours differ by >= 10 m/s
# (~3 Doppler resolution cells) so no car sits in a neighbour's CA-CFAR window at the same speed
# (which hid cars by up to 13 dB in the first version, sorted 1, 2, 3, 4, ...).
DEFAULT_DELTAS = [1.0, 13.0, 2.0, 18.0, 3.0, -10.0, 4.0, -6.0, 6.0, -4.0, 9.0, -2.0]
SIM_TARGET_KEYS = ("name", "snr_db", "range_m", "angle_deg", "height_m", "radial_velocity_mps")


def ensure_manifest(path, files, config_path, cc) -> dict:
    """Load the frame manifest; scan (and add) every input file that is not in it yet."""
    p = Path(path)
    man = json.loads(p.read_text()) if p.exists() else {"config": str(config_path), "rules": "see radar_stap.frame_select",
                                                         "files": []}
    have = {Path(f["file"]).name for f in man["files"]}
    missing = [f for f in files if Path(f).name not in have]
    for f in missing:
        t0 = time.time()
        man["files"].append(to_json(scan_file(f, cc, log=lambda *x: None)))
        print(f"[manifest] scanned {Path(f).name} ({time.time() - t0:.0f} s)", flush=True)
    if missing:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(man))
    return man


def manifest_entry(manifest: dict, path) -> dict:
    entry = next((f for f in manifest["files"] if Path(f["file"]).name == Path(path).name), None)
    if entry is None:
        raise SystemExit(f"{path} not in the manifest")
    return entry


def make_targets(rmin, rmax, snr_db, deltas, speed, height_m, radar_h, vmax, height_t=0.75):
    """Boresight targets; radial velocity = boresight ground clutter at that range + delta (wrapped)."""
    r = np.linspace(rmin + 2, rmax - 2, len(deltas))
    out = []
    for i, (ri, d) in enumerate(zip(r, deltas)):
        v_clut = -speed * math.cos(math.asin(min(radar_h / ri, 1.0)))
        v_true = v_clut + d
        out.append({"name": f"t{i}", "snr_db": float(snr_db), "range_m": float(ri), "angle_deg": 0.0,
                    "height_m": float(height_t), "radial_velocity_mps": float((v_true + vmax) % (2 * vmax) - vmax),
                    "delta_v_mps": float(d), "clutter_v_mps": float(v_clut), "unwrapped_v_mps": float(v_true)})
    return out


def target_cells(snaps_t, W_na, targets, raxis, test_bins):
    """(test-bin index, Doppler index) of each target, located on its own (known) component."""
    tb = list(test_bins)
    cells, info = [], []
    for t in targets:
        b0 = int(np.argmin(np.abs(raxis.range_m - t["range_m"])))
        cand = [b for b in range(b0 - 1, b0 + 2) if b in tb]
        if not cand:
            continue
        p = [np.mean(np.max(np.abs(snaps_t[:, b] @ W_na.conj()) ** 2, axis=-1)) for b in cand]
        b = cand[int(np.argmax(p))]
        jd = int(np.argmax(np.mean(np.abs(snaps_t[:, b] @ W_na.conj()) ** 2, axis=0)))
        cells.append((tb.index(b), jd))
        info.append({**{k: t[k] for k in ("name", "range_m", "radial_velocity_mps", "delta_v_mps")},
                     "bin_range_m": float(raxis.range_m[b]), "doppler_index": jd})
    return cells, info


# Results format history. 2: circular MDV, CA-CFAR, training length / policy in the key; 3: CFAR at matched Pfa;
# 4: fake cars interleaved in speed (no CFAR masking), +-2 Doppler resolution cells excluded around each
# 5: EVERY non-corrupt frame of the file (chunked, merged), not a 10-frame window
# 6: fake-car strength swept (--target-snr-db, one run per strength, in the key)
# 7: clean policy learns from the data WITHOUT the fake cars (was: car range bins removed, sidelobes left);
#    every frame of a chunk solved at once from running sums, scoring on the GPU
RESULTS_SCHEMA = 10  # 10: raw-only baseline, hard highway, long-chunk traffic fix; do not mix older results


def run_key(scen: str, cnr: float, num_training: int, policy: str, snr: float | None = None) -> str:
    s = "" if snr is None else f"_snr{snr:g}"
    level = "real" if cnr == float("-inf") else f"{cnr:g}"
    return f"{scen}_cnr{level}{s}_nt{num_training}_{policy}"


def training_mask(valid: np.ndarray, cell_info: list, raxis, half_width: int = 2) -> np.ndarray:
    """Copy of ``valid`` with the injected targets' range bins (+-half_width) removed from training."""
    v = np.array(valid, bool)
    for c in cell_info:
        b = int(np.argmin(np.abs(raxis.range_m - c["bin_range_m"])))
        v[max(b - half_width, 0):b + half_width + 1] = False
    return v


def resolve_car_backend(name: str):
    """auto -> cupy if usable else numpy_batched (never silently the slow per-bin path)."""
    from radar_stap.backend import BackendUnavailable
    from radar_stap.batched import resolve_backend

    if name == "auto":
        try:
            return resolve_backend("cupy")
        except BackendUnavailable:
            return resolve_backend("numpy_batched")
    return resolve_backend(name)


def spikiness(clutter_snaps: np.ndarray, test_bins, half_window: int = 10) -> dict:
    """Spikiness of clutter at the radar output: per (frame, range bin) power, divided by a running
    median over +-half_window bins (removes the slow range trend), then E[P^2]/E[P]^2 (1 = constant
    power; Gaussian speckle with this array/beam reads ~1.1-1.2) and max/median."""
    P = np.mean(np.abs(clutter_snaps) ** 2, axis=-1)  # (frames, bins)
    tb = np.asarray(test_bins)
    ref = np.stack([np.median(P[:, max(b - half_window, 0):b + half_window + 1], axis=1) for b in tb], axis=1)
    x = (P[:, tb] / ref).ravel()
    x = x / x.mean()
    return {"power_moment": float(np.mean(x ** 2)), "max_over_median": float(x.max() / np.median(x)),
            "top5pct_power_share": float(np.sort(x)[::-1][:max(1, x.size // 20)].sum() / x.sum())}


def clutter_level(s: str) -> float:
    """--cnr-db value: a number (dB), or 'real' = NO fake clutter (the real recording's own clutter only)."""
    return float("-inf") if str(s).lower() in ("real", "none") else float(s)


def expand_scenarios(names, nus):
    out = []
    for n in names:
        out += [(f"spiky_nu{v:g}", "spiky", float(v)) for v in nus] if n == "spiky" else [(n, n, None)]
    return out


def scenario_impairments(name: str, speed: float, a, nu: float | None = None) -> Impairments:
    common = dict(platform_speed_mps=speed, platform_height_m=a.radar_height, depression_deg=-a.tilt_up_deg,
                  range_min_m=5.0, range_max_m=a.clutter_range_max, frame_period_s=a.frame_period,
                  cnr_db=30.0, motion="forward", azimuth_min_deg=-80.0, azimuth_max_deg=80.0,
                  num_scatterers=a.scatterers, seed=a.seed)
    if name in WORLD_SCENARIOS:  # shaped like the real recordings (configs/highway_world.yaml); hard = + HARD
        return world_impairments(load_world(getattr(a, "highway_world", None)), hard=name == "highway_hard", **common)
    if name == "clean":
        return Impairments.clean(**common)
    if name == "spiky":
        return Impairments.clean(**common, texture_shape=nu, texture_cell_deg=a.texture_cell_deg)
    # car-scale impairments: patchy road/verges, guard-rail-like discretes, a clutter edge inside the window
    return Impairments(**common, edge_range_m=70.0, edge_step_db=6.0, num_discretes=40, discrete_db=25.0,
                       patch_size_m=5.0, patch_size_deg=10.0, crab_deg=1.0, speed_jitter_mps=0.2,
                       vibration_amp_mm=0.05, vibration_hz=30.0)


def plot(results: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, run in results["runs"].items():
        ev = run["evaluation"]
        v = np.array(ev["velocity_mps"])
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for name, m in ev["methods"].items():
            if "sinr_loss_db" in m:
                ax[0].plot(np.array(m.get("velocity_mps", v)), m["sinr_loss_db"], label=name)
                roc = m.get("cfar_roc") or m.get("roc")
                if roc:
                    ax[1].semilogx(np.maximum(roc["pfa"], 1e-5), roc["pd"], label=name)
        ax[0].set(xlabel="radial velocity hypothesis (m/s)", ylabel="SINR loss (dB)", ylim=(-50, 2),
                  title=f"{key}: SINR loss vs Doppler (boresight)")
        ax[1].axvline(1e-3, color="k", lw=0.8, ls=":")
        ax[1].set(xlabel="false-alarm rate (measured)", ylabel="fraction of fake cars found",
                  title=f"{key}: CA-CFAR detector", xlim=(1e-5, 1))
        for x in ax:
            x.grid(alpha=0.3)
            x.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{key}_sinr_loss_roc.png", dpi=110)
        plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--live", action="store_true", help="offline replay: REAL bins only, no injections; output candidate tracks, not verified vehicle classifications")
    ap.add_argument("--live-beams", nargs="+", type=float, default=[-30, -15, 0, 15, 30])
    ap.add_argument("--live-pfa", type=float, default=1e-5)
    ap.add_argument("--live-censor", choices=["none", "gip", "gip_tuned", "ai"], default="none")
    ap.add_argument("--manifest", default="outputs/highway/frame_manifest.json",
                    help="per-frame lost-chirp flags (scripts/select_frames.py); built automatically if missing")
    ap.add_argument("--inputs", nargs="+", required=True, help="capture files, globs allowed; every frame is used")
    ap.add_argument("--output-dir", default="outputs/car_stap_lab")
    ap.add_argument("--chunk-frames", type=int, default=100,
                    help="test frames processed together (memory / resume step only; all frames are processed)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="QUICK CHECKS ONLY: first N frames of each file (default: all frames)")
    ap.add_argument("--doppler-hypotheses", type=int, default=64,
                    help="Doppler grid for the main methods (64 -> 0.9 m/s steps; JDL always uses one per chirp)")
    ap.add_argument("--num-training", type=int, nargs="+", default=None,
                    help="training bins per frame to sweep (default: the config value)")
    ap.add_argument("--training-policy", nargs="+", default=["clean", "contaminated"],
                    choices=["clean", "contaminated"],
                    help="clean: target bins removed from training (best case); contaminated: left in (realistic)")
    ap.add_argument("--backend", default="auto", choices=["auto", "cupy", "numpy_batched", "numpy"],
                    help="auto = cupy (GPU) if available else numpy_batched; numpy = per-bin reference")
    ap.add_argument("--precision", default=None, choices=["single", "double"],
                    help="default single on GPU, double on CPU")
    ap.add_argument("--batch-bins", type=int, default=32, help="(unused; kept so old commands still parse)")
    ap.add_argument("--frame-batch", type=int, default=8,
                    help="test frames solved together on the GPU (lower it if the GPU runs out of memory)")
    ap.add_argument("--cfar-ref", type=int, default=16, help="CA-CFAR reference cells per side")
    ap.add_argument("--cfar-guard", type=int, default=2, help="CA-CFAR guard cells per side")
    ap.add_argument("--test-range", type=float, nargs=2, default=None,
                    help="default: the world's (10-100 m, where the real clutter is) for highway-only runs, else 30 100")
    ap.add_argument("--methods", nargs="+", default=["nonadaptive", "jdl", "efa", "pc", "mvdr", "nscm"])
    ap.add_argument("--scenarios", nargs="+", default=["highway", "highway_hard"],
                    choices=["highway", "highway_hard", "clean", "impaired", "spiky"],
                    help="highway = fake clutter shaped like the real recordings (scripts/build_highway_world.py); "
                         "highway_hard = the same + gantries, a clutter edge, clutter motion, channel errors "
                         "(radar_stap.highway_world.HARD); clean / impaired / spiky = the older generic roads")
    ap.add_argument("--highway-world", default=None, help="fitted world (default configs/highway_world.yaml)")
    ap.add_argument("--cars", default="traffic", choices=["traffic", "boresight"],
                    help="traffic = realistic moving, flickering cars in real lanes (radar_stap.traffic), "
                         "strength given at 50 m; boresight = the old fixed cars straight ahead at --deltas")
    ap.add_argument("--spiky-nu", type=float, nargs="+", default=[1.0, 0.3, 0.1],
                    help="K-distribution shape per resolution cell for the spiky scenario (smaller = spikier)")
    ap.add_argument("--texture-cell-deg", type=float, default=30.0, help="texture cell width (about one beamwidth)")
    ap.add_argument("--cnr-db", type=clutter_level, nargs="+", default=None,
                    help="fake clutter / real power per element over the test range; 'real' = no fake clutter "
                         "(your recordings + fake cars only). Default for highway runs: real 20 35 50; "
                         "otherwise 20 30 40")
    ap.add_argument("--speed", type=float, default=None,
                    help="platform speed m/s. Default: the world's (30 m/s) for highway-only runs, else 27.78")
    ap.add_argument("--target-snr-db", type=float, nargs="+", default=None,
                    help="fake-car strengths, per raw sample vs real power; one run per value. Default: traffic "
                         "-21 -18 -15 dB at 50 m (the real cars' median, ~19.5 dB in the survey, is ~-18 dB here); "
                         "boresight -25 -22 -19")
    ap.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS,
                    help="target radial speed relative to the boresight clutter (m/s)")
    ap.add_argument("--radar-height", type=float, default=1.13)
    ap.add_argument("--tilt-up-deg", type=float, default=1.5)
    ap.add_argument("--frame-period", type=float, default=0.02)
    ap.add_argument("--clutter-range-max", type=float, default=125.0)
    ap.add_argument("--scatterers", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--snapshot-cache", default=None,
                    help="save the injected snapshots per chunk + road here and reuse them in later runs "
                         "(about 2 GB per recording and road type set; refuses if the data settings differ)")
    ap.add_argument("--censor", nargs="+", default=["none"], choices=["none", "gip", "gip_tuned", "ai", "oracle"],
                    help="training-data selection for the contaminated policy: none, gip (classical, textbook "
                         "threshold), gip_tuned (classical, threshold tuned like the AI's; needs --censor-model), "
                         "ai (needs --censor-model), oracle (VALIDATION ONLY: removes exactly the snapshots the "
                         "answer key says hold a car); each adds the policy contaminated_<name>")
    ap.add_argument("--censor-model", default="outputs/censor/censor_model.pkl",
                    help="AI censor trained by scripts/censor_train.py")
    ap.add_argument("--censor-max-fraction", type=float, default=0.25,
                    help="never remove more than this fraction of a frame's learning snapshots")
    ap.add_argument("--collect-dir", default=None,
                    help="COLLECT MODE: save AI training examples here (contaminated data) instead of evaluating")
    ap.add_argument("--collect-chunk-step", type=int, default=1,
                    help="collect mode: use every Nth chunk (training examples are a sample anyway; "
                         "evaluation always uses every frame)")
    ap.add_argument("--collect-per-condition", type=int, default=150,
                    help="collect mode: car snapshots kept per chunk and condition (plus twice as many car-free)")
    a = ap.parse_args(argv)
    hw_only = set(a.scenarios) <= set(WORLD_SCENARIOS)
    world = load_world(a.highway_world) if set(a.scenarios) & set(WORLD_SCENARIOS) else None
    if a.speed is None:
        a.speed = float(world["speed_mps"]) if hw_only else 27.78
    if a.cnr_db is None:
        # 'real' first: the recordings already hold the real clutter, so adding a fitted copy would double it
        a.cnr_db = [float("-inf")] + [float(c) for c in world["stress_lab_cnr_db"][1:]] if hw_only else [20.0, 30.0, 40.0]
    if a.target_snr_db is None:
        a.target_snr_db = [-21.0, -18.0, -15.0] if a.cars == "traffic" else [-25.0, -22.0, -19.0]
    if a.test_range is None:
        a.test_range = [float(x) for x in world["realistic"]["lab_test_range_m"]] if hw_only else [30.0, 100.0]
    if world is not None and abs(a.speed - float(world["speed_mps"])) > 0.5:
        print(f"note: --speed {a.speed} differs from the highway world's {world['speed_mps']} m/s")
    pols = [p for p in a.training_policy if p == "clean"]
    if "contaminated" in a.training_policy:
        pols += ["contaminated" if c == "none" else f"contaminated_{c}" for c in a.censor]
    a.policies = ["contaminated"] if a.collect_dir else pols

    t_start = time.time()
    cc = load_capture_config(a.config)
    tfr = int(cc.stap.training_frames)
    n_trains = a.num_training or [int(cc.stap.num_training)]
    xp, backend_used = resolve_car_backend(a.backend)
    precision = a.precision or ("single" if backend_used == "cupy" else "double")
    files = sorted({p for g in a.inputs for p in glob.glob(g)}, key=lambda p: (len(Path(p).name), Path(p).name))
    if not files:
        raise SystemExit(f"no input files match {a.inputs}")
    if a.live:
        for path in files:
            replay_file(a, cc, path, xp, precision)
        return 0
    manifest = ensure_manifest(a.manifest, files, a.config, cc)
    print(f"backend: {backend_used} ({precision}), {len(files)} files, every frame except lost-chirp ones, "
          f"chunks of {a.chunk_frames}, {a.doppler_hypotheses} Doppler hypotheses, training {n_trains} x {tfr} frames, "
          f"policy {a.policies}" + (f", COLLECT MODE -> {a.collect_dir}" if a.collect_dir else ""), flush=True)
    for path in files:
        run_file(a, cc, path, manifest_entry(manifest, path), xp, backend_used, precision, n_trains, tfr)
    print(f"all files done in {time.time() - t_start:.0f} s")
    return 0


def run_file(a, cc, path, entry, xp, backend_used, precision, n_trains, tfr) -> Path:
    """Every non-corrupt frame of one file, chunk by chunk (resumable), merged per test condition."""
    from radar_stap.censor import build_censor, car_labels, snapshot_features

    t_file = time.time()
    half = tfr // 2
    name = Path(path).name
    out_dir = Path(a.collect_dir or a.output_dir) / Path(path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path, prog_path = out_dir / "results.json", out_dir / "progress.json"
    old = json.loads(res_path.read_text()) if res_path.exists() else None
    if old is not None and old.get("schema") != RESULTS_SCHEMA:  # older format: keep aside, never mix
        keep = res_path.with_name(f"results_v{old.get('schema', 1)}.json")
        res_path.replace(keep)
        print(f"older results (format {old.get('schema', 1)}) moved to {keep}")
    nF = int(entry["num_frames"]) if a.max_frames is None else min(int(entry["num_frames"]), a.max_frames)
    lost = np.asarray(entry["lost_chirp"], bool)[:nF]
    chunks = [(s, min(s + a.chunk_frames, nF)) for s in range(0, nF, a.chunk_frames)]
    scens = expand_scenarios(a.scenarios, a.spiky_nu)
    conds = [(c, snr, nt, pol) for c in a.cnr_db for snr in a.target_snr_db for nt in n_trains
             for pol in a.policies]
    sig = {"schema": RESULTS_SCHEMA, "frames": nF, "chunk_frames": a.chunk_frames, "seed": a.seed,
           "keys": sorted(run_key(s, c, nt, p, snr) for s, _, _ in scens for c, snr, nt, p in conds),
           "methods": list(a.methods), "doppler_hypotheses": a.doppler_hypotheses, "cars": a.cars,
           "collect": bool(a.collect_dir), "censor_max_fraction": a.censor_max_fraction,
           "censor_model": ([str(a.censor_model), Path(a.censor_model).stat().st_mtime]
                            if {"ai", "gip_tuned"} & set(a.censor) and Path(a.censor_model).exists() else None)}
    # Resume is valid only for the same physical data, world, calibration and censor settings.
    import hashlib
    physical = {k: vars(a).get(k) for k in ("speed", "scatterers", "radar_height", "tilt_up_deg", "test_range",
                "deltas", "texture_cell_deg", "clutter_range_max", "frame_period", "cfar_ref", "cfar_guard",
                "collect_chunk_step", "collect_per_condition")}
    physical["config_sha256"] = hashlib.sha256(Path(a.config).read_bytes()).hexdigest()
    physical["world"] = load_world(a.highway_world) if set(a.scenarios) & set(WORLD_SCENARIOS) else None
    physical["hard_defaults"] = HARD
    physical["lost"] = lost.tolist()
    physical["input"] = [str(Path(path).resolve()), Path(path).stat().st_size, Path(path).stat().st_mtime_ns]
    sig["physical"] = physical
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else None
    if prog is not None and prog.get("signature") != sig:
        print(f"[{name}] settings differ from the saved progress: starting this file again")
        prog = None
    prog = prog or {"signature": sig, "chunks_done": [], "acc": {}, "info": {}}

    fmt = dataclasses.replace(cc.adc_format, num_frames=None)
    cube, _ = load_capture_file(path, fmt, cc.allow_partial_final_frame, nF)
    model = capture_model(cc)
    D = model.num_channels * model.num_loops
    nu = model.doppler_grid(a.doppler_hypotheses)
    nu_j = model.doppler_grid(cc.adc_format.chirps_per_frame)
    S_main = model.steering(direction_from_angles(0.0), nu)
    cxp = xp if backend_used == "cupy" else np  # GIP / features on the GPU too
    censors = {} if a.collect_dir else {c: build_censor(c, D, a.censor_model, a.censor_max_fraction, xp=cxp)
                                         for c in a.censor if c not in ("none", "oracle")}
    if a.snapshot_cache:  # cached snapshots are only valid for the exact same injected data
        csig = {k: vars(a)[k] for k in ("seed", "scatterers", "speed", "radar_height", "tilt_up_deg", "test_range",
                                         "deltas", "chunk_frames", "max_frames", "texture_cell_deg",
                                         "clutter_range_max", "frame_period", "config")}
        csig["injected_car_db"] = float(a.target_snr_db[0])
        csig["schema"] = RESULTS_SCHEMA
        csig["config_sha256"] = physical["config_sha256"]
        csig["cars"] = a.cars
        csig["scenarios"] = list(a.scenarios)
        if set(a.scenarios) & set(WORLD_SCENARIOS):
            wd = load_world(a.highway_world)
            csig["highway_world"] = {"impairments": wd.get("impairments"), "hard": {**HARD, **(wd.get("hard") or {})}}
        sig_path = Path(a.snapshot_cache) / "signature.json"
        if sig_path.exists() and json.loads(sig_path.read_text()) != csig:
            raise SystemExit(f"{sig_path}: cached snapshots were made with different settings; use another "
                             f"--snapshot-cache folder")
        sig_path.parent.mkdir(parents=True, exist_ok=True)
        sig_path.write_text(json.dumps(csig, indent=1))
    for cn_ in ("ai", "gip_tuned"):
        if cn_ in censors and Path(path).stem in censors[cn_].info.get("trained_on", []):
            raise SystemExit(f"{name}: the model {a.censor_model} ({cn_}) was trained on this recording; evaluate "
                             f"it with the model trained on the other half")
    w = cc.waveform
    vmax = (299792458.0 / w.carrier_frequency_hz) / (4 * (w.idle_time_s + w.ramp_end_time_s))  # single TX
    look = direction_from_angles(0.0)
    snr_ref = float(a.target_snr_db[0])  # cars are injected once at this strength and rescaled (exact: linear)
    targets = make_targets(*a.test_range, snr_ref, a.deltas, a.speed, 0.0, a.radar_height, vmax)
    (out_dir / "targets_truth.json").write_text(json.dumps(
        {"frames": nF, "strengths_db": list(a.target_snr_db), "injected_at_db": snr_ref, "cars": a.cars,
         "targets": targets if a.cars == "boresight" else
         {"composition": list(COMPOSITION), "strength_at_m": 50.0, "note": "new random traffic per chunk (seeded)"}},
        indent=1))
    pv = [0.0, a.speed * math.cos(math.radians(a.tilt_up_deg)), -a.speed * math.sin(math.radians(a.tilt_up_deg))]
    gpu = xp if backend_used == "cupy" else None  # clutter synthesis on the GPU as well
    print(f"[{name}] {nF} frames: {int((~lost).sum())} tested, {int(lost.sum())} corrupt (lost chirp) left out, "
          f"{len(chunks)} chunks, {len(chunks) - len(prog['chunks_done'])} to do", flush=True)

    for ci, (c0, c1) in enumerate(chunks):
        if ci in prog["chunks_done"] or (a.collect_dir and ci % max(1, a.collect_chunk_step)):
            continue
        tc = time.time()
        lo, hi = max(0, c0 - half), min(nF, c1 + half)  # + the training neighbours of the edge frames
        tests = [f - lo for f in range(c0, c1) if not lost[f]]
        bad = [f - lo for f in range(lo, hi) if lost[f]]
        good = [f - lo for f in range(lo, hi) if not lost[f]]
        collect_buf = []
        tfn, car_names = None, None
        if a.cars == "traffic":  # the SAME traffic on every road of this chunk
            cars = make_traffic(np.random.default_rng(a.seed + 1000 * ci + 7), a.speed, hi - lo, a.frame_period,
                                a.test_range, snr_ref, a.radar_height)
            car_names = [c.name for c in cars]
            tfn = (lambda fr, pos, vel, cars=cars: frame_targets(cars, fr, a.frame_period, pos, vel))  # noqa: E731
        for scen, kind, tex_nu in (scens if tests else []):
            imp = dataclasses.replace(scenario_impairments(kind, a.speed, a, tex_nu), seed=a.seed + 1000 * ci)
            t0 = time.time()
            cdir = None if not a.snapshot_cache else Path(a.snapshot_cache) / Path(path).stem
            cf = None if cdir is None else cdir / f"chunk{ci:03d}_{scen}.npz"  # this road's clutter + cars
            cr = None if cdir is None else cdir / f"chunk{ci:03d}_real.npy"  # the real recording: same for every road
            if cf is not None and cf.exists() and cr.exists():
                z = np.load(cf)
                sn, sc, st = np.load(cr), z["sc"], z["st"]
                comp = {"impairments": json.loads(str(z["impairments"])),
                        "truth_frames": json.loads(str(z["truth_frames"])) if "truth_frames" in z.files else []}
                _, raxis = to_snapshots(cube[lo:lo + 1], cc, cc.rx_calibration)
            else:
                comp = inject(cc, cube[lo:hi], imp, [{k: t[k] for k in SIM_TARGET_KEYS} for t in targets],
                              static_removal=False, log=lambda *x: None, xp=gpu, targets_fn=tfn)
                sn, raxis = to_snapshots(comp["real"], cc, cc.rx_calibration)
                sc, _ = to_snapshots(comp["clutter"], cc, cc.rx_calibration)
                st, _ = to_snapshots(comp["targets"], cc, cc.rx_calibration)
                if cf is not None:  # complex64; written to a temp file first so a crash never leaves half a file
                    sn, sc, st = (np.asarray(x, np.complex64) for x in (sn, sc, st))
                    cdir.mkdir(parents=True, exist_ok=True)
                    if not cr.exists():
                        tmp = cr.with_name(cr.stem + ".tmp.npy")
                        np.save(tmp, sn)
                        tmp.replace(cr)
                    tmp = cf.with_name(cf.stem + ".tmp.npz")
                    np.savez(tmp, sc=sc, st=st, impairments=json.dumps(comp["impairments"]),
                             truth_frames=json.dumps(comp.get("truth_frames", [])))
                    tmp.replace(cf)
            t_inj = time.time() - t0
            valid = (raxis.range_m >= cc.processing.range_min_m) & (raxis.range_m <= cc.processing.range_max_m)
            test_bins = np.flatnonzero((raxis.range_m >= a.test_range[0]) & (raxis.range_m <= a.test_range[1]))
            spk = spikiness(sc[tests], test_bins)
            cnr0 = float(np.mean(np.abs(sc[tests][:, test_bins]) ** 2) / np.mean(np.abs(sn[tests][:, test_bins]) ** 2))
            noise_el = float(np.mean(np.abs(sn[good][:, test_bins]) ** 2))
            feat_cache = {}  # (CNR, car strength) -> features: GIP and AI share one pass
            if a.collect_dir:  # real objects in the recording itself: unknown label, never used as examples
                real_amb = snapshot_features(sn, S_main, valid, xp=cxp)[..., -1] > 10.0
            cells, cell_info = {}, {}
            for grid_name, grid in (("main", nu), ("jdl", nu_j)):
                if a.cars == "traffic":  # per frame, from each car's true range and radial speed
                    pf = traffic_cells(comp["truth_frames"], car_names, raxis.range_m, test_bins, model.velocity_of(grid),
                                       range_doppler_s=w.carrier_frequency_hz / w.chirp_slope_hz_per_s)[:, tests, :]
                    cells[grid_name] = pf
                    cell_info[grid_name] = [{"name": n, "scored_frames": int(((pf[k, :, 0] >= 0) & (pf[k, :, 2] == 1)).sum()),
                                             "in_window_frames": int((pf[k, :, 0] >= 0).sum())}
                                            for k, n in enumerate(car_names)]
                    continue
                W_na = build_method("nonadaptive", model, cc.stap).weights(None, model.steering(look, grid), grid).W
                cells[grid_name], cell_info[grid_name] = target_cells(st[tests], W_na, targets, raxis, test_bins)
            common = dict(cfar_ref=a.cfar_ref, cfar_guard=a.cfar_guard, log=lambda *x: None, backend=xp,
                          precision=precision, frame_batch=a.frame_batch, exclude_frames=bad)
            amp = {snr: 10 ** ((snr - snr_ref) / 20) for snr in a.target_snr_db}  # car amplitude vs injected
            groups = {}
            for cnr, snr, nt, pol in conds:
                groups.setdefault((cnr, nt, pol), []).append(snr)
            for (cnr, nt, pol), snrs in groups.items():
                g = 0.0 if cnr == float("-inf") else math.sqrt(10 ** (cnr / 10) / cnr0)
                base = {"noise": sn, "clutter": sc * g}
                base["train"] = base["noise"] + base["clutter"]  # the same data WITHOUT the fake cars
                methods = {m: build_method(m, model, cc.stap, noise_level=noise_el, platform_velocity_mps=pv)
                           for m in a.methods if m != "jdl"}
                # clean: the filters learn from the data without the fake cars, so ONE set of filters serves
                # every car strength (scored by rescaling the cars' filtered output: exact, it is linear).
                # contaminated: the cars are in the learning data, so each strength learns its own filters.
                jobs = [(snrs, "train")] if pol == "clean" else [([s], "total") for s in snrs]
                for js, tkey in jobs:
                    t1 = time.time()
                    if tkey == "total":
                        snaps = dict(base, targets=st * amp[js[0]])
                        scales = [1.0]
                    else:
                        snaps = dict(base, targets=st)
                        scales = [amp[s] for s in js]
                    snaps["total"] = base["train"] + snaps["targets"]
                    keep, cstat = None, None
                    if a.collect_dir:
                        feats = snapshot_features(snaps["total"], S_main, valid, xp=cxp)
                        lab = car_labels(snaps["targets"], noise_el)
                        fi, bi = np.meshgrid(tests, np.flatnonzero(valid), indexing="ij")
                        fi, bi = fi.ravel(), bi.ravel()
                        y = lab[fi, bi]
                        pos, neg = np.flatnonzero(y), np.flatnonzero(~y & ~real_amb[fi, bi])
                        rng = np.random.default_rng([a.seed, ci, len(collect_buf)])
                        k = a.collect_per_condition
                        sel = np.concatenate([rng.choice(pos, min(pos.size, k), replace=False),
                                              rng.choice(neg, min(neg.size, 2 * k), replace=False)])
                        collect_buf.append({"X": feats[fi[sel], bi[sel]].astype(np.float16), "y": y[sel],
                                            "frame": (fi[sel] + lo).astype(np.int32), "bin": bi[sel].astype(np.int32),
                                            "scenario": np.full(sel.size, scen), "cnr_db": np.full(sel.size, cnr),
                                            "car_db": np.full(sel.size, js[0])})
                        continue
                    cname = pol.split("_", 1)[1] if "_" in pol else None
                    if cname:
                        lab = car_labels(snaps["targets"], noise_el)
                        if cname == "oracle":  # VALIDATION ONLY: the answer key itself (perfect flagging)
                            keep = np.broadcast_to(np.asarray(valid, bool), lab.shape) & ~lab
                        else:
                            fk = (cnr, js[0])
                            if fk not in feat_cache:
                                feat_cache[fk] = snapshot_features(snaps["total"], S_main, valid, xp=cxp)
                            keep = censors[cname].keep_from_features(feat_cache[fk], valid)
                        vm = np.broadcast_to(np.asarray(valid, bool), keep.shape)[tests]
                        kt, lt = keep[tests], lab[tests]
                        cstat = {"removed": float((~kt & vm).sum() / vm.sum()),
                                 "car_snapshots_removed": float((~kt & lt & vm).sum() / max((lt & vm).sum(), 1)),
                                 "carfree_snapshots_removed": float((~kt & ~lt & vm).sum() / max((~lt & vm).sum(), 1))}
                    evs = evaluate(snaps, model, methods, look, nu, tests, test_bins, valid, nt, cc.stap.num_guard,
                                   tfr, truth_cells=cells["main"], training_key=tkey, target_scales=scales,
                                   training_keep=keep, **common)
                    if "jdl" in a.methods:
                        jdl = JointDomainLocalized(model, look, noise_level=noise_el,
                                                   forward_backward=bool(cc.stap.forward_backward))
                        ejs = evaluate(snaps, model, {"jdl": jdl}, look, nu_j, tests, test_bins, valid, nt,
                                       cc.stap.num_guard, tfr, truth_cells=cells["jdl"], training_key=tkey,
                                       target_scales=scales, training_keep=keep, **common)
                        for s_amp, ej in ejs.items():
                            if "sinr_loss_db" in ej["methods"]["jdl"]:
                                ej["methods"]["jdl"]["velocity_mps"] = ej["velocity_mps"]  # its own Doppler grid
                            evs[s_amp]["methods"]["jdl"] = ej["methods"]["jdl"]
                    t_eval = (time.time() - t1) / len(js)
                    for snr, s_amp in zip(js, scales):
                        ev = evs[s_amp]
                        key = run_key(scen, cnr, nt, pol, snr)
                        acc = EvalAccumulator(D, a.cfar_ref, state=prog["acc"].get(key))
                        acc.add(ev, len(tests), {m: cells["jdl"] if m == "jdl" else cells["main"] for m in ev["methods"]})
                        prog["acc"][key] = acc.state()
                        info = prog["info"].setdefault(key, {
                            "scenario": scen, "texture_shape": tex_nu, "cnr_db": cnr, "target_snr_db": snr,
                             "added_clutter": cnr != float("-inf"),
                            "num_training": nt, "training_frames": tfr, "training_policy": pol,
                            "training_data": "without the fake cars" if pol == "clean" else "with the fake cars",
                            "impairments": comp["impairments"], "target_cells": cell_info,
                            "test_range_m": [float(raxis.range_m[test_bins[0]]), float(raxis.range_m[test_bins[-1]])],
                            "inject_seconds": 0.0, "evaluate_seconds": 0.0, "spikiness_sum": {k: 0.0 for k in spk},
                            "spikiness_frames": 0})
                        info["inject_seconds"] += t_inj / len(conds)
                        info["evaluate_seconds"] += t_eval
                        for k, v in spk.items():
                            info["spikiness_sum"][k] += v * len(tests)
                        info["spikiness_frames"] += len(tests)
                        if cstat:
                            cs = info.setdefault("censor_sum", {k: 0.0 for k in cstat})
                            for k, v in cstat.items():
                                cs[k] += v * len(tests)
        if a.collect_dir and collect_buf:
            np.savez_compressed(out_dir / f"chunk{ci:03d}.npz",
                                **{k: np.concatenate([b[k] for b in collect_buf]) for k in collect_buf[0]})
        prog["chunks_done"].append(ci)
        prog_path.write_text(json.dumps(prog))  # only complete chunks are saved: a restart never double-counts
        step = max(1, a.collect_chunk_step) if a.collect_dir else 1
        left = sum(1 for c in range(len(chunks)) if c not in prog["chunks_done"] and c % step == 0)
        print(f"[{name}] chunk {len(prog['chunks_done'])}/{len(chunks)} (frames {c0}-{c1 - 1}, {len(tests)} tested): "
              f"{time.time() - tc:.0f} s, about {left * (time.time() - tc) / 3600:.1f} h left for this file", flush=True)

    if a.collect_dir:
        print(f"[{name}] collected AI training examples in {out_dir} ({time.time() - t_file:.0f} s)", flush=True)
        return out_dir
    results = {"schema": RESULTS_SCHEMA, "input": str(path), "frames_in_file": nF,
               "frames_tested": int((~lost).sum()), "frames_corrupt_left_out": int(lost.sum()),
               "corrupt_frames": np.flatnonzero(lost).tolist(), "chunks": len(chunks), "backend": backend_used,
               "precision": precision, "args": vars(a), "runs": {}, "accumulators": prog["acc"],
               "physical_signature": physical}
    for key, state in prog["acc"].items():
        ev = EvalAccumulator(D, a.cfar_ref, state=state).result()
        info = dict(prog["info"][key])
        n_spk, s_spk = info.pop("spikiness_frames"), info.pop("spikiness_sum")
        info["spikiness"] = {k: v / max(n_spk, 1) for k, v in s_spk.items()}
        if "censor_sum" in info:  # fractions of the test frames' learning snapshots removed
            info["censor"] = {k: v / max(n_spk, 1) for k, v in info.pop("censor_sum").items()}
        info.update({"backend": backend_used, "precision": precision, "frames_tested": ev["frames"],
                     "measured_cnr_db": ev["cnr_per_element_db"], "evaluation": ev})
        results["runs"][key] = info
        summ = ", ".join(f"{n}: MDV5 {m['mdv_mps']['5db']:.1f} Pd {m['cfar']['0.001']['matched_pd']:.2f}"
                         for n, m in ev["methods"].items() if "mdv_mps" in m and "cfar" in m)
        print(f"[{name} {key}] {ev['frames']} frames, CNR {ev['cnr_per_element_db']:.1f} dB | {summ}", flush=True)
    res_path.write_text(json.dumps(results))
    plot(results, out_dir)
    print(f"[{name}] done in {time.time() - t_file:.0f} s -> {res_path}", flush=True)
    return res_path


class ReplayTracker:
    """Offline candidate association, NOT a vehicle classifier. Doppler is unwrapped against measured
    range migration after two observations; ambiguous early estimates remain wrapped. Tracks need
    three hits to be confirmed. Constant-range-rate prediction, one detection per track per frame."""
    def __init__(self, period, velocity_period, max_gap=5):
        self.T, self.period, self.gap = period, velocity_period, max_gap
        self.active, self.next_id = [], 1

    def update(self, frame, detections):
        from scipy.optimize import linear_sum_assignment

        self.active = [t for t in self.active if frame - t["last"] <= self.gap]
        cost = np.full((len(self.active), len(detections)), 1e6)
        for i, t in enumerate(self.active):
            dt = (frame - t["last"]) * self.T
            for j, d in enumerate(detections):
                dr = abs(d["range_m"] - (t["range"] + t["rate"] * dt))
                dv = abs((d["radial_wrapped_mps"] - t["wrapped"] + self.period / 2) % self.period - self.period / 2)
                da = abs(d["angle_deg"] - t["angle"])
                if dr <= 3.0 + 80 * dt and dv <= 6 and da <= 25:
                    cost[i, j] = dr / (3 + 80 * dt) + dv / 6 + da / 25
        pairs = [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e5] if cost.size else []
        assigned = {j for _, j in pairs}
        for j, d in enumerate(detections):
            pair = next((i for i, jj in pairs if jj == j), None)
            if pair is None:
                t = {"id": self.next_id, "first": frame, "last": frame, "hits": 0, "range": d["range_m"],
                     "wrapped": d["radial_wrapped_mps"], "rate": d["radial_wrapped_mps"], "angle": d["angle_deg"]}
                self.next_id += 1
                self.active.append(t)
            else:
                t = self.active[pair]
            if j in assigned:
                rate = (d["range_m"] - t["range"]) / ((frame - t["last"]) * self.T)
                t["rate"] = rate if t["hits"] == 1 else 0.7 * t["rate"] + 0.3 * rate
            t.update(last=frame, range=d["range_m"], wrapped=d["radial_wrapped_mps"], angle=d["angle_deg"], hits=t["hits"] + 1)
            vr = d["radial_wrapped_mps"]
            if t["hits"] >= 3:
                vr += self.period * round((t["rate"] - vr) / self.period)
            d.update(track_id=t["id"], track_hits=t["hits"], confirmed=t["hits"] >= 3,
                     radial_unwrapped_mps=vr if t["hits"] >= 3 else None)
        return detections


def replay_peaks(power, ranges, velocities, angles, pfa, ref=16, guard=2):
    """CFAR per beam with range/Doppler local maxima, then suppress duplicates across beams.
    Nominal Pfa is PER CELL, not a calibrated scene/track false-alarm rate."""
    from scipy.ndimage import maximum_filter
    from radar_stap.stap_lab import ca_cfar_statistic, cfar_alpha

    T, n = ca_cfar_statistic(power, ref, guard)
    local = maximum_filter(power, size=(1, 3, 3), mode="wrap")
    mask = (T > cfar_alpha(n, pfa)[None, :, None]) & (power >= local)
    inds = np.argwhere(mask)
    order = sorted(inds.tolist(), key=lambda q: float(T[tuple(q)]), reverse=True)
    out, span = [], len(velocities) * abs(velocities[1] - velocities[0])
    for a, b, j in order:
        rr, vr, angle = float(ranges[b]), float(velocities[j]), float(angles[a])
        if any(abs(rr - d["range_m"]) < 1.5 and abs((vr - d["radial_wrapped_mps"] + span / 2) % span - span / 2) < 4
               and abs(angle - d["angle_deg"]) <= 30 for d in out):
            continue
        out.append({"range_m": rr, "radial_wrapped_mps": vr, "angle_deg": angle,
                    "cfar_ratio_db": float(10 * np.log10(max(T[a, b, j], 1e-30)))})
    return out


def replay_file(a, cc, path, xp, precision):
    """REAL data only. No simulator/answer key used. Offline speed -> multi-look STAP -> CFAR ->
    candidate tracks. Absolute radial motion is withheld if ego speed or Doppler unwrap is unknown.
    Candidate tracks are not proof of cars: no labels/video exist to measure real-car precision/recall."""
    import csv
    from radar_stap.batched import run_adaptive_frames
    from radar_stap.censor import build_censor, snapshot_features
    from radar_stap.ego_speed import EgoSpeed, estimate
    from radar_stap.frame_select import lost_chirp_frames

    if not 0 < a.live_pfa < 1 or a.frame_period <= 0:
        raise ValueError("live-pfa must be in (0,1), frame-period positive")
    fmt = dataclasses.replace(cc.adc_format, num_frames=None)
    cube, _ = load_capture_file(path, fmt, cc.allow_partial_final_frame, a.max_frames)
    lost, _ = lost_chirp_frames(cube)
    ego = estimate(cube, cc, lost, est=EgoSpeed(cc, frame_period_s=a.frame_period))
    folder = Path(a.output_dir) / Path(path).stem / "real_replay"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ego_speed.json").write_text(json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ego.items()}))
    model = capture_model(cc)
    D, half = model.num_channels * model.num_loops, cc.stap.training_frames // 2
    censor = None if a.live_censor == "none" else build_censor(a.live_censor, D, a.censor_model, a.censor_max_fraction, xp=np)
    if censor is not None and Path(path).stem in censor.info.get("trained_on", []):
        raise ValueError("replay recording was used to train this censor: use its held-out fold's model")
    all_rows, counts = [], {}
    for name in a.methods:
        tracker = None
        used = 0
        for c0 in range(0, len(cube), a.chunk_frames):
            c1 = min(len(cube), c0 + a.chunk_frames)
            lo, hi = max(0, c0 - half), min(len(cube), c1 + half)
            tests = [f - lo for f in range(c0, c1) if not lost[f]]
            if not tests:
                continue
            sn, ra = to_snapshots(cube[lo:hi], cc, cc.rx_calibration)
            valid = (ra.range_m >= cc.processing.range_min_m) & (ra.range_m <= cc.processing.range_max_m)
            tb = np.flatnonzero(valid & (ra.range_m >= a.test_range[0]) & (ra.range_m <= a.test_range[1]))
            nu = model.doppler_grid(cc.adc_format.chirps_per_frame if name == "jdl" else a.doppler_hypotheses)
            velocities = model.velocity_of(nu)
            period = len(nu) * abs(velocities[1] - velocities[0])
            tracker = tracker or ReplayTracker(a.frame_period, period)
            keep = None
            if censor is not None:
                S0 = model.steering(direction_from_angles(0), nu)
                keep = censor.keep_from_features(snapshot_features(sn, S0, valid), valid)
            planes = []
            for angle in a.live_beams:
                look = direction_from_angles(angle)
                noise = float(np.median(np.mean(np.abs(sn[:, tb]) ** 2, axis=-1)))
                method = (JointDomainLocalized(model, look, noise_level=noise, forward_backward=cc.stap.forward_backward)
                          if name == "jdl" else build_method(name, model, cc.stap, noise_level=noise))
                S = model.steering(look, nu)
                if method.adaptive:
                    ys, _ = run_adaptive_frames({"total": sn}, sn, method, S, nu, tests, tb, valid,
                                               (a.num_training or [cc.stap.num_training])[0], cc.stap.num_guard,
                                               cc.stap.training_frames, np.flatnonzero(lost[lo:hi]).tolist(),
                                               np if xp is None else xp, precision, a.frame_batch, keep=keep)
                    y = ys["total"]
                    y = y.get() if hasattr(y, "get") else y
                else:
                    y = sn[tests][:, tb] @ method.weights(None, S, nu).W.conj()
                planes.append(np.abs(y) ** 2)
            powers = np.stack(planes, axis=1)
            for i, fr in enumerate(tests):
                frame = fr + lo
                detections = replay_peaks(powers[i], ra.range_m[tb], velocities, a.live_beams,
                                          a.live_pfa, a.cfar_ref, a.cfar_guard)
                for d in tracker.update(frame, detections):
                    vr = d["radial_unwrapped_mps"]
                    absolute = vr + float(ego["speed_mps"][frame]) * math.cos(math.radians(d["angle_deg"])) if (
                        ego["reliable"][frame] and vr is not None) else None
                    d.update(frame=frame, method=name, time_s=frame * a.frame_period,
                             ego_mps=float(ego["speed_mps"][frame]) if ego["reliable"][frame] else None,
                             world_radial_mps=absolute, motion=("unknown" if absolute is None else
                             "stationary-compatible" if abs(absolute) < 3 else "moving-candidate"))
                    all_rows.append(d)
            used += len(tests)
        counts[name] = used
    fields = ["frame", "time_s", "method", "track_id", "track_hits", "confirmed", "range_m", "angle_deg",
              "radial_wrapped_mps", "radial_unwrapped_mps", "ego_mps", "world_radial_mps", "motion", "cfar_ratio_db"]
    for filename, rows in (("detections.csv", all_rows), ("candidate_tracks.csv", [r for r in all_rows if r["confirmed"]])):
        with (folder / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    summary = {"input": str(path), "frames": len(cube), "non_corrupt": int((~lost).sum()),
               "corrupt": int(lost.sum()), "frames_processed_by_method": counts,
               "detections": len(all_rows), "confirmed_track_observations": sum(r["confirmed"] for r in all_rows),
               "injected_cars": False, "injected_clutter": False, "offline": True,
               "warning": "candidate tracks, not verified cars; no real-car precision/recall without labels; Pfa is per cell"}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[replay] {Path(path).name}: {summary} -> {folder}")
    return summary


if __name__ == "__main__":
    sys.exit(main())
