"""ONE BUTTON: the whole AI training-data-selection experiment, resumable, within a time budget.

    python scripts/run_ai_experiment.py

Steps (re-running the same command continues where it stopped):
  0. checks: every recording has its old results (outputs/bin*_results.json); the new runs reuse the
     old runs' data settings (seed, road, cars, ...) so they see IDENTICAL data
  1. collect AI training examples from every recording (every --collect-chunk-step-th chunk)
  2. train two models (CPU, minutes): one on the first half of the recordings, one on the second half
  3. test every frame, most important first, one unit (recording x stage) at a time; the comparison is
     rebuilt after EVERY unit, so stopping at any point (Ctrl+C) leaves a complete report of what is done:
       main    GIP tuned + AI on all recordings (the headline)
       oracle  answer-key flagging on all recordings (upper bound: is the AI or censoring the limit?)
       gip     textbook GIP on all recordings
     within a stage, recordings alternate between the two halves (each tested with the model trained on
     the other half), so a partial result always covers both halves
A model is never tested on a recording it trained on (car_stap_lab.py refuses).
Outputs: <work>/comparison.md (paste it back), <work>/models/*.json (training report), <work>/status.json
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import statistics
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import car_stap_lab as LAB  # noqa: E402
import censor_train as TRAIN  # noqa: E402
import compare_censoring as CMP  # noqa: E402
from radar_stap.storage import check_storage, storage_root  # noqa: E402,F401  (storage_root re-exported)

# settings that define the injected data: taken from the old results so the new runs match them exactly
DATA_ARGS = {"seed": "--seed", "scatterers": "--scatterers", "speed": "--speed", "radar_height": "--radar-height",
             "tilt_up_deg": "--tilt-up-deg", "test_range": "--test-range", "doppler_hypotheses": "--doppler-hypotheses",
             "chunk_frames": "--chunk-frames", "texture_cell_deg": "--texture-cell-deg",
             "clutter_range_max": "--clutter-range-max", "frame_period": "--frame-period", "cnr_db": "--cnr-db",
             "target_snr_db": "--target-snr-db", "deltas": "--deltas", "cfar_ref": "--cfar-ref",
             "cfar_guard": "--cfar-guard", "num_training": "--num-training", "max_frames": "--max-frames",
             "manifest": "--manifest", "cars": "--cars", "highway_world": "--highway-world"}


def hours(s):
    return f"{s / 3600:.1f} h"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", default=["outputs/highway/bin*_Raw_0.bin"])
    ap.add_argument("--old", default="outputs/highway_traffic/*/results.json",
                    help="results of the baseline benchmark (scripts/car_stap_lab.py) on the same recordings")
    ap.add_argument("--work", default="outputs/ai_experiment_v10")
    ap.add_argument("--budget-hours", type=float, default=None,
                    help="optional: do not START a unit that would end past this many hours (from the measured "
                         "time of earlier units of the same stage). Ctrl+C is always safe too")
    ap.add_argument("--stages", nargs="+", default=["main", "oracle", "gip"], choices=["main", "oracle", "gip"],
                    help="in priority order: main = GIP tuned + AI; oracle = answer-key upper bound; gip = textbook GIP")
    ap.add_argument("--methods", nargs="+", default=["mvdr", "nscm", "pc"])
    ap.add_argument("--scenarios", nargs="+", default=None, help="default: the baseline run's road types")
    ap.add_argument("--spiky-nu", type=float, nargs="+", default=[0.1])
    ap.add_argument("--collect-chunk-step", type=int, default=5)
    ap.add_argument("--collect-per-condition", type=int, default=500)
    ap.add_argument("--storage-root", default=None,
                    help="folder for the big outputs (default: storage.root in the config; 'none' = use --work)")
    ap.add_argument("--snapshot-cache", default=None,
                    help="where the injected snapshots are saved for reuse (default <storage>/snapshot_cache; "
                         "'none' = do not save). Later runs (new models, more methods) skip regenerating them")
    ap.add_argument("--censors", nargs="+", default=["gip_tuned", "ai"], help="censors of the 'main' stage")
    a, extra = ap.parse_known_args(argv)  # anything else is passed on to car_stap_lab.py (e.g. --frame-batch 4)
    t0 = time.time()
    work = Path(a.work)
    (work / "models").mkdir(parents=True, exist_ok=True)
    status_path = work / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    def save(**kw):
        status.update(kw)
        status_path.write_text(json.dumps(status, indent=1))

    # ---- 0. checks -------------------------------------------------------------------------------
    files = sorted({p for g in a.inputs for p in glob.glob(g)}, key=lambda p: (len(Path(p).name), Path(p).name))
    if len(files) < 2:
        raise SystemExit(f"need at least 2 recordings, found {files}")
    old = {}
    for p in glob.glob(a.old):
        R = json.loads(Path(p).read_text())
        old[re.split(r"[\\/]", str(R["input"]))[-1]] = R
    missing = [Path(f).name for f in files if Path(f).name not in old]
    if missing:
        raise SystemExit(f"no old results for {missing} (looked for {a.old})")
    stale = [n for n, R in old.items() if R.get("schema") != LAB.RESULTS_SCHEMA]
    if stale:
        raise SystemExit(f"old results {stale[:3]} are schema {old[stale[0]].get('schema')}, made on the flawed fake road "
                         f"(before the geometry fixes). Make a new baseline with scripts/car_stap_lab.py first")
    o0 = old[Path(files[0]).name]["args"]
    differ = [(Path(f).name, k) for f in files for k in DATA_ARGS if old[Path(f).name]["args"].get(k) != o0.get(k)]
    if differ:
        raise SystemExit(f"the old results were made with different settings per recording: {differ[:5]}")
    if a.scenarios is None:
        a.scenarios = list(o0["scenarios"])
    if not set(a.scenarios) <= set(o0["scenarios"]) or not set(a.spiky_nu) <= set(o0["spiky_nu"]):
        raise SystemExit(f"--scenarios / --spiky-nu must be a subset of the old run's {o0['scenarios']} / {o0['spiky_nu']}")
    data = []
    for k, flag in DATA_ARGS.items():
        v = o0.get(k)
        if v is None:
            continue
        val = lambda x: "real" if isinstance(x, float) and x == float("-inf") else str(x)  # noqa: E731  ('-inf' parses as a flag)
        data += [flag] + ([val(x) for x in v] if isinstance(v, list) else [val(v)])
    cfg = o0["config"]
    sroot = storage_root(cfg, a.storage_root)
    big = work if sroot is None else sroot / "radar_stap" / Path(a.work).name  # big outputs live here
    cache_on = (a.snapshot_cache or "").lower() != "none"
    need_gb = 1.0 + (len(files) * (1 + 2 * len(a.scenarios)) * 0.39 if cache_on and not a.snapshot_cache else 0.0)
    free_gb = check_storage(sroot, need_gb) if sroot is not None else None
    big.mkdir(parents=True, exist_ok=True)
    half = len(files) // 2
    first, second = files[:half], files[half:]
    stem = lambda fs: [Path(f).stem for f in fs]  # noqa: E731
    road = ["--scenarios", *a.scenarios, "--spiky-nu", *[str(x) for x in a.spiky_nu]]
    cache = None if not cache_on else (a.snapshot_cache or str(big / "snapshot_cache"))
    if cache:
        road += ["--snapshot-cache", cache]
    print(f"[0] {len(files)} recordings, old results found for all; first half {stem(first)}, second half "
          f"{stem(second)}; methods {a.methods}; roads {a.scenarios} (spiky {a.spiky_nu}); censors {a.censors}; "
          f"stages {a.stages}; budget {a.budget_hours or 'none'} h; snapshot cache {cache or 'off'} (about "
          f"{len(files) * (1 + 2 * len(a.scenarios)) * 0.39:.0f} GB of disk when full)", flush=True)
    print(f"[0] big outputs (cache, AI examples): {big}"
          + (f" ({free_gb:.0f} GB free)" if free_gb is not None else "")
          + f"; small outputs (results, models, comparison.md): {work}", flush=True)

    signature = {"schema": LAB.RESULTS_SCHEMA, "data": {k: o0.get(k) for k in DATA_ARGS},
                 "files": files, "methods": a.methods, "scenarios": a.scenarios, "spiky_nu": a.spiky_nu,
                 "stages": a.stages, "censors": a.censors, "extra": extra,
                 "collect_step": a.collect_chunk_step, "collect_per_condition": a.collect_per_condition}
    if status and status.get("signature") != signature:
        raise SystemExit("AI work folder contains a different experiment/version; choose a fresh --work folder")
    save(signature=signature)

    # ---- 1. collect --------------------------------------------------------------------------------
    t = time.time()
    ex = big / "examples"
    LAB.main(["--config", cfg, "--inputs", *files, "--collect-dir", str(ex), "--collect-chunk-step",
              str(a.collect_chunk_step), "--collect-per-condition", str(a.collect_per_condition), *road, *data, *extra])
    save(collect_seconds=status.get("collect_seconds", 0) + time.time() - t)
    print(f"[1] collect done ({hours(time.time() - t)})", flush=True)

    # ---- 2. train ------------------------------------------------------------------------------------
    models = {}
    for name, recs in (("first", first), ("second", second)):
        path = work / "models" / f"model_trained_on_{name}_half.pkl"
        newest = max((p.stat().st_mtime for r in stem(recs) for p in (ex / r).glob("chunk*.npz")), default=0)
        if not path.exists() or path.stat().st_mtime < newest:
            t = time.time()
            TRAIN.main(["--collect-dir", str(ex), "--recordings", *stem(recs), "--out", str(path)])
            print(f"[2] model trained on the {name} half ({time.time() - t:.0f} s)", flush=True)
        models[name] = path

    # ---- 3. evaluate (every frame), most important first; comparison rebuilt after EVERY unit ---------
    # unit = one recording x one stage. Stop any time (Ctrl+C): comparison.md always holds every finished
    # unit and re-running continues with the unfinished one (its finished chunks are kept). Recordings
    # alternate between the halves, so a partial result always covers both halves.
    ev = work / "censor_eval"
    interleaved = [f for pair in itertools.zip_longest(second, first) for f in pair if f]
    stage_censors = {"main": a.censors, "oracle": ["oracle"], "gip": ["gip"]}
    done = status.get("units_done", [])
    secs = status.get("unit_seconds", {})
    total = len(a.stages) * len(files)

    def compare():
        CMP.main(["--old", a.old, "--new", str(ev / "*" / "*" / "results.json"), "--out", str(work / "comparison.md")])

    for stage in a.stages:
        for f in interleaved:
            unit = f"{stage}:{Path(f).stem}"
            if unit in done:
                continue
            if a.budget_hours is not None and secs.get(stage):
                est = statistics.median(secs[stage])
                if time.time() - t0 + est > a.budget_hours * 3600:
                    print(f"[3] budget reached: next unit {unit} takes about {hours(est)}. {len(done)}/{total} units done; "
                          f"{work / 'comparison.md'} is complete for them. Run again to continue.", flush=True)
                    return 0
            model = models["first"] if f in second else models["second"]  # never the model trained on it
            t = time.time()
            LAB.main(["--config", cfg, "--inputs", f, "--output-dir", str(ev / stage), "--training-policy",
                      "contaminated", "--censor", *stage_censors[stage], "--censor-model", str(model),
                      "--methods", *a.methods, *road, *data, *extra])
            dt = time.time() - t
            done.append(unit)
            secs.setdefault(stage, []).append(dt)
            save(units_done=done, unit_seconds=secs)
            compare()
            print(f"[3] {unit} done ({hours(dt)}); {len(done)}/{total} units; {work / 'comparison.md'} updated: "
                  f"safe to stop", flush=True)
    print(f"all {total} units done in this session's {hours(time.time() - t0)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
