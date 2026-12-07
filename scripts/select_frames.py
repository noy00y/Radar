"""Label every frame of the vehicle captures (corrupt / stationary / moving / near_wrap) -> manifest.

    python scripts/select_frames.py --config configs/radar_capture_vehicle_highway.yaml \
        --inputs outputs/highway/bin*_Raw_0.bin --output outputs/highway/frame_manifest.json

Rules and their justification: src/radar_stap/frame_select.py (module docstring).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar_stap.capture import load_capture_config  # noqa: E402
from radar_stap.frame_select import scan_file, summarize, to_json  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="capture files (globs allowed)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--speed-v2", action="store_true", help="offline Doppler + range migration + continuity; unknown when evidence is weak")
    ap.add_argument("--frame-period", type=float, default=0.02)
    a = ap.parse_args(argv)
    cc = load_capture_config(a.config)
    files = sorted({p for g in a.inputs for p in glob.glob(g)},
                   key=lambda p: (len(Path(p).name), Path(p).name))  # bin2 before bin10
    if not files:
        raise SystemExit(f"no input files match {a.inputs}")
    manifest = {"config": a.config, "rules": "see radar_stap.frame_select", "files": []}
    for p in files:
        t0 = time.time()
        s = scan_file(p, cc, speed_v2=a.speed_v2, frame_period_s=a.frame_period)
        manifest["files"].append(to_json(s))
        print(f"{Path(p).name}: {summarize(s)}  ({time.time() - t0:.0f} s)", flush=True)
    tot = {}
    for f in manifest["files"]:
        for k, v in f["summary"].items():
            if isinstance(v, int):
                tot[k] = tot.get(k, 0) + v
    manifest["totals"] = tot
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(manifest))
    print("TOTAL:", tot)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
