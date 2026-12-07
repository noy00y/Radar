"""The fitted "highway world": fake clutter shaped like the real recordings (scripts/survey.py) --
range profile, patchiness, median barrier, poles, the real driving speed -- whose STRENGTH is then
turned up for STAP stress tests (the lab's --cnr-db dial). Fitted by scripts/build_highway_world.py
into configs/highway_world.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

from .inject import Impairments

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "highway_world.yaml"

# "hard highway": the fitted world PLUS things a highway has that the 12 recordings barely showed, at
# grounded sizes. Overridable with a "hard:" section in the YAML.
HARD = {
    "gantry_spacing_m": 150.0, "gantry_height_m": 6.0, "gantry_halfwidth_m": 15.0,
    "gantry_db": 30.0,                      # overhead sign gantries / bridges
    "edge_range_m": 60.0, "edge_step_db": 10.0,  # on-ramp / barrier end / bridge: a brighter stretch of road
    "icm_std_mps": 0.3,                     # wind on verges (fitted world: 0.05)
    "vibration_amp_mm": 0.1,                # dash vibration (fitted world: 0.05)
    "chan_error_deg": 6.0, "chan_error_db": 0.4,  # residual calibration error: living-room vs in-car estimates
                                            # differ by 0.4-8.5 deg and ~0.4 dB per channel
    "chan_drift_deg_per_s": 2.0, "chan_drift_db_per_s": 0.1,  # drift during a drive (heat, vibration)
}
WORLD_SCENARIOS = ("highway", "highway_hard")


def _tuples(x):
    if isinstance(x, (list, tuple)):
        return tuple(_tuples(v) for v in x)
    return x


def load_world(path=None) -> dict:
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise SystemExit(f"{p} not found: fit it with python scripts/build_highway_world.py")
    return yaml.safe_load(p.read_text())


def world_impairments(world: dict, hard: bool = False, **common) -> Impairments:
    """Impairments = the lab's common settings, overridden by the fitted world (+ HARD if hard)."""
    kw = {k: _tuples(v) for k, v in (world.get("impairments") or {}).items()}
    if hard:
        kw.update({**HARD, **(world.get("hard") or {})})
    return Impairments(**{**common, **kw})
