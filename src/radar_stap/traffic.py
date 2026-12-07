"""Realistic fake highway traffic: cars that MOVE (world positions + velocities, re-placed every
frame), FLICKER (strength jumps frame to frame like the real cars in scripts/survey.py), get weaker
with range (radar equation), and drive in real lanes:

  lead      your lane,                       your speed +-3 m/s
  adjacent  +-3.7 m,                         your speed +-5 m/s
  slow      right lane / yours,              12-22 m/s (trucks, merging)
  oncoming  beyond the median barrier,       27-33 m/s the other way
  stopped   right shoulder +7.4 m,           0-2 m/s (stalled / emergency: sits IN the clutter)

Each chunk places every car so that it is at its own range slot (spread over the test range) at the
middle of the chunk; fast ones cross the window during the chunk. Strengths are given AT ref_range_m
(the lab's --target-snr-db) and follow 40 dB per decade of range. Flicker: AR(1) log-normal in dB,
spread flicker_sigma_db, frame-to-frame correlation flicker_rho; the defaults (3 dB, 0.65) give a
frame-to-frame jump of ~2.5 dB rms, the median measured on the real cars; mean power unchanged.

Scoring (stap_lab): a car is scored only in frames where it is inside the test range and within
beam_deg of boresight (the lab's single look direction); outside, it is still in the data and its
range rows are never counted as target-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LANE_M = 3.7
CAR_HEIGHT_M = 0.75
# 12 cars, interleaved over the range slots so neighbours differ in kind (and speed)
COMPOSITION = ("lead", "adjacent", "stopped", "oncoming", "adjacent", "slow",
               "lead", "adjacent", "stopped", "oncoming", "adjacent", "slow")


@dataclass
class Car:
    name: str
    kind: str
    lateral_m: float
    y0_m: float  # along-road position at frame 0 (radar starts at y = 0)
    speed_mps: float  # along the road (negative = oncoming)
    base_db: float  # strength at ref_range_m
    flicker_db: np.ndarray  # (frames,)


def _lane_and_speed(kind: str, ego: float, rng) -> tuple[float, float]:
    if kind == "lead":
        return 0.0, ego + rng.uniform(-3, 3)
    if kind == "adjacent":
        return float(rng.choice([-LANE_M, LANE_M])), ego + rng.uniform(-5, 5)
    if kind == "slow":
        return float(rng.choice([LANE_M, 0.0])), rng.uniform(12, 22)
    if kind == "oncoming":
        return float(rng.choice([-3 * LANE_M, -4 * LANE_M])), -rng.uniform(27, 33)
    if kind == "stopped":
        return 2 * LANE_M, rng.uniform(0, 2)
    raise ValueError(kind)


def flicker(rng, frames: int, sigma_db: float, rho: float) -> np.ndarray:
    """AR(1) strength variation in dB with unit MEAN power."""
    x = np.zeros(frames)
    if sigma_db > 0 and frames:
        e = rng.standard_normal(frames)
        x[0] = sigma_db * e[0]
        for f in range(1, frames):
            x[f] = rho * x[f - 1] + math.sqrt(1 - rho**2) * sigma_db * e[f]
    mean_db = 10 * math.log10(math.exp((sigma_db * math.log(10) / 10) ** 2 / 2))  # log-normal mean
    return x - mean_db


def make_traffic(rng, ego_speed: float, frames: int, frame_period: float, test_range, strength_db: float,
                 radar_height: float = 1.13, flicker_sigma_db: float = 3.0, flicker_rho: float = 0.65) -> list[Car]:
    slots = np.linspace(test_range[0] + 2, test_range[1] - 2, len(COMPOSITION))
    t_mid = (frames - 1) / 2 * frame_period
    dz = CAR_HEIGHT_M - radar_height
    cars = []
    for i, (r, kind) in enumerate(zip(slots, COMPOSITION)):
        lat, v = _lane_and_speed(kind, ego_speed, rng)
        y_rel = math.sqrt(max(r**2 - lat**2 - dz**2, 1.0))
        cars.append(Car(f"c{i}_{kind}", kind, lat, ego_speed * t_mid + y_rel - v * t_mid, float(v), float(strength_db),
                        flicker(rng, frames, flicker_sigma_db, flicker_rho)))
    return cars


def frame_targets(cars: list[Car], frame: int, frame_period: float, radar_pos, radar_vel=None,
                  ref_range_m: float = 50.0, max_range_m: float = 125.0) -> list[dict]:
    """Simulator targets of the cars ahead of the radar in this frame (up to max_range_m), given
    RELATIVE to the radar: range, array angle, height and radial velocity from the cars' world
    positions/velocities (the simulator's scene-size check is about the world origin, which the radar
    leaves behind over a chunk). Exact for one frame: a car moves ~1.5 cm during the 0.5 ms of chirps."""
    out = []
    rp = np.asarray(radar_pos, float)
    rv = np.zeros(3) if radar_vel is None else np.asarray(radar_vel, float)
    for c in cars:
        p = np.array([c.lateral_m, c.y0_m + c.speed_mps * frame * frame_period, CAR_HEIGHT_M])
        if p[1] - rp[1] < 2.0:  # beside / behind the radar: outside the antenna pattern
            continue
        r = float(np.linalg.norm(p - rp))
        if r > max_range_m:
            continue
        snr = c.base_db + 40 * math.log10(ref_range_m / max(r, 5.0)) + float(c.flicker_db[frame])
        u = (p - rp) / r
        out.append({"name": c.name, "snr_db": snr, "range_m": r, "angle_deg": math.degrees(math.asin(u[0])),
                    "height_m": CAR_HEIGHT_M, "radial_velocity_mps": float((np.array([0.0, c.speed_mps, 0.0]) - rv) @ u)})
    return out


def traffic_cells(truth_frames: list[list[dict]], names: list[str], range_m, test_bins, grid_velocity,
                  beam_deg: float = 12.0, range_doppler_s: float = 0.0) -> np.ndarray:
    """(cars, frames, 3) int: test-bin index (-1 = not in the test range), Doppler index, scored (1/0).
    The Doppler index is the grid velocity nearest the car's true radial velocity (wrapped). The range
    bin is where the car APPEARS: FMCW range-Doppler coupling shifts it by v_r * f_c / slope
    (range_doppler_s = f_c / slope; e.g. -0.41 m at -59 m/s, ~1 bin, for this waveform)."""
    tb = np.asarray(test_bins)
    gv = np.asarray(grid_velocity, float)
    span = gv.size * abs(gv[1] - gv[0]) if gv.size > 1 else 1.0  # = 2 v_max (the grid wraps)
    out = np.full((len(names), len(truth_frames), 3), -1, int)
    out[..., 2] = 0
    rm = np.asarray(range_m, float)
    for f, truths in enumerate(truth_frames):
        by = {t["name"]: t for t in truths}
        for k, n in enumerate(names):
            t = by.get(n)
            if t is None:
                continue
            b = int(np.argmin(np.abs(rm - (t["range_m"] + t["radial_velocity_mps"] * range_doppler_s))))
            if b < tb[0] or b > tb[-1]:
                continue
            d = np.abs(((gv - t["radial_velocity_mps"]) + span / 2) % span - span / 2)
            out[k, f] = (int(np.searchsorted(tb, b)), int(np.argmin(d)), int(abs(t["angle_deg"]) <= beam_deg))
    return out
