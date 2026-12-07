"""Inject simulated moving-platform clutter (with realistic impairments) and movers into a real capture.

Real static-radar recording -> optional static-clutter removal -> + simulated clutter of a moving
platform (the angle-Doppler ridge) + simulated targets, passed through the board's measured channel
errors (inverse of ``rx_calibration``), in ADC counts relative to the measured real noise level.

All components are returned separately (real, clutter, targets), so STAP metrics such as SINR
loss and clutter attenuation can be measured exactly (see :mod:`radar_stap.stap_lab`).

Impairments (each can be switched off by setting it to 0 / None):
  * clutter heterogeneity: log-normal patch reflectivity (``patch_sigma_db`` over patches of
    ``patch_size_m`` x ``patch_size_deg``)
  * clutter edge: ``edge_step_db`` stronger beyond slant range ``edge_range_m``
  * strong discretes: ``num_discretes`` scatterers ``discrete_db`` above the mean scatterer
  * internal clutter motion: random line-of-sight speed per scatterer per frame (``icm_std_mps``)
  * platform speed jitter per frame (``speed_jitter_mps``), crab angle (``crab_deg``: velocity
    not along the array axis), vibration (``vibration_amp_mm`` at ``vibration_hz``) plus random
    line-of-sight jitter per chirp (``phase_noise_mm``), applied to clutter and targets

Clutter synthesis uses the simulator's exact phase over (receiver, chirp) and its exact fast-time
phase at the centre chirp of each block of ``block`` chirps (keeps range migration within the CPI):
relative error vs the full simulator 4.5e-3 on random scatterers, ~7 s per frame for 20000.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import simulator as sim
from .adc_loader import AdcFormat, encode_cube
from .config import deep_merge, load_yaml_with_base, simulation_config_from_dict, wavelength_for

SIM_BASE = Path(__file__).resolve().parents[2] / "configs" / "simulation.yaml"


@dataclass
class Impairments:
    platform_speed_mps: float = 15.0
    platform_height_m: float = 51.0
    depression_deg: float = 20.0
    crab_deg: float = 2.0
    speed_jitter_mps: float = 0.3
    vibration_amp_mm: float = 0.1
    vibration_hz: float = 40.0
    phase_noise_mm: float = 0.01
    icm_std_mps: float = 0.1
    cnr_db: float = 20.0  # total clutter power / noise power per raw sample per channel
    num_scatterers: int = 20000
    range_min_m: float = 55.0  # slant; must exceed platform_height_m
    range_max_m: float = 285.0
    azimuth_min_deg: float = -75.0
    azimuth_max_deg: float = 75.0
    range_power_exponent: float = 3.0
    patch_sigma_db: float = 6.0
    patch_size_m: float = 10.0
    patch_size_deg: float = 10.0
    edge_range_m: float | None = 200.0
    edge_step_db: float = 10.0
    num_discretes: int = 40
    discrete_db: float = 30.0  # above the mean scatterer power
    frame_period_s: float = 0.05
    seed: int = 1
    # "side": platform moves along the array axis (x), the overlook/airborne case.
    # "forward": platform moves along boresight (y), the car case; the clutter field is extended
    # ahead by the distance driven so the far edge of the processed window stays filled.
    motion: str = "side"
    # Spiky clutter (compound-Gaussian / K-distributed): each ground resolution cell of
    # texture_cell_m x texture_cell_deg gets a Gamma(nu, 1/nu) power multiplier (mean 1). Small nu =
    # spikier (nu ~ 0.5-2 typical of low-grazing land/road clutter); None = Gaussian (off).
    # texture_cell_m None = the waveform's range resolution; texture_cell_deg ~ one beamwidth.
    texture_shape: float | None = None
    texture_cell_m: float | None = None
    texture_cell_deg: float = 30.0
    # Geometry weighting of each ground scatterer (antenna pattern^2 x range falloff). True (default):
    # recomputed every frame from the current position (zero behind the radar). False = the original,
    # FLAWED behaviour (only to reproduce results made before the fix): computed once from the first
    # frame, so with motion="forward" scatterers the car has driven past stay fully visible
    # beside/behind the radar (at positive, receding speeds) and approaching ones keep their far-range weight.
    per_frame_geometry: bool = True
    # Highway structures (see configs/highway_world.yaml, fitted to the real recordings by
    # scripts/build_highway_world.py). range_profile_db: ((slant range m, dB), ...) knots, linear in dB,
    # held flat outside the knots; multiplies every scatterer's power by where it currently is.
    range_profile_db: tuple | None = None
    # barriers: ((lateral offset m, height m, dB vs one ground scatterer of the same geometry), ...):
    # continuous lines of scatterers every barrier_spacing_m along the road (median barrier, guard rail)
    barriers: tuple = ()
    barrier_spacing_m: float = 0.25
    # poles / signs: one every pole_spacing_m (random positions along the road) at a lateral offset
    # drawn from pole_lateral_m, pole_db above one ground scatterer of the same geometry
    pole_spacing_m: float | None = None
    pole_lateral_m: tuple = ()
    pole_height_m: float = 3.0
    pole_db: float = 20.0
    # overhead sign gantries / bridges: one every gantry_spacing_m, a line of scatterers across the road
    # (+-gantry_halfwidth_m) at gantry_height_m, gantry_db above one ground scatterer of the same geometry
    gantry_spacing_m: float | None = None
    gantry_height_m: float = 6.0
    gantry_halfwidth_m: float = 15.0
    gantry_db: float = 30.0
    # receive-channel errors NOT removed by the calibration (applied to the fake clutter and cars):
    # a static random error per chunk (chan_error_deg / _db rms per channel) plus a random-walk drift
    # (chan_drift_deg_per_s / _db_per_s rms over one second)
    chan_error_deg: float = 0.0
    chan_error_db: float = 0.0
    chan_drift_deg_per_s: float = 0.0
    chan_drift_db_per_s: float = 0.0

    @classmethod
    def clean(cls, **kw) -> "Impairments":
        """Homogeneous clutter, ideal straight constant-speed platform (the textbook case)."""
        base = dict(crab_deg=0.0, speed_jitter_mps=0.0, vibration_amp_mm=0.0, phase_noise_mm=0.0, icm_std_mps=0.0,
                    patch_sigma_db=0.0, edge_range_m=None, num_discretes=0)
        base.update(kw)
        return cls(**base)


def sim_config(cc, position, velocity, depression_deg, targets=None, seed=1):
    """Simulation config with the capture's waveform/array and the given platform state."""
    w, f = cc.waveform, cc.adc_format
    ov = {
        "scenario_name": "inject", "seed": int(seed),
        "radar": {"carrier_frequency_hz": w.carrier_frequency_hz, "chirp_slope_hz_per_s": w.chirp_slope_hz_per_s,
                  "idle_time_s": w.idle_time_s, "adc_start_time_s": w.adc_start_time_s,
                  "ramp_end_time_s": w.ramp_end_time_s, "adc_sample_rate_hz": w.adc_sample_rate_hz,
                  "num_adc_samples": f.num_adc_samples, "num_chirps": f.chirps_per_frame, "sampling": "complex",
                  "mixer_convention": w.mixer_convention, "noise_power": 1.0},
        "array": {"position_units": cc.antenna.position_units, "rx_positions": cc.antenna.rx_positions,
                  "tx_positions": cc.antenna.tx_positions, "tx_schedule": cc.tx_schedule},
        "platform": {"position_m": [float(v) for v in position], "velocity_mps": [float(v) for v in velocity],
                     "yaw_deg": 0.0, "depression_deg": float(depression_deg)},
        "clutter": {"enabled": False},
        "targets": targets or [{"name": "dummy", "snr_db": -200.0, "range_m": 100.0, "angle_deg": 0.0,
                                "height_m": 0.0, "radial_velocity_mps": 0.0}],
        "stationary_reflectors": [],
        "processing": {"range_min_m": 0.0, "range_max_m": None, "range_nfft": None, "doppler_nfft": None},
        "stap": {"enabled": False},
        "monte_carlo": {"enabled": False},
    }
    return simulation_config_from_dict(deep_merge(_sim_base(), ov))  # deep_merge copies the base


@functools.lru_cache(maxsize=1)
def _sim_base() -> dict:
    """configs/simulation.yaml parsed once (sim_config is called for every frame)."""
    return load_yaml_with_base(SIM_BASE)


def _fast_time_phase(sub, cfg, geom, n):
    """Exact fast-time IF phase of chirp n on receiver 0, normalised to sample 0: (S, K)."""
    t_n = sim.ramp_start_times(cfg.radar)[n:n + 1]
    t_f = sim.fast_time_axis(cfg.radar)
    L, Ld = sim.path_lengths(sub, geom, t_n)
    tau = (L[:, :1, :, None] + Ld[:, :1, :, None] * t_f) / sim.SPEED_OF_LIGHT
    phi = sim.if_phase(tau, t_f, cfg.radar.carrier_frequency_hz, cfg.radar.chirp_slope_hz_per_s,
                       cfg.radar.mixer_convention)[:, 0, 0, :]
    R = np.exp(1j * phi)
    return R * np.conj(R[:, :1])


def fast_synthesize(scat, cfg, geom, coef, chunk=2000, block=16):
    """Coherent sum of scatterer returns (M, N, K); see module docstring for the approximation."""
    K, N, M = cfg.radar.num_adc_samples, cfg.radar.num_chirps, geom.rx_body.shape[0]
    rad1 = dataclasses.replace(cfg.radar, num_adc_samples=1)
    cfg1 = dataclasses.replace(cfg, radar=rad1)
    out = np.zeros((M, N, K), complex)
    for s0 in range(0, scat.size, chunk):
        idx = np.arange(s0, min(s0 + chunk, scat.size))
        sub = scat.subset(idx)
        R0 = sim.unit_raw_responses(sub, cfg1, geom)[..., 0] * coef[idx, None, None]  # (s, M, N)
        for b0 in range(0, N, block):
            F = _fast_time_phase(sub, cfg, geom, min(b0 + block // 2, N - 1))
            out[:, b0:b0 + block, :] += np.einsum("smn,sk->mnk", R0[:, :, b0:b0 + block], F, optimize=True)
    return out


def _path_lengths_xp(pos, vel, geom, chirp_times, xp):
    """simulator.path_lengths on an array module (pos, vel: (S, 3) device arrays)."""
    P = len(geom.tx_schedule)
    tx_idx = np.array([geom.tx_schedule[n % P] for n in range(chirp_times.size)])
    plat = geom.position[None, :] + geom.velocity[None, :] * chirp_times[:, None]  # (N, 3)
    tx_w = xp.asarray(plat + geom.tx_body[tx_idx] @ geom.rotation.T)  # (N, 3)
    rx_w = xp.asarray(plat[None, :, :] + (geom.rx_body @ geom.rotation.T)[:, None, :])  # (M, N, 3)
    t = xp.asarray(chirp_times)[None, :, None]
    ps = pos[:, None, :] + vel[:, None, :] * t  # (S, N, 3)
    dvel = vel - xp.asarray(geom.velocity)[None]
    d_tx = ps - tx_w[None]
    r_tx = xp.sqrt(xp.sum(d_tx * d_tx, axis=-1))
    rdot_tx = xp.sum(d_tx * dvel[:, None, :], axis=-1) / r_tx
    d_rx = ps[:, None, :, :] - rx_w[None]
    r_rx = xp.sqrt(xp.sum(d_rx * d_rx, axis=-1))
    rdot_rx = xp.sum(d_rx * dvel[:, None, None, :], axis=-1) / r_rx
    return r_tx[:, None, :] + r_rx, rdot_tx[:, None, :] + rdot_rx


def fast_synthesize_xp(scat, cfg, geom, coef, xp, chunk=4000, block=16):
    """fast_synthesize on an array module (CuPy = GPU). Same approximation, float64 phases
    (the carrier phase is ~1e5 rad; float32 would add phase noise that limits deep nulls)."""
    r = cfg.radar
    K, N, M = r.num_adc_samples, r.num_chirps, geom.rx_body.shape[0]
    t_n = sim.ramp_start_times(r)
    t_f = sim.fast_time_axis(r)
    tfx = xp.asarray(t_f)
    c0 = sim.SPEED_OF_LIGHT
    ph = functools.partial(sim.if_phase, carrier_hz=r.carrier_frequency_hz, slope_hz_per_s=r.chirp_slope_hz_per_s,
                           mixer=r.mixer_convention)
    out = xp.zeros((M, N, K), complex)
    for s0 in range(0, scat.size, chunk):
        sl = slice(s0, min(s0 + chunk, scat.size))
        pos, vel = xp.asarray(scat.positions[sl]), xp.asarray(scat.velocities[sl])
        Lp, Ld = _path_lengths_xp(pos, vel, geom, t_n, xp)  # (s, M, N)
        R0 = xp.exp(1j * ph((Lp + Ld * float(t_f[0])) / c0, float(t_f[0]))) * xp.asarray(coef[sl])[:, None, None]
        for b0 in range(0, N, block):
            n = min(b0 + block // 2, N - 1)
            L1, Ld1 = _path_lengths_xp(pos, vel, geom, t_n[n:n + 1], xp)  # as _fast_time_phase
            tau = (L1[:, :1, :, None] + Ld1[:, :1, :, None] * tfx) / c0
            Fp = xp.exp(1j * ph(tau, tfx)[:, 0, 0, :])
            Fp = Fp * xp.conj(Fp[:, :1])
            out[:, b0:b0 + block, :] += xp.tensordot(R0[:, :, b0:b0 + block], Fp, axes=([0], [0]))
    return out.get() if hasattr(out, "get") else out


def range_profile(imp: Impairments, r) -> np.ndarray:
    """Power multiplier of the fitted range profile (1 if none)."""
    r = np.asarray(r, float)
    if not imp.range_profile_db:
        return np.ones_like(r)
    k = np.asarray(imp.range_profile_db, float)
    return 10 ** (np.interp(r, k[:, 0], k[:, 1]) / 10)


def geometry_weight(imp: Impairments, geom, pos, r) -> np.ndarray:
    """Antenna pattern^2 x range falloff x fitted range profile at the given geometry."""
    return (geom.pattern_gain(pos) ** 2 * (np.maximum(r, 1e-6) / imp.range_min_m) ** (-imp.range_power_exponent)
            * range_profile(imp, r))


def _structures(imp: Impairments, geom, rng):
    """Barrier lines, poles, gantries: positions (S, 3), power multiplier (S,), kind (1 barrier, 2 pole,
    3 gantry)."""
    x0, y0 = float(geom.position[0]), float(geom.position[1])
    pos, mult, kind = [], [], []
    for lat, h, rel in imp.barriers:
        ys = np.arange(0.5, imp.range_max_m, imp.barrier_spacing_m) + rng.uniform(0, imp.barrier_spacing_m)
        pos.append(np.column_stack([np.full(ys.size, x0 + lat), y0 + ys, np.full(ys.size, h)]))
        mult.append(np.full(ys.size, 10 ** (rel / 10)))
        kind.append(np.full(ys.size, 1))
    if imp.gantry_spacing_m:
        for yg in rng.uniform(0.5, imp.range_max_m, max(1, int(round(imp.range_max_m / imp.gantry_spacing_m)))):
            xs = np.arange(-imp.gantry_halfwidth_m, imp.gantry_halfwidth_m + 1e-9, 0.5)
            pos.append(np.column_stack([x0 + xs, np.full(xs.size, y0 + yg), np.full(xs.size, imp.gantry_height_m)]))
            mult.append(np.full(xs.size, 10 ** (imp.gantry_db / 10)))
            kind.append(np.full(xs.size, 3))
    if imp.pole_spacing_m and imp.pole_lateral_m:
        m = max(1, int(round(imp.range_max_m / imp.pole_spacing_m)))
        ys = rng.uniform(0.5, imp.range_max_m, m)
        lat = rng.choice(np.asarray(imp.pole_lateral_m, float), m) + rng.uniform(-1.0, 1.0, m)
        pos.append(np.column_stack([x0 + lat, y0 + ys, np.full(m, imp.pole_height_m)]))
        mult.append(np.full(m, 10 ** (imp.pole_db / 10)))
        kind.append(np.full(m, 2))
    if not pos:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    return np.concatenate(pos), np.concatenate(mult), np.concatenate(kind)


def build_clutter_field(imp: Impairments, cfg, geom, rng):
    """Static scatterers (world positions, complex amplitudes): ground with heterogeneity, edge,
    discretes, plus optional barrier lines and poles."""
    if imp.range_min_m <= imp.platform_height_m:
        raise ValueError("range_min_m must exceed platform_height_m (slant range below the platform height)")
    n = imp.num_scatterers
    r = rng.uniform(imp.range_min_m, imp.range_max_m, n)
    az = rng.uniform(imp.azimuth_min_deg, imp.azimuth_max_deg, n)
    rho = np.sqrt(r**2 - imp.platform_height_m**2)
    a = np.deg2rad(az)
    pos = np.column_stack([geom.position[0] + rho * np.sin(a), geom.position[1] + rho * np.cos(a), np.zeros(n)])
    spos, smult, skind = _structures(imp, geom, rng)
    kind = np.concatenate([np.zeros(n, int), skind])
    if spos.size:
        d = spos - np.asarray(geom.position)[None]
        pos = np.concatenate([pos, spos])
        r = np.concatenate([r, np.linalg.norm(d, axis=1)])
        az = np.concatenate([az, np.degrees(np.arctan2(d[:, 0], d[:, 1]))])
    w = geometry_weight(imp, geom, pos, r)
    geo0 = w.copy()  # the geometry part alone, for per-frame reweighting
    ground = kind == 0
    w = w * np.concatenate([np.ones(n), smult])
    if imp.patch_sigma_db > 0:
        pr = np.floor(r / imp.patch_size_m).astype(int)
        pa = np.floor((az - imp.azimuth_min_deg) / imp.patch_size_deg).astype(int)
        keys, inv = np.unique(pr * 10000 + pa, return_inverse=True)
        w = np.where(ground, w * 10 ** (rng.normal(0.0, imp.patch_sigma_db, keys.size)[inv] / 10), w)
    if imp.edge_range_m is not None:
        w = np.where(r > imp.edge_range_m, w * 10 ** (imp.edge_step_db / 10), w)
    texture = None
    if imp.texture_shape is not None:
        if imp.texture_shape <= 0:
            raise ValueError("texture_shape (K-distribution nu) must be > 0")
        cell_m = imp.texture_cell_m or texture_cell_from_waveform(cfg)
        tr = np.floor(r / cell_m).astype(np.int64)
        ta = np.floor((az - imp.azimuth_min_deg) / imp.texture_cell_deg).astype(np.int64)
        keys, inv = np.unique(tr * 100000 + ta, return_inverse=True)
        texture = rng.gamma(imp.texture_shape, 1.0 / imp.texture_shape, keys.size)[inv]
        texture = np.where(ground, texture, 1.0)
        w = w * texture
    p = w / w.sum() * 10 ** (imp.cnr_db / 10)
    disc = np.array([], int)
    if imp.num_discretes > 0:
        disc = rng.choice(n, imp.num_discretes, replace=False)
        p[disc] = p[:n].mean() * 10 ** (imp.discrete_db / 10)
    m = pos.shape[0]
    amp = np.sqrt(p) * (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / math.sqrt(2)
    return {"positions": pos, "amplitudes": amp, "powers": p, "slant_range_m": r, "azimuth_deg": az,
            "discretes": disc, "texture": texture, "geometry_weight0": geo0, "kind": kind}


def geometry_reweight(field_: dict, geom, imp: Impairments) -> np.ndarray:
    """Amplitude factor per scatterer that moves its frame-0 geometry weight to the CURRENT geometry
    (antenna pattern^2 x range falloff at the current position); 0 behind the radar.

    Scatterers are drawn uniform in (range, azimuth) around the FIRST frame's position, i.e. with an
    areal density ~ 1/r0. After driving, the ground just ahead was far from that origin and is sparse;
    the power factor r0 / r_now restores the density the first frame had at the current range, so the
    road's strength does not fade along the chunk (it did: -6.7 dB at 8-20 m over 100 frames)."""
    r = np.maximum(np.linalg.norm(field_["positions"] - np.asarray(geom.position)[None], axis=1), 1e-6)
    now = geometry_weight(imp, geom, field_["positions"], r)
    # density compensation: ground only (barriers / poles are spaced evenly along the road, not ~ 1/r0)
    ground = field_.get("kind", np.zeros(r.size, int)) == 0
    now = np.where(ground, now * np.asarray(field_["slant_range_m"]) / r, now)
    w0 = field_["geometry_weight0"]
    return np.sqrt(np.divide(now, w0, out=np.zeros_like(now), where=w0 > 0))


def texture_cell_from_waveform(cfg) -> float:
    """Range resolution c / (2 B) with B the sampled bandwidth."""
    rd = cfg.radar
    return 299792458.0 / (2 * rd.chirp_slope_hz_per_s * rd.num_adc_samples / rd.adc_sample_rate_hz)


def _vibration_phase(imp: Impairments, cfg, frame: int, rng, lam: float) -> np.ndarray:
    tc = cfg.radar.idle_time_s + cfg.radar.ramp_end_time_s
    t = frame * imp.frame_period_s + np.arange(cfg.radar.num_chirps) * tc
    d = imp.vibration_amp_mm * 1e-3 * np.sin(2 * np.pi * imp.vibration_hz * t + rng.uniform(0, 2 * np.pi))
    d = d + imp.phase_noise_mm * 1e-3 * rng.standard_normal(t.size)
    return np.exp(1j * 4 * np.pi * d / lam)  # two-way line-of-sight displacement


def remove_static(cube: np.ndarray) -> np.ndarray:
    """Subtract each channel's mean over the chirps (zero-Doppler) per frame and sample."""
    return cube - cube.mean(axis=1, keepdims=True)


def _velocity(imp: Impairments, v: float, crab: float) -> list[float]:
    if imp.motion == "forward":
        return [v * math.sin(crab), v * math.cos(crab), 0.0]
    if imp.motion == "side":
        return [v * math.cos(crab), v * math.sin(crab), 0.0]
    raise ValueError(f"motion must be 'side' or 'forward', got {imp.motion!r}")


def inject(cc, real_cube: np.ndarray, imp: Impairments, targets: list[dict] | None = None,
           static_removal: bool = True, cal=None, speeds_mps=None, log=print, xp=None, targets_fn=None) -> dict:
    """real_cube: (frames, chirps, rx, samples) decoded counts. Returns components in counts.
    speeds_mps: optional per-frame platform speed (else imp.platform_speed_mps); jitter is added.
    xp: array module for the clutter synthesis (cupy = GPU); None = the NumPy reference.
    targets_fn: optional callable(frame, radar_position, radar_velocity) -> target dicts for THAT frame (moving
    traffic, radar_stap.traffic); overrides ``targets``. The per-frame truths are returned in
    "truth_frames"."""
    rng = np.random.default_rng(imp.seed)
    real = remove_static(real_cube) if static_removal else np.array(real_cube, complex)
    noise_power = float(np.median(np.var(real, axis=(0, 1, 3))))  # complex variance per sample, per RX
    scale = math.sqrt(noise_power)
    F = real.shape[0]
    base = np.full(F, imp.platform_speed_mps, float) if speeds_mps is None else np.asarray(speeds_mps, float)
    if base.shape != (F,):
        raise ValueError(f"speeds_mps must have one value per frame ({F}), got shape {base.shape}")
    cal = cc.rx_calibration if cal is None else cal
    chan_err = 1.0 / np.array([complex(a, b) for a, b in cal]) if cal is not None else np.ones(real.shape[2])
    crab = math.radians(imp.crab_deg)
    cfg0 = sim_config(cc, [0, 0, imp.platform_height_m], _velocity(imp, float(base[0]), 0.0), imp.depression_deg,
                      seed=imp.seed)
    geom0 = sim.RadarGeometry.from_config(cfg0)
    lam = wavelength_for(cfg0.radar)
    field_imp = imp
    if imp.motion == "forward":  # cover the road that comes into range while driving
        travel = float(np.sum(np.abs(base))) * imp.frame_period_s
        field_imp = dataclasses.replace(imp, range_max_m=imp.range_max_m + travel)
    field_ = build_clutter_field(field_imp, cfg0, geom0, rng)
    clutter = np.zeros_like(real)
    tg = np.zeros_like(real)
    speeds, truth, truth_frames = [], None, []
    # channel errors the calibration does not remove (own generator: other random draws are unchanged)
    crng = np.random.default_rng(imp.seed + 7919)
    nch = real.shape[2]
    resid = (10 ** (crng.normal(0, imp.chan_error_db, nch) / 20)
             * np.exp(1j * np.deg2rad(crng.normal(0, imp.chan_error_deg, nch))))
    sq = math.sqrt(imp.frame_period_s)
    drift_ph = np.cumsum(crng.normal(0, imp.chan_drift_deg_per_s * sq, (F, nch)), axis=0)
    drift_db = np.cumsum(crng.normal(0, imp.chan_drift_db_per_s * sq, (F, nch)), axis=0)
    x = 0.0
    for fr in range(F):
        v = float(base[fr]) + imp.speed_jitter_mps * rng.standard_normal()
        vel = _velocity(imp, v, crab)
        pos = [0.0, x, imp.platform_height_m] if imp.motion == "forward" else [x, 0.0, imp.platform_height_m]
        tf = targets_fn(fr, pos, vel) if targets_fn is not None else targets
        cfg = sim_config(cc, pos, vel, imp.depression_deg, tf, seed=imp.seed)
        scene = sim.build_scene(cfg)
        geom = scene.geometry
        los = field_["positions"] - geom.position[None]
        los /= np.linalg.norm(los, axis=1, keepdims=True)
        vel_s = (imp.icm_std_mps * rng.standard_normal(los.shape[0]))[:, None] * los
        amps = field_["amplitudes"] * geometry_reweight(field_, geom, imp) if imp.per_frame_geometry else field_["amplitudes"]
        scat = sim.ScattererSet("clutter", field_["positions"], vel_s, amps, field_["powers"], [])
        coef = sim.mixer_amplitude(scat.amplitudes, cfg.radar.mixer_convention)
        Xc = fast_synthesize(scat, cfg, geom, coef) if xp is None else fast_synthesize_xp(scat, cfg, geom, coef, xp)
        Xt = sim.synthesize(scene.targets, cfg, geom) if tf else np.zeros_like(Xc)
        vib = _vibration_phase(imp, cfg, fr, rng, lam)[None, :, None]
        Xc, Xt = Xc * vib, Xt * vib
        ef = chan_err * resid * 10 ** (drift_db[fr] / 20) * np.exp(1j * np.deg2rad(drift_ph[fr]))
        e = ef[:, None, None] * scale
        clutter[fr] = np.transpose(Xc * e, (1, 0, 2))
        tg[fr] = np.transpose(Xt * e, (1, 0, 2))
        if truth is None:
            truth = [t.as_dict() for t in scene.truths] if tf else []
        if targets_fn is not None:
            truth_frames.append([{k: t.as_dict()[k] for k in ("name", "range_m", "radial_velocity_mps", "angle_deg", "snr_db")}
                                 for t in scene.truths] if tf else [])
        speeds.append(v)
        x += v * math.cos(crab) * imp.frame_period_s
        log(f"[inject] frame {fr + 1}/{F}: platform {v:.2f} m/s, x = {x:.2f} m")
    return {"real": real, "clutter": clutter, "targets": tg, "noise_power_counts": noise_power,
            "truth": truth if (targets or targets_fn) else [], "truth_frames": truth_frames,
            "platform_speeds_mps": speeds, "impairments": dataclasses.asdict(imp),
            "clutter_field": {k: field_[k] for k in ("slant_range_m", "azimuth_deg", "powers")},
            "discrete_ranges_m": field_["slant_range_m"][field_["discretes"]].tolist()}


def write_bin(cube: np.ndarray, path, fmt: AdcFormat) -> int:
    """Quantise (frames, chirps, rx, samples) complex counts to int16 and write; returns clipped count."""
    q = np.rint(cube.real) + 1j * np.rint(cube.imag)
    clip = int(np.sum(np.abs(q.real) > 32767) + np.sum(np.abs(q.imag) > 32767))
    q = np.clip(q.real, -32768, 32767) + 1j * np.clip(q.imag, -32768, 32767)
    f = AdcFormat(**{**fmt.as_dict(), "num_frames": cube.shape[0]})
    Path(path).write_bytes(encode_cube(q, f))
    return clip
