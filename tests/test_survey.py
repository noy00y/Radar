"""The survey measures what it claims to: checked on injected scenes whose components (noise, stationary
clutter, cars, channel errors) are known separately. Also the per-frame clutter geometry fix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from radar_stap.capture import load_capture_config
from radar_stap.inject import Impairments, inject
from radar_stap.stap_lab import to_snapshots
from radar_stap.survey import Survey, db

CFG = Path(__file__).resolve().parents[1] / "configs" / "radar_capture_vehicle_highway.yaml"
V, F = 27.8, 24
E_TRUE = np.array([1.0, 1.2, 0.85, 1.05]) * np.exp(1j * np.radians([0, 25, -20, 10]))  # channel errors
CARS = [("pacing", -8.0, 40.0, 0.0, 0.0), ("oncoming", -10.0, 90.0, -15.0, 2.6), ("adjacent", -9.0, 30.0, 20.0, 1.0),
        ("away", -12.0, 60.0, 5.0, 4.5), ("left", -14.0, 100.0, -25.0, 9.0), ("right", -11.0, 70.0, 30.0, 12.0)]
TARGETS = [dict(name=n, snr_db=s, range_m=r, angle_deg=a, height_m=0.75, radial_velocity_mps=v) for n, s, r, a, v in CARS]


def _imp(kind, **kw):
    common = dict(platform_speed_mps=V, platform_height_m=1.13, depression_deg=-1.5, range_min_m=5.0, range_max_m=125.0,
                  frame_period_s=0.02, cnr_db=30.0, motion="forward", azimuth_min_deg=-80.0, azimuth_max_deg=80.0,
                  num_scatterers=4000, seed=3, speed_jitter_mps=0.0)
    if kind == "clean":
        return Impairments.clean(**common, **kw)
    return Impairments(**common, edge_range_m=70.0, edge_step_db=6.0, num_discretes=40, discrete_db=25.0,
                       patch_size_m=5.0, patch_size_deg=10.0, crab_deg=1.0, vibration_amp_mm=0.05, vibration_hz=30.0, **kw)


def _scene(kind, cnr_db=10.0, num_scatterers=4000, **kw):
    cc = load_capture_config(CFG)
    f = cc.adc_format
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 40, (F, f.chirps_per_frame, 4, f.num_adc_samples)) + 1j * rng.normal(0, 40, (F, f.chirps_per_frame, 4, f.num_adc_samples))
    imp = _imp(kind, **kw)
    imp = Impairments(**{**imp.__dict__, "num_scatterers": num_scatterers})
    cal = [[float(z.real), float(z.imag)] for z in 1 / E_TRUE]  # inject applies 1/cal = the channel errors
    comp = inject(cc, noise, imp, TARGETS, static_removal=False, cal=cal, log=lambda *x: None)
    k = 10 ** ((cnr_db - imp.cnr_db) / 20)
    sn, ra = to_snapshots(comp["real"], cc, None)
    sc, _ = to_snapshots(comp["clutter"], cc, None)
    st, _ = to_snapshots(comp["targets"], cc, None)
    return cc, ra, sn, k * sc, st


@pytest.fixture(scope="module")
def messy():
    cc, ra, sn, sc, st = _scene("impaired")
    S = Survey(cc, ra.range_m)
    S.add(sn + sc + st, list(range(F)), [V] * F)
    return cc, ra, sn, sc, st, S, S.summary()


def test_noise_clutter_strength_and_spikiness_match_the_truth(messy):
    cc, ra, sn, sc, st, S, out = messy
    T = Survey(cc, ra.range_m)
    Yn, Yc = T.doppler(sn), T.doppler(sc)
    band = T.band(V)
    s2 = float(np.mean(np.abs(Yn[:, T.vr]) ** 2))
    cnr = np.median((np.abs(Yc[:, :, band, :]) ** 2).mean(axis=3).sum(axis=2)[:, T.vr].mean(axis=1) / T.L / s2)
    idx = np.flatnonzero(T.vr)
    ng = idx.size // 16
    Pc = (np.abs(Yc[:, idx[:ng * 16]][:, :, band, :]) ** 2).reshape(F, ng, 16, band.sum(), 4)
    Pc = Pc.transpose(0, 1, 3, 2, 4).reshape(F, ng, band.sum(), -1)
    tau2 = float(np.sum(Pc.var(axis=3) + Pc.mean(axis=3) ** 2) / 2 / np.sum(Pc.mean(axis=3) ** 2))
    assert abs(out["noise_db"] - db(s2)) < 0.6
    assert abs(out["stationary"]["cnr_db_median"] - db(cnr)) < 1.0
    assert abs(out["stationary"]["spikiness_E_tau2"] - tau2) < 0.05 * tau2


def test_every_car_found_with_the_right_strength_and_angle(messy):
    cc, ra, sn, sc, st, S, out = messy
    T = Survey(cc, ra.range_m)
    Yt = T.doppler(st)
    s2 = float(np.mean(np.abs(T.doppler(sn)[:, T.vr]) ** 2))
    mv = np.array(S.acc["mov"])
    bins = []
    for t in TARGETS:
        rb = int(np.argmin(np.abs(ra.range_m - t["range_m"])))
        jb = int(np.argmin(np.abs(((T.v - t["radial_velocity_mps"] + T.vmax) % (2 * T.vmax)) - T.vmax)))
        bins.append(rb)
        hit = mv[(np.abs(mv[:, 1] - rb) <= 2) & (np.minimum(np.abs(mv[:, 3] - jb), T.L - np.abs(mv[:, 3] - jb)) <= 1)]
        assert len(np.unique(hit[:, 0])) >= 0.9 * F, t["name"]
        true = db(np.median((np.abs(Yt[:, rb, jb, :] @ T.A_mov.conj()) ** 2 / T.C**2).max(axis=1)) / (s2 / T.C))
        assert abs(np.median(hit[:, 6]) - true) < 1.5, t["name"]
        assert abs(np.median(hit[:, 5]) - t["angle_deg"]) <= 3.0, t["name"]
    spurious = sum(1 for row in mv if min(abs(row[1] - b) for b in bins) > 2)
    assert spurious / F <= 0.5


def test_in_car_calibration_recovers_the_channel_errors(messy):
    cal = messy[-1]["calibration"]
    assert cal["best"] == "in_car"
    assert cal["focus"]["in_car"]["mean"] > cal["focus"]["none"]["mean"] + 0.03
    ref = 1 / E_TRUE
    k = np.arange(4)
    ref = ref / ref[0]
    ref = ref * np.exp(-1j * np.polyfit(k, np.unwrap(np.angle(ref)), 1)[0] * k)
    ref = ref / ref[0]
    est = cal["in_car_estimate"]
    assert np.max(np.abs(np.array(est["phase_deg"]) - np.degrees(np.angle(ref)))) < 3.0
    assert np.max(np.abs(np.array(est["gain"]) - np.abs(ref))) < 0.05


def test_strong_objects_well_above_reference_on_messy_road_and_not_on_smooth(messy):
    so = messy[-1]["stationary_objects"]
    assert so["per_frame"] > 4 * so["smooth_clutter_reference_per_frame"]
    # smooth road at the research runs' scatterer density (dense enough to be close to Gaussian)
    cc, ra, sn, sc, st = _scene("clean", num_scatterers=20000)
    S = Survey(cc, ra.range_m)
    S.add(sn + sc + st, list(range(F)), [V] * F)
    so = S.summary()["stationary_objects"]
    assert so["per_frame"] <= so["smooth_clutter_reference_per_frame"]


def test_clutter_geometry_follows_the_car():
    """Fixed injection: frame 0 unchanged; ground the car has passed no longer shows up at receding
    (positive) speeds, which the old one-shot geometry did."""
    cc, ra, sn, sc_new, st = _scene("impaired")
    _, _, _, sc_old, _ = _scene("impaired", per_frame_geometry=False)
    assert np.array_equal(sc_new[0], sc_old[0])
    T = Survey(cc, ra.range_m)
    pos = T.v > 1.9
    late = slice(F - 4, F)
    p_new = np.mean(np.abs(T.doppler(sc_new[late])[:, T.vr][:, :, pos]) ** 2)
    p_old = np.mean(np.abs(T.doppler(sc_old[late])[:, T.vr][:, :, pos]) ** 2)
    assert db(p_old) - db(p_new) > 6.0
    # and the road ahead does not fade as the car drives (scatterer density compensation)
    near = T.vr & (ra.range_m < 20.0)
    P = (np.abs(T.doppler(sc_new)) ** 2).mean(axis=(2, 3))[:, near].mean(axis=1)
    assert abs(db(P[-4:].mean()) - db(P[:4].mean())) < 1.0


def test_all_echoes_needs_no_speed_and_matches_truth():
    """Speed-free measurement: exact chance occupancy on noise alone; echo level within ~1.5 dB of truth
    for echoes near/below the noise (as in the real recordings)."""
    cc, ra, sn, sc, st = _scene("impaired", cnr_db=-2.0)
    N = Survey(cc, ra.range_m)
    N.add_all(sn, list(range(F)))
    on = N.summary_all()
    T = Survey(cc, ra.range_m)
    s2 = float(np.mean(np.abs(T.doppler(sn)[:, T.vr]) ** 2))
    assert abs(on["noise_db"] - db(s2)) < 0.15
    assert abs(on["occupancy_pct"][">= 6 dB"] - on["occupancy_chance_pct"][">= 6 dB"]) < 0.2
    assert on["occupancy_pct"][">= 10 dB"] < 0.02
    S = Survey(cc, ra.range_m)
    S.add_all(sn + sc + st, list(range(F)))
    o = S.summary_all()
    Ye = T.doppler(sc + st)
    true = np.median(((np.abs(Ye) ** 2).mean(axis=3).sum(axis=2) / T.L / s2)[:, T.vr].mean(axis=1))
    assert -1.5 < o["enr_db_median"] - db(true) < 0.3
    assert o["occupancy_pct"][">= 10 dB"] > 10 * on["occupancy_pct"][">= 10 dB"] + 0.5


def test_band_keeps_zero_speed_for_movers_and_handles_aliasing():
    cc = load_capture_config(CFG)
    T = Survey(cc, np.arange(10.0))
    b = T.band(V)
    assert not b[int(np.argmin(np.abs(T.v)))]  # cars pacing us
    assert b[int(np.argmin(np.abs(T.v + T.vmax)))]  # straight-ahead clutter near -vmax
    b2 = T.band(T.vmax + 3.0)  # faster than v_max: straight-ahead clutter wraps to positive speeds
    assert b2[int(np.argmin(np.abs(T.v - (2 * T.vmax - (T.vmax + 3.0)))))]
