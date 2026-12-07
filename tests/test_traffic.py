"""Realistic traffic: flicker statistics, cars move, and the per-frame scoring cells sit on the cars."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from radar_stap.angle_processing import direction_from_angles
from radar_stap.capture import load_capture_config
from radar_stap.inject import Impairments, inject
from radar_stap.stap_lab import capture_model, per_frame_cells, to_snapshots
from radar_stap.traffic import COMPOSITION, flicker, frame_targets, make_traffic, traffic_cells

CFG = Path(__file__).resolve().parents[1] / "configs" / "radar_capture_vehicle_highway.yaml"


def test_flicker_matches_the_real_cars_and_keeps_mean_power():
    x = flicker(np.random.default_rng(0), 100000, 3.0, 0.65)
    assert abs(np.std(np.diff(x)) - 2.5) < 0.1  # real cars: ~2.5 dB frame-to-frame (survey)
    assert abs(np.mean(10 ** (x / 10)) - 1.0) < 0.02


def test_a_full_length_chunk_is_a_valid_scene_at_every_frame():
    """Regression: with world positions the simulator refused 100-frame chunks (the radar drives
    ~60 m from the origin; oncoming cars start far out)."""
    from radar_stap import simulator as sim
    from radar_stap.inject import sim_config

    cc = load_capture_config(CFG)
    F = 110
    cars = make_traffic(np.random.default_rng(2), 30.0, F, 0.02, (10.0, 100.0), -18.0)
    for fr in (0, F // 2, F - 1):
        pos, vel = [0.0, 30.0 * 0.02 * fr, 1.13], [0.0, 30.0, 0.0]
        tf = frame_targets(cars, fr, 0.02, pos, vel)
        assert tf and all(t["range_m"] <= 125.0 for t in tf)
        truths = sim.build_scene(sim_config(cc, pos, vel, -1.5, tf)).truths
        for t, tr in zip(tf, truths):  # the simulator puts each car where it really is
            assert abs(tr.range_m - t["range_m"]) < 0.05 and abs(tr.radial_velocity_mps - t["radial_velocity_mps"]) < 0.05


def test_static_cells_convert_to_per_frame():
    pf = per_frame_cells([(3, 5), (7, 1)], 4)
    assert pf.shape == (2, 4, 3) and (pf[0, :, :2] == [3, 5]).all() and (pf[:, :, 2] == 1).all()


def test_cars_move_and_scoring_cells_sit_on_them():
    cc = load_capture_config(CFG)
    mdl = capture_model(cc)
    F = 16
    imp = Impairments.clean(platform_speed_mps=30.0, platform_height_m=1.13, depression_deg=-1.5, range_min_m=5.0,
                            range_max_m=125.0, frame_period_s=0.02, cnr_db=-200.0, motion="forward", num_scatterers=10)
    cars = make_traffic(np.random.default_rng(5), 30.0, F, 0.02, (10.0, 100.0), 0.0)
    assert [c.kind for c in cars] == list(COMPOSITION)
    comp = inject(cc, np.zeros((F, 16, 4, 240), complex) + 1e-3, imp, [], static_removal=False, log=lambda *x: None,
                  targets_fn=lambda fr, pos, vel: frame_targets(cars, fr, 0.02, pos, vel))
    on = [t for t in comp["truth_frames"][0] if t["name"].endswith("oncoming")]
    on_last = {t["name"]: t for t in comp["truth_frames"][-1]}
    assert any(on_last[t["name"]]["range_m"] < t["range_m"] - 10 for t in on if t["name"] in on_last)  # closing fast
    st, ra = to_snapshots(comp["targets"], cc, None)
    tb = np.flatnonzero((ra.range_m >= 10) & (ra.range_m <= 100))
    nu = mdl.doppler_grid(64)
    w = cc.waveform
    pf = traffic_cells(comp["truth_frames"], [c.name for c in cars], ra.range_m, tb, mdl.velocity_of(nu),
                       range_doppler_s=w.carrier_frequency_hz / w.chirp_slope_hz_per_s)
    S = mdl.steering(direction_from_angles(0.0), nu)
    n = 0
    for k in range(len(cars)):
        for f in np.flatnonzero((pf[k, :, 0] >= 0) & (pf[k, :, 2] == 1)):
            P = np.abs(st[f, tb] @ S.conj()) ** 2
            ib, jd = pf[k, f, :2]
            assert P[ib, jd] >= 10 ** (-0.3) * P[max(ib - 2, 0):ib + 3, max(jd - 2, 0):jd + 3].max()
            n += 1
    assert n > 8 * F
