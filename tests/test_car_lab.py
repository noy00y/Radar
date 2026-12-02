"""Car captures: frame labelling, ego-speed estimation and forward-looking injection."""

from pathlib import Path

import numpy as np
import pytest

from radar_stap import frame_select as fs
from radar_stap import inject as inj
from radar_stap import simulator as sim
from radar_stap.angle_processing import direction_from_angles
from radar_stap.capture import load_capture_config
from radar_stap.stap import build_method
from radar_stap.stap_lab import capture_model, to_snapshots

CFG = Path(__file__).resolve().parents[1] / "configs" / "radar_capture_vehicle_highway.yaml"
H, TILT = 1.13, -1.5  # dashboard mount: height, depression (negative = tilted up)


def _noise(rng, shape, scale=50.0):
    return scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def _forward_clutter(cc, v, rng, n=3000, frames=2, cnr_amp=20.0):
    cfg = inj.sim_config(cc, [0, 0, H], [0, v, 0], TILT)
    geom = sim.RadarGeometry.from_config(cfg)
    imp = inj.Impairments.clean(platform_height_m=H, range_min_m=5.0, range_max_m=120.0, num_scatterers=n,
                                azimuth_min_deg=-80, azimuth_max_deg=80, range_power_exponent=2.0, cnr_db=25.0)
    f = inj.build_clutter_field(imp, cfg, geom, rng)
    scat = sim.ScattererSet("c", f["positions"], np.zeros_like(f["positions"]), f["amplitudes"], f["powers"], [])
    X = inj.fast_synthesize(scat, cfg, geom, sim.mixer_amplitude(scat.amplitudes, cfg.radar.mixer_convention))
    out = [np.transpose(X * np.exp(1j * rng.uniform(0, 6.28)) + _noise(rng, X.shape, 1.0), (1, 0, 2)) * cnr_amp
           for _ in range(frames)]
    return np.stack(out)


def test_lost_chirp_frames_flags_only_zeroed_chirps():
    rng = np.random.default_rng(0)
    cube = np.rint(_noise(rng, (5, 16, 4, 240)))
    cube[2, 7] = 0          # one lost chirp (all RX, all samples) in frame 2
    cube[4, 3, :, :10] = 0  # 10 of 240 samples zero in one chirp of frame 4 -> 4 % > 2 % threshold
    lost, _ = fs.lost_chirp_frames(cube)
    assert lost.tolist() == [False, False, True, False, True]


def test_label_rules_and_training_window():
    # 3 s segments (a 1 s jump of 12 m/s is physically implausible and is flagged speed_unknown)
    F = 600
    lost = np.zeros(F, bool)
    lost[225] = True
    speed = np.r_[np.full(150, 0.5), np.full(150, 15.0), np.full(150, 27.5), np.full(150, 15.0)]
    contrast = np.full(F, 3.0)
    contrast[500:520] = 0.1  # ridge too weak -> speed unknown
    lab = fs.label_frames(lost, speed, contrast, vmax=29.0, doppler_bin_mps=3.6, training_frames=3)
    L = lab["label"]
    assert L[225] == "corrupt"
    assert L[50] == "stationary" and L[200] == "moving" and L[375] == "near_wrap"
    assert (L[500:520] == "speed_unknown").all()
    assert not lab["window_ok"][224] and not lab["window_ok"][225] and not lab["window_ok"][226]
    assert lab["window_ok"][223] and lab["window_ok"][227]
    # a 1 s, 12 m/s jump is flagged
    jump = np.r_[np.full(250, 15.0), np.full(50, 27.5), np.full(250, 15.0)]
    lab2 = fs.label_frames(np.zeros(jump.size, bool), jump, np.full(jump.size, 3.0), 29.0, 3.6)
    assert lab2["label"][275] == "speed_unknown"


@pytest.mark.parametrize("v", [0.0, 15.0, 27.8, 31.0])  # 31 m/s is above v_max = 29 m/s (aliased ridge)
def test_ego_speed_from_forward_clutter(v):
    cc = load_capture_config(CFG)
    rng = np.random.default_rng(int(v * 10) + 1)
    r = fs.EgoSpeedEstimator(cc).estimate(_forward_clutter(cc, v, rng))
    assert np.all(np.abs(r["speed_mps"] - v) <= 0.75)


def test_forward_injection_keeps_real_and_places_targets():
    cc = load_capture_config(CFG)
    rng = np.random.default_rng(5)
    real = np.rint(_noise(rng, (3, 16, 4, 240)))
    targets = [{"name": "a", "snr_db": -10.0, "range_m": 40.0, "angle_deg": 0.0, "height_m": 0.75,
                "radial_velocity_mps": -20.0},
               {"name": "b", "snr_db": -10.0, "range_m": 80.0, "angle_deg": 0.0, "height_m": 0.75,
                "radial_velocity_mps": 5.0}]
    imp = inj.Impairments.clean(platform_speed_mps=27.78, platform_height_m=H, depression_deg=TILT, range_min_m=5.0,
                                range_max_m=125.0, frame_period_s=0.02, cnr_db=20.0, motion="forward",
                                num_scatterers=2000)
    comp = inj.inject(cc, real, imp, targets, static_removal=False, log=lambda *a: None)
    assert np.array_equal(comp["real"], real.astype(complex))
    # injected clutter alone gives back the platform speed
    assert np.all(np.abs(fs.EgoSpeedEstimator(cc).estimate(comp["clutter"] * 50)["speed_mps"] - 27.78) <= 0.75)
    # targets at their range bin and Doppler cell (nonadaptive boresight filter on the target component)
    model = capture_model(cc)
    nu = model.doppler_grid(32)
    vel = model.velocity_of(nu)
    St, rax = to_snapshots(comp["targets"], cc, cc.rx_calibration)
    W = build_method("nonadaptive", model, cc.stap).weights(None, model.steering(direction_from_angles(0.0), nu), nu).W
    for t in targets:
        b = int(np.argmin(np.abs(rax.range_m - t["range_m"])))
        y = np.abs(St[:, b - 2:b + 3] @ W.conj()) ** 2          # (frames, 5 bins, J)
        bb, jd = np.unravel_index(np.argmax(y.mean(0)), y.shape[1:])
        assert abs(int(bb) - 2) <= 1
        assert abs(vel[jd] - t["radial_velocity_mps"]) <= (vel[1] - vel[0])


def test_k_texture_mean_one_and_spikier_for_small_nu():
    cc = load_capture_config(CFG)
    cfg = inj.sim_config(cc, [0, 0, H], [0, 27.0, 0], TILT)
    geom = sim.RadarGeometry.from_config(cfg)
    m2 = {}
    for nu in (4.0, 0.3):
        imp = inj.Impairments.clean(platform_height_m=H, range_min_m=5.0, range_max_m=120.0, num_scatterers=20000,
                                    texture_shape=nu, texture_cell_deg=30.0)
        f = inj.build_clutter_field(imp, cfg, geom, np.random.default_rng(2))
        t = f["texture"]
        assert abs(t.mean() - 1.0) < 0.15  # mean-one multiplier: CNR calibration unaffected
        m2[nu] = np.mean(t ** 2) / np.mean(t) ** 2
    assert m2[0.3] > m2[4.0] + 1.0  # Gamma(nu): E[t^2]/E[t]^2 = 1 + 1/nu
    off = inj.build_clutter_field(inj.Impairments.clean(platform_height_m=H, range_min_m=5.0, num_scatterers=100),
                                  cfg, geom, np.random.default_rng(0))
    assert off["texture"] is None
    with pytest.raises(ValueError):
        inj.build_clutter_field(inj.Impairments.clean(platform_height_m=H, range_min_m=5.0, texture_shape=0.0),
                                cfg, geom, np.random.default_rng(0))


def test_nscm_distortionless_and_invariant_to_per_snapshot_power():
    from radar_stap.stap import NormalizedMVDR, normalized_sample_covariance

    cc = load_capture_config(CFG)
    model = capture_model(cc)
    D = model.dimension
    nu = model.doppler_grid(16)
    S = model.steering(direction_from_angles(0.0), nu)
    rng = np.random.default_rng(1)
    X = _noise(rng, (3 * D, D), 1.0)
    tex = rng.gamma(0.3, 1 / 0.3, X.shape[0])  # spiky per-snapshot power
    m = NormalizedMVDR(model, "trace_relative", 0.01, None)
    W1 = m.weights(X, S, nu).W
    W2 = m.weights(X * np.sqrt(tex)[:, None], S, nu).W
    assert np.allclose(np.einsum("dj,dj->j", W1.conj(), S), 1.0, atol=1e-10)
    assert np.allclose(W1, W2, atol=1e-8)  # spikes in training power do not change NSCM weights
    R = normalized_sample_covariance(X)
    assert np.isclose(np.trace(R).real, np.mean(np.sum(np.abs(X) ** 2, 1)), rtol=1e-10)  # trace matches the SCM
    assert build_method("nscm", model, cc.stap, noise_level=1.0).name == "nscm"


def test_car_lab_expands_spiky_scenarios():
    import importlib.util
    spec = importlib.util.spec_from_file_location("car_stap_lab", CFG.parents[1] / "scripts" / "car_stap_lab.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    assert lab.expand_scenarios(["clean", "spiky"], [1.0, 0.1]) == [("clean", "clean", None),
                                                                   ("spiky_nu1", "spiky", 1.0),
                                                                   ("spiky_nu0.1", "spiky", 0.1)]
    flat = np.ones((2, 40, 8))
    assert abs(lab.spikiness(flat, range(10, 30))["power_moment"] - 1.0) < 1e-12


def test_circular_mdv_wraps_around_the_doppler_edge():
    from radar_stap.stap_lab import circular_mdv

    J = 32
    vel = (np.arange(J) - J // 2) * 1.0
    mid = np.zeros(J)
    mid[14:19] = -20.0  # notch of 5 cells centred at index 16
    edge = np.roll(mid, -15)  # same notch centred at index 1: spans indices 31, 0, 1, 2, 3
    assert circular_mdv(mid, vel, -5.0) == (3.0, False)
    assert circular_mdv(edge, vel, -5.0) == (3.0, False)  # identical width, not truncated at index 0
    assert circular_mdv(np.full(J, -20.0), vel, -5.0) == (16.0, True)
    assert circular_mdv(np.full(J, -1.0), vel, -5.0)[0] == 0.0


def test_ca_cfar_holds_nominal_pfa_in_noise_and_detects_spike():
    from radar_stap.stap_lab import ca_cfar

    rng = np.random.default_rng(0)
    P = rng.exponential(1.0, (10, 300, 32))
    for pfa in (1e-2, 1e-3):
        emp = ca_cfar(P, 16, 2, pfa).mean()
        assert 0.6 * pfa < emp < 1.6 * pfa
    P[3, 150, 7] = 200.0
    assert ca_cfar(P, 16, 2, 1e-3)[3, 150, 7]


def test_cfar_statistic_matches_direct_and_matched_threshold():
    from radar_stap.stap_lab import _ca_cfar_direct, ca_cfar, ca_cfar_statistic, cfar_alpha

    rng = np.random.default_rng(1)
    P = rng.exponential(1.0, (10, 300, 32)) * np.linspace(1, 30, 300)[None, :, None]  # range trend
    for pfa in (1e-2, 1e-3):
        assert np.array_equal(ca_cfar(P, 16, 2, pfa), _ca_cfar_direct(P, 16, 2, pfa))
    T, n = ca_cfar_statistic(P, 16, 2)
    thr = np.quantile(T, 1 - 1e-3)
    assert abs((T > thr).mean() - 1e-3) < 2e-5  # matched threshold hits the target rate
    # in Gaussian noise the textbook factor is already right: no threshold raise needed (+-1 dB)
    assert abs(10 * np.log10(thr / np.median(cfar_alpha(n, 1e-3)))) < 1.0


@pytest.mark.parametrize("name", ["mvdr", "nscm", "pc", "efa"])
def test_batched_components_match_per_bin_reference(name):
    from radar_stap.batched import run_adaptive_batched_components
    from radar_stap.stap import select_training_bins

    cc = load_capture_config(CFG)
    model = capture_model(cc)
    D = model.dimension
    nu = model.doppler_grid(32)
    S = model.steering(direction_from_angles(0.0), nu)
    rng = np.random.default_rng(3)
    A = _noise(rng, (D, 6), 1.0)
    pool = (_noise(rng, (3, 80, 6), 1.0) @ A.T) * 5 + _noise(rng, (3, 80, D), 1.0)
    pool *= np.sqrt(rng.gamma(0.5, 2.0, (3, 80)))[..., None]  # spiky power, exercises NSCM
    comps = {"a": pool[1], "b": _noise(rng, (80, D), 1.0)}
    valid = np.ones(80, bool)
    tb = np.array([30, 41, 55])
    trs = [select_training_bins(int(b), 40, 3, valid) for b in tb]
    meth = build_method(name, model, cc.stap, noise_level=1.0)
    ys, *_ = run_adaptive_batched_components(comps, pool, meth, S, nu, tb, trs, np)
    for i, (b, tr) in enumerate(zip(tb, trs)):
        W = build_method(name, model, cc.stap, noise_level=1.0).weights(pool[:, tr].reshape(-1, D), S, nu).W
        for k in comps:
            assert np.allclose(ys[k][i], comps[k][b] @ W.conj(), rtol=1e-8, atol=1e-10)


def test_car_lab_training_policy_and_backend_helpers():
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("car_stap_lab", CFG.parents[1] / "scripts" / "car_stap_lab.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    assert lab.run_key("spiky_nu0.1", 30.0, 64, "clean") == "spiky_nu0.1_cnr30_nt64_clean"
    d = np.array(lab.DEFAULT_DELTAS)  # range neighbours must not share a Doppler cell (CFAR masking)
    assert sorted(d.tolist()) == sorted([1, 2, 3, 4, 6, 9, 13, 18, -2, -4, -6, -10])
    assert np.min(np.abs(np.diff(d))) >= 10.0
    rax = SimpleNamespace(range_m=np.arange(100) * 0.5)
    v = lab.training_mask(np.ones(100, bool), [{"bin_range_m": 20.0}, {"bin_range_m": 40.0}], rax)
    assert (~v).sum() == 10 and not v[40] and not v[80] and v[37] and v[83]
    xp, used = lab.resolve_car_backend("numpy_batched")
    assert xp is np and used == "numpy_batched"


def test_side_motion_is_still_the_default_and_bad_speeds_rejected():
    assert inj.Impairments().motion == "side"
    cc = load_capture_config(CFG)
    real = np.zeros((2, 16, 4, 240), complex) + 1.0
    with pytest.raises(ValueError):
        inj.inject(cc, real, inj.Impairments.clean(motion="forward", platform_height_m=H, range_min_m=5.0),
                   speeds_mps=[27.0], log=lambda *a: None)
    with pytest.raises(ValueError):
        inj._velocity(inj.Impairments(motion="sideways"), 1.0, 0.0)
