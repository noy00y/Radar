"""All-frames pipeline: GPU code paths vs the CPU reference, chunk merging, corrupt-frame handling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from radar_stap import inject as I
from radar_stap import simulator as sim
from radar_stap.angle_processing import direction_from_angles
from radar_stap.backend import BackendUnavailable
from radar_stap.batched import resolve_backend, run_adaptive_batched_components
from radar_stap.capture import load_capture_config
from radar_stap.config import load_simulation_config
from radar_stap.stap import build_method, select_training_bins
from radar_stap.stap_lab import EvalAccumulator, JointDomainLocalized, _exceed, capture_model, evaluate

CFG = Path(__file__).resolve().parents[1] / "configs" / "radar_capture_vehicle_highway.yaml"


def _backends():
    out = [np]
    try:
        xp, _ = resolve_backend("cupy")
        out.append(xp)
    except BackendUnavailable:
        pass
    return out


def _to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


@pytest.mark.parametrize("forward_backward", [False, True])
@pytest.mark.parametrize("noise_level", [None, 1.0])
def test_jdl_batched_matches_per_bin_reference(forward_backward, noise_level):
    cc = load_capture_config(CFG)
    model = capture_model(cc)
    look = direction_from_angles(0.0)
    nu = model.doppler_grid(model.num_loops)
    D = model.num_channels * model.num_loops
    rng = np.random.default_rng(3)
    pool = (rng.standard_normal((3, 60, D)) + 1j * rng.standard_normal((3, 60, D))) / math.sqrt(2)
    x = rng.standard_normal((60, D)) + 1j * rng.standard_normal((60, D))
    tests = np.arange(20, 40)
    trs = [select_training_bins(int(b), 16, 2, np.ones(60, bool)) for b in tests]
    S = model.steering(look, nu)
    jdl = JointDomainLocalized(model, look, noise_level=noise_level, forward_backward=forward_backward)
    ref = np.array([x[b] @ jdl.weights(pool[:, tr].reshape(-1, D), S, nu).W.conj() for b, tr in zip(tests, trs)])
    for xp in _backends():
        prec, tol = ("double", 1e-10) if xp is np else ("single", 1e-3)
        ys, _, _, _ = run_adaptive_batched_components({"a": x, "b": 2 * x}, pool, jdl, S, nu, tests, trs, xp, prec, 7)
        assert np.linalg.norm(ys["a"] - ref) / np.linalg.norm(ref) < tol
        assert np.linalg.norm(ys["b"] - 2 * ref) / np.linalg.norm(ref) < tol


def test_gpu_clutter_synthesis_matches_reference_and_config_cache():
    cc = load_capture_config(CFG)
    from radar_stap.config import load_yaml_with_base

    cfg = I.sim_config(cc, [0, 0, 1.13], [0, 27.78, 0], -1.5, seed=1)
    cfg2 = I.sim_config(cc, [0, 5.0, 1.13], [0, 20.0, 0], -1.5, seed=1)
    assert I._sim_base() == load_yaml_with_base(I.SIM_BASE)  # per-frame overrides never touch the cache
    assert cfg.radar.carrier_frequency_hz == cc.waveform.carrier_frequency_hz
    assert list(cfg2.platform.position_m) == [0.0, 5.0, 1.13] and list(cfg.platform.position_m) == [0.0, 0.0, 1.13]
    assert load_simulation_config(I.SIM_BASE, None).radar is not None
    geom = sim.RadarGeometry.from_config(cfg)
    rng = np.random.default_rng(1)
    S = 1500
    pos = np.column_stack([rng.uniform(-30, 30, S), rng.uniform(10, 120, S), np.zeros(S)])
    amp = rng.standard_normal(S) + 1j * rng.standard_normal(S)
    scat = sim.ScattererSet("c", pos, rng.normal(0, 0.1, (S, 3)), amp, np.abs(amp) ** 2, [])
    coef = sim.mixer_amplitude(amp, cfg.radar.mixer_convention)
    ref = I.fast_synthesize(scat, cfg, geom, coef)
    for xp in _backends():  # float64 on every backend
        new = I.fast_synthesize_xp(scat, cfg, geom, coef, xp)
        assert np.linalg.norm(new - ref) / np.linalg.norm(ref) < 1e-9


def _lowrank_scene(F=5, R=70, rank=6, seed=3):
    """Noise + strong low-rank clutter + one target (bin 35, Doppler 9 of 64) in every frame."""
    cc = load_capture_config(CFG)
    model = capture_model(cc)
    D = model.num_channels * model.num_loops
    rng = np.random.default_rng(seed)

    def cn(*s):
        return (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / math.sqrt(2)

    look = direction_from_angles(0.0)
    snaps = {"noise": cn(F, R, D), "clutter": (20 * cn(F, R, rank)) @ cn(D, rank).conj().T,
             "targets": np.zeros((F, R, D), complex)}
    snaps["targets"][:, 35] = 3 * model.steering(look, model.doppler_grid(64))[:, 9]
    snaps["train"] = snaps["noise"] + snaps["clutter"]
    snaps["total"] = snaps["train"] + snaps["targets"]
    return cc, model, look, snaps


def _same_result(a, b, tol_db, target_flips, empty_flips):
    """Same metrics up to tol_db, and detection counts up to a few SAMPLES flipping across a threshold
    (single precision moves a value lying right at a threshold to the other side; with e.g. 4 target
    samples one flip is 0.25 of Pd, so tolerances are in samples, not in rates)."""
    n_t, n_e = b["cfar"]["target_samples"], b["cfar"]["empty_cells"]
    tt, te = target_flips / n_t + 1e-12, empty_flips / n_e + 1e-12
    np.testing.assert_allclose(a["sinr_loss_db"], b["sinr_loss_db"], atol=tol_db, rtol=0)
    np.testing.assert_allclose(a["per_target_output_sinr_db"], b["per_target_output_sinr_db"], atol=tol_db, rtol=0)
    assert a["cfar"]["empty_cells"] == n_e and a["cfar"]["target_samples"] == n_t
    for pf in ("0.001", "0.01"):
        for k, tol in (("pd", tt), ("matched_pd", tt), ("pfa_empirical", te), ("matched_pfa", te),
                       ("ghost_rate", 5 * te)):  # ghost cells are about 1/5 of the target-free cells
            assert a["cfar"][pf][k] == pytest.approx(b["cfar"][pf][k], abs=tol), (pf, k)
        assert abs(a["cfar"][pf]["real_object_detections"] - b["cfar"][pf]["real_object_detections"]) <= empty_flips
    for curve in ("roc", "cfar_roc"):
        np.testing.assert_allclose(a[curve]["pd"], b[curve]["pd"], atol=tt, rtol=0, err_msg=curve)
        np.testing.assert_allclose(a[curve]["pfa"], b[curve]["pfa"], atol=te, rtol=0, err_msg=curve)


_KW = dict(num_training=24, num_guard=2, training_frames=3, log=lambda *x: None, exclude_frames={2}, cfar_ref=8)
_PV = [0.0, 27.77, -0.73]


@pytest.mark.parametrize("xp,precision", [(m, p) for m in _backends() for p in ("double", "single")],
                         ids=lambda v: getattr(v, "__name__", v))
def test_all_frames_engine_and_gpu_scoring_match_per_bin_reference(xp, precision):
    """evaluate(): every frame at once from running sums (+ scoring on xp) == the per-bin, per-frame
    double-precision reference, for every method, with a corrupt frame (2) in the middle.
    double: identical (no sample may flip); single: within 0.05 dB, at most 1 target sample and 10
    target-free cells (of 6400) on the other side of a threshold (measured: up to 4 on an RTX 3060)."""
    cc, model, look, snaps = _lowrank_scene()
    nu, nu_j = model.doppler_grid(64), model.doppler_grid(model.num_loops)
    tb, valid, tests = np.arange(20, 50), np.ones(70, bool), [0, 1, 3, 4]
    tols = (0.05, 1, 10) if precision == "single" else (1e-9, 0, 0)
    fast = dict(backend=xp, precision=precision, frame_batch=3)
    meths = {m: build_method(m, model, cc.stap, noise_level=1.0, platform_velocity_mps=_PV)
             for m in ("nonadaptive", "mvdr", "nscm", "pc", "efa")}
    ref = evaluate(snaps, model, meths, look, nu, tests, tb, valid, truth_cells=[(15, 9)], **_KW)
    new = evaluate(snaps, model, meths, look, nu, tests, tb, valid, truth_cells=[(15, 9)], **_KW, **fast)
    for m in meths:
        assert "error" not in ref["methods"][m], ref["methods"][m]
        _same_result(new["methods"][m], ref["methods"][m], *tols)
    jdl = {"jdl": JointDomainLocalized(model, look, noise_level=1.0, forward_backward=True)}
    ref = evaluate(snaps, model, jdl, look, nu_j, tests, tb, valid, truth_cells=[(15, 2)], **_KW)
    new = evaluate(snaps, model, jdl, look, nu_j, tests, tb, valid, truth_cells=[(15, 2)], **_KW, **fast)
    _same_result(new["methods"]["jdl"], ref["methods"]["jdl"], *tols)


@pytest.mark.parametrize("xp,precision", [(m, p) for m in _backends() for p in ("double", "single")],
                         ids=lambda v: getattr(v, "__name__", v))
def test_training_selection_matches_per_bin_reference(xp, precision):
    """training_keep (snapshots left out of the learning data): all-frames engine == per-bin reference."""
    cc, model, look, snaps = _lowrank_scene()
    nu, nu_j = model.doppler_grid(64), model.doppler_grid(model.num_loops)
    tb, valid, tests = np.arange(20, 50), np.ones(70, bool), [0, 1, 3, 4]
    keep = np.random.default_rng(1).random((5, 70)) > 0.1
    keep[:, 33:38] = False  # the car's bins, in every frame
    tols = (0.05, 1, 10) if precision == "single" else (1e-9, 0, 0)
    fast = dict(backend=xp, precision=precision, frame_batch=3)
    meths = {m: build_method(m, model, cc.stap, noise_level=1.0, platform_velocity_mps=_PV)
             for m in ("mvdr", "nscm", "pc", "efa")}
    kw = dict(_KW, num_training=40, truth_cells=[(15, 9)], training_keep=keep)  # 40: enough left after removal
    ref = evaluate(snaps, model, meths, look, nu, tests, tb, valid, **kw)
    new = evaluate(snaps, model, meths, look, nu, tests, tb, valid, **kw, **fast)
    for m in meths:
        assert "error" not in ref["methods"][m], ref["methods"][m]
        _same_result(new["methods"][m], ref["methods"][m], *tols)
    jdl = {"jdl": JointDomainLocalized(model, look, noise_level=1.0, forward_backward=True)}
    kwj = dict(kw, truth_cells=[(15, 2)])
    _same_result(evaluate(snaps, model, jdl, look, nu_j, tests, tb, valid, **kwj, **fast)["methods"]["jdl"],
                 evaluate(snaps, model, jdl, look, nu_j, tests, tb, valid, **kwj)["methods"]["jdl"], *tols)
    full = evaluate(snaps, model, {"mvdr": meths["mvdr"]}, look, nu, tests, tb, valid,
                    **dict(_KW, num_training=40, truth_cells=[(15, 9)]), **fast)
    assert np.max(np.abs(np.subtract(full["methods"]["mvdr"]["sinr_loss_db"],
                                     new["methods"]["mvdr"]["sinr_loss_db"]))) > 1e-6


def test_censors_flag_a_contaminating_car_and_respect_the_cap():
    from radar_stap.censor import GipCensor, apply_cap, car_labels, snapshot_features

    cc, model, look, snaps = _lowrank_scene()
    S = model.steering(look, model.doppler_grid(64))
    valid = np.ones(70, bool)
    car = 10 * snaps["targets"]  # a strong car in bin 35, every frame
    total = snaps["train"] + car
    keep = GipCensor(64).keep(total, S, valid)
    assert not keep[:, 35].any()  # removed in every frame
    assert (~keep).mean() < 0.1  # most car-free snapshots stay
    lab = car_labels(car, 1.0)
    assert lab[:, 35].all() and lab.sum() == lab[:, 35].sum()
    feats = snapshot_features(total, S, valid)
    assert feats.shape == (5, 70, 64 + 3)
    assert feats[:, 35, 9].mean() > feats[:, 30, 9].mean() + 3  # a peak at the car's own speed
    shared = GipCensor(64).keep_from_features(feats, valid)  # GIP from the shared feature pass
    assert (shared == keep).mean() > 0.995 and not shared[:, 35].any()
    cap = apply_cap(np.ones((5, 70), bool), np.random.default_rng(0).random((5, 70)), valid, 0.25)
    assert ((~cap).sum(axis=1) == int(0.25 * 70)).all()


@pytest.mark.parametrize("xp", _backends(), ids=lambda m: m.__name__)
def test_gip_and_features_on_gpu_match_cpu(xp):
    from radar_stap.censor import gip, snapshot_features

    cc, model, look, snaps = _lowrank_scene()
    S = model.steering(look, model.doppler_grid(64))
    valid = np.ones(70, bool)
    np.testing.assert_allclose(gip(snaps["total"], xp=xp), gip(snaps["total"]), rtol=1e-9)
    np.testing.assert_allclose(snapshot_features(snaps["total"], S, valid, xp=xp),
                               snapshot_features(snaps["total"], S, valid), atol=1e-4)


def test_one_filter_set_scores_every_car_strength_exactly():
    """Clean policy: filters learnt WITHOUT the cars, scored for several car strengths at once ==
    a separate run per strength; and learning WITH the cars (contaminated) really differs."""
    cc, model, look, snaps = _lowrank_scene()
    nu = model.doppler_grid(64)
    tb, valid, tests = np.arange(20, 50), np.ones(70, bool), [0, 1, 3, 4]
    meths = {m: build_method(m, model, cc.stap, noise_level=1.0, platform_velocity_mps=_PV) for m in ("mvdr", "efa")}
    kw = dict(_KW, backend=np, precision="double", truth_cells=[(15, 9)])
    both = evaluate(snaps, model, meths, look, nu, tests, tb, valid, training_key="train", target_scales=[1.0, 2.0], **kw)
    s2 = dict(snaps, targets=snaps["targets"] * 2.0)
    s2["total"] = s2["train"] + s2["targets"]
    alone = evaluate(s2, model, meths, look, nu, tests, tb, valid, training_key="train", **kw)
    once = evaluate(snaps, model, meths, look, nu, tests, tb, valid, training_key="train", **kw)
    contaminated = evaluate(s2, model, meths, look, nu, tests, tb, valid, training_key="total", **kw)
    for m in meths:
        _same_result(both[2.0]["methods"][m], alone["methods"][m], 1e-9, 0, 0)
        _same_result(both[1.0]["methods"][m], once["methods"][m], 1e-9, 0, 0)
        assert both[2.0]["methods"][m]["per_target_output_sinr_db"][0] == pytest.approx(
            both[1.0]["methods"][m]["per_target_output_sinr_db"][0] + 20 * math.log10(2.0), abs=1e-9)
        diff = np.max(np.abs(np.subtract(contaminated["methods"][m]["sinr_loss_db"], alone["methods"][m]["sinr_loss_db"])))
        assert diff > 1e-6, m  # the cars in the learning data change the filters


def test_gpu_detector_helpers_match_cpu():
    from scipy.ndimage import binary_dilation

    from radar_stap.stap_lab import _dilate, ca_cfar_statistic

    rng = np.random.default_rng(0)
    m = rng.random((3, 40, 32)) > 0.97
    p = rng.exponential(size=(3, 40, 32))
    v, t = rng.exponential(size=5000), np.logspace(-1, 1, 30)
    T0, n0 = ca_cfar_statistic(p, 8, 2)
    for xp in _backends():
        assert np.array_equal(_to_np(_dilate(xp.asarray(m), xp)), binary_dilation(m, structure=np.ones((1, 3, 5))))
        T1, n1 = ca_cfar_statistic(xp.asarray(p), 8, 2, xp)
        np.testing.assert_allclose(_to_np(T1), T0, rtol=1e-12)
        assert np.array_equal(n0, n1)
        np.testing.assert_allclose(_exceed(xp.asarray(v), t, xp), _exceed(v, t), atol=0)


def test_run_key_includes_fake_car_strength():
    import importlib.util

    spec = importlib.util.spec_from_file_location("car_stap_lab", CFG.parents[1] / "scripts" / "car_stap_lab.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    assert lab.run_key("clean", 30.0, 128, "clean", -22.0) == "clean_cnr30_snr-22_nt128_clean"
    assert lab.run_key("clean", 30.0, 128, "clean", -19.0) != lab.run_key("clean", 30.0, 128, "clean", -25.0)


def test_exceed_equals_the_loop():
    v = np.random.default_rng(0).exponential(size=4000)
    t = np.logspace(-1, 1, 40)
    assert np.array_equal(_exceed(v, t), np.array([(v > x).mean() for x in t]))


def _scene():
    cc = load_capture_config(CFG)
    model = capture_model(cc)
    D = model.num_channels * model.num_loops
    look = direction_from_angles(0.0)
    nu = model.doppler_grid(64)
    S = model.steering(look, nu)
    rng = np.random.default_rng(7)
    F, R = 6, 90
    cn = lambda: (rng.standard_normal((F, R, D)) + 1j * rng.standard_normal((F, R, D))) / math.sqrt(2)  # noqa: E731
    noise, clutter = cn(), 5 * cn()
    tb = np.arange(20, 70)
    cells = [(10, 5), (30, 40)]
    targets = np.zeros_like(noise)
    for ib, jd in cells:
        targets[:, tb[ib]] = 3 * S[:, jd]
    snaps = {"noise": noise, "clutter": clutter, "targets": targets, "total": noise + clutter + targets}
    methods = {"nonadaptive": build_method("nonadaptive", model, cc.stap),
               "mvdr": build_method("mvdr", model, cc.stap, noise_level=1.0)}
    return cc, model, D, look, nu, snaps, methods, tb, cells, np.ones(R, bool)


def test_chunk_merge_equals_one_evaluation_over_all_frames():
    cc, model, D, look, nu, snaps, methods, tb, cells, valid = _scene()
    kw = dict(num_training=32, num_guard=2, training_frames=3, truth_cells=cells, log=lambda *x: None)
    full = evaluate(snaps, model, methods, look, nu, list(range(6)), tb, valid, **kw)
    acc = EvalAccumulator(D, 16)
    for part in ([0, 1, 2], [3, 4, 5]):
        acc.add(evaluate(snaps, model, methods, look, nu, part, tb, valid, **kw), len(part),
                {m: cells for m in methods})
    merged = EvalAccumulator(D, 16, state=acc.state()).result()  # also through the saved state
    assert merged["frames"] == 6
    assert merged["cnr_per_element_db"] == pytest.approx(full["cnr_per_element_db"], abs=1e-9)
    for m in methods:
        a, b = merged["methods"][m], full["methods"][m]
        np.testing.assert_allclose(a["sinr_loss_db"], b["sinr_loss_db"], atol=1e-9)
        assert a["mdv_mps"] == b["mdv_mps"]
        np.testing.assert_allclose(a["per_target_output_sinr_db"], b["per_target_output_sinr_db"], atol=1e-9)
        np.testing.assert_allclose(a["cfar_roc"]["pd"], b["cfar_roc"]["pd"], atol=1e-12)
        np.testing.assert_allclose(a["cfar_roc"]["pfa"], b["cfar_roc"]["pfa"], atol=1e-12)
        for pf in ("0.001", "0.01"):
            for k in ("pd", "pfa_empirical", "ghost_rate"):
                assert a["cfar"][pf][k] == pytest.approx(b["cfar"][pf][k], abs=1e-12)
            assert a["cfar"][pf]["real_object_detections"] == b["cfar"][pf]["real_object_detections"]
        assert a["cfar"]["empty_cells"] == b["cfar"]["empty_cells"]


def test_corrupt_neighbour_is_left_out_of_training_only():
    cc, model, D, look, nu, snaps, methods, tb, cells, valid = _scene()
    kw = dict(num_training=32, num_guard=2, training_frames=3, log=lambda *x: None)
    mv = {"mvdr": methods["mvdr"]}
    # frame 0 with frame 1 corrupt trains on frame 0 alone == evaluating a one-frame recording
    a = evaluate(snaps, model, mv, look, nu, [0], tb, valid, exclude_frames=[1], **kw)
    b = evaluate({k: v[:1] for k, v in snaps.items()}, model, mv, look, nu, [0], tb, valid, **kw)
    np.testing.assert_allclose(a["methods"]["mvdr"]["sinr_loss_db"], b["methods"]["mvdr"]["sinr_loss_db"], atol=1e-9)
    c = evaluate(snaps, model, mv, look, nu, [0], tb, valid, **kw)  # without the exclusion it differs
    assert not np.allclose(a["methods"]["mvdr"]["sinr_loss_db"], c["methods"]["mvdr"]["sinr_loss_db"], atol=1e-3)
