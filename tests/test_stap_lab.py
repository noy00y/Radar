"""Injection (fast clutter synthesis) and the JDL reduced-dimension method."""

from pathlib import Path

import numpy as np

from radar_stap import simulator as sim
from radar_stap.angle_processing import direction_from_angles
from radar_stap.capture import load_capture_config
from radar_stap.inject import fast_synthesize, sim_config
from radar_stap.stap_lab import JointDomainLocalized, capture_model

CFG = Path(__file__).resolve().parents[1] / "configs" / "radar_capture_highway_overlook.yaml"


def test_fast_synthesis_matches_exact_simulator():
    cc = load_capture_config(CFG)
    cfg = sim_config(cc, [0, 0, 51.0], [15.0, 0, 0], 20.0)
    geom = sim.RadarGeometry.from_config(cfg)
    rng = np.random.default_rng(3)
    n = 40
    r = rng.uniform(60, 280, n)
    az = np.deg2rad(rng.uniform(-70, 70, n))
    rho = np.sqrt(r**2 - 51.0**2)
    pos = np.column_stack([rho * np.sin(az), rho * np.cos(az), np.zeros(n)])
    vel = 0.1 * rng.standard_normal((n, 3))
    scat = sim.ScattererSet("clutter", pos, vel, np.ones(n, complex), np.ones(n), [])
    c = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    exact = sim.synthesize(scat, cfg, geom, coefficients=c)
    fast = fast_synthesize(scat, cfg, geom, c)
    assert np.linalg.norm(fast - exact) / np.linalg.norm(exact) < 1e-2


def test_jdl_distortionless_and_optimal_in_white_noise():
    cc = load_capture_config(CFG)
    model = capture_model(cc)
    nu = model.doppler_grid(model.num_loops)
    rng = np.random.default_rng(0)
    D = model.dimension
    X = (rng.standard_normal((200, D)) + 1j * rng.standard_normal((200, D))) / np.sqrt(2)
    for ang in (0.0, 17.0):
        look = direction_from_angles(ang)
        S = model.steering(look, nu)
        W = JointDomainLocalized(model, look, noise_level=1.0, forward_backward=True).weights(X, S, nu).W
        assert np.allclose(np.einsum("dj,dj->j", W.conj(), S), 1.0, atol=1e-10)
        loss = 1.0 / (D * np.sum(np.abs(W) ** 2, axis=0))  # white-noise SINR loss
        assert 10 * np.log10(loss.mean()) > -0.2
