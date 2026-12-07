"""The fitted highway world loads, its barrier sits where it should, and results schemas agree."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radar_stap.highway_world import load_world, world_impairments
from radar_stap.inject import Impairments, _structures

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_world_loads_with_the_stress_dial_and_builds_impairments():
    w = load_world()
    assert w["stress_lab_cnr_db"][0] < 0 and w["stress_lab_cnr_db"][1:] == [20.0, 35.0, 50.0]
    imp = world_impairments(w, platform_speed_mps=30.0, platform_height_m=1.13, range_min_m=5.0, motion="forward")
    assert isinstance(imp.barriers, tuple) and imp.barriers and imp.range_profile_db
    assert imp.per_frame_geometry


def test_barrier_is_a_line_at_its_lateral_offset_and_poles_are_placed():
    imp = Impairments(range_max_m=125.0, barriers=((-7.0, 0.8, 20.0),), pole_spacing_m=50.0, pole_lateral_m=(9.5,))
    geom = SimpleNamespace(position=np.array([0.0, 0.0, 1.13]))
    pos, mult, kind = _structures(imp, geom, np.random.default_rng(0))
    bar = pos[kind == 1]
    assert np.allclose(bar[:, 0], -7.0) and np.allclose(bar[:, 2], 0.8)
    assert np.all(np.diff(np.sort(bar[:, 1])) > 0.2) and bar[:, 1].max() > 120
    assert np.allclose(mult[kind == 1], 100.0)
    poles = pos[kind == 2]
    assert len(poles) >= 2 and np.all(np.abs(poles[:, 0] - 9.5) <= 1.0)


def test_lab_highway_scenario_and_schema_constants():
    import car_stap_lab as LAB
    import summarize_results as SR

    assert SR.SCHEMA == LAB.RESULTS_SCHEMA
    a = SimpleNamespace(radar_height=1.13, tilt_up_deg=1.5, clutter_range_max=125.0, frame_period=0.02,
                        scatterers=1000, seed=1, texture_cell_deg=30.0, highway_world=None)
    imp = LAB.scenario_impairments("highway", 30.0, a)
    assert imp.platform_speed_mps == 30.0 and imp.barriers
