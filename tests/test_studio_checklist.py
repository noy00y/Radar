"""The `studio:` section of each experiment config is the checklist typed into mmWave Studio.
The code ignores it, so these tests make sure it agrees with the values the code DOES use
(waveform, adc_format, tx_schedule) and with the Studio settings of the verified captures."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    "radar_capture_highway_overlook.yaml",
    "radar_capture_vehicle.yaml",
    "radar_capture_vehicle_highway.yaml",
]
SLOPE_STEP_MHZ_PER_US = 3.6e3 * 900 / 2**26  # AWR/IWR18xx profile slope LSB (~0.0483 MHz/us)


def _load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


@pytest.mark.parametrize("name", CONFIGS)
def test_studio_profile_matches_processing_waveform(name):
    d = _load(name)
    w, f, p = d["waveform"], d["adc_format"], d["studio"]["sensor_config"]["profile"]
    assert p["start_freq_ghz"] == pytest.approx(w["carrier_frequency_hz"] / 1e9)
    assert p["freq_slope_mhz_per_us"] == pytest.approx(w["chirp_slope_hz_per_s"] / 1e12)
    assert p["idle_time_us"] == pytest.approx(w["idle_time_s"] * 1e6)
    assert p["adc_start_time_us"] == pytest.approx(w["adc_start_time_s"] * 1e6)
    assert p["ramp_end_time_us"] == pytest.approx(w["ramp_end_time_s"] * 1e6)
    assert p["sample_rate_ksps"] == pytest.approx(w["adc_sample_rate_hz"] / 1e3)
    assert p["adc_samples"] == f["num_adc_samples"]
    # sampling must end before the ramp does
    assert p["adc_start_time_us"] + p["adc_samples"] / (p["sample_rate_ksps"] / 1e3) <= p["ramp_end_time_us"]
    # Studio's displayed bandwidth = slope x ramp end time
    assert p["bandwidth_mhz_shown"] == pytest.approx(p["freq_slope_mhz_per_us"] * p["ramp_end_time_us"], abs=0.01)
    # chirp stays inside the frequency limits
    lo, hi = d["studio"]["static_config"]["freq_limit_ghz"]
    assert lo <= p["start_freq_ghz"] and p["start_freq_ghz"] + p["bandwidth_mhz_shown"] / 1e3 <= hi


@pytest.mark.parametrize("name", CONFIGS)
def test_studio_slope_is_on_the_hardware_grid(name):
    p = _load(name)["studio"]["sensor_config"]["profile"]
    steps = p["freq_slope_mhz_per_us"] / SLOPE_STEP_MHZ_PER_US
    assert abs(steps - round(steps)) < 0.01


@pytest.mark.parametrize("name", CONFIGS)
def test_studio_frame_chirp_static_match_processing(name):
    d = _load(name)
    f, s = d["adc_format"], d["studio"]
    sc, ch, fr, p = s["static_config"], s["sensor_config"]["chirp"], s["sensor_config"]["frame"], s["sensor_config"]["profile"]
    assert fr["num_chirp_loops"] == f["chirps_per_frame"]
    assert fr["num_frames"] == f["num_frames"]
    assert fr["start_chirp_tx"] == fr["end_chirp_tx"] == 0
    # frame must fit in its period
    active_ms = fr["num_chirp_loops"] * (p["idle_time_us"] + p["ramp_end_time_us"]) / 1e3
    assert active_ms < fr["periodicity_ms"]
    # TX: chirp and static config enable exactly the TX in tx_schedule (TX1 must be unchecked)
    on = [i for i, e in enumerate(ch["tx_enable"]) if e]
    assert on == sorted(set(d["tx_schedule"]))
    assert sc["tx_enable"] == ch["tx_enable"]
    assert sum(sc["rx_enable"]) == f["num_rx"]
    # ADC config
    assert sc["adc_bits"] == f["adc_bits"] == 16
    assert sc["adc_format"] == "complex1x" and f["data_type"] == "complex"
    assert sc["iq_swap"] == f["iq_order"].lower() == "i_first"
    # values seen in the Studio screenshots of the verified setup (2026-11-10)
    assert sc["rf_ldo_bypass_enable"] is False and sc["pa_ldo_ip_disable"] is False
    dc = s["data_config"]
    assert (dc["data_path"], dc["packet0"], dc["lane_clock"], dc["data_rate_mbps"], dc["lane_format"]) == (
        "lvds", "adc_only", "ddr", 600, 0)
    assert dc["lanes_enabled"] == [1, 2] and s["capture_card"]["lvds_lanes"] == 2
    assert dc["msb_first"] is True and dc["crc"] is False
    assert (p["rx_gain_db"], p["hpf1_corner_khz"], p["hpf2_corner_khz"]) == (30, 175, 350)
    # channel correction is done in software (rx_calibration): Studio's must stay neutral
    irx = s["sensor_config"]["inter_rx_gain_phase"]
    assert all(v == 0 for v in irx["dig_gain_db"] + irx["dig_phase_shift_deg"])


@pytest.mark.parametrize("name", CONFIGS)
def test_config_with_new_studio_section_still_loads(name):
    from radar_stap.capture import load_capture_config

    cc = load_capture_config(ROOT / "configs" / name)
    assert cc.adc_format.num_adc_samples > 0
