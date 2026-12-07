"""Per-frame quality labels for real vehicle captures: what can be used for STAP, and how.

Rules (each is a property STAP actually depends on; nothing is dropped for being "uninteresting"):

  1. corrupt   -> EXCLUDED everywhere. A frame with a zero-filled (lost) chirp breaks the
                  space-time model: the 16-chirp snapshot no longer matches any Doppler steering
                  vector, so as a TEST frame it smears every target, and as TRAINING data it puts
                  a fake structure into the covariance of every range bin.
  2. stationary (ego speed < 2 m/s)        -> kept, labelled. Clutter collapses to 0 m/s: valid
                  data, but it is the static-radar case, not moving-platform STAP. Report apart.
  3. moving     (2 m/s <= speed <= v_max - 1 Doppler bin) -> the main set.
  4. near_wrap  (speed > v_max - 1 Doppler resolution cell = 29.1 - 3.6 = 25.5 m/s = 92 km/h
                  here) -> kept, labelled. Adaptive STAP nulls
                  aliased clutter just as well (it learns the covariance, wherever the ridge is),
                  but the mainbeam ridge folds over to +v, so speed-dependent metrics (MDV, which
                  velocities are "clear") must be reported apart.
  5. speed_unknown -> the road-clutter ridge is too weak to read the ego speed (windowed contrast
                  < MIN_CONTRAST_DB, or the estimate jumps vs its 2 s running median). Kept: the
                  data are valid; only speed-dependent uses (speed-stratified results, placing
                  targets relative to the REAL clutter) cannot use these frames. Checked first, so
                  a weak-clutter frame is never mislabelled stationary/near_wrap.
  6. window_ok (flag) -> the frame and its training neighbours (training_frames) are all not
                  corrupt. Test frames need window_ok, otherwise the covariance mixes in a bad frame.

What is NOT a rejection criterion, and why:
  * real cars in the scene (cars ahead at ~0 m/s relative, oncoming wrapped cars): real
    interference/targets are what STAP research on measured data is about; strong ones are
    handled by training censoring. They only matter as unknown "extra" detections.
  * speed changes / lane changes: the CPI is 0.54 ms (the car moves 1.5 cm); within a CPI the
    scene is frozen. Speed varies between frames, and the covariance is re-estimated every frame.
  * the windshield return: at < 1 m, outside the processed 8-115 m, and no clipping.

Ego speed (no GPS): forward-looking ground clutter at array angle theta sits at
v_r = -v_p cos(theta) (beyond ~10 m). For each candidate v_p the mean over angles of the
75th-percentile-over-range (normalised) power along that ridge is scored; a percentile over range
suppresses discrete movers (a car ahead fills a few range bins, the road fills many of them).
Doppler aliasing is modelled, so speeds above v_max are found as wrapped ridges.
The dashboard captures have WEAK road clutter (ridge only ~1-3 dB above the floor per frame), so
the scores are averaged over SMOOTH_FRAMES (0.5 s) before the argmax: speed cannot change by
more than ~2 m/s in 0.5 s. Validated on synthetic forward clutter: within 0.5 m/s for 0-31 m/s.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict

import numpy as np

from . import capture as cm
from .capture import capture_radar_config
from .config import ProcessingConfig, wavelength_for

STATIONARY_MPS = 2.0
LOST_CHIRP_ZERO_FRACTION = 0.02   # > 2 % exact zeros in one chirp (noise alone gives ~0.3 %); a lost
# DCA1000 packet zero-fills only PART of a chirp, so the threshold must stay low to catch it.
SMOOTH_FRAMES = 25                # 0.5 s at 50 Hz (a car cannot change speed by > ~2 m/s in 0.5 s)
RANGE_PERCENTILE = 75.0
MIN_CONTRAST_DB = 0.5             # windowed ridge score vs median over candidate speeds
UNRELIABLE_JUMP_MPS = 3.6         # windowed estimate differs from its 2 s running median by > 1 Doppler cell
CONSISTENCY_FRAMES = 101          # 2 s


def lost_chirp_frames(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frames, chirps, rx, samples) -> (lost flag per frame, max zero fraction over chirps)."""
    zc = np.mean(cube == 0, axis=(2, 3))
    return np.any(zc > LOST_CHIRP_ZERO_FRACTION, axis=1), zc.max(axis=1)


def _wrap(v, vmax):
    return (np.asarray(v) + vmax) % (2 * vmax) - vmax


class EgoSpeedEstimator:
    """Ego speed per frame from the forward-looking clutter ridge (see module docstring)."""

    def __init__(self, cc, range_min_m=10.0, range_max_m=100.0, angles_deg=np.arange(-45, 46, 5.0),
                 speeds_mps=np.arange(0.0, 35.01, 0.25)):
        self.cc = cc
        self.radar = capture_radar_config(cc)
        self.proc = ProcessingConfig(**asdict(cc.processing))
        self.lam = wavelength_for(self.radar)
        self.tc = self.radar.idle_time_s + self.radar.ramp_end_time_s
        self.vmax = self.lam / (4 * self.tc)
        self.rmin, self.rmax = range_min_m, range_max_m
        self.angles = np.asarray(angles_deg, float)
        self.speeds = np.asarray(speeds_mps, float)
        m = np.arange(len(cc.antenna.rx_positions))
        pos = np.asarray(cc.antenna.rx_positions, float)[:, 0]  # half-wavelength units along x
        self.A = np.exp(1j * np.pi * pos[None, :] * np.sin(np.deg2rad(self.angles))[:, None])  # (angles, M)
        cal = cc.rx_calibration
        self.cal = np.ones(m.size, complex) if cal is None else np.array([complex(a, b) for a, b in cal])
        self._vgrid = None

    def _index_table(self, vgrid):
        target = _wrap(-self.speeds[:, None] * np.cos(np.deg2rad(self.angles))[None, :], self.vmax)  # (S, A)
        d = np.abs(_wrap(target[..., None] - vgrid[None, None, :], self.vmax))
        return np.argmin(d, axis=-1)  # (S, A)

    def frame_maps(self, cube: np.ndarray):
        """Median-over-range normalised angle-Doppler maps (frames, angles, doppler) in dB."""
        Y, rax = cm.range_fft(cm.cube_to_cpis(cube), self.radar, self.proc)
        keep = (rax.range_m >= self.rmin) & (rax.range_m <= self.rmax)
        out = []
        for f in range(Y.shape[0]):
            V = cm.to_virtual_cube(Y[f][..., keep], self.cc.tx_schedule) * self.cal[:, None, None]
            Z, dax = cm.doppler_fft(V, self.tc, self.lam, self.proc.doppler_window, self.proc.doppler_nfft)
            if self._vgrid is None:
                self._vgrid = np.asarray(dax.velocity_mps, float)
                self._idx = self._index_table(self._vgrid)
            B = np.einsum("am,mjr->ajr", self.A.conj(), Z)          # (angles, doppler, range)
            P = 10 * np.log10(np.abs(B) ** 2 + 1e-30)
            P -= np.median(P, axis=(0, 1), keepdims=True)            # normalise each range bin
            out.append(np.percentile(P, RANGE_PERCENTILE, axis=2))    # percentile over range
        return np.stack(out)

    def estimate(self, cube: np.ndarray) -> dict:
        M = self.frame_maps(cube)                                    # (F, A, J)
        a = np.arange(self.angles.size)
        score = np.stack([M[:, a, self._idx[s]].mean(axis=1) for s in range(self.speeds.size)], axis=1)  # (F, S)
        best = np.argmax(score, axis=1)
        contrast = score[np.arange(score.shape[0]), best] - np.median(score, axis=1)
        return {"speed_mps": self.speeds[best], "contrast_db": contrast, "score": score}


def _running_median(x: np.ndarray, n: int) -> np.ndarray:
    h = n // 2
    xp = np.pad(x, h, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, n), axis=1)


def windowed_speed(score: np.ndarray, speeds: np.ndarray, lost: np.ndarray, n: int = SMOOTH_FRAMES):
    """Average (F, S) ridge scores over n frames (corrupt frames excluded) -> speed, contrast per frame."""
    sc = np.where(lost[:, None], 0.0, score)
    w = (~lost).astype(float)
    k = np.ones(n)
    # numpy's 'same' returns max(F, n), not F, for short clips. Centre-crop the FULL
    # convolution explicitly so even a one-frame recording keeps exactly one label.
    start = (n - 1) // 2
    conv = lambda x: np.convolve(x, k, mode="full")[start:start + len(w)]
    num = np.stack([conv(sc[:, j]) for j in range(sc.shape[1])], axis=1)
    den = np.maximum(conv(w), 1.0)[:, None]
    S = num / den
    best = np.argmax(S, axis=1)
    return speeds[best], S[np.arange(S.shape[0]), best] - np.median(S, axis=1)


def label_frames(lost: np.ndarray, speed_win: np.ndarray, contrast_win: np.ndarray, vmax: float,
                 doppler_bin_mps: float, training_frames: int = 3) -> dict:
    """Apply the rules of the module docstring to the windowed ego-speed estimate."""
    F = lost.size
    smooth = np.asarray(speed_win, float)
    unreliable = (contrast_win < MIN_CONTRAST_DB) | (
        np.abs(smooth - _running_median(smooth, CONSISTENCY_FRAMES)) > UNRELIABLE_JUMP_MPS)
    wrap_mps = vmax - doppler_bin_mps
    label = np.where(lost, "corrupt", np.where(unreliable, "speed_unknown",
                     np.where(smooth < STATIONARY_MPS, "stationary",
                              np.where(smooth > wrap_mps, "near_wrap", "moving"))))
    h = training_frames // 2
    window_ok = np.array([not lost[max(0, f - h):f - h + training_frames].any() and not lost[f] for f in range(F)])
    return {"label": label, "speed_smooth_mps": smooth, "speed_unreliable": unreliable, "window_ok": window_ok,
            "near_wrap_threshold_mps": float(wrap_mps)}


def scan_file(path, cc, chunk_frames: int = 500, log=print, speed_v2: bool = False, frame_period_s=0.02) -> dict:
    """Integrity + ego speed + labels for every frame of one capture file."""
    fmt = dataclasses.replace(cc.adc_format, num_frames=None)
    cube, rep = cm.load_capture_file(str(path), fmt, True, None)
    lost, zmax = lost_chirp_frames(cube)
    est = EgoSpeedEstimator(cc)
    sp, sc = [], []
    for f0 in range(0, cube.shape[0], chunk_frames):
        r = est.estimate(cube[f0:f0 + chunk_frames])
        sp.append(r["speed_mps"]); sc.append(r["score"])
    sp, sc = np.concatenate(sp), np.concatenate(sc)
    sw, co = windowed_speed(sc, est.speeds, lost)
    dbin = float(np.mean(np.diff(est._vgrid))) * (cc.processing.doppler_nfft / cc.adc_format.chirps_per_frame)
    lab = label_frames(lost, sw, co, est.vmax, dbin, cc.stap.training_frames)
    estimator_name = "ridge_v1"
    if speed_v2:
        from .ego_speed import EgoSpeed, estimate

        ee = EgoSpeed(cc, frame_period_s=frame_period_s)
        rr = estimate(cube, cc, lost, chunk_frames=min(chunk_frames, 300), est=ee, log=log)
        sp, sw, co = rr["speed_mps"], rr["speed_mps"], rr["contrast"]
        lab = label_frames(lost, sw, co, est.vmax, dbin, cc.stap.training_frames)
        lab["speed_unreliable"] |= ~rr["reliable"]
        lab["label"][lab["speed_unreliable"] & ~lost] = "speed_unknown"
        estimator_name = rr["estimator"]
    log(f"[frames] {path}: {cube.shape[0]} frames, corrupt {int(lost.sum())}")
    return {"file": str(path), "num_frames": int(cube.shape[0]), "decode_warnings": list(rep.warnings),
            "speed_estimator": estimator_name,
            "vmax_mps": float(est.vmax), "doppler_resolution_mps": dbin,
            "near_wrap_threshold_mps": lab["near_wrap_threshold_mps"],
            "lost_chirp": lost, "max_zero_fraction": zmax, "speed_raw_mps": sp, "contrast_win_db": co,
            "speed_smooth_mps": lab["speed_smooth_mps"], "speed_unreliable": lab["speed_unreliable"],
            "label": lab["label"], "window_ok": lab["window_ok"]}


def summarize(scan: dict) -> dict:
    lab, ok = scan["label"], scan["window_ok"]
    out = {k: int(np.sum(lab == k)) for k in ("moving", "near_wrap", "stationary", "speed_unknown", "corrupt")}
    out["usable_test_frames"] = int(np.sum(ok & (lab != "corrupt")))
    mv = lab == "moving"
    out["moving_speed_median_mps"] = float(np.median(scan["speed_smooth_mps"][mv])) if mv.any() else None
    return out


def to_json(scan: dict) -> dict:
    """JSON-serialisable manifest entry (per-frame arrays as lists)."""
    j = {}
    for k, v in scan.items():
        if isinstance(v, np.ndarray):
            j[k] = v.tolist() if v.dtype.kind != "f" else np.round(v, 3).tolist()
        else:
            j[k] = v
    j["summary"] = summarize(scan)
    return j
