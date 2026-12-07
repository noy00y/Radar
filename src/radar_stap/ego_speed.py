"""Ego speed that keeps working above v_max (~29 m/s = ~104 km/h here) and with weak road echo.

Why frame_select.EgoSpeedEstimator fails on the dashboard captures: it scores each candidate speed by
the Doppler ridge alone, frame by frame; with road echo only ~1-3 dB above the floor, energy that is
NOT road (pacing cars and windshield leakage near 0 m/s, oncoming cars) wins, and it sticks at the
ends of its 0-35 m/s grid. This estimator combines three cues:

  1. Doppler: stationary returns at array angle theta sit at v_r = -v cos(theta) (wrapped).
  2. RANGE MIGRATION: the same returns come closer by v cos(theta) * lag * T over `lag_frames`
     frames. Range does not wrap, and pacing cars / leakage (range rate ~0) do not migrate. For each
     candidate v the range profile at v's ridge cell in frame f is correlated with frame f + lag's,
     shifted by the predicted migration.
  3. CONTINUITY: speed changes by at most max_step_mps per frame (default 0.25 m/s per 20 ms =
     12.5 m/s^2, harder than emergency braking): Viterbi over the whole recording.

Doppler cells with |v_r| < min_doppler_mps (pacing cars, leakage, DC) are ignored, so speeds below
~1.6 m/s are not measurable (reported unreliable). Speeds are searched over 1-45 m/s; the
Doppler wrap repeats every 2 v_max = 58 m/s. Weak or ambiguous echoes can still make speed
unidentifiable; the confidence flag is a heuristic, not a calibrated probability. This is offline
(non-causal) replay: future frames contribute to both migration and the continuity path.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import capture as cm
from .frame_select import EgoSpeedEstimator, _wrap, lost_chirp_frames

RELIABLE_CONTRAST = 1.0  # windowed combined score at the chosen speed vs its median over speeds (z units)


class EgoSpeed(EgoSpeedEstimator):
    def __init__(self, cc, range_min_m=8.0, range_max_m=100.0, angles_deg=np.arange(-20, 21, 5.0),
                 speeds_mps=np.arange(1.0, 45.01, 0.25), lag_frames=25, frame_period_s=0.02,
                 min_doppler_mps=1.5, migration_weight=1.0):
        super().__init__(cc, range_min_m, range_max_m, angles_deg, speeds_mps)
        self.lag, self.T, self.vmin_d, self.wm = int(lag_frames), float(frame_period_s), float(min_doppler_mps), migration_weight
        self.dr = None

    def maps(self, cube: np.ndarray) -> np.ndarray:
        """(frames, angles, doppler, range) power in dB, each range bin normalised by its median."""
        Y, rax = cm.range_fft(cm.cube_to_cpis(cube), self.radar, self.proc)
        rm = np.asarray(rax.range_m)
        keep = (rm >= self.rmin) & (rm <= self.rmax)
        self.dr = float(np.mean(np.diff(rm[keep])))
        out = None
        for f in range(Y.shape[0]):
            V = cm.to_virtual_cube(Y[f][..., keep], self.cc.tx_schedule) * self.cal[:, None, None]
            Z, dax = cm.doppler_fft(V, self.tc, self.lam, self.proc.doppler_window, self.proc.doppler_nfft)
            if self._vgrid is None:
                self._vgrid = np.asarray(dax.velocity_mps, float)
                self._idx = self._index_table(self._vgrid)
            P = 10 * np.log10(np.abs(np.einsum("am,mjr->ajr", self.A.conj(), Z)) ** 2 + 1e-30)
            P -= np.median(P, axis=(0, 1), keepdims=True)
            if out is None:
                out = np.empty((Y.shape[0],) + P.shape, np.float32)
            out[f] = P
        c = np.cos(np.deg2rad(self.angles))[None, :]
        self.valid = np.abs(_wrap(-self.speeds[:, None] * c, self.vmax)) >= self.vmin_d  # (S, A)
        self.shift = self.speeds[:, None] * c * self.lag * self.T / self.dr               # bins closer
        return out

    def doppler_score(self, P: np.ndarray) -> np.ndarray:
        Q = np.percentile(P, 75.0, axis=-1)  # (F, A, J): percentile over range suppresses single cars
        num = np.zeros((P.shape[0], self.speeds.size))
        for a in range(self.angles.size):
            num += Q[:, a, self._idx[:, a]] * self.valid[:, a]
        n = self.valid.sum(axis=1)
        return np.where(n > 0, num / np.maximum(n, 1), np.nan)

    def migration_score(self, P: np.ndarray) -> np.ndarray:
        """(F - lag, S): correlation of frame f's ridge-cell range profile with frame f + lag's,
        shifted by the migration that speed predicts."""
        F, R = P.shape[0] - self.lag, P.shape[-1]
        if F <= 0:
            return np.full((0, self.speeds.size), np.nan)
        i = np.arange(R)[None, :]
        num, wsum = np.zeros((F, self.speeds.size)), np.zeros(self.speeds.size)
        for a in range(self.angles.size):
            j = self._idx[:, a]
            X, Yl = P[:F, a][:, j, :], P[self.lag:, a][:, j, :]  # (F, S, R)
            pos = i - self.shift[:, a][:, None]                    # (S, R): where bin i's object is later
            i0 = np.floor(pos).astype(int)
            w = (pos - i0)[None]
            ok = ((i0 >= 0) & (i0 + 1 < R))[None]
            i0c = np.clip(i0, 0, R - 2)[None]
            Ys = (1 - w) * np.take_along_axis(Yl, np.broadcast_to(i0c, Yl.shape), -1) \
                + w * np.take_along_axis(Yl, np.broadcast_to(i0c + 1, Yl.shape), -1)
            cnt = np.maximum(ok.sum(-1), 1)
            xm = X - (X * ok).sum(-1, keepdims=True) / cnt[..., None]
            ym = Ys - (Ys * ok).sum(-1, keepdims=True) / cnt[..., None]
            xm, ym = xm * ok, ym * ok
            c = (xm * ym).sum(-1) / np.sqrt((xm**2).sum(-1) * (ym**2).sum(-1) + 1e-12)
            num += c * self.valid[:, a]
            wsum += self.valid[:, a]
        return np.where(wsum > 0, num / np.maximum(wsum, 1), np.nan)


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).copy()
    x[~np.isfinite(x).any(axis=1)] = 0.0
    m = np.nanmedian(x, axis=1, keepdims=True)
    s = np.nanstd(x, axis=1, keepdims=True)
    return np.nan_to_num((x - m) / np.where(s > 0, s, 1.0))


def viterbi(score: np.ndarray, max_step: int, penalty: float = 0.05) -> np.ndarray:
    """Path through (F, S) maximising sum of scores, moving at most max_step states per frame."""
    F, S = score.shape
    acc = score[0].copy()
    back = np.zeros((F, S), np.int32)
    for f in range(1, F):
        best, arg = np.full(S, -np.inf), np.zeros(S, np.int32)
        for d in range(-max_step, max_step + 1):
            src = np.roll(acc, d) - penalty * abs(d)
            if d > 0:
                src[:d] = -np.inf
            elif d < 0:
                src[d:] = -np.inf
            better = src > best
            best[better], arg[better] = src[better], (np.arange(S) - d)[better]
        acc, back[f] = best + score[f], arg
    path = np.empty(F, int)
    path[-1] = int(np.argmax(acc))
    for f in range(F - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    return path


def estimate(cube: np.ndarray, cc, lost=None, chunk_frames: int = 300, max_step_mps: float = 0.25,
             est: EgoSpeed | None = None, log=lambda *x: None) -> dict:
    """Per-frame ego speed for a whole recording (frames, chirps, rx, samples)."""
    est = est or EgoSpeed(cc)
    F = cube.shape[0]
    if F == 0:
        raise ValueError("speed estimation needs at least one frame")
    if est.lag < 1 or est.T <= 0 or chunk_frames < 1:
        raise ValueError("lag, frame period and chunk size must be positive")
    lost = np.zeros(F, bool) if lost is None else np.asarray(lost, bool)
    D = np.full((F, est.speeds.size), np.nan)
    M = np.full((F, est.speeds.size), np.nan)
    for c0 in range(0, F, chunk_frames):
        c1 = min(F, c0 + chunk_frames)
        P = est.maps(cube[c0:min(F, c1 + est.lag)])
        D[c0:c1] = est.doppler_score(P[:c1 - c0])
        m = est.migration_score(P)[:c1 - c0]
        M[c0:c0 + m.shape[0]] = m
        log(f"[ego_speed] frames {c0}-{c1} of {F}")
    bad = lost.copy()  # a corrupt frame (or its lag partner) carries no information
    bad_m = bad | np.r_[bad[est.lag:], np.ones(min(est.lag, F), bool)][:F]
    score = _z(D) * ~bad[:, None] + est.wm * _z(M) * ~bad_m[:, None]
    step = max(1, int(round(max_step_mps / float(np.mean(np.diff(est.speeds))))))
    path = viterbi(score, step)
    W = uniform_filter1d(score, 51, axis=0, mode="nearest")
    contrast = W[np.arange(F), path] - np.median(W, axis=1)
    # Require evidence in physical dB as well as a sharp relative winner: noise always has a
    # maximum after z-normalisation, and Viterbi alone can turn that into a plausible smooth path.
    raw = np.nan_to_num(D - np.nanmedian(D, axis=1, keepdims=True))
    raw = uniform_filter1d(raw * ~lost[:, None], 51, axis=0, mode="nearest")
    evidence = raw[np.arange(F), path]
    reliable = ((contrast >= RELIABLE_CONTRAST) & (evidence >= 0.5) & ~lost
                & (path > 0) & (path < est.speeds.size - 1))
    return {"speed_mps": est.speeds[path], "contrast": contrast, "reliable": reliable, "lost": lost,
            "vmax_mps": float(est.vmax), "evidence_db": evidence,
            "estimator": "doppler_migration_viterbi_v2", "offline": True}


def estimate_file(path, cc, log=print, **kw) -> dict:
    fmt = dataclasses.replace(cc.adc_format, num_frames=None)
    cube, _ = cm.load_capture_file(str(path), fmt, True, None)
    lost, _ = lost_chirp_frames(cube)
    r = estimate(cube, cc, lost, log=log, **kw)
    log(f"[ego_speed] {path}: {int(r['reliable'].sum())}/{cube.shape[0]} frames reliable, median "
        f"{np.median(r['speed_mps'][r['reliable']]) if r['reliable'].any() else float('nan'):.1f} m/s")
    return r
