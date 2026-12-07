"""Survey of the REAL recordings: what is actually in them, measured from the data alone (no injection,
no STAP), so the simulated clutter and cars can be built to match.

Every quantity is measured after the range FFT and a Hann Doppler filter over the chirps, per receive
channel ("per element"), relative to the measured noise power sigma2 of one (range bin, Doppler bin,
channel) cell -- i.e. on the same numbers STAP works on.

* noise sigma2: median/ln2 of |Y|^2 over cells away from the stationary band and from 0 m/s
* stationary clutter = EVERYTHING that stands still in the world (road, rails, poles, signs, bridges):
  from a radar moving at v_ego it arrives at radial speed v_r = -v_ego cos(theta) (the "stationary
  band" of Doppler bins). Per range bin CNR = (1/L) sum_band (|Y|^2 - sigma2) / sigma2 = stationary
  power per chirp sample per element over noise (Parseval for the normalised Hann DFT)
* stationary image: each band Doppler bin holds the two angles +-theta with that speed; the receive
  channels split left/right by least squares -> power vs (range, angle)
* spikiness E[tau^2] of the stationary power (1 = smooth Gaussian clutter; K-distribution nu: 1 + 1/nu),
  from intensity moments with the noise removed: E[P^2] = 2 E[(tau c + s)^2] per complex-Gaussian cell
* strong stationary objects: band cells >= 15 dB above noise AND >= 10 dB above the typical stationary
  power at that angle in that frame (a mover inside the band cannot be told apart without STAP)
* movers: cells OUTSIDE the stationary band (where they are visible without STAP) >= 15 dB above noise
  after angle beamforming: strength vs range, range extent, radial speed, angle, frame-to-frame flicker
* windshield / near range: 0 m/s power below 1.5 m, its leakage into 8-40 m, ADC clipping
* calibration: how well strong single-source returns match the ideal array ("focus" = fraction of the
  energy captured by the best steering vector; 1 = perfect) with the YAML calibration, none, and one
  estimated in the car (estimated on even frames, scored on odd frames, so it is not scored on its
  own fitting data). A linear phase slope across the channels only shifts every angle (mount yaw) and
  cannot be told apart from where objects are, so it is removed from the estimate and does not affect
  the focus score.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import median_filter

from .angle_processing import direction_from_angles
from .stap_lab import capture_model

STAT_ANGLE_MAX_DEG = 80.0  # stationary returns considered out to this angle
ANGLE_BIN_DEG = 5.0  # stationary image angle bins
SPLIT_MIN_DEG = 10.0  # below this, +-theta cannot be split by 4 channels: one direction (0 deg) is fitted
MOVER_GRID = np.arange(-60.0, 60.01, 2.0)
FOCUS_GRID = np.arange(-80.0, 80.01, 0.5)
DET_SNR_DB = 15.0  # detection: this far above the noise of the cell
DISC_CONTRAST_DB = 10.0  # strong stationary object: this far above the typical stationary power
STRONG_SNR_DB = 20.0  # cells used for the calibration check
TEXTURE_GROUP = 16  # range bins pooled per spikiness estimate
LOCAL_BINS = 21  # "typical" stationary power = running median over this many range bins (~12 m)
MAX_STRONG_PER_CHUNK = 3000
LN2 = math.log(2.0)
SURVEY_VERSION = 2  # 2: added the speed-free "all echoes" measurement on every non-corrupt frame
# noise from the lowest 10% of cell powers. Exact on noise alone; when echoes spread into almost every
# cell it reads high, so the all-echo level reads LOW by <= ~1 dB at echo-to-noise <= 4 dB, 1.6 dB at 13 dB
Q_NOISE = 0.10
OCC_DB = (6.0, 10.0)  # occupancy thresholds over the noise of one beam cell


def db(x):
    return 10.0 * np.log10(np.maximum(np.asarray(x, float), 1e-12))


class Survey:
    """Accumulate the survey over chunks of one recording, then ``summary()``."""

    def __init__(self, cc, range_m, model=None):
        self.cc = cc
        self.m = model or capture_model(cc)
        self.C, self.L = int(self.m.num_channels), int(self.m.num_loops)
        T = float(self.m.slow_time_interval)
        self.nu = self.m.doppler_grid(self.L)  # the DFT grid of the chirps
        self.v = np.asarray(self.m.velocity_of(self.nu), float)  # radial speed of each Doppler bin
        self.vmax = float(self.m.velocity_of(1.0 / (2.0 * T)))
        self.dv = 2.0 * self.vmax / self.L
        t = np.arange(self.L)[:, None] * T + np.asarray(self.m.time_offsets, float)[None, :]  # (L, C)
        w = np.hanning(self.L)
        self.Wd = w[None, :, None] * np.exp(-2j * np.pi * self.nu[:, None, None] * t[None]) / np.sqrt(np.sum(w**2))
        self.r_m = np.asarray(range_m, float)
        p = cc.processing
        self.vr = (self.r_m >= p.range_min_m) & (self.r_m <= p.range_max_m)
        self.zero = np.abs(self.v) <= 1.01 * self.dv  # 0 m/s and its neighbours: cars pacing us
        self.j0 = int(np.argmin(np.abs(self.v)))
        self.A_mov = self.steer(MOVER_GRID)
        self.A_foc = self.steer(FOCUS_GRID)
        self.ang_edges = np.arange(-STAT_ANGLE_MAX_DEG, STAT_ANGLE_MAX_DEG + 1e-9, ANGLE_BIN_DEG)
        R, NA = self.r_m.size, self.ang_edges.size - 1
        self.lim = float(1 << (cc.adc_format.adc_bits - 1))
        self.acc = {"frames_used": 0, "cnr": [], "noise": [], "image": np.zeros((R, NA)), "tex_num": 0.0,
                    "tex_den": 0.0, "disc": [], "mov": [], "near": [], "leak": [], "strong": [],
                    "clip": 0, "samples": 0, "absmax": 0.0, "speed": [], "disc_cells": 0,
                    "all_frames": 0, "all_noise": [], "all_enr": [], "occ": np.zeros((len(OCC_DB), R)),
                    "occ_cells": np.zeros(R)}
        # 4 orthogonal (DFT) beams of the 4-element array: their noise powers are independent exponentials
        u = (2 * np.arange(self.C) + 1) / self.C - 1.0
        self.A_occ = self.steer(np.degrees(np.arcsin(u)))

    # ---- helpers ------------------------------------------------------------------------------------
    def steer(self, deg) -> np.ndarray:
        """(C, G) spatial steering vectors (|a_c| = 1) for angles in degrees."""
        u = np.atleast_2d(direction_from_angles(np.asarray(deg, float)))
        return np.exp(-2j * np.pi * (self.m.positions @ u.T) / self.m.wavelength)

    def doppler(self, X) -> np.ndarray:
        """(F, R, D) snapshots, x[l*C + c] -> (F, R, J, C) per-channel Doppler bins."""
        F, R, _ = X.shape
        return np.einsum("jlc,frlc->frjc", self.Wd, X.reshape(F, R, self.L, self.C), optimize=True)

    def band(self, v_ego: float) -> np.ndarray:
        """(J,) bool: Doppler bins holding stationary returns at ego speed v_ego (aliasing included),
        widened by one bin for the Hann main lobe."""
        lo, hi = -v_ego, -v_ego * math.cos(math.radians(STAT_ANGLE_MAX_DEG))
        b = np.zeros(self.L, bool)
        for n in (-1, 0, 1):
            vj = self.v + 2.0 * self.vmax * n
            b |= (vj + self.dv / 2 >= lo) & (vj - self.dv / 2 <= hi)
        # the 0 m/s bin stays with the movers: stationary returns only reach 0 m/s from ~90 deg (outside the
        # field of view), while cars pacing us sit exactly there
        return (b | np.roll(b, 1) | np.roll(b, -1)) & ~(np.abs(self.v) < self.dv / 2)

    def band_angle(self, j: int, v_ego: float) -> float:
        """|theta| (deg) of the stationary returns in Doppler bin j."""
        lo, hi = -v_ego, -v_ego * math.cos(math.radians(STAT_ANGLE_MAX_DEG))
        best, dist = None, None
        for n in (-1, 0, 1):
            vu = self.v[j] + 2.0 * self.vmax * n
            d = max(lo - vu, vu - hi, 0.0)
            if dist is None or d < dist:
                best, dist = min(max(vu, lo), hi), d
        return float(np.degrees(np.arccos(np.clip(-best / v_ego, -1.0, 1.0))))

    # ---- per chunk ----------------------------------------------------------------------------------
    def add_raw(self, cube):
        """ADC clipping check on the decoded counts (frames, chirps, rx, samples)."""
        re, im = np.abs(np.real(cube)), np.abs(np.imag(cube))
        self.acc["clip"] += int(np.sum((re >= self.lim - 1) | (im >= self.lim - 1)))
        self.acc["samples"] += int(re.size)
        self.acc["absmax"] = max(self.acc["absmax"], float(max(re.max(), im.max())))

    def add_all(self, X, frames):
        """EVERY non-corrupt frame, no ego speed needed: all echoes together (stationary objects, road,
        rails, cars, windshield leakage) versus noise.

        * noise sigma2: lowest-10% quantile of |Y|^2 over all (range, Doppler, channel) cells / -ln(0.9)
        * echo-to-noise per range bin: (1/L) sum_j (mean_c |Y|^2 - sigma2) / sigma2 (Parseval, as the CNR)
        * occupancy: fraction of (range, Doppler, beam) cells whose beam power is >= 6 / 10 dB over the
          beam noise; noise alone gives exp(-10^(t/10)): 1.83% / 0.0045%
        """
        if len(frames) == 0:
            return
        Y = self.doppler(np.asarray(X))
        a, vr, C, L = self.acc, self.vr, self.C, self.L
        thr = np.array([10 ** (t / 10) for t in OCC_DB])
        for i in range(len(frames)):
            P = np.abs(Y[i]) ** 2  # (R, J, C)
            s2 = float(np.quantile(P[vr], Q_NOISE) / -math.log(1.0 - Q_NOISE))
            if not s2 > 0:
                continue
            a["all_frames"] += 1
            a["all_noise"].append(s2)
            a["all_enr"].append(((P.mean(axis=2) - s2).sum(axis=1) / L / s2).astype(np.float32))
            B = np.abs(Y[i] @ self.A_occ.conj()) ** 2 / C**2 / (s2 / C)  # (R, J, beams), noise mean 1
            a["occ"] += (B[None] >= thr[:, None, None, None]).sum(axis=(2, 3))
            a["occ_cells"] += B.shape[1] * B.shape[2]

    def summary_all(self) -> dict:
        a, vr = self.acc, self.vr
        n = a["all_frames"]
        if n == 0:
            return {"frames_used": 0}
        enr = np.stack(a["all_enr"])
        per_frame = enr[:, vr].mean(axis=1)
        prof, occ_r = {}, {}
        for r0 in range(int(self.cc.processing.range_min_m // 10 * 10), int(self.cc.processing.range_max_m) + 1, 10):
            m = vr & (self.r_m >= r0) & (self.r_m < r0 + 10)
            if m.any():
                prof[f"{r0}-{r0 + 10} m"] = float(db(np.median(enr[:, m].mean(axis=1))))
                occ_r[f"{r0}-{r0 + 10} m"] = float(100 * a["occ"][-1, m].sum() / a["occ_cells"][m].sum())
        cells = a["occ_cells"][vr].sum()
        return {"frames_used": int(n), "noise_db": float(db(np.median(a["all_noise"]))),
                "enr_db_median": float(db(np.median(per_frame))),
                "enr_db_p10_p90": [float(db(np.percentile(per_frame, 10))), float(db(np.percentile(per_frame, 90)))],
                "enr_db_by_range": prof,
                "occupancy_pct": {f">= {t:.0f} dB": float(100 * a["occ"][k, vr].sum() / cells) for k, t in enumerate(OCC_DB)},
                "occupancy_chance_pct": {f">= {t:.0f} dB": float(100 * math.exp(-(10 ** (t / 10)))) for t in OCC_DB},
                "occupancy_10db_pct_by_range": occ_r}

    def add(self, X, frames, speeds):
        """X (F, R, D) uncalibrated snapshots of usable frames; frames: their indices; speeds: ego m/s."""
        if len(frames) == 0:
            return
        Y = self.doppler(np.asarray(X))
        a, vr, C, L = self.acc, self.vr, self.C, self.L
        R = self.r_m.size
        strong_quota = MAX_STRONG_PER_CHUNK
        for i, (fr, v_ego) in enumerate(zip(frames, speeds)):
            Yf = Y[i]  # (R, J, C)
            P = np.abs(Yf) ** 2
            band = self.band(float(v_ego))
            noise_bins = ~band & ~self.zero
            if not noise_bins.any():
                continue
            s2 = float(np.median(P[vr][:, noise_bins, :]) / LN2)
            if not s2 > 0:
                continue
            a["frames_used"] += 1
            a["noise"].append(s2)
            a["speed"].append(float(v_ego))
            # stationary clutter power per element (Parseval), per range bin
            cnr = (P[:, band, :].mean(axis=2) - s2).sum(axis=1) / L / s2
            a["cnr"].append(cnr.astype(np.float32))
            # spikiness: intensity moments per (group of range bins, band Doppler bin)
            idx = np.flatnonzero(vr)
            ng = idx.size // TEXTURE_GROUP
            if ng:
                Pg = P[idx[:ng * TEXTURE_GROUP]][:, band, :]  # (ng*G, Jb, C)
                Pg = Pg.reshape(ng, TEXTURE_GROUP, Pg.shape[1], C).transpose(0, 2, 1, 3).reshape(ng, Pg.shape[1], -1)
                m1, m2 = Pg.mean(axis=2), (Pg**2).mean(axis=2)
                c = m1 - s2
                ok = c > 0.5 * s2
                a["tex_num"] += float(np.sum((m2 / 2 - 2 * c * s2 - s2**2)[ok]))
                a["tex_den"] += float(np.sum((c**2)[ok]))
            # stationary image + strong stationary objects. Side 0 = +theta (or 0 deg), side 1 = -theta.
            PW = np.zeros((R, L, 2))
            SNR = np.zeros((R, L, 2))
            TYP = np.full((R, L, 2), np.inf)  # typical power around each range bin (local, not global)
            ANG = np.zeros((L, 2))
            for j in np.flatnonzero(band):
                th = self.band_angle(int(j), float(v_ego))
                angs = [0.0] if th < SPLIT_MIN_DEG else [th, -th]
                A = self.steer(angs)  # (C, K)
                Ainv = np.linalg.pinv(A)  # (K, C)
                nv = np.real(np.diag(np.linalg.inv(A.conj().T @ A)))  # noise variance of each coefficient / s2
                pw = np.abs(Yf[:, j, :] @ Ainv.T) ** 2  # (R, K)
                for k, ang in enumerate(angs):
                    ab = int(np.clip(np.searchsorted(self.ang_edges, ang, side="right") - 1, 0, self.ang_edges.size - 2))
                    a["image"][vr, ab] += (pw[vr, k] - s2 * nv[k]) / s2 / L
                    PW[:, j, k], SNR[:, j, k] = pw[:, k], pw[:, k] / (s2 * nv[k])
                    TYP[:, j, k] = median_filter(pw[:, k], size=LOCAL_BINS, mode="nearest")
                    ANG[j, k] = ang
                    a["disc_cells"] += int(vr.sum())
            # one detection per object: the local peak over range AND over neighbouring band Doppler bins
            hit = (vr[:, None, None] & (SNR >= 10 ** (DET_SNR_DB / 10))
                   & (PW >= TYP * 10 ** (DISC_CONTRAST_DB / 10)))
            # an object at +theta can leak into the -theta estimate of the same bin: keep the stronger side
            hit[:, :, 1] &= PW[:, :, 1] >= PW[:, :, 0]
            hit[:, :, 0] &= PW[:, :, 0] >= PW[:, :, 1]
            for dr, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                hit &= PW >= np.roll(np.roll(PW, dr, axis=0), dj, axis=1)
            for r, j, k in zip(*np.nonzero(hit)):
                a["disc"].append((int(fr), float(self.r_m[r]), float(ANG[j, k]), float(db(SNR[r, j, k])),
                                  float(db(PW[r, j, k] / max(TYP[r, j, k], 1e-30)))))
                single = bool(ANG[j, 0] == 0.0 or PW[r, j, 1 - k] < 0.1 * PW[r, j, k])
                if single and SNR[r, j, k] >= 10 ** (STRONG_SNR_DB / 10) and strong_quota > 0:
                    a["strong"].append((int(fr), Yf[r, j, :].astype(np.complex64)))
                    strong_quota -= 1
            # movers: outside the stationary band, beamformed over angle
            pk = np.zeros((R, L))
            gi = np.zeros((R, L), int)
            for j in np.flatnonzero(~band):
                Bm = np.abs(Yf[:, j, :] @ self.A_mov.conj()) ** 2 / C**2  # per-element power of a point source
                pk[:, j] = Bm.max(axis=1) / (s2 / C)
                gi[:, j] = Bm.argmax(axis=1)
            pk[~vr] = 0.0
            pk[np.abs(MOVER_GRID[gi]) >= MOVER_GRID.max() - 1e-9] = 0.0  # peak at the grid edge: wide-angle leakage
            loc = pk >= 10 ** (DET_SNR_DB / 10)
            for dr, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                loc &= pk >= np.roll(np.roll(pk, dr, axis=0), dj, axis=1)
            for r, j in zip(*np.nonzero(loc)):
                lo = hi = r
                while lo - 1 >= 0 and pk[lo - 1, j] >= pk[r, j] / 10 and r - lo < 40:
                    lo -= 1
                while hi + 1 < R and pk[hi + 1, j] >= pk[r, j] / 10 and hi - r < 40:
                    hi += 1
                a["mov"].append((int(fr), int(r), float(self.r_m[r]), int(j), float(self.v[j]),
                                 float(MOVER_GRID[gi[r, j]]), float(db(pk[r, j])), int(hi - lo + 1)))
                if pk[r, j] >= 10 ** (STRONG_SNR_DB / 10) and strong_quota > 0:
                    a["strong"].append((int(fr), Yf[r, j, :].astype(np.complex64)))
                    strong_quota -= 1
            # windshield: 0 m/s power near the radar and its leakage further out
            P0 = P[:, self.j0, :].mean(axis=1) / s2
            near = self.r_m < 1.5
            a["near"].append(float(P0[near].max()) if near.any() else float("nan"))
            a["leak"].append(P0[(self.r_m >= 8.0) & (self.r_m <= 40.0)].astype(np.float32))

    # ---- calibration ----------------------------------------------------------------------------------
    def focus(self, Y) -> tuple[np.ndarray, np.ndarray]:
        """Fraction of each cell's energy in its best steering vector, and that vector's index."""
        f = np.abs(Y @ self.A_foc.conj()) ** 2 / (self.C * np.sum(np.abs(Y) ** 2, axis=1, keepdims=True))
        return f.max(axis=1), f.argmax(axis=1)

    def estimate_cal(self, Y, iters: int = 15) -> np.ndarray:
        """Per-channel correction e (data * e) that makes strong single-source cells look like ideal
        steering vectors; e[0] = 1 and no linear phase slope (see module docstring)."""
        Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)  # every cell counts equally
        e = np.ones(self.C, complex)
        k = np.arange(self.C)
        for _ in range(iters):
            Yc = Y * e
            _, g = self.focus(Yc)
            av = self.A_foc[:, g].T  # (N, C)
            gain = np.sum(av.conj() * Yc, axis=1) / self.C
            e = np.sum(np.conj(Y) * gain[:, None] * av, axis=0) / np.sum(np.abs(Y) ** 2, axis=0)
            e = e / e[0]
            slope = np.polyfit(k, np.unwrap(np.angle(e)), 1)[0]
            e = e * np.exp(-1j * slope * k)
            e = e / e[0]
        return e

    def calibration(self) -> dict:
        st = self.acc["strong"]
        if len(st) < 20:
            return {"cells": len(st), "note": "too few strong single-source returns to judge the calibration"}
        fr = np.array([s[0] for s in st])
        Y = np.stack([s[1] for s in st]).astype(complex)
        fit, test = Y[fr % 2 == 0], Y[fr % 2 == 1]
        if len(fit) < 10 or len(test) < 10:
            fit = test = Y
        room = np.array([complex(a_, b_) for a_, b_ in self.cc.rx_calibration]) if self.cc.rx_calibration else None
        incar = self.estimate_cal(fit)
        opts = {"none": np.ones(self.C, complex), "yaml": room, "in_car": incar}
        out = {"cells": int(len(Y)), "fit_cells": int(len(fit)), "test_cells": int(len(test)), "focus": {}}
        for name, e in opts.items():
            if e is not None:
                f, _ = self.focus(test * e)
                out["focus"][name] = {"mean": float(np.mean(f)), "median": float(np.median(f))}

        def describe(e):
            k = np.arange(self.C)
            e = e / e[0]
            slope = np.polyfit(k, np.unwrap(np.angle(e)), 1)[0]
            e = e * np.exp(-1j * slope * k)
            e = e / e[0]
            return {"gain": np.round(np.abs(e), 3).tolist(), "phase_deg": np.round(np.degrees(np.angle(e)), 1).tolist()}

        out["in_car_estimate"] = {**describe(incar), "as_yaml": [[round(float(z.real), 6), round(float(z.imag), 6)]
                                                                 for z in incar]}
        if room is not None:
            out["yaml_calibration"] = describe(room)
        best = max(out["focus"], key=lambda n: out["focus"][n]["mean"])
        out["best"] = best
        return out

    # ---- summary ------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        a = self.acc
        n = a["frames_used"]
        out = {"survey_version": SURVEY_VERSION, "all_echoes": self.summary_all(), "frames_used": n}
        if a["samples"]:
            out["adc"] = {"clipped_fraction": a["clip"] / a["samples"], "max_abs_code": a["absmax"],
                          "full_scale": self.lim}
        if n == 0:
            return out
        vr = self.vr
        cnr = np.stack(a["cnr"])  # (n, R)
        out["ego_speed_mps"] = {"median": float(np.median(a["speed"])), "min": float(np.min(a["speed"])),
                                "max": float(np.max(a["speed"]))}
        out["noise_db"] = float(db(np.median(a["noise"])))
        per_frame = cnr[:, vr].mean(axis=1)
        prof = {}
        for r0 in range(int(self.cc.processing.range_min_m // 10 * 10), int(self.cc.processing.range_max_m) + 1, 10):
            m = vr & (self.r_m >= r0) & (self.r_m < r0 + 10)
            if m.any():
                prof[f"{r0}-{r0 + 10} m"] = float(db(np.median(cnr[:, m].mean(axis=1))))
        img = a["image"] / n
        mids = (self.ang_edges[:-1] + self.ang_edges[1:]) / 2
        out["stationary"] = {
            "cnr_db_median": float(db(np.median(per_frame))),
            "cnr_db_p10_p90": [float(db(np.percentile(per_frame, 10))), float(db(np.percentile(per_frame, 90)))],
            "cnr_db_by_range": prof,
            "power_by_angle_db": {f"{m_:+.0f}": float(db(img[vr, i].mean())) for i, m_ in enumerate(mids)},
            "spikiness_E_tau2": (a["tex_num"] / a["tex_den"]) if a["tex_den"] > 0 else None,
        }
        et = out["stationary"]["spikiness_E_tau2"]
        out["stationary"]["spikiness_equivalent_nu"] = (1.0 / (et - 1.0)) if et and et > 1.0 else None
        depth = float(self.r_m[vr].max() - self.r_m[vr].min())
        d = np.array(a["disc"]) if a["disc"] else np.zeros((0, 5))
        # reference: smooth (Gaussian) clutter alone exceeds 10x its local median in a fraction 2^-10 of
        # cells (the local-peak rule removes some). Lumpy/spiky clutter exceeds it too, so a count well
        # above it means discrete objects OR very spiky clutter, not necessarily objects.
        chance = a["disc_cells"] / n * math.exp(-(10 ** (DISC_CONTRAST_DB / 10)) * LN2)
        disc = {"per_frame": float(len(d) / n), "smooth_clutter_reference_per_frame": float(chance),
                "per_100m_depth": float(len(d) / n / depth * 100.0)}
        if len(d):
            y, x = d[:, 1] * np.sin(np.radians(d[:, 2])), d[:, 1] * np.cos(np.radians(d[:, 2]))
            disc["snr_db_p10_p50_p90"] = np.percentile(d[:, 3], [10, 50, 90]).round(1).tolist()
            disc["contrast_db_p50"] = float(np.median(d[:, 4]))
            side = d[:, 2] != 0
            if side.any():
                h, e_ = np.histogram(y[side], bins=np.arange(-30.5, 31.0, 1.0))
                top = np.argsort(h)[::-1][:4]
                disc["lateral_offset_m_top"] = [{"offset_m": float((e_[t] + e_[t + 1]) / 2),
                                                 "share": float(h[t] / h.sum())} for t in top if h[t]]
                gaps = []
                for f_ in np.unique(d[side, 0]):
                    m = side & (d[:, 0] == f_)
                    for yo in np.unique(np.round(y[m])):
                        xs = np.sort(x[m][np.abs(y[m] - yo) <= 1.5])
                        g = np.diff(xs)
                        gaps += g[g >= 1.0].tolist()
                if gaps:
                    disc["along_track_spacing_m_p25_p50_p75"] = np.percentile(gaps, [25, 50, 75]).round(1).tolist()
        out["stationary_objects"] = disc
        mv = np.array(a["mov"]) if a["mov"] else np.zeros((0, 8))
        mov = {"per_frame": float(len(mv) / n)}
        if len(mv):
            mov["snr_db_p10_p50_p90"] = np.percentile(mv[:, 6], [10, 50, 90]).round(1).tolist()
            byr = {}
            for r0 in range(0, 120, 20):
                m = (mv[:, 2] >= r0) & (mv[:, 2] < r0 + 20)
                if m.sum() >= 5:
                    byr[f"{r0}-{r0 + 20} m"] = float(np.median(mv[m, 6]))
            mov["snr_db_by_range"] = byr
            ok = mv[:, 2] > 0
            if ok.sum() >= 10:
                mov["snr_vs_range_slope_db_per_decade"] = float(np.polyfit(np.log10(mv[ok, 2]), mv[ok, 6], 1)[0])
            dr = float(np.median(np.diff(self.r_m)))
            mov["range_extent_bins_p50_p90"] = np.percentile(mv[:, 7], [50, 90]).tolist()
            mov["range_extent_m_p50"] = float(np.median(mv[:, 7]) * dr)
            vals, cnt = np.unique(np.round(mv[:, 4], 2), return_counts=True)
            top = np.argsort(cnt)[::-1][:5]
            mov["radial_speed_mps_top"] = [{"v_mps": float(vals[t]), "share": float(cnt[t] / cnt.sum())} for t in top]
            mov["angle_deg_p10_p50_p90"] = np.percentile(mv[:, 5], [10, 50, 90]).tolist()
            mov.update(self._flicker(mv))
        out["movers_outside_stationary_band"] = mov
        leak = np.median(np.stack(a["leak"]), axis=0) if a["leak"] else np.zeros(0)
        lr = self.r_m[(self.r_m >= 8.0) & (self.r_m <= 40.0)]
        out["windshield"] = {"near_0mps_db_above_noise": float(db(np.nanmedian(a["near"]))),
                             "leak_0mps_db_above_noise_max": float(db(leak.max())) if leak.size else None,
                             "leak_at_m": float(lr[int(np.argmax(leak))]) if leak.size else None,
                             "leak_0mps_db_above_noise_mean": float(db(leak.mean())) if leak.size else None}
        out["calibration"] = self.calibration()
        return out

    def _flicker(self, mv) -> dict:
        """Link each mover to the nearest one in the next frame (Doppler +-1 bin, range +-3 bins)."""
        by = {}
        for i, row in enumerate(mv):
            by.setdefault(int(row[0]), []).append(i)
        jumps, nxt = [], {}
        for f_, ids in by.items():
            cand = by.get(f_ + 1, [])
            for i in ids:
                best, bd = None, None
                for k in cand:
                    dj = min(abs(mv[i, 3] - mv[k, 3]), self.L - abs(mv[i, 3] - mv[k, 3]))
                    dr = abs(mv[i, 1] - mv[k, 1])
                    if dj <= 1 and dr <= 3 and (bd is None or dr < bd):
                        best, bd = k, dr
                if best is not None:
                    jumps.append(mv[best, 6] - mv[i, 6])
                    nxt[i] = best
        lengths, seen = [], set(nxt.values())
        for i in range(len(mv)):
            if i in seen:
                continue
            n_, k = 1, i
            while k in nxt:
                k = nxt[k]
                n_ += 1
            lengths.append(n_)
        out = {"linked_fraction": float(len(nxt) / max(len(mv), 1))}
        if jumps:
            out["flicker_db_std"] = float(np.std(jumps))
        if lengths:
            out["track_frames_p50_p90"] = np.percentile(lengths, [50, 90]).tolist()
        return out

    def details(self) -> dict:
        """Arrays for the storage folder (image, CNR per frame, detections)."""
        a = self.acc
        return {"range_m": self.r_m, "angle_edges_deg": self.ang_edges,
                "stationary_image": a["image"] / max(a["frames_used"], 1),
                "cnr_per_frame": np.stack(a["cnr"]).astype(np.float16) if a["cnr"] else np.zeros((0, 0)),
                "stationary_objects": np.array(a["disc"]) if a["disc"] else np.zeros((0, 5)),
                "stationary_objects_columns": np.array(["frame", "range_m", "angle_deg", "snr_db", "contrast_db"]),
                "movers": np.array(a["mov"]) if a["mov"] else np.zeros((0, 8)),
                "movers_columns": np.array(["frame", "range_bin", "range_m", "doppler_bin", "radial_mps", "angle_deg",
                                            "snr_db", "extent_bins"])}
