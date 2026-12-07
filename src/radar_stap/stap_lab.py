"""STAP research harness on injected data: reduced-dimension JDL method + GMTI STAP metrics.

Because the interference is injected, every component is known separately in the snapshot domain:
  noise   = real recording after static removal (real receiver noise; also any real movers)
  clutter = injected moving-platform clutter
  targets = injected movers (known truth)
Weights are trained on the TOTAL data (as in practice), then applied to each component, giving:

  SINR loss L(nu)  = sigma_n^2 / (D * E|w^H x_int|^2)      (output SINR / noise-only optimum D*SNR)
  IF(nu)           = (sigma_c^2 + sigma_n^2) / E|w^H x_int|^2   (output SINR / input SINR, per element)
  CA(nu)           = sigma_c^2 / E|w^H x_clutter|^2           (clutter attenuation)
  SCV(nu)          = IF(nu) / SINR_required                   (sub-clutter visibility)
  MDV              = half-width of the clutter notch where L < -3 dB / -5 dB, measured on the
                     CIRCULAR Doppler axis (-v_max and +v_max are neighbours), i.e. how far from
                     the clutter speed a target must be before the SINR loss is under 3 / 5 dB
  ROC              = Pd vs Pfa of |w^H x_total|^2 / E|w^H x_int|^2 (injected target cells vs
                     target-free cells). CLAIRVOYANT: the normalisation uses the true
                     interference power, so it is a best case
  CA-CFAR          = realistic detector: per Doppler bin, threshold = alpha * mean |y|^2 of
                     num_ref range cells each side (guard cells excluded), alpha set for the
                     nominal Pfa in Gaussian interference; reports Pd and the EMPIRICAL Pfa.
                     MATCHED: the CFAR statistic |y|^2 / local mean is thresholded so that every
                     method has the SAME empirical Pfa on the target-free cells (fair comparison);
                     also the threshold raise this needs vs the textbook factor, and where the
                     false alarms of the nominal detector fall (inside the clutter notch or not).
                     Target-free cells exclude each injected target's range rows (its echo spans
                     +-2 Doppler resolution cells; detections elsewhere in those rows are GHOSTS,
                     reported as ghost_rate) and the REAL objects of the recording (strict CFAR on
                     the real-only output), which are true detections, not false alarms
  sample support   = mean L outside the notch vs number of training samples
  complexity       = measured weight time per test bin + the methods' MAC estimates
All distortionless filters (w^H s = 1), so the target term is the injected target power.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .adc_loader import cube_to_cpis
from .capture import capture_radar_config
from .config import ProcessingConfig, wavelength_for
from .covariance import InsufficientTrainingError
from .datacube import snapshots, to_virtual_cube, virtual_positions, virtual_time_offsets
from .range_processing import range_fft
from .stap import SpaceTimeModel, WeightResult, select_training_bins


# ---------------------------------------------------------------------------
# Data plumbing
# ---------------------------------------------------------------------------


def capture_model(cc) -> SpaceTimeModel:
    radar = capture_radar_config(cc)
    lam = wavelength_for(radar)
    scale = lam / 2 if cc.antenna.position_units == "half_wavelength" else 1.0
    rx = np.asarray(cc.antenna.rx_positions, float) * scale
    tx = np.asarray(cc.antenna.tx_positions, float) * scale
    tc = radar.idle_time_s + radar.ramp_end_time_s
    sched = cc.tx_schedule
    return SpaceTimeModel(virtual_positions(rx, tx, sched), virtual_time_offsets(sched, rx.shape[0], tc),
                          radar.num_chirps // len(sched), len(sched) * tc, lam)


def to_snapshots(cube: np.ndarray, cc, rx_calibration=None):
    """(frames, chirps, rx, samples) -> space-time snapshots (frames, range_bins, D) and range axis.
    Linear, so it can be applied to each component separately. Applies rx_calibration if given."""
    radar = capture_radar_config(cc)
    proc = ProcessingConfig(**asdict(cc.processing))
    Y, raxis = range_fft(cube_to_cpis(cube), radar, proc)
    cal = None if rx_calibration is None else np.array([complex(a, b) for a, b in rx_calibration])
    out = []
    for f in range(Y.shape[0]):
        V = to_virtual_cube(Y[f], cc.tx_schedule)
        if cal is not None:
            V = V * cal[:, None, None]
        out.append(snapshots(V))
    return np.stack(out), raxis


# ---------------------------------------------------------------------------
# Reduced-dimension method: joint domain localized (JDL) STAP
# ---------------------------------------------------------------------------


@dataclass
class JointDomainLocalized:
    """JDL: adapt on a local block of num_angle x num_doppler orthogonal beams around each
    (look angle, Doppler) hypothesis. Dimension num_angle*num_doppler (9) instead of D, so
    ~2x9 = 18 training samples suffice (RMB) instead of ~2D. Needs the Doppler grid to be the
    DFT grid of the slow-time samples (num_doppler_hypotheses == num_loops)."""

    model: SpaceTimeModel
    look_direction: np.ndarray
    num_angle: int = 3
    num_doppler: int = 3
    loading_value: float = 1.0
    noise_level: float | None = None
    forward_backward: bool = False
    name: str = "jdl"
    adaptive: bool = True

    def _basis(self, nu_grid):
        C, L, T = self.model.num_channels, self.model.num_loops, self.model.slow_time_interval
        if nu_grid.size != L or np.ptp(self.model.time_offsets) > 0:
            raise ValueError("jdl needs single-TX data and num_doppler_hypotheses == number of chirps")
        ka = np.arange(self.num_angle) - self.num_angle // 2
        kd = np.arange(self.num_doppler) - self.num_doppler // 2
        B = self.model.spatial(self.look_direction)[:, None] * np.exp(2j * np.pi * np.outer(np.arange(C), ka) / C)
        m = np.rint(nu_grid * L * T).astype(int) % L  # DFT index of each hypothesis
        return B, m, kd, L, T

    def _project(self, X, B, L):
        n = X.shape[0]
        Xs = X.reshape(n, L, -1) @ np.conj(B)  # (n, L, A): spatial beams around the look angle
        return np.fft.fft(Xs, axis=1)  # (n, L, A): Doppler DFT bins

    def weights(self, training, S, nu_grid) -> WeightResult:
        nu_grid = np.asarray(nu_grid, float)
        B, m, kd, L, T = self._basis(nu_grid)
        X = training
        if self.forward_backward:
            Lr, C = L, self.model.num_channels
            X = np.concatenate([X, np.conj(X.reshape(-1, Lr, C)[:, ::-1, ::-1].reshape(X.shape[0], -1))])
        P = self._project(X, B, L)
        n, D = X.shape[0], X.shape[1]
        r = self.num_angle * self.num_doppler
        if n < r:
            raise InsufficientTrainingError(f"jdl: {n} training samples < reduced dimension {r}")
        idx = (m[:, None] + kd[None, :]) % L  # (J, Dn)
        Z = P[:, idx, :].reshape(n, nu_grid.size, r)  # (n, J, r) doppler-major, angle fastest
        R = np.einsum("njp,njq->jpq", Z, np.conj(Z), optimize=True) / n  # (J, r, r)
        load = self.loading_value * (self.noise_level * D if self.noise_level is not None
                                     else float(np.median(np.linalg.eigvalsh(R)[:, 0])))
        R = R + load * np.eye(r)[None]
        c = (self.num_doppler // 2) * self.num_angle + self.num_angle // 2
        e = np.zeros(r); e[c] = 1.0
        wt = np.linalg.solve(R, np.broadcast_to(e, (nu_grid.size, r))[..., None])[..., 0]  # (J, r)
        wt = wt / (D * wt[:, c].real[:, None])  # distortionless: s~ = D e_c
        # full-dimension weights w_j = sum_i wt_i * t_i, t_{d,a}[l, c] = B[c, a] exp(j 2 pi (m_j + kd) l / L)
        l = np.arange(L)
        Tm = np.exp(2j * np.pi * np.outer(l, 1) * ((m[:, None] + kd[None, :]) % L)[:, None, :] / L)  # (J, L, Dn)
        W = np.einsum("jld,ca,jda->jlc", Tm, B, wt.reshape(-1, self.num_doppler, self.num_angle), optimize=True)
        W = W.reshape(nu_grid.size, D).T
        return WeightResult(W, {"reduced_dimension": r, "loading": load, "training_samples": n})

    def complexity(self, D, L, J) -> float:
        r = self.num_angle * self.num_doppler
        return float(L * D * self.num_angle + J * (L * r * r + r**3))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _db(x):
    return 10 * np.log10(np.maximum(np.asarray(x, float), 1e-300))


def ca_cfar_statistic(power, num_ref: int, num_guard: int, xp=np):
    """CA-CFAR along range (axis 1) of power (F, B, J): returns (power / mean of the reference
    cells, reference-cell count per range bin (B,), NumPy). Windows are truncated at the edges.
    xp: array module of ``power`` (cupy = on the GPU)."""
    F, B, J = power.shape
    cs = xp.concatenate([xp.zeros((F, 1, J), power.dtype), xp.cumsum(power, axis=1)], axis=1)
    b = np.arange(B)

    def wsum(a, c):
        a, c = np.clip(a, 0, B), np.clip(c, 0, B)
        return cs[:, xp.asarray(c)] - cs[:, xp.asarray(a)], c - a

    sl, nl = wsum(b - num_guard - num_ref, b - num_guard)
    sr, nr = wsum(b + num_guard + 1, b + num_guard + 1 + num_ref)
    n = np.maximum(nl + nr, 1)
    mean = (sl + sr) / xp.asarray(n, dtype=power.dtype)[None, :, None]
    return power / xp.maximum(mean, np.finfo(float).tiny), n


def _dilate(mask, xp=np, range_half: int = 1, doppler_half: int = 2):
    """Binary dilation of (F, B, J) by a (1, 2*range_half+1, 2*doppler_half+1) box, zero outside
    (== scipy.ndimage.binary_dilation with that structure); runs on the GPU with cupy."""
    F, B, J = mask.shape
    p = xp.zeros((F, B + 2 * range_half, J + 2 * doppler_half), bool)
    p[:, range_half:range_half + B, doppler_half:doppler_half + J] = mask
    out = xp.zeros_like(mask, dtype=bool)
    for i in range(2 * range_half + 1):
        for j in range(2 * doppler_half + 1):
            out |= p[:, i:i + B, j:j + J]
    return out


def cfar_alpha(n, pfa: float):
    """Textbook CA-CFAR factor on the local mean for n reference cells, Gaussian interference."""
    n = np.asarray(n, float)
    return n * (pfa ** (-1.0 / n) - 1.0)


def ca_cfar(power: np.ndarray, num_ref: int, num_guard: int, pfa: float) -> np.ndarray:
    """Cell-averaging CFAR along range (axis 1) of power (F, B, J); both sides, windows truncated
    at the edges (alpha uses the actual cell count). Returns detections (F, B, J)."""
    T, n = ca_cfar_statistic(power, num_ref, num_guard)
    return T > cfar_alpha(n, pfa)[None, :, None]


def _ca_cfar_direct(power, num_ref, num_guard, pfa):  # kept only as a cross-check in tests
    F, B, J = power.shape
    cs = np.concatenate([np.zeros((F, 1, J)), np.cumsum(power, axis=1)], axis=1)
    b = np.arange(B)

    def wsum(a, c):
        a, c = np.clip(a, 0, B), np.clip(c, 0, B)
        return cs[:, c] - cs[:, a], c - a

    sl, nl = wsum(b - num_guard - num_ref, b - num_guard)
    sr, nr = wsum(b + num_guard + 1, b + num_guard + 1 + num_ref)
    n = np.maximum(nl + nr, 1)
    alpha = n * (pfa ** (-1.0 / n) - 1.0)
    return power > (alpha / n)[None, :, None] * (sl + sr)


def _exceed(values, thresholds, xp=np) -> np.ndarray:
    """Fraction of values > each threshold (== [(v > t).mean() for t], one sort instead of a loop)."""
    v = xp.sort(xp.ravel(values))
    t = np.asarray(thresholds, float)
    if v.size == 0:
        return np.full(t.shape, np.nan)
    k = xp.searchsorted(v, xp.asarray(t, dtype=v.dtype), side="right")
    return (v.size - np.asarray(k.get() if hasattr(k, "get") else k)) / v.size


def circular_mdv(loss_db: np.ndarray, vel: np.ndarray, thr_db: float) -> tuple[float, bool]:
    """Half-width of the notch below thr_db on the circular Doppler axis; (value, all_blind)."""
    J = len(loss_db)
    dv = float(abs(vel[1] - vel[0]))
    ok = np.asarray(loss_db) >= thr_db
    if not ok.any():
        return J * dv / 2, True
    n = int(np.argmin(loss_db))
    if ok[n]:
        return 0.0, False
    lo = 1
    while not ok[(n - lo) % J]:
        lo += 1
    hi = 1
    while not ok[(n + hi) % J]:
        hi += 1
    return (lo + hi) / 2 * dv, False


def evaluate(snaps: dict, model, methods: dict, direction, nu_grid, test_frames, test_bins, valid,
             num_training=128, num_guard=3, training_frames=9, sinr_required_db=13.0, truth_cells=None, log=print,
             backend=None, precision="double", batch_bins=32, cfar_ref=16, cfar_guard=2, cfar_pfas=(1e-3, 1e-2),
             real_object_pfa=1e-4, exclude_frames=None, training_key="total", target_scales=None, frame_batch=8,
             training_keep=None):
    """snaps: dict of (frames, bins, D) arrays with keys total, noise, clutter, targets.
    backend: None = per-bin reference; an array module (numpy / cupy, see batched.resolve_backend)
    runs every adaptive method (mvdr / nscm / pc / efa / jdl) for ALL test frames at once
    (batched.run_adaptive_frames) and the scoring on the same module (GPU with cupy).
    exclude_frames: frame indices (corrupt) never used as training; a test frame next to one trains
    on its remaining neighbours.
    training_key: which snaps entry the filters learn from ("total"; or e.g. one without the targets).
    target_scales: score the SAME filters for several target amplitude scales (only valid when the
    training data does not contain the targets); returns {scale: result} instead of one result.
    training_keep: optional (frames, bins) bool; False = that snapshot is never used as training
    (training-data selection, see censor.py)."""
    from .batched import BATCHED_METHODS, run_adaptive_frames

    bad = {int(g) for g in (exclude_frames or ())}

    S = model.steering(direction, nu_grid)
    D, J = S.shape
    tb = np.asarray(test_bins)
    sig_n = float(np.mean(np.abs(snaps["noise"][test_frames][:, tb]) ** 2))
    sig_c = float(np.mean(np.abs(snaps["clutter"][test_frames][:, tb]) ** 2))
    vel = model.velocity_of(nu_grid)
    half = training_frames // 2
    nF = snaps["total"].shape[0]
    results = {"sigma_noise_per_element": sig_n, "sigma_clutter_per_element": sig_c,
               "cnr_per_element_db": float(_db(sig_c / sig_n)), "velocity_mps": vel.tolist(), "methods": {}}
    scales_ = [1.0] if target_scales is None else [float(s) for s in target_scales]
    by_scale = {s: {**results, "methods": {}} for s in scales_}
    xs = np if backend is None else backend  # scoring on the GPU with cupy
    keys = ("total", "clutter", "noise", "targets")
    for name, meth in methods.items():
        out = {k: np.zeros((len(test_frames), tb.size, J), complex) for k in keys}
        t_w, err = 0.0, None
        try:
            if backend is not None and meth.adaptive and meth.name in BATCHED_METHODS:
                ys, t_w = run_adaptive_frames({k: snaps[k] for k in keys}, snaps[training_key], meth, S, nu_grid,
                                              list(test_frames), tb, valid, num_training, num_guard, training_frames,
                                              bad, backend, precision, frame_batch, keep=training_keep)
                out.update(ys)
            elif not meth.adaptive:  # fixed weights: every frame and bin at once
                Wc = meth.weights(None, S, nu_grid).W.conj()
                for key in keys:
                    out[key] = snaps[key][list(test_frames)][:, tb] @ Wc
            else:  # per-bin reference path
                for i, f in enumerate(test_frames):
                    fr = [g for g in range(f - half, f - half + training_frames) if 0 <= g < nF and g not in bad] or [f]
                    pool = snaps[training_key][fr]
                    for k, b in enumerate(tb):
                        tr = select_training_bins(int(b), num_training, num_guard, valid)
                        t0 = time.perf_counter()
                        rows_ = pool[:, tr].reshape(-1, D)
                        if training_keep is not None:
                            rows_ = rows_[np.asarray(training_keep, bool)[fr][:, tr].reshape(-1)]
                        W = meth.weights(rows_, S, nu_grid).W
                        t_w += time.perf_counter() - t0
                        Wc = W.conj()
                        for key in keys:
                            out[key][i, k] = snaps[key][f, b] @ Wc
        except (InsufficientTrainingError, ValueError, np.linalg.LinAlgError) as e:
            err = str(e)
        if err:
            for s in scales_:
                by_scale[s]["methods"][name] = {"error": err}
            log(f"[eval] {name}: {err}")
            continue
        out["int"] = out["clutter"] + out["noise"]
        for s in scales_:
            o = out if s == 1.0 else {**out, "targets": out["targets"] * s, "total": out["int"] + out["targets"] * s}
            res = _score_method(o, meth, xs, model, D, J, vel, sig_n, sig_c, t_w, len(test_frames), tb.size,
                                num_training, training_frames, sinr_required_db, truth_cells, cfar_ref, cfar_guard,
                                cfar_pfas, real_object_pfa)
            by_scale[s]["methods"][name] = res
            log(f"[eval] {name} (target scale {s:g}): MDV(5dB) {res['mdv_mps']['5db']:.2f} m/s, "
                f"median CA {res['median_ca_db']:.1f} dB, {res['weight_seconds_per_bin'] * 1e3:.2f} ms/bin")
    return by_scale if target_scales is not None else by_scale[1.0]


def per_frame_cells(truth_cells, n_frames: int) -> np.ndarray:
    """(targets, frames, 3) int array (test bin or -1, Doppler index, scored 0/1). Accepts the static
    form [(bin, doppler), ...] (same cell in every frame, always scored) or that array itself
    (moving traffic, radar_stap.traffic.traffic_cells)."""
    a = np.asarray(truth_cells)
    if a.ndim == 3:
        if a.shape[1] != n_frames:
            raise ValueError(f"per-frame truth cells cover {a.shape[1]} frames, the outputs {n_frames}")
        return a.astype(int)
    a = a.reshape(-1, 2).astype(int)
    out = np.ones((a.shape[0], n_frames, 3), int)
    out[:, :, :2] = a[:, None, :]
    return out


def _score_method(out, meth, xp, model, D, J, vel, sig_n, sig_c, t_w, n_frames, n_bins, num_training,
                  training_frames, sinr_required_db, truth_cells, cfar_ref, cfar_guard, cfar_pfas, real_object_pfa):
    """All metrics of one method from its filtered outputs (frames, bins, J) per component; the
    big arrays are processed on ``xp`` (cupy = GPU)."""
    def host(a):
        return np.asarray(a.get() if hasattr(a, "get") else a)

    g = {k: xp.asarray(v) for k, v in out.items()}
    P_int = host(xp.mean(xp.abs(g["int"]) ** 2, axis=(0, 1)))
    P_c = host(xp.mean(xp.abs(g["clutter"]) ** 2, axis=(0, 1)))
    loss = sig_n / (D * P_int)
    IF = (sig_c + sig_n) / P_int
    # no added clutter ('real' baseline): clutter attenuation is undefined -> NaN, without a 0/0 warning
    CA = np.divide(sig_c, P_c, out=np.full_like(P_c, np.nan), where=P_c > 0)
    notch = int(np.argmin(loss))
    dv = float(abs(vel[1] - vel[0]))
    mdv, blind = {}, {}
    for thr in (-3.0, -5.0):
        mdv[f"{int(-thr)}db"], blind[f"{int(-thr)}db"] = circular_mdv(_db(loss), vel, thr)
    dist = np.abs(vel - vel[notch])
    dist = np.minimum(dist, J * dv - dist)  # circular distance from the notch
    clear = dist > 2 * max(mdv["5db"], dv)
    any_clear = bool(clear.any())  # False when the notch spans the whole band (severe clutter)
    res = {
        "sinr_loss_db": _db(loss).tolist(), "improvement_factor_db": _db(IF).tolist(),
        "clutter_attenuation_db": _db(CA).tolist(),
        "notch_velocity_mps": float(vel[notch]), "notch_depth_db": float(_db(loss[notch])),
        "mdv_mps": mdv, "mdv_all_blind": blind, "doppler_step_mps": dv,
        "mean_sinr_loss_clear_db": float(_db(np.mean(loss[clear]))) if any_clear else None,
        "mean_if_clear_db": float(_db(np.mean(IF[clear]))) if any_clear else None,
        "median_ca_db": float(np.median(_db(CA))),
        "mean_scv_clear_db": float(_db(np.mean(IF[clear])) - sinr_required_db) if any_clear else None,
        "weight_seconds_per_bin": t_w / (n_frames * n_bins) if meth.adaptive else 0.0,
        "complexity_macs_per_bin": float(meth.complexity(D, num_training * training_frames, J)),
    }
    if truth_cells is None or len(truth_cells) == 0:
        return res
    shape = g["total"].shape
    z = xp.abs(g["total"]) ** 2 / xp.asarray(P_int)[None, None]
    dw_ex = max(2, int(round(2 * J / model.num_loops)))
    pf = per_frame_cells(truth_cells, shape[0])  # (targets, frames, 3): test bin (-1 absent), Doppler, scored
    tm, ex, tr = np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool)
    jj = np.arange(J)
    for k in range(pf.shape[0]):
        for f in range(shape[0]):
            ib, jd, scored = (int(v) for v in pf[k, f])
            if ib < 0:
                continue
            # a target's echo spans +-2 bins in range and +-2 Doppler RESOLUTION cells (J / num_loops
            # grid steps each): none of that may count as a false alarm or as target-free
            ex[f, max(ib - 2, 0):ib + 3, :] |= np.isin(jj, np.arange(jd - dw_ex, jd + dw_ex + 1) % J)[None]
            tr[f, max(ib - 2, 0):ib + 3, :] = True
            if scored:
                tm[f, ib, jd] = True
    tmask, excl = xp.asarray(tm), xp.asarray(ex)
    # REAL objects in the recording (e.g. the car ahead) are true detections, not false alarms:
    # find them on the real-data-only output (no injected clutter / cars) with a strict CFAR,
    # grow by +-1 range bin and +-2 Doppler steps, and keep them out of the target-free set
    Tr, n_r = ca_cfar_statistic(xp.abs(g["noise"]) ** 2, cfar_ref, cfar_guard, xp)
    real = _dilate(Tr > xp.asarray(cfar_alpha(n_r, real_object_pfa))[None, :, None], xp)
    # a strong target also leaks GHOSTS at other speeds of its own range (full-dimension adaptive
    # filters have high Doppler sidelobes): its whole range rows (+-2 bins) are not target-free;
    # ghosts are reported separately below
    band = excl.copy()
    trows = xp.asarray(tr)
    real &= ~trows
    excl = trows | real
    zt, zn = z[tmask], z[~excl]
    thr = np.logspace(-1, 4, 300)
    pd, pfa = _exceed(zt, thr, xp), _exceed(zn, thr, xp)
    res["roc"] = {"threshold": thr.tolist(), "pd": pd.tolist(), "pfa": pfa.tolist()}
    for target_pfa in (1e-3, 1e-2):
        k = np.flatnonzero(pfa <= target_pfa)
        res[f"pd_at_pfa_{target_pfa:g}"] = float(pd[k[0]]) if k.size else None
    # per target (slot): output power summed over its scored frames, binned by the Doppler cell it
    # was in (so chunks merge exactly: SINR = sum_j power_j / P_int[j] / frames, with the merged P_int)
    gt = host(xp.abs(g["targets"]) ** 2)
    pj = np.zeros((pf.shape[0], J))
    cnt = []
    for k in range(pf.shape[0]):
        fs = np.flatnonzero((pf[k, :, 0] >= 0) & (pf[k, :, 2] == 1))
        cnt.append(int(fs.size))
        np.add.at(pj[k], pf[k, fs, 1], gt[fs, pf[k, fs, 0], pf[k, fs, 1]])
    res["per_target_power_by_doppler"], res["per_target_frames"] = pj.tolist(), cnt
    res["per_target_output_sinr_db"] = [float(_db(float(np.sum(pj[k] / P_int)) / c)) if c else None
                                        for k, c in enumerate(cnt)]
    T, n_ref = ca_cfar_statistic(xp.abs(g["total"]) ** 2, cfar_ref, cfar_guard, xp)
    Tt, Tn = T[tmask], T[~excl]
    in_notch = xp.broadcast_to(xp.asarray(dist <= max(mdv["5db"], dv))[None, None, :], T.shape)[~excl]
    res["cfar"] = {"num_ref": int(cfar_ref), "num_guard": int(cfar_guard), "exclusion_doppler_bins": dw_ex,
                   "target_samples": int(tmask.sum()), "empty_cells": int(Tn.size),
                   "notch_cell_fraction": float(in_notch.mean()),
                   "real_object_cell_fraction": float(real.mean())}
    ghost_cells = max(int((trows & ~band).sum()), 1)
    for pf in cfar_pfas:
        a_nom = cfar_alpha(n_ref, pf)
        det = T > xp.asarray(a_nom)[None, :, None]
        fa = det[~excl]
        n_fa = int(fa.sum())
        thr_m = float(xp.quantile(Tn, 1.0 - pf))  # same EMPIRICAL Pfa for every method
        res["cfar"][f"{pf:g}"] = {
            "pd": float(det[tmask].mean()), "pfa_empirical": float(fa.mean()),
            "false_alarms_in_notch_fraction": float(in_notch[fa].mean()) if n_fa else None,
            "real_object_detections": int((det & real).sum()),
            "ghost_rate": float(int((det & trows & ~band).sum()) / ghost_cells),
            "matched_pd": float((Tt > thr_m).mean()),
            "matched_pfa": float((Tn > thr_m).mean()),
            "threshold_raise_db": float(_db(thr_m / np.median(a_nom))),
        }
    grid = np.logspace(-0.5, 3.5, 300)
    res["cfar_roc"] = {"threshold": grid.tolist(), "pd": _exceed(Tt, grid, xp).tolist(),
                       "pfa": _exceed(Tn, grid, xp).tolist()}
    return res


def _interp_at_pfa(grid, pd, pfa, pf):
    """(Pd, threshold) where a decreasing Pfa curve on a threshold grid crosses pf (linear in Pfa)."""
    pd, pfa = np.asarray(pd, float), np.asarray(pfa, float)
    k = np.flatnonzero(pfa <= pf)
    if not k.size:
        return None, None
    i = int(k[0])
    if i == 0 or pfa[i - 1] == pfa[i]:
        return float(pd[i]), float(grid[i])
    w = (pfa[i - 1] - pf) / (pfa[i - 1] - pfa[i])
    return float(pd[i - 1] + w * (pd[i] - pd[i - 1])), float(grid[i - 1] * (grid[i] / grid[i - 1]) ** w)


class EvalAccumulator:
    """Merge evaluate() results of consecutive frame chunks into ONE result over all their frames.

    Exact for everything that is a power average or a count: SINR loss / IF / CA (and so MDV),
    per-target SINR, Pd / Pfa / ghost / real-object counts, and both ROC curves on their fixed
    threshold grids. The fair (matched-Pfa) Pd is read off the merged CFAR ROC (3% threshold steps).
    The clairvoyant ROC is normalised per chunk by that chunk's interference power.
    The state is plain JSON (``state()``), so a run can be resumed chunk by chunk."""

    def __init__(self, D: int, cfar_ref: int, sinr_required_db: float = 13.0, state: dict | None = None):
        self.D, self.cfar_ref, self.req = int(D), int(cfar_ref), float(sinr_required_db)
        self.s = state or {"n": 0, "sig_n": 0.0, "sig_c": 0.0, "velocity_mps": None, "methods": {}}

    def state(self) -> dict:
        return self.s

    def add(self, ev: dict, n_frames: int, cells: dict):
        """ev: evaluate() output for n_frames test frames; cells: method -> truth cells it used."""
        s, n = self.s, int(n_frames)
        s["n"] += n
        s["sig_n"] += n * ev["sigma_noise_per_element"]
        s["sig_c"] += n * ev["sigma_clutter_per_element"]
        s["velocity_mps"] = ev["velocity_mps"]
        for name, e in ev["methods"].items():
            m = s["methods"].setdefault(name, {"n": 0, "errors": [], "pfas": []})
            if "sinr_loss_db" not in e:
                m["errors"].append(e.get("error", "unknown"))
                continue

            def acc(key, val):
                val = np.asarray(val, float)
                m[key] = (np.asarray(m[key]) + val).tolist() if key in m else val.tolist()

            P_int = ev["sigma_noise_per_element"] / (self.D * 10 ** (np.asarray(e["sinr_loss_db"]) / 10))
            P_c = ev["sigma_clutter_per_element"] / 10 ** (np.asarray(e["clutter_attenuation_db"]) / 10)
            acc("P_int", n * P_int)
            acc("P_c", n * P_c)
            acc("weight_seconds", n * e["weight_seconds_per_bin"])
            m["n"] += n
            m["velocity_mps"] = e.get("velocity_mps", ev["velocity_mps"])
            m["complexity_macs_per_bin"] = e["complexity_macs_per_bin"]
            if "cfar" not in e:
                continue
            c = e["cfar"]
            ts, ec = c["target_samples"], c["empty_cells"]
            acc("target_samples", ts)
            acc("empty_cells", ec)
            acc("roc_pd", ts * np.asarray(e["roc"]["pd"]))
            acc("roc_pfa", ec * np.asarray(e["roc"]["pfa"]))
            acc("croc_pd", ts * np.asarray(e["cfar_roc"]["pd"]))
            acc("croc_pfa", ec * np.asarray(e["cfar_roc"]["pfa"]))
            m["roc_threshold"], m["croc_threshold"] = e["roc"]["threshold"], e["cfar_roc"]["threshold"]
            acc("target_power_j", e["per_target_power_by_doppler"])  # per target slot, per Doppler cell
            acc("target_frames", e["per_target_frames"])
            acc("notch_frac", n * c["notch_cell_fraction"])
            acc("real_frac", n * c["real_object_cell_fraction"])
            m["cfar_cfg"] = {k: c[k] for k in ("num_ref", "num_guard", "exclusion_doppler_bins")}
            cl = np.asarray(cells[name])
            if cl.ndim == 2:  # fixed cars: same cells every chunk (moving traffic: per frame, not kept)
                m["cells"] = cl.tolist()
            for pf, d in c.items():
                if not isinstance(d, dict):
                    continue
                fa = d["pfa_empirical"] * ec
                acc(f"pd_{pf}", d["pd"] * ts)
                acc(f"fa_{pf}", fa)
                acc(f"fanotch_{pf}", (d["false_alarms_in_notch_fraction"] or 0.0) * fa)
                acc(f"real_{pf}", d["real_object_detections"])
                acc(f"ghost_{pf}", n * d["ghost_rate"])
                if pf not in m["pfas"]:
                    m["pfas"].append(pf)

    def result(self) -> dict:
        """Same structure as evaluate(), over all frames added so far."""
        s = self.s
        N = max(s["n"], 1)
        sig_n, sig_c = s["sig_n"] / N, s["sig_c"] / N
        out = {"frames": s["n"], "sigma_noise_per_element": sig_n, "sigma_clutter_per_element": sig_c,
               "cnr_per_element_db": float(_db(sig_c / sig_n)) if sig_n else None,
               "velocity_mps": s["velocity_mps"], "methods": {}}
        for name, m in s["methods"].items():
            if not m["n"]:
                out["methods"][name] = {"error": "; ".join(sorted(set(m["errors"]))) or "no frames"}
                continue
            n = m["n"]
            P_int, P_c = np.asarray(m["P_int"]) / n, np.asarray(m["P_c"]) / n
            vel = np.asarray(m["velocity_mps"])
            loss, IF, CA = sig_n / (self.D * P_int), (sig_c + sig_n) / P_int, sig_c / P_c
            J = loss.size
            notch = int(np.argmin(loss))
            dv = float(abs(vel[1] - vel[0]))
            mdv, blind = {}, {}
            for thr in (-3.0, -5.0):
                mdv[f"{int(-thr)}db"], blind[f"{int(-thr)}db"] = circular_mdv(_db(loss), vel, thr)
            dist = np.abs(vel - vel[notch])
            dist = np.minimum(dist, J * dv - dist)
            clear = dist > 2 * max(mdv["5db"], dv)
            anyc = bool(clear.any())
            r = {
                "frames": n, "chunks_with_errors": len(m["errors"]), "velocity_mps": vel.tolist(),
                "sinr_loss_db": _db(loss).tolist(), "improvement_factor_db": _db(IF).tolist(),
                "clutter_attenuation_db": _db(CA).tolist(),
                "notch_velocity_mps": float(vel[notch]), "notch_depth_db": float(_db(loss[notch])),
                "mdv_mps": mdv, "mdv_all_blind": blind, "doppler_step_mps": dv,
                "mean_sinr_loss_clear_db": float(_db(np.mean(loss[clear]))) if anyc else None,
                "mean_if_clear_db": float(_db(np.mean(IF[clear]))) if anyc else None,
                "median_ca_db": float(np.median(_db(CA))),
                "mean_scv_clear_db": float(_db(np.mean(IF[clear])) - self.req) if anyc else None,
                "weight_seconds_per_bin": m["weight_seconds"] / n,
                "complexity_macs_per_bin": m["complexity_macs_per_bin"],
            }
            if "target_samples" in m:
                ts, ec = m["target_samples"], m["empty_cells"]
                rpd, rpfa = np.asarray(m["roc_pd"]) / ts, np.asarray(m["roc_pfa"]) / ec
                r["roc"] = {"threshold": m["roc_threshold"], "pd": rpd.tolist(), "pfa": rpfa.tolist()}
                for tp in (1e-3, 1e-2):
                    k = np.flatnonzero(rpfa <= tp)
                    r[f"pd_at_pfa_{tp:g}"] = float(rpd[k[0]]) if k.size else None
                r["per_target_output_sinr_db"] = [float(_db(float(np.sum(np.asarray(pw) / P_int)) / c)) if c else None
                                                  for pw, c in zip(m["target_power_j"], m["target_frames"])]
                r["per_target_frames"] = [int(c) for c in m["target_frames"]]
                grid = np.asarray(m["croc_threshold"])
                cpd, cpfa = np.asarray(m["croc_pd"]) / ts, np.asarray(m["croc_pfa"]) / ec
                r["cfar_roc"] = {"threshold": grid.tolist(), "pd": cpd.tolist(), "pfa": cpfa.tolist()}
                r["cfar"] = {**m["cfar_cfg"], "target_samples": int(round(ts)), "empty_cells": int(round(ec)),
                             "notch_cell_fraction": m["notch_frac"] / n, "real_object_cell_fraction": m["real_frac"] / n}
                for pf in m["pfas"]:
                    fa = m[f"fa_{pf}"]
                    mp, thr = _interp_at_pfa(grid, cpd, cpfa, float(pf))
                    r["cfar"][pf] = {
                        "pd": m[f"pd_{pf}"] / ts, "pfa_empirical": fa / ec,
                        "false_alarms_in_notch_fraction": m[f"fanotch_{pf}"] / fa if fa else None,
                        "real_object_detections": int(round(m[f"real_{pf}"])), "ghost_rate": m[f"ghost_{pf}"] / n,
                        "matched_pd": mp, "matched_pfa": float(pf) if mp is not None else None,
                        "threshold_raise_db": float(_db(thr / cfar_alpha(2 * self.cfar_ref, float(pf)))) if thr else None,
                    }
            out["methods"][name] = r
        return out


def sample_support(snaps, model, make_method, direction, nu_grid, frame, test_bins, valid, configs, num_guard=3, log=print):
    """Mean SINR loss outside the clutter notch vs training size. configs: [(num_training, frames)]."""
    S = model.steering(direction, nu_grid)
    D = S.shape[0]
    tb = np.asarray(test_bins)
    sig_n = float(np.mean(np.abs(snaps["noise"][frame][tb]) ** 2))
    out = []
    for nt, nfr in configs:
        fr = [g for g in range(frame - nfr // 2, frame - nfr // 2 + nfr) if 0 <= g < snaps["total"].shape[0]]
        pool = snaps["total"][fr]
        meth = make_method()
        try:
            P = 0.0
            for b in tb:
                tr = select_training_bins(int(b), nt, num_guard, valid)
                W = meth.weights(pool[:, tr].reshape(-1, D), S, nu_grid).W
                y = (snaps["clutter"][frame, b] + snaps["noise"][frame, b]) @ W.conj()
                P = P + np.abs(y) ** 2
            loss = sig_n / (D * P / tb.size)
            keep = _db(loss) > np.percentile(_db(loss), 25)  # drop the notch region
            n_samples = nt * len(fr) * (2 if getattr(meth, "forward_backward", False) else 1)
            out.append({"num_training": nt, "frames": len(fr), "samples": n_samples,
                        "mean_sinr_loss_db": float(_db(np.mean(loss[keep])))})
        except (InsufficientTrainingError, ValueError, np.linalg.LinAlgError) as e:
            out.append({"num_training": nt, "frames": len(fr), "error": str(e)[:120]})
        log(f"[support] {meth.name} {out[-1]}")
    return out
