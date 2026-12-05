"""Batched STAP weight computation for many test bins at once (NumPy on CPU or CuPy on GPU).

The per-bin implementation in :mod:`radar_stap.stap` is the reference. This module
computes the SAME filters (MVDR, PC, EFA, incl. forward-backward averaging, multi-frame
pooled training and multiple look angles) for a chunk of B test bins with batched
linear algebra, so a GPU can be used (RTX 3060: run in single precision -- consumer
GPUs run float64 at ~1/64 of float32 speed).

Outputs are formed directly as y = w^H x without materialising every weight vector:

* MVDR: q = (R + aI)^-1 s,  y = q^H x / (q^H s)
* NSCM: as MVDR with R the normalized sample covariance (rows scaled to equal power)
* PC:   w = s - U_k U_k^H s, y = w^H x / (w^H s)
* EFA:  reduced q~ = (R~ + aI)^-1 s~,  y = q~^H z / (q~^H s~),  z = T^H x

which equals w^H x for the distortionless weights of the reference implementation.
Selected in YAML with ``stap.backend`` (numpy | numpy_batched | cupy | auto),
``stap.precision`` (double | single) and ``stap.gpu_batch_bins``.
"""

from __future__ import annotations

import logging
import math
import time
from types import ModuleType

import numpy as np

from .backend import BackendUnavailable, get_array_module, to_numpy

log = logging.getLogger(__name__)

BACKENDS = ("numpy", "numpy_batched", "cupy", "auto")
PRECISIONS = {"double": (np.complex128, np.float64), "single": (np.complex64, np.float32)}
BATCHED_METHODS = ("mvdr", "nscm", "pc", "efa", "jdl")


def resolve_backend(name: str) -> tuple[ModuleType | None, str]:
    """YAML backend name -> (array module or None for the per-bin reference path, name used)."""
    if name == "numpy":
        return None, "numpy"
    if name == "numpy_batched":
        return np, "numpy_batched"
    if name == "cupy":
        return get_array_module("cupy"), "cupy"  # raises BackendUnavailable
    if name == "auto":
        try:
            return get_array_module("cupy"), "cupy"
        except BackendUnavailable as exc:
            log.warning("stap.backend auto: %s -> using the CPU reference path", exc)
            return None, "numpy"
    raise ValueError(f"unknown stap.backend {name!r} (supported: {BACKENDS})")


def _sync(xp) -> None:
    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()


def _noise_floor(ev, xp, fraction: float = 0.25):
    """Mean of the smallest ``fraction`` of (ascending) eigenvalues along the last axis."""
    k = max(1, int(math.ceil(fraction * ev.shape[-1])))
    return xp.maximum(ev[..., :k].mean(axis=-1), 0.0)


def _levels(R, mode: str, value: float, noise_level, xp):
    """Absolute loading level per matrix of R (..., D, D), same rules as covariance.loading_level."""
    D = R.shape[-1]
    if mode == "noise_eig_relative":
        return value * _noise_floor(xp.linalg.eigvalsh(R), xp)
    if mode == "absolute":
        return xp.full(R.shape[:-2], float(value), dtype=R.real.dtype)
    if mode == "trace_relative":
        return value * xp.real(xp.trace(R, axis1=-2, axis2=-1)) / D
    if mode == "noise_relative":
        if noise_level is None:
            raise ValueError("loading_mode 'noise_relative' requires a noise level")
        return xp.full(R.shape[:-2], float(value * noise_level), dtype=R.real.dtype)
    raise ValueError(f"unknown loading mode {mode!r}")


def _covariance(X, forward_backward: bool, xp):
    """(B, N, D) rows -> (B, D, D) Hermitian sample covariance R[i, j] = mean x_i x_j^*."""
    R = xp.matmul(xp.swapaxes(X, 1, 2), xp.conj(X)) / X.shape[1]
    R = 0.5 * (R + xp.conj(xp.swapaxes(R, 1, 2)))
    if forward_backward:
        R = 0.5 * (R + xp.conj(R[:, ::-1, ::-1]))
    return R


def _project(X, F, C: int, xp):
    """Rows (T, D) -> reduced z = T_j^H x, T_j = kron(F_j, I_C); returns (J0, T, Q*C)."""
    T = X.shape[0]
    J0, L, Q = F.shape
    X2 = X.reshape(T, L, C).transpose(1, 0, 2).reshape(L, T * C)
    Z = xp.matmul(xp.conj(xp.swapaxes(F, 1, 2)), X2)  # (J0, Q, T*C)
    return Z.reshape(J0, Q, T, C).transpose(0, 2, 1, 3).reshape(J0, T, Q * C)


# ---------------------------------------------------------------------------
# Per-chunk kernels: X (B, N, D) training rows, x (B, D) or (B, K, D) test snapshots
# (K = several components filtered with the same weights), S (D, J)
# ---------------------------------------------------------------------------

def _apply(Wc_like, x, g, xp):
    """y[b, (k,) j] = sum_d conj(W[b, d, j]) x[b, (k,) d] / g[b, j]."""
    x3 = x[:, None] if x.ndim == 2 else x
    y = xp.matmul(x3, xp.conj(Wc_like)) / g[:, None]
    return y[:, 0] if x.ndim == 2 else y


def _nscm_rows(X, xp):
    """Rows scaled to power D (NSCM) and the factor mean(p)/D restoring the SCM trace."""
    D = X.shape[-1]
    p = xp.sum(xp.abs(X) ** 2, axis=-1)  # (B, N)
    p = xp.maximum(p, xp.finfo(p.dtype).tiny)
    return X * xp.sqrt(D / p)[..., None], p.mean(axis=-1) / D


def mvdr_chunk(X, x, S, method, xp):
    B, N, D = X.shape
    if (2 * N if method.forward_backward else N) < D:
        from .covariance import InsufficientTrainingError

        raise InsufficientTrainingError(f"L={N} training snapshots"
                                        f"{' (x2 forward-backward)' if method.forward_backward else ''} < "
                                        f"dimension D={D}: covariance is singular")
    if method.name == "nscm":
        Xn, scale = _nscm_rows(X, xp)
        R = _covariance(Xn, method.forward_backward, xp) * scale[:, None, None].astype(X.real.dtype)
    else:
        R = _covariance(X, method.forward_backward, xp)
    return _mvdr_solve(R, x, S, method, xp)


def _mvdr_solve(R, x, S, method, xp):
    """MVDR / NSCM outputs from a ready (B, D, D) covariance."""
    B, D = R.shape[0], R.shape[-1]
    lev = _levels(R, method.loading_mode, method.loading_value, method.noise_level, xp)
    A = R + lev[:, None, None] * xp.eye(D, dtype=R.dtype)[None]
    Q = xp.linalg.solve(A, xp.ascontiguousarray(xp.broadcast_to(S, (B,) + S.shape)))  # (B, D, J)
    g = xp.sum(xp.conj(Q) * S[None], axis=1)  # q^H s
    return _apply(Q, x, g, xp), {"loading_mean": float(to_numpy(lev).mean())}


def pc_chunk(X, x, S, method, xp):
    return _pc_solve(_covariance(X, method.forward_backward, xp), x, S, method, xp)


def _pc_solve(R, x, S, method, xp):
    """PC outputs from a ready (B, D, D) covariance."""
    B, D = R.shape[0], R.shape[-1]
    ev, U = xp.linalg.eigh(R)  # ascending
    nf = _noise_floor(ev, xp)
    if method.rank is not None:
        k = xp.full((B,), int(method.rank))
    else:
        k = xp.sum(ev > method.threshold * nf[:, None], axis=1)
    k = xp.minimum(k, D - 1)
    keep = xp.arange(D)[None, :] >= (D - k)[:, None]  # the k largest (ascending order)
    UhS = xp.matmul(xp.conj(xp.swapaxes(U, 1, 2)), S[None])  # (B, D, J)
    W = S[None] - xp.matmul(U, keep[:, :, None] * UhS)
    g = xp.sum(xp.conj(W) * S[None], axis=1)
    return _apply(W, x, g, xp), {"rank_mean": float(to_numpy(k).mean())}


class _EfaState:
    """EFA projections of every pooled snapshot and the reduced steering, built once per call."""

    def __init__(self, method, pool_rows, S, nu_grid, xp, cdtype):
        from .stap import efa_filters

        model = method.model
        self.C = C = model.num_channels
        nu_u, inv = np.unique(np.asarray(nu_grid, float), return_inverse=True)
        self.inv = xp.asarray(np.asarray(inv).reshape(-1))
        F = xp.asarray(efa_filters(model, nu_u, method.num_bins, method.temporal_taper).astype(cdtype))
        self.F = F
        J0, Lp, Q = F.shape
        self.r = Q * C
        self.Z = _project(pool_rows, F, C, xp)  # (J0, N_pool, r)
        self.Zb = _project(xp.conj(pool_rows[:, ::-1]), F, C, xp) if method.forward_backward else None
        J = S.shape[1]
        Fj = F[self.inv]
        self.Sr = xp.einsum("jlc,jlq->jqc", S.T.reshape(J, Lp, C), xp.conj(Fj)).reshape(J, self.r)
        if method.loading_mode == "noise_relative":
            fn2 = (xp.abs(F) ** 2).sum(axis=1).mean(axis=1)
            self.noise_levels = method.loading_value * method.noise_level * fn2  # (J0,)
        else:
            self.noise_levels = None


def efa_chunk(idx, x, st: _EfaState, method, xp):
    """idx (B, N) pooled row indices of each test bin's training set."""
    Zs = st.Z[:, idx]  # (J0, B, N, r)
    if st.Zb is not None:
        Zs = xp.concatenate([Zs, st.Zb[:, idx]], axis=2)
    T = Zs.shape[2]
    if T < st.r:
        from .covariance import InsufficientTrainingError

        raise InsufficientTrainingError(f"EFA needs >= {st.r} training snapshots, got {T}")
    Zs = xp.swapaxes(Zs, 0, 1)  # (B, J0, T, r)
    Rr = xp.matmul(xp.swapaxes(Zs, 2, 3), xp.conj(Zs)) / T  # (B, J0, r, r)
    return _efa_solve(Rr, T, x, st, method, xp)


def _efa_solve(Rr, T, x, st, method, xp):
    """EFA outputs from ready reduced covariances Rr (B, J0, r, r) estimated from T samples."""
    Rr = 0.5 * (Rr + xp.conj(xp.swapaxes(Rr, 2, 3)))
    if st.noise_levels is not None:
        lev0 = xp.broadcast_to(st.noise_levels[None], Rr.shape[:2])
    else:
        lev0 = _levels(Rr, method.loading_mode, method.loading_value, None, xp)  # (B, J0)
    A = Rr[:, st.inv] + lev0[:, st.inv][..., None, None] * xp.eye(st.r, dtype=Rr.dtype)  # (B, J, r, r)
    B, J = A.shape[:2]
    Qr = xp.linalg.solve(A, xp.ascontiguousarray(xp.broadcast_to(st.Sr[None, ..., None], (B, J, st.r, 1))))[..., 0]
    g = xp.sum(xp.conj(Qr) * st.Sr[None], axis=2)  # (B, J)
    x3 = x[:, None] if x.ndim == 2 else x  # (B, K, D)
    K = x3.shape[1]
    zp = _project(x3.reshape(B * K, -1), st.F, st.C, xp)  # (J0, B*K, r)
    z = xp.transpose(zp.reshape(zp.shape[0], B, K, st.r), (1, 2, 0, 3))[:, :, st.inv]  # (B, K, J, r)
    y = xp.sum(xp.conj(Qr)[:, None] * z, axis=3) / g[:, None]
    y = y[:, 0] if x.ndim == 2 else y
    return y, {"loading_mean": float(to_numpy(lev0).mean()), "reduced_dimension": st.r, "training_samples": int(T)}


class _JdlState:
    """JDL projections (num_angle beams x Doppler DFT) of every pooled snapshot, built once per call.
    Same transform as stap_lab.JointDomainLocalized: z = t^H x for the local block of each hypothesis."""

    def __init__(self, method, pool_rows, nu_grid, xp, cdtype):
        nu = np.asarray(nu_grid, float)
        Bm, m, kd, L, _ = method._basis(nu)
        self.L, self.C = L, method.model.num_channels
        self.A, self.Dn = method.num_angle, method.num_doppler
        self.r = self.A * self.Dn
        self.c = (self.Dn // 2) * self.A + self.A // 2  # centre (look angle, hypothesis) element
        self.J = nu.size
        self.Bc = xp.asarray(np.conj(Bm).astype(cdtype))  # (C, A)
        self.idx = xp.asarray((m[:, None] + kd[None, :]) % L)  # (J, Dn)
        self.P = self.project(pool_rows, xp)
        if method.forward_backward:
            n = pool_rows.shape[0]
            fb = xp.conj(pool_rows.reshape(n, L, self.C)[:, ::-1, ::-1].reshape(n, L * self.C))
            self.Pb = self.project(fb, xp)
        else:
            self.Pb = None

    def project(self, X, xp):
        """(n, D) -> (n, L, A): spatial beams around the look angle, then Doppler DFT."""
        n = X.shape[0]
        return xp.fft.fft(xp.matmul(X.reshape(n, self.L, self.C), self.Bc), axis=1)

    def reduce(self, P):
        """(n, L, A) -> (n, J, r), doppler-major, angle fastest."""
        Z = P[:, self.idx, :]  # (n, J, Dn, A)
        return Z.reshape(P.shape[0], self.J, self.r)


def jdl_chunk(idx, x, st: _JdlState, method, xp):
    """idx (B, N) pooled row indices of each test bin's training set; x (B, D) or (B, K, D)."""
    B, N = idx.shape
    Z = st.reduce(st.P[idx.reshape(-1)]).reshape(B, N, st.J, st.r)
    if st.Pb is not None:
        Z = xp.concatenate([Z, st.reduce(st.Pb[idx.reshape(-1)]).reshape(B, N, st.J, st.r)], axis=1)
    n = Z.shape[1]
    D = st.L * st.C
    if n < st.r:
        from .covariance import InsufficientTrainingError

        raise InsufficientTrainingError(f"jdl: {n} training samples < reduced dimension {st.r}")
    Zt = xp.transpose(Z, (0, 2, 1, 3))  # (B, J, n, r)
    R = xp.matmul(xp.swapaxes(Zt, 2, 3), xp.conj(Zt)) / n  # (B, J, r, r): R[p, q] = mean z_p z_q^*
    return _jdl_solve(R, n, x, st, method, xp)


def _jdl_solve(R, n, x, st, method, xp):
    """JDL outputs from ready local covariances R (B, J, r, r) estimated from n samples."""
    B, D = R.shape[0], st.L * st.C
    if method.noise_level is not None:
        lev = xp.full((B,), method.loading_value * method.noise_level * D, dtype=R.real.dtype)
    else:
        lev = method.loading_value * xp.median(xp.linalg.eigvalsh(R)[..., 0], axis=1)
    A = R + lev[:, None, None, None] * xp.eye(st.r, dtype=R.dtype)
    e = xp.zeros((B, st.J, st.r, 1), dtype=R.dtype)
    e[:, :, st.c, 0] = 1.0
    wt = xp.linalg.solve(A, e)[..., 0]  # (B, J, r)
    wt = wt / (D * wt[..., st.c].real[..., None])  # distortionless
    x3 = x[:, None] if x.ndim == 2 else x  # (B, K, D)
    K = x3.shape[1]
    z = st.reduce(st.project(x3.reshape(B * K, D), xp)).reshape(B, K, st.J, st.r)
    y = xp.sum(xp.conj(wt)[:, None] * z, axis=3)  # w^H x = sum_i conj(wt_i) t_i^H x
    y = y[:, 0] if x.ndim == 2 else y
    return y, {"loading_mean": float(to_numpy(lev).mean()), "reduced_dimension": st.r, "training_samples": int(n)}


# ---------------------------------------------------------------------------

def run_adaptive_batched(snaps, pool, method, S, nu_grid, test_bins, training_lists, xp,
                         precision: str = "double", batch_bins: int = 32):
    """Outputs (n_test, J) for an adaptive method using batched linear algebra on ``xp``.

    ``pool`` (K, R, D) pooled CPIs, ``training_lists`` list of training-bin index arrays
    (one per test bin, equal length). Returns (out, weight_seconds, infos, device_bytes).
    """
    if method.name not in BATCHED_METHODS:
        raise ValueError(f"no batched implementation for {method.name!r}")
    if precision not in PRECISIONS:
        raise ValueError(f"stap.precision must be one of {sorted(PRECISIONS)}")
    cdtype = PRECISIONS[precision][0]
    K, R_bins, D = pool.shape
    t0 = time.perf_counter()
    pool_rows = xp.asarray(np.ascontiguousarray(pool.reshape(-1, D)).astype(cdtype))
    snaps_d = xp.asarray(np.asarray(snaps).astype(cdtype))
    S_d = xp.asarray(np.asarray(S).astype(cdtype))
    tests = np.asarray(test_bins, int)
    rows = np.stack([(np.arange(K)[:, None] * R_bins + np.asarray(tr)[None, :]).reshape(-1)
                     for tr in training_lists])  # (n_test, K*num_training)
    st = (_EfaState(method, pool_rows, S_d, nu_grid, xp, cdtype) if method.name == "efa" else
          _JdlState(method, pool_rows, nu_grid, xp, cdtype) if method.name == "jdl" else None)
    outs, infos = [], []
    step = max(1, int(batch_bins))
    for c0 in range(0, tests.size, step):
        sel = slice(c0, c0 + step)
        idx = xp.asarray(rows[sel])
        x = snaps_d[xp.asarray(tests[sel])]
        if method.name == "efa":
            y, info = efa_chunk(idx, x, st, method, xp)
        elif method.name == "jdl":
            y, info = jdl_chunk(idx, x, st, method, xp)
        else:
            X = pool_rows[idx]  # (B, N, D)
            y, info = (mvdr_chunk if method.name in ("mvdr", "nscm") else pc_chunk)(X, x, S_d, method, xp)
        outs.append(y)
        infos.append({"bin": int(tests[c0]), "chunk_bins": int(min(step, tests.size - c0)), **info})
    out = xp.concatenate(outs, axis=0) if outs else xp.zeros((0,) + tuple(snaps.shape[1:-1]) + (S.shape[1],), cdtype)
    _sync(xp)
    seconds = time.perf_counter() - t0
    device_bytes = int(xp.get_default_memory_pool().total_bytes()) if hasattr(xp, "get_default_memory_pool") else 0
    return np.asarray(to_numpy(out), dtype=np.complex128), seconds, infos, device_bytes


# ---------------------------------------------------------------------------
# All test frames of a chunk at once, training covariances from running sums
# ---------------------------------------------------------------------------

def _runs(training_lists):
    """Contiguous [start, end) runs of each (sorted) training-bin list, padded: (B, M) starts, ends."""
    runs = []
    for tr in training_lists:
        t = np.sort(np.asarray(tr, int))
        cut = np.flatnonzero(np.diff(t) > 1) + 1
        runs.append([(int(p[0]), int(p[-1]) + 1) for p in np.split(t, cut)])
    M = max(len(r) for r in runs)
    s = np.zeros((len(runs), M), int)
    e = np.zeros((len(runs), M), int)
    for b, r in enumerate(runs):
        for m, (a, c) in enumerate(r):
            s[b, m], e[b, m] = a, c
    return s, e


def _row_contributions(X, method, st, xp):
    """Per-snapshot covariance contribution of rows X (n, D) (complex128): (n, ...) and its row count
    weight. The training covariance of a test cell is the mean of these over its training rows."""
    name = method.name
    if name in ("mvdr", "pc"):
        return X[:, :, None] * xp.conj(X[:, None, :]), None
    if name == "nscm":
        D = X.shape[-1]
        p = xp.maximum(xp.sum(xp.abs(X) ** 2, axis=-1), np.finfo(np.float64).tiny)
        Xn = X * xp.sqrt(D / p)[:, None]
        return Xn[:, :, None] * xp.conj(Xn[:, None, :]), p
    if name == "efa":
        Z = xp.swapaxes(_project(X, st.F, st.C, xp), 0, 1)  # (n, J0, r)
        Q = Z[..., :, None] * xp.conj(Z[..., None, :])
        if method.forward_backward:
            Zb = xp.swapaxes(_project(xp.conj(X[:, ::-1]), st.F, st.C, xp), 0, 1)
            Q = Q + Zb[..., :, None] * xp.conj(Zb[..., None, :])
        return Q, None
    if name == "jdl":
        Z = st.reduce(st.project(X, xp))  # (n, J, r)
        Q = Z[..., :, None] * xp.conj(Z[..., None, :])
        if method.forward_backward:
            n = X.shape[0]
            fb = xp.conj(X.reshape(n, st.L, st.C)[:, ::-1, ::-1].reshape(n, st.L * st.C))
            Zb = st.reduce(st.project(fb, xp))
            Q = Q + Zb[..., :, None] * xp.conj(Zb[..., None, :])
        return Q, None
    raise ValueError(f"no batched implementation for {method.name!r}")


class _BasisState:
    """Projection constants of EFA / JDL (no pooled rows needed)."""

    def __init__(self, method, S, nu_grid, xp, cdtype):
        self.empty = xp.zeros((0, S.shape[0]), cdtype)
        if method.name == "efa":
            self.st = _EfaState(method, self.empty, S, nu_grid, xp, cdtype)
        elif method.name == "jdl":
            self.st = _JdlState(method, self.empty, nu_grid, xp, cdtype)
        else:
            self.st = None


def run_adaptive_frames(components: dict, train, method, S, nu_grid, test_frames, test_bins, valid, num_training,
                        num_guard, training_frames, bad=(), xp=np, precision: str = "single", frame_batch: int = 8,
                        keep=None):
    """Outputs of an adaptive method for EVERY test frame of a chunk at once.

    The training covariance of test cell (f, b) is the mean of x x^H over the training bins of b
    (stap.select_training_bins) in the frames of f's window (training_frames around f, minus the
    ``bad`` ones; f alone if none is left) of ``train`` (F, R, D) -- the same data and rule as the
    per-frame path. Each snapshot's contribution is computed once per frame (float64), summed over
    range with running (prefix) sums, and only the solves run in ``precision``.
    components: {name: (F, R, D)} test data filtered with the same weights.
    keep: optional (F, R) bool, False = that training snapshot is left out (training-data selection);
    each test cell then averages over its remaining snapshots only.
    Returns ({name: (n_test, n_bins, J) complex128}, seconds)."""
    from .stap import select_training_bins

    if method.name not in BATCHED_METHODS:
        raise ValueError(f"no batched implementation for {method.name!r}")
    cdtype = PRECISIONS[precision][0]
    t0 = time.perf_counter()
    F, R_bins, D = train.shape
    tb = np.asarray(test_bins, int)
    trs = [select_training_bins(int(b), num_training, num_guard, valid) for b in tb]
    n_tr = np.array([len(t) for t in trs], float)
    rs, re = _runs(trs)
    rs_d, re_d = xp.asarray(rs), xp.asarray(re)
    half = training_frames // 2
    bad = {int(g) for g in bad}
    wins = [[g for g in range(f - half, f - half + training_frames) if 0 <= g < F and g not in bad] or [f]
            for f in test_frames]
    kp = np.ones((F, R_bins)) if keep is None else np.asarray(keep, bool).astype(float)
    ck = np.concatenate([np.zeros((F, 1)), np.cumsum(kp, axis=1)], axis=1)  # (F, R+1) kept snapshots
    per_frame = (ck[:, re] - ck[:, rs]).sum(axis=2)  # (F, n_bins) kept training snapshots per frame
    counts = np.stack([per_frame[w].sum(axis=0) for w in wins])  # (n_test, n_bins)
    fb_rows = 2 if (method.forward_backward and method.name in ("efa", "jdl")) else 1
    min_rows = int(counts.min())
    if method.name in ("mvdr", "nscm") and (2 * min_rows if method.forward_backward else min_rows) < D:
        from .covariance import InsufficientTrainingError

        raise InsufficientTrainingError(f"L={min_rows} training snapshots"
                                        f"{' (x2 forward-backward)' if method.forward_backward else ''} < "
                                        f"dimension D={D}: covariance is singular")
    S_d = xp.asarray(np.asarray(S).astype(cdtype))
    bs = _BasisState(method, S, nu_grid, xp, cdtype)
    st = bs.st
    if method.name == "efa" and fb_rows * min_rows < st.r:
        from .covariance import InsufficientTrainingError

        raise InsufficientTrainingError(f"EFA needs >= {st.r} training snapshots, got {fb_rows * min_rows}")
    if method.name == "jdl" and fb_rows * min_rows < st.r:
        from .covariance import InsufficientTrainingError

        raise InsufficientTrainingError(f"jdl: {fb_rows * min_rows} training samples < reduced dimension {st.r}")
    names = list(components)
    J = S.shape[1]
    outs = {n: np.zeros((len(test_frames), tb.size, J), np.complex128) for n in names}
    cache = {}  # frame -> (prefix sums of contributions over range, prefix of NSCM power)

    def prefix(g):
        if g not in cache:
            Q, p = _row_contributions(xp.asarray(np.asarray(train[g], np.complex128)), method, st, xp)
            if keep is not None:
                kg = xp.asarray(kp[g])
                Q = Q * kg.reshape((-1,) + (1,) * (Q.ndim - 1))
                p = None if p is None else p * kg
            C = xp.concatenate([xp.zeros((1,) + Q.shape[1:], Q.dtype), xp.cumsum(Q, axis=0)], axis=0)
            Cp = None if p is None else xp.concatenate([xp.zeros(1, p.dtype), xp.cumsum(p)])
            cache[g] = (C, Cp)
        return cache[g]

    def window_sum(C):  # (R+1, ...) -> (n_bins, ...) sum over each bin's training runs
        out = 0
        for m in range(rs.shape[1]):
            out = out + (C[re_d[:, m]] - C[rs_d[:, m]])
        return out

    step = max(1, int(frame_batch))
    for i0 in range(0, len(test_frames), step):
        idx = list(range(i0, min(i0 + step, len(test_frames))))
        need = sorted({g for i in idx for g in wins[i]})
        for g in [g for g in cache if g not in need]:
            del cache[g]
        Rs, scales = [], []
        for i in idx:
            acc, accp = 0, 0
            for g in wins[i]:
                C, Cp = prefix(g)
                acc = acc + window_sum(C)
                if Cp is not None:
                    accp = accp + window_sum(Cp)
            rows = xp.asarray(np.maximum(counts[i], 1))  # (n_bins,) training snapshots of each test cell
            shape = (-1,) + (1,) * (acc.ndim - 1)
            Rm = acc / (fb_rows * rows).reshape(shape)
            Rs.append(Rm)
            if method.name == "nscm":
                scales.append(accp / rows / D)
        Rb = xp.concatenate(Rs, axis=0)  # (nb * n_bins, ...)
        x = xp.asarray(np.stack([np.stack([components[n][test_frames[i]][tb] for n in names], axis=1) for i in idx])
                       .reshape(len(idx) * tb.size, len(names), D).astype(cdtype))
        if method.name in ("mvdr", "nscm", "pc"):
            Rb = 0.5 * (Rb + xp.conj(xp.swapaxes(Rb, 1, 2)))
            if method.forward_backward:
                Rb = 0.5 * (Rb + xp.conj(Rb[:, ::-1, ::-1]))
            if method.name == "nscm":
                Rb = Rb * xp.concatenate(scales)[:, None, None]
            Rb = Rb.astype(cdtype)
            y, _ = (_pc_solve if method.name == "pc" else _mvdr_solve)(Rb, x, S_d, method, xp)
        elif method.name == "efa":
            y, _ = _efa_solve(Rb.astype(cdtype), int(fb_rows * min_rows), x, st, method, xp)
        else:
            y, _ = _jdl_solve(Rb.astype(cdtype), int(fb_rows * min_rows), x, st, method, xp)
        y = np.asarray(to_numpy(y), np.complex128).reshape(len(idx), tb.size, len(names), J)
        for k, n in enumerate(names):
            outs[n][idx[0]:idx[-1] + 1] = y[:, :, k]
    _sync(xp)
    return outs, time.perf_counter() - t0


def run_adaptive_batched_components(components: dict, pool, method, S, nu_grid, test_bins, training_lists, xp,
                                    precision: str = "double", batch_bins: int = 32):
    """Like :func:`run_adaptive_batched` but filters several (R, D) components of the test CPI
    with the SAME weights (trained on ``pool``). Returns ({name: (n_test, J)}, seconds, infos, bytes)."""
    names = list(components)
    stacked = np.stack([np.asarray(components[n]) for n in names], axis=1)  # (R, K, D)
    out, sec, infos, dev = run_adaptive_batched(stacked, pool, method, S, nu_grid, test_bins, training_lists, xp,
                                                precision, batch_bins)
    return {n: out[:, i] for i, n in enumerate(names)}, sec, infos, dev
