"""Training-data selection ("censoring") for STAP.

STAP filters learn the background from neighbouring range bins. A car inside that learning data
teaches the filter to cancel the car too. A censor flags learning snapshots (frame, range bin) that
look like they contain a car; they are left out of the learning data (evaluate(training_keep=...)).

* GipCensor: the classical method, the generalized inner product (GIP): how unusual a snapshot is
  compared with the local average covariance; flagged above a fixed statistical threshold.
* AiCensor: a gradient-boosted classifier on per-snapshot features, trained by
  scripts/censor_train.py on recordings that are never used for testing.

Both only see the received data. The injected-car truth is used for training labels and scoring.
At most ``max_fraction`` of a frame's snapshots are ever removed (the most suspicious ones), so the
filters always keep enough learning data.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.stats import gamma

FEATURE_VERSION = 1


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def gip(Xv, loading: float = 1e-3, window: int = 64, block: int = 16, xp=np) -> np.ndarray:
    """Local generalized inner product x^H R^-1 x / D of every snapshot Xv (F, n, D); R is the sample
    covariance of the same frame over about ``window`` neighbouring bins (at least 2D snapshots),
    diagonally loaded by ``loading`` x its mean eigenvalue. About 1 for a typical snapshot.
    All frames of a block are one batched matrix product + solve (on the GPU with xp=cupy).
    Returns NumPy (F, n)."""
    Xv = xp.asarray(Xv)
    F, n, D = Xv.shape
    out = xp.empty((F, n))
    eye = xp.eye(D, dtype=Xv.dtype)
    for b0 in range(0, n, block):
        b1 = min(b0 + block, n)
        lo, hi = max(0, b0 - window // 2), min(n, b1 + window // 2)
        while hi - lo < 2 * D and (lo > 0 or hi < n):
            lo, hi = max(0, lo - 8), min(n, hi + 8)
        T = Xv[:, lo:hi]
        R = xp.matmul(xp.swapaxes(T, 1, 2), xp.conj(T)) / T.shape[1]  # R[d, e] = mean x_d x_e^*
        R = R + loading * (xp.real(xp.trace(R, axis1=1, axis2=2)) / D)[:, None, None] * eye
        x = xp.swapaxes(Xv[:, b0:b1], 1, 2)  # (F, D, m)
        Y = xp.linalg.solve(R, x)
        out[:, b0:b1] = xp.real(xp.sum(xp.conj(x) * Y, axis=1)) / D
    return _host(out)


def snapshot_features(X, S, valid, half_window: int = 16, xp=np) -> np.ndarray:
    """Per-snapshot features (F, R, J + 3) float32 from received data only; 0 outside ``valid``.

    X (F, R, D) snapshots; S (D, J) look-direction steering (one column per tested speed).
      [:J]   boresight power at each tested speed, dB above its local range average (a car is a
             peak at its own speed; the road is removed because it is the same in neighbouring bins)
      [J]    total power, dB above its local range average
      [J+1]  local GIP in dB relative to the frame's median GIP
      [J+2]  the largest of the [:J] excesses
    """
    X = np.asarray(X)
    F, R, D = X.shape
    v = np.flatnonzero(np.asarray(valid, bool))
    Xv = X[:, v].astype(np.complex128)
    Sn = np.asarray(S) / np.linalg.norm(S, axis=0, keepdims=True)
    Pdb = 10 * np.log10(np.abs(Xv @ Sn.conj()) ** 2 + 1e-30)  # (F, n, J)
    Tdb = 10 * np.log10(np.mean(np.abs(Xv) ** 2, axis=-1) + 1e-30)  # (F, n)
    w = 2 * half_window + 1
    exc = Pdb - uniform_filter1d(Pdb, w, axis=1, mode="nearest")
    exct = Tdb - uniform_filter1d(Tdb, w, axis=1, mode="nearest")
    g = gip(Xv, xp=xp)
    J = Pdb.shape[-1]
    out = np.zeros((F, R, J + 3), np.float32)
    out[:, v, :J] = exc
    out[:, v, J] = exct
    out[:, v, J + 1] = 10 * np.log10(g / np.median(g, axis=1, keepdims=True))
    out[:, v, J + 2] = exc.max(axis=-1)
    return out


def car_labels(St, noise_power: float, threshold_db: float = -10.0) -> np.ndarray:
    """(F, R) True where the injected cars put at least threshold_db of the noise power per element
    into that snapshot (the snapshots that would contaminate the learning data)."""
    return np.mean(np.abs(np.asarray(St)) ** 2, axis=-1) >= noise_power * 10 ** (threshold_db / 10)


def apply_cap(flag, score, valid, max_fraction: float) -> np.ndarray:
    """keep mask (F, R): valid and not flagged; per frame at most max_fraction of the valid snapshots
    are removed (the highest scores)."""
    flag = np.asarray(flag, bool)
    valid = np.asarray(valid, bool)
    v = np.flatnonzero(valid)
    lim = int(max_fraction * v.size)
    keep = np.broadcast_to(valid, flag.shape).copy()
    for f in range(flag.shape[0]):
        fl = v[flag[f, v]]
        if fl.size > lim:
            fl = fl[np.argsort(score[f, fl])[::-1][:lim]]
        keep[f, fl] = False
    return keep


class GipCensor:
    """Classical: remove snapshots whose local GIP (relative to the frame's median) exceeds a threshold.
    Textbook ("gip"): what a target-free Gaussian snapshot would reach with probability ``pfa``
    (Gamma(D) quantile). Tuned ("gip_tuned"): ``threshold`` set by scripts/censor_train.py on the
    training recordings so that it removes the same fraction of car-free snapshots as the AI."""

    name = "gip"

    def __init__(self, D: int, pfa: float = 1e-3, max_fraction: float = 0.25, threshold: float | None = None):
        self.pfa, self.max_fraction = float(pfa), float(max_fraction)
        self.threshold = float(gamma.ppf(1 - pfa, D) / gamma.ppf(0.5, D)) if threshold is None else float(threshold)
        self.info = {}
        self.xp = np

    def keep(self, X, S, valid) -> np.ndarray:
        v = np.flatnonzero(np.asarray(valid, bool))
        g = gip(np.asarray(X)[:, v].astype(np.complex128), xp=self.xp)
        score = np.zeros(np.asarray(X).shape[:2])
        score[:, v] = g / np.median(g, axis=1, keepdims=True)
        return apply_cap(score > self.threshold, score, valid, self.max_fraction)

    def keep_from_features(self, feats, valid) -> np.ndarray:
        """Same rule from snapshot_features() output (its GIP column), so GIP and AI share one pass."""
        score = 10 ** (np.asarray(feats[..., -2], float) / 10)
        score[:, ~np.asarray(valid, bool)] = 0.0
        return apply_cap(score > self.threshold, score, valid, self.max_fraction)


class AiCensor:
    """AI: a classifier (scripts/censor_train.py) scores how likely each snapshot holds a car; those
    at or above the trained threshold are removed."""

    name = "ai"

    def __init__(self, path, max_fraction: float = 0.25):
        with open(path, "rb") as f:  # your own trained model file (pickle: only load files you made)
            d = pickle.load(f)
        if d.get("feature_version") != FEATURE_VERSION:
            raise ValueError(f"{path}: trained with feature version {d.get('feature_version')}, "
                             f"this code uses {FEATURE_VERSION}: re-run scripts/censor_train.py")
        self.model, self.threshold = d["model"], float(d["threshold"])
        self.half_window, self.max_fraction = int(d["half_window"]), float(max_fraction)
        self.info = {k: d[k] for k in ("metrics", "trained_on", "gip_threshold") if k in d}
        self.xp = np

    def scores(self, X, S, valid) -> np.ndarray:
        feats = snapshot_features(X, S, valid, self.half_window, xp=self.xp)
        v = np.flatnonzero(np.asarray(valid, bool))
        p = np.zeros(feats.shape[:2])
        p[:, v] = self.model.predict_proba(feats[:, v].reshape(-1, feats.shape[-1]))[:, 1].reshape(len(feats), v.size)
        return p

    def keep(self, X, S, valid) -> np.ndarray:
        p = self.scores(X, S, valid)
        return apply_cap(p >= self.threshold, p, valid, self.max_fraction)

    def keep_from_features(self, feats, valid) -> np.ndarray:
        v = np.flatnonzero(np.asarray(valid, bool))
        p = np.zeros(feats.shape[:2])
        p[:, v] = self.model.predict_proba(feats[:, v].reshape(-1, feats.shape[-1]))[:, 1].reshape(len(feats), v.size)
        return apply_cap(p >= self.threshold, p, valid, self.max_fraction)


def build_censor(name: str, D: int, model_path=None, max_fraction: float = 0.25, gip_pfa: float = 1e-3, xp=np):
    """xp: array module for the GIP part (cupy = GPU); the classifier itself runs on the CPU."""
    if name == "gip":
        g = GipCensor(D, gip_pfa, max_fraction)
        g.xp = xp
        return g
    if name == "gip_tuned":
        ai = build_censor("ai", D, model_path, max_fraction)  # the tuned threshold lives in the same file
        if "gip_threshold" not in ai.info:
            raise SystemExit(f"{model_path} has no tuned GIP threshold: re-run scripts/censor_train.py")
        g = GipCensor(D, gip_pfa, max_fraction, threshold=ai.info["gip_threshold"])
        g.name, g.info, g.xp = "gip_tuned", {"trained_on": ai.info.get("trained_on", [])}, xp
        return g
    if name == "ai":
        if model_path is None or not Path(model_path).exists():
            raise SystemExit(f"AI censor model not found: {model_path} (run scripts/censor_train.py first)")
        c = AiCensor(model_path, max_fraction)
        c.xp = xp
        return c
    raise ValueError(f"unknown censor {name!r}")
