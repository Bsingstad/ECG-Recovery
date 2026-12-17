"""Training-free beat-template replication (re-implementation of the method
described by Hassannia, Reyna, Clifford and Sameni, Computing in Cardiology
2026, "Reconstruction of complete 12-lead ECGs from incomplete digitized ECG
printouts").

This is our Python re-implementation from the published description, not the
authors' code (their pipeline uses MATLAB functions of the OSET toolbox). Where
the description leaves a choice open, the choice made here is marked
``(choice)``.

1. **Limb-lead recovery.** Missing limb-lead samples that follow from observed
   limb leads (Einthoven/Goldberger) are filled in, so every limb lead is known
   for 5 s on the standard layout.
2. **Template replication.** R peaks are detected on lead II (the full-length
   rhythm strip). For every lead that is not fully observed, beat epochs are
   cut around the lead-II R peaks inside the lead's observed window. The epoch
   length is the longest RR interval in that window, split 1/3 before and 2/3
   after the R peak (choice). The epochs are combined by robust weighted
   averaging (Leski 2002: weights inversely proportional to each epoch's
   squared distance from the current average, iterated). The template is
   placed at every lead-II R peak in the lead's missing samples; where
   neighbouring copies overlap, samples are averaged with weights inversely
   proportional to the inter-beat variance of the template at that position.
   Samples covered by no copy get the template's median level (choice).
3. **R-peak realignment.** A per-lead offset ``delta`` (within +-20 ms,
   choice) is estimated by cross-correlating the replicated signal with the
   observed window and the replication is repeated at ``r_k + delta``.
4. **Null-space projection.** The 12-lead estimate is projected onto the
   8-dimensional space of signals that satisfy Einthoven/Goldberger,
   ``X <- P X`` with ``P = I - A' (A A')^-1 A``.

Finally observed samples are re-inserted, as for every method in this
package; on the standard layout this leaves the limb leads consistent up to
the quantisation of the observations.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..beats import detect_beats, refine_fiducials
from ..leads import LEADS, LIMB_FROM_I_II
from ..masking import independent_observations
from ..signal import contiguous_runs
from .base import Reconstructor

_LIMB = ("I", "II", "III", "aVR", "aVL", "aVF")


def constraint_projector() -> np.ndarray:
    """Orthogonal projector (12 x 12) onto signals satisfying the limb-lead
    relations (rows of A: each derived limb lead minus its I/II combination)."""
    rows = []
    for name in ("III", "aVR", "aVL", "aVF"):
        a = np.zeros(12)
        a[LEADS.index(name)] = 1.0
        ci, cii = LIMB_FROM_I_II[name]
        a[0] -= ci
        a[1] -= cii
        rows.append(a)
    A = np.array(rows)
    return np.eye(12) - A.T @ np.linalg.solve(A @ A.T, A)


def robust_weighted_average(epochs: np.ndarray, n_iter: int = 20, eps: float = 1e-12):
    """Leski (2002) robust weighted average of epochs ``(B, w)``; returns
    ``(template, weighted variance per sample)``."""
    v = epochs.mean(axis=0)
    w = np.full(len(epochs), 1.0 / len(epochs))
    for _ in range(n_iter):
        d = ((epochs - v) ** 2).sum(axis=1) + eps
        w = (1.0 / d) / (1.0 / d).sum()
        v_new = w @ epochs
        if np.allclose(v_new, v, atol=1e-9):
            v = v_new
            break
        v = v_new
    var = w @ (epochs - v) ** 2
    return v, var


class TemplateReplication(Reconstructor):
    """Beat-template replication with limb-lead recovery and null-space
    projection (see module docstring).

    Parameters
    ----------
    pre_frac : float
        Fraction of the epoch placed before the R peak.
    max_shift : float
        Largest realignment offset (s).
    fs : int
        Sampling rate (Hz).
    """

    name = "template_replication"

    def __init__(self, pre_frac: float = 1 / 3, max_shift: float = 0.02, fs: int = 500):
        self.pre_frac = float(pre_frac)
        self.max_shift = float(max_shift)
        self.fs = int(fs)
        self.P = constraint_projector()
        self.sos = butter(2, 0.5, btype="highpass", fs=self.fs, output="sos")

    # ------------------------------------------------------------- helpers
    def _fill_limb(self, ecg: np.ndarray, mask: np.ndarray):
        """Stage 1: limb samples determined by observed limb leads."""
        x8, m8 = independent_observations(ecg, mask)
        out, known = ecg.copy(), mask.copy()
        both = m8[:, 0] & m8[:, 1]
        for name, (a, b) in LIMB_FROM_I_II.items():
            k = LEADS.index(name)
            add = both & ~known[:, k]
            out[add, k] = a * x8[add, 0] + b * x8[add, 1]
            known[add, k] = True
        return out, known

    def _replicate(self, x: np.ndarray, obs: np.ndarray, peaks: np.ndarray, shift: int = 0):
        n = len(x)
        runs = contiguous_runs(obs)
        if not runs:
            return np.zeros(n)
        a_obs, b_obs = max(runs, key=lambda r: r[1] - r[0])
        inside = peaks[(peaks >= a_obs) & (peaks < b_obs)]
        rr = np.diff(inside)
        L = int(rr.max()) if len(rr) else int(np.median(np.diff(peaks))) if len(peaks) > 1 else self.fs
        pre = int(round(self.pre_frac * L))
        post = L - pre
        level = float(np.median(x[obs]))
        epochs = [x[p - pre + shift:p + post + shift] for p in inside
                  if p - pre + shift >= a_obs and p + post + shift <= b_obs]
        out = np.full(n, level)
        if not epochs:
            return out
        tmpl, var = robust_weighted_average(np.stack(epochs))
        wvar = 1.0 / (var + 1e-6)
        acc = np.zeros(n)
        wsum = np.zeros(n)
        for p in peaks:
            lo, hi = p - pre + shift, p + post + shift
            s0, s1 = max(lo, 0), min(hi, n)
            if s1 <= s0:
                continue
            acc[s0:s1] += wvar[s0 - lo:s1 - lo] * tmpl[s0 - lo:s1 - lo]
            wsum[s0:s1] += wvar[s0 - lo:s1 - lo]
        cov = wsum > 0
        out[cov] = acc[cov] / wsum[cov]
        return out

    def _realign(self, x, obs, rep, peaks) -> int:
        """Offset (samples) maximising the correlation of the replicated and
        observed signal in the observed window."""
        sh = int(self.max_shift * self.fs)
        best, best_s = -np.inf, 0
        xo = x[obs] - x[obs].mean()
        for s in range(-sh, sh + 1):
            r = np.roll(rep, s)[obs]
            r = r - r.mean()
            den = np.sqrt((xo * xo).sum() * (r * r).sum())
            c = (xo * r).sum() / den if den > 0 else -np.inf
            if c > best:
                best, best_s = c, s
        return best_s

    # ----------------------------------------------------------- predict
    def reconstruct(self, ecg_obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ecg = np.where(mask & np.isfinite(ecg_obs), ecg_obs, np.nan)
        ecg, known = self._fill_limb(ecg, mask & np.isfinite(ecg_obs))
        n = ecg.shape[0]
        ii = LEADS.index("II")
        out = np.where(known, ecg, 0.0)
        if not known[:, ii].all():
            for k in range(12):
                if known[:, k].any():
                    out[~known[:, k], k] = np.median(ecg[known[:, k], k])
            return out
        ref = sosfiltfilt(self.sos, ecg[:, ii])
        peaks = refine_fiducials(ref[:, None], detect_beats(ref[:, None], self.fs), self.fs)
        for k in range(12):
            obs = known[:, k]
            if obs.all() or not obs.any():
                continue
            x = np.where(obs, ecg[:, k], 0.0)
            rep = self._replicate(x, obs, peaks)
            if len(peaks) > 1:
                d = self._realign(x, obs, rep, peaks)
                if d != 0:
                    rep = self._shifted(x, obs, peaks, d)
            out[~obs, k] = rep[~obs]
        out = out @ self.P.T                                   # null-space projection
        return np.where(mask & np.isfinite(ecg_obs), ecg_obs, out)

    def _shifted(self, x, obs, peaks, d):
        """Replication with templates cut and placed at ``peaks + d``."""
        p = peaks + d
        p = p[(p >= 0) & (p < len(x))]
        return self._replicate(x, obs, p)
