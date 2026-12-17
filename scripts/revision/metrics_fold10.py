"""Score fold-10 predictions (``run_fold10.py`` and the retrained U-Net).

Scoring views (``ecgrecon.metrics``):

* ``unknown``  - samples of the independent leads that are neither observed
  nor determined by observed leads (main outcome; 3-rhythm layout: I at
  5-10 s and V2, V3, V4, V6 in their three hidden quarters);
* ``missing``  - every unobserved sample of all 12 leads (earlier outcome);
* ``*_shape``  - the same after a 0.67 Hz zero-phase high-pass of truth and
  prediction.

Statistics
----------
* pooled r / RMSE: per lead over all scored samples of all records, then the
  mean over leads;
* per-record r / RMSE: per record and lead over its scored samples, averaged
  over the scored leads of that record; summarised by median and IQR;
* paired differences (proposed minus comparator) with 95% percentile
  bootstrap intervals, resampling *patients* (2000 resamples);
* the share of records for which the proposed method has a lower per-record r.

The U-Net is scored as produced and after the same consistency step as every
other method (``unet_projected``): lead I is the least-squares combination of
the U-Net's five non-II limb outputs given the observed lead II, observed and
determined samples are re-inserted, and the dependent limb leads are
recomputed from I and II.

    python scripts/revision/metrics_fold10.py --setting 3rhythm
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgrecon.leads import INDEPENDENT_IDX, LEADS, LIMB_FROM_I_II
from ecgrecon.masking import apply_mask, determined_mask, independent_observations, paper_mask
from ecgrecon.methods.base import finalize
from ecgrecon.metrics import highpass

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "cache" / "ptbxl_v103_all.npy"
META = REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"
SCP = REPO / "ptb_xl" / "v103_meta" / "1.0.3_scp_statements.csv"
RHYTHM = {"3rhythm": ("II", "V1", "V5"), "IIonly": ("II",)}
UNET_DIR = {"3rhythm": REPO / "cache" / "unet_fold", "IIonly": REPO / "cache" / "unet_fold_IIonly"}
VIEWS = ("unknown", "missing", "unknown_shape", "shape")
#: ablation contrasts reported besides the comparisons with the proposed method
CONTRASTS = [("core_prior", "core_olsT"),          # population prior on the transform weights
             ("core_dower_prior", "core_olsT"),    # Dower-derived prior on the transform weights
             ("core_olsT", "core_ols"),            # prior on the baseline (shared-wander) regression
             ("core_olsT_residual", "core_olsT"),  # gated residual without transform prior
             ("unet_projected", "unet")]           # consistency step for the U-Net


# ------------------------------------------------------------ consistency
def consistency_project(pred12: np.ndarray, ecg_obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Least-squares lead-I estimate from the five non-II limb outputs given
    lead II, then the package's ``finalize`` (observations re-inserted,
    Einthoven/Goldberger exact)."""
    x8, m8 = independent_observations(ecg_obs, mask)
    ii = np.where(m8[:, 1], x8[:, 1], pred12[:, 1])
    num = np.zeros(len(pred12))
    den = 0.0
    for name, (a, b) in LIMB_FROM_I_II.items():
        if name == "II":
            continue
        num += a * (pred12[:, LEADS.index(name)] - b * ii)
        den += a * a
    est8 = np.column_stack([num / den, ii, pred12[:, 6:12]])
    return finalize(est8, x8, m8, ecg_obs, mask)


# ------------------------------------------------------------ statistics
def suff_stats(t: np.ndarray, p: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Per-record per-lead sufficient statistics ``(N, 12, 7)``:
    n, sum t, sum p, sum tt, sum pp, sum tp, sum squared error."""
    s = sel.astype(np.float64)
    tt, pp = t * s, p * s
    return np.stack([s.sum(1), tt.sum(1), pp.sum(1), (tt * t).sum(1), (pp * p).sum(1),
                     (tt * p).sum(1), (((t - p) ** 2) * s).sum(1)], axis=-1)


def r_rmse(S: np.ndarray):
    """Pearson r and RMSE from sufficient statistics (last axis)."""
    n, st, sp, stt, spp, stp, sse = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = stp - st * sp / n
        vt = stt - st * st / n
        vp = spp - sp * sp / n
        r = cov / np.sqrt(vt * vp)
        rmse = np.sqrt(sse / n)
    r = np.where(n > 0, r, np.nan)
    return r, np.where(n > 0, rmse, np.nan)


def summary(S: np.ndarray, rows=None) -> dict:
    """Pooled and per-record statistics of ``S`` (N, 12, 7) over ``rows``."""
    if rows is not None:
        S = S[rows]
    leads = np.flatnonzero(S[..., 0].sum(0) > 0)
    pr, prm = r_rmse(S[:, leads].sum(0))
    rr, rrm = r_rmse(S[:, leads])
    rec_r = np.nanmean(rr, axis=1)
    rec_rmse = np.nanmean(rrm, axis=1)
    q = lambda v: [float(np.nanpercentile(v, 25)), float(np.nanmedian(v)), float(np.nanpercentile(v, 75))]
    return {
        "n_records": int(S.shape[0]), "leads": [LEADS[j] for j in leads],
        "pooled_r_per_lead": pr.tolist(), "pooled_rmse_per_lead": prm.tolist(),
        "pooled_r": float(np.mean(pr)), "pooled_rmse": float(np.mean(prm)),
        "record_r_q": q(rec_r), "record_rmse_q": q(rec_rmse),
        "record_r_median_per_lead": np.nanmedian(rr, axis=0).tolist(),
        "record_rmse_median_per_lead": np.nanmedian(rrm, axis=0).tolist(),
    }


def _prep(S, rows, leads):
    """Rows' statistics of the scored leads and their per-record r and RMSE."""
    Sl = S[rows][:, leads]
    rr, rrm = r_rmse(Sl)
    return Sl.reshape(len(rows), -1), Sl.shape[1:], np.nanmean(rr, 1), np.nanmean(rrm, 1)


def _stats_for_bootstrap(P, w):
    """Pooled r, pooled RMSE, median per-record r and RMSE with row weights w
    (number of times each row is drawn)."""
    Sl, shape, rec_r, rec_rmse = P
    pr, prm = r_rmse((w @ Sl).reshape(shape))
    rep = np.repeat(np.arange(len(w)), w.astype(np.int64))
    return np.array([np.mean(pr), np.mean(prm), np.nanmedian(rec_r[rep]), np.nanmedian(rec_rmse[rep])])


def paired_bootstrap(Sa, Sb, patients, n_boot=2000, seed=0, rows=None) -> dict:
    """Patient-cluster percentile bootstrap of a - b for pooled r, pooled
    RMSE, median per-record r and median per-record RMSE. A drawn patient
    contributes all of its records, as often as it is drawn."""
    rows = np.arange(len(Sa)) if rows is None else np.asarray(rows)
    leads = np.flatnonzero(Sa[..., 0].sum(0) > 0)
    A, B = _prep(Sa, rows, leads), _prep(Sb, rows, leads)
    upat, inv = np.unique(patients[rows], return_inverse=True)
    G = len(upat)
    one = np.ones(len(rows))
    est = _stats_for_bootstrap(A, one) - _stats_for_bootstrap(B, one)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, 4))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(np.float64)
        boots[b] = _stats_for_bootstrap(A, w) - _stats_for_bootstrap(B, w)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ("pooled_r", "pooled_rmse", "median_record_r", "median_record_rmse")
    # share of records where a has lower per-record r than b
    return {**{k: {"estimate": float(e), "lo": float(l), "hi": float(h)}
               for k, e, l, h in zip(names, est, lo, hi)},
            "share_records_a_lower_r": float(np.mean(A[2] < B[2])),
            "n_patients": int(G), "n_boot": n_boot}


# ------------------------------------------------------------ strata
def strata(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    codes = meta.scp_codes.apply(ast.literal_eval)
    has = lambda cs: codes.apply(lambda d: any(c in d for c in cs)).to_numpy()
    af = has(["AFIB", "AFLT"])
    paced = has(["PACE"])
    ectopy = has(["PVC", "PAC", "SVARR", "BIGU", "TRIGU"])
    sinus = has(["SR", "SBRAD", "STACH", "SARRH"]) & ~af & ~paced & ~ectopy
    out = {"rhythm:sinus_no_ectopy": sinus, "rhythm:af_or_flutter": af,
           "rhythm:ectopic_beats": ectopy & ~af & ~paced, "rhythm:paced": paced}
    scp = pd.read_csv(SCP, index_col=0)
    diag = scp[scp.diagnostic == 1].diagnostic_class.to_dict()
    for cls in ("NORM", "MI", "STTC", "CD", "HYP"):
        out[f"superclass:{cls}"] = codes.apply(
            lambda d: any(diag.get(c) == cls for c in d)).to_numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="3rhythm", choices=list(RHYTHM))
    ap.add_argument("--reference", default="physio")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--artefact-mv", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=6, help="processes for the bootstrap")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse metrics/<label>.npz that are newer than the label's predictions")
    args = ap.parse_args()

    d = REPO / "cache" / "revision" / args.setting
    md = d / "metrics"
    md.mkdir(exist_ok=True)
    ids = np.load(d / "ecg_ids.npy")
    all_ids = np.load(str(DATA).replace(".npy", "_ids.npy"))
    data = np.load(DATA, mmap_mode="r")
    trows = np.searchsorted(all_ids, ids)
    N = len(ids)
    meta = pd.read_csv(META, index_col="ecg_id").loc[ids]
    patients = meta.patient_id.to_numpy().astype(np.int64)
    mask = paper_mask(5000, 1250, rhythm=RHYTHM[args.setting])
    indep = np.zeros(12, bool)
    indep[list(INDEPENDENT_IDX)] = True
    sel = {"unknown": ~determined_mask(mask) & indep, "missing": ~mask}

    src = {p.stem: p for p in sorted(d.glob("*.npy")) if p.stem != "ecg_ids"}
    up = UNET_DIR[args.setting] / "pred_fold10.npy"
    if up.exists():
        uid = np.load(UNET_DIR[args.setting] / "pred_fold10_ids.npy")
        assert np.array_equal(uid, ids), "U-Net rows do not match fold-10 rows"
        src["unet"] = up
    labels = list(src) + (["unet_projected"] if "unet" in src else [])
    reused = {}
    if args.reuse:
        for lab in labels:
            f, p = md / f"{lab}.npz", src["unet" if lab == "unet_projected" else lab]
            if f.exists() and f.stat().st_mtime > p.stat().st_mtime:
                z = np.load(f)
                if set(z.files) == set(VIEWS):
                    reused[lab] = {v: z[v] for v in VIEWS}
        if ("unet" in reused) != ("unet_projected" in reused):     # computed together
            reused.pop("unet", None), reused.pop("unet_projected", None)
        print("reusing:", sorted(reused), flush=True)
    preds = {lab: np.load(p, mmap_mode="r") for lab, p in src.items() if lab not in reused}
    if "unet" in preds:
        proj_mm = np.lib.format.open_memmap(UNET_DIR[args.setting] / "pred_fold10_projected.npy",
                                            mode="w+", dtype=np.float32, shape=(N, 5000, 12))
    stats = {lab: reused.get(lab) or {v: np.zeros((N, 12, 7)) for v in VIEWS} for lab in labels}
    art = np.zeros(N, bool)
    for c in range(0, N, 128):
        rr = np.arange(c, min(c + 128, N))
        t = np.asarray(data[trows[rr]], dtype=np.float64)
        art[rr] = np.nanmax(np.abs(t), axis=(1, 2)) > args.artefact_mv
        ht = highpass(t) if preds else None
        for lab, mm in preds.items():
            P = np.asarray(mm[rr], dtype=np.float64)
            variants = {lab: P}
            if lab == "unet":
                Pp = np.stack([consistency_project(p, apply_mask(x, mask), mask) for p, x in zip(P, t)])
                proj_mm[rr] = Pp
                variants["unet_projected"] = Pp
            for lv, Pv in variants.items():
                hp = highpass(Pv)
                for v in VIEWS:
                    base = "missing" if v == "shape" else v.replace("_shape", "")
                    a, b = (ht, hp) if v.endswith("shape") else (t, Pv)
                    stats[lv][v][rr] = suff_stats(a, b, np.broadcast_to(sel[base], t.shape))
        print(f"scored {rr[-1] + 1}/{N}", flush=True)
    for lab in labels:
        if lab not in reused:
            np.savez(md / f"{lab}.npz", **stats[lab])

    groups = {"all": np.arange(len(ids)), "excl_artefacts": np.flatnonzero(~art)}
    for name, m in strata(meta).items():
        groups[name] = np.flatnonzero(m)
    res = {"n_records": int(len(ids)), "n_patients": int(len(np.unique(patients))),
           "artefact_ecg_ids": ids[art].tolist(),
           "group_sizes": {g: int(len(r)) for g, r in groups.items()}, "summary": {}, "paired": {}}
    for g, rows in groups.items():
        res["summary"][g] = {lab: {v: summary(S[v], rows) for v in VIEWS} for lab, S in stats.items()}
    ref = args.reference
    others = [lab for lab in stats if lab != ref]
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = {(lab, g, v): ex.submit(paired_bootstrap, stats[ref][v], stats[lab][v], patients,
                                       args.n_boot, 0, groups[g])
                for lab in others for g in ("all", "excl_artefacts") for v in ("unknown", "missing")}
        for lab in others:
            res["paired"][f"{ref} - {lab}"] = {g: {v: futs[lab, g, v].result() for v in ("unknown", "missing")}
                                               for g in ("all", "excl_artefacts")}
            print("bootstrap", lab, flush=True)
        # direct contrasts between ablation variants (a - b)
        pairs = [(a, b) for a, b in CONTRASTS if a in stats and b in stats]
        futs = {(a, b, g): ex.submit(paired_bootstrap, stats[a]["unknown"], stats[b]["unknown"], patients,
                                     args.n_boot, 0, groups[g])
                for a, b in pairs for g in ("all", "excl_artefacts")}
        res["contrasts"] = {f"{a} - {b}": {g: {"unknown": futs[a, b, g].result()} for g in ("all", "excl_artefacts")}
                            for a, b in pairs}
    # per-record effect of the residual with and without the gate (vs the transform with prior)
    if all(k in stats for k in ("physio", "physio_ungated", "core_prior")):
        def rec_r(S):
            leads = np.flatnonzero(S[..., 0].sum(0) > 0)
            return np.nanmean(r_rmse(S[:, leads])[0], 1)
        base = rec_r(stats["core_prior"]["unknown"])
        res["residual_per_record"] = {}
        for lab in ("physio", "physio_ungated"):
            dd = rec_r(stats[lab]["unknown"]) - base
            res["residual_per_record"][lab] = {
                "share_lower": float(np.mean(dd < 0)), "n_lower_by_0.01": int((dd < -0.01).sum()),
                "n_lower_by_0.02": int((dd < -0.02).sum()), "min": float(np.nanmin(dd)),
                "percentiles_0.1_1_50_99": [float(np.nanpercentile(dd, q)) for q in (0.1, 1, 50, 99)]}
    (md / "summary.json").write_text(json.dumps(res, indent=1))
    for lab in stats:
        s = res["summary"]["all"][lab]["unknown"]
        print(f"{lab:>22}: unknown pooled r {s['pooled_r']:.3f} rmse {s['pooled_rmse']:.3f} "
              f"record r {s['record_r_q'][1]:.3f} [{s['record_r_q'][0]:.3f}, {s['record_r_q'][2]:.3f}]")


if __name__ == "__main__":
    main()
