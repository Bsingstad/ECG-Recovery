"""Waveform features in the hidden windows (fold 10).

For every record, beats are detected on the observed rhythm strips and the QRS
onset and offset (J point) are located on the median rhythm-strip beat, by a
spatial-velocity threshold. These time points come from observed data only and
are applied identically to the true and the reconstructed signal.

For every lead with unknown samples (3-rhythm layout: I, V2, V3, V4, V6),
the beats whose window [-200, +500] ms lies entirely in unknown samples are
averaged sample-wise (median beat), separately for truth and each method, and
measured:

* ``qrs``  - QRS peak-to-peak amplitude (onset to offset);
* ``st60`` - level at J + 60 ms minus the isoelectric level (mean of
  onset - 30 ms to onset - 10 ms);
* ``t``    - signed T-wave amplitude: the largest deviation from the
  isoelectric level in [J + 80 ms, J + 360 ms] (limited to 0.7 RR after
  the R peak).

Output: ``cache/revision/<setting>/clinical.npz`` with arrays
``<method>_<feature>`` of shape (N, 12) (NaN where not measured) and
``clinical_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from ecgrecon.beats import detect_beats, refine_fiducials
from ecgrecon.leads import INDEPENDENT_IDX, LEADS
from ecgrecon.masking import determined_mask, paper_mask

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "cache" / "ptbxl_v103_all.npy"
META = REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"
RHYTHM = {"3rhythm": ("II", "V1", "V5"), "IIonly": ("II",)}
FS = 500
PRE, POST = int(0.2 * FS), int(0.5 * FS)
FEATURES = ("qrs", "st60", "t")
SOS = butter(2, 0.5, btype="highpass", fs=FS, output="sos")


def qrs_bounds(med: np.ndarray):
    """QRS onset/offset (sample index within the beat window) from the median
    rhythm-strip beat ``(PRE+POST, k)``."""
    v = np.sqrt((np.diff(med, axis=0, prepend=med[:1]) ** 2).sum(axis=1))
    v = uniform_filter1d(v, int(0.01 * FS))
    r = PRE
    core = v[r - int(0.06 * FS): r + int(0.06 * FS)]
    th = 0.15 * core.max()
    on = r - int(0.02 * FS)
    while on > r - int(0.12 * FS) and v[on] > th:
        on -= 1
    off = r + int(0.04 * FS)
    while off < r + int(0.16 * FS) and v[off] > th:
        off += 1
    return on, off


def measure(beat: np.ndarray, on: int, off: int, rr: float) -> tuple[float, float, float]:
    iso = beat[on - int(0.03 * FS): on - int(0.01 * FS)].mean()
    qrs = beat[on:off + 1].max() - beat[on:off + 1].min()
    st60 = beat[off + int(0.06 * FS)] - iso
    t_end = min(off + int(0.36 * FS), PRE + int(0.7 * rr), len(beat) - 1)
    seg = beat[off + int(0.08 * FS): t_end + 1] - iso
    t = seg[np.argmax(np.abs(seg))] if len(seg) else np.nan
    return qrs, st60, t


def _record(args):
    truth, preds, unknown, rhythm_idx = args
    out = {lab: np.full((12, 3), np.nan) for lab in ["truth", *preds]}
    sig = sosfiltfilt(SOS, truth[:, rhythm_idx], axis=0)
    fid = refine_fiducials(sig, detect_beats(sig, FS), FS)
    if len(fid) < 3:
        return out, 0
    rr = float(np.median(np.diff(fid)))
    inner = fid[(fid - PRE >= 0) & (fid + POST <= len(truth))]
    med_r = np.median(np.stack([sig[f - PRE:f + POST] for f in inner]), axis=0)
    on, off = qrs_bounds(med_r)
    n_beats = 0
    for j in range(12):
        ok = [f for f in inner if unknown[f - PRE:f + POST, j].all()]
        if len(ok) < 2:
            continue
        n_beats += len(ok)
        for lab, x in [("truth", truth), *preds.items()]:
            beat = np.median(np.stack([x[f - PRE:f + POST, j] for f in ok]), axis=0)
            out[lab][j] = measure(beat, on, off, rr)
    return out, n_beats


def agreement(tv: np.ndarray, pv: np.ndarray) -> dict:
    ok = np.isfinite(tv) & np.isfinite(pv)
    d = pv[ok] - tv[ok]
    return {"n": int(ok.sum()), "bias": float(d.mean()), "sd": float(d.std(ddof=1)),
            "loa": [float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
            "mae": float(np.abs(d).mean()), "r": float(np.corrcoef(tv[ok], pv[ok])[0, 1])}


def summarise(F: dict, labels, rows) -> dict:
    res = {}
    t_qrs, t_st, t_t = (F[f"truth_{f}"][rows] for f in FEATURES)
    for lab in labels:
        p_qrs, p_st, p_t = (F[f"{lab}_{f}"][rows] for f in FEATURES)
        big = np.isfinite(t_qrs) & (t_qrs >= 0.1) & np.isfinite(p_qrs)
        ratio = p_qrs[big] / t_qrs[big]
        st = agreement(t_st.ravel(), p_st.ravel())
        ok = np.isfinite(t_st) & np.isfinite(p_st)
        tc, pc = np.abs(t_st[ok]) >= 0.1, np.abs(p_st[ok]) >= 0.1
        st["within_0.05mV"] = float(np.mean(np.abs(p_st[ok] - t_st[ok]) <= 0.05))
        st["dev0.1_sens"] = float(np.mean(pc[tc])) if tc.any() else None
        st["dev0.1_spec"] = float(np.mean(~pc[~tc])) if (~tc).any() else None
        st["dev0.1_n_true"] = int(tc.sum())
        po = (tc == pc).mean()
        pe = tc.mean() * pc.mean() + (1 - tc.mean()) * (1 - pc.mean())
        st["dev0.1_kappa"] = float((po - pe) / (1 - pe)) if pe < 1 else None
        tt = agreement(t_t.ravel(), p_t.ravel())
        okt = np.isfinite(t_t) & np.isfinite(p_t) & (np.abs(t_t) >= 0.1)
        tt["polarity_agreement_|T|>=0.1"] = float(np.mean(np.sign(p_t[okt]) == np.sign(t_t[okt])))
        inv = okt & (t_t < 0)
        tt["inverted_T_detected"] = float(np.mean(p_t[inv] < 0)) if inv.any() else None
        tt["n_inverted_true"] = int(inv.sum())
        res[lab] = {"qrs_ratio_q": [float(np.percentile(ratio, q)) for q in (25, 50, 75)],
                    "qrs_n": int(big.sum()), "qrs_agreement": agreement(t_qrs.ravel(), p_qrs.ravel()),
                    "st60": st, "t": tt}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="3rhythm", choices=list(RHYTHM))
    ap.add_argument("-m", "--method", action="append",
                    default=None, help="labels in cache/revision/<setting> or unet / unet_projected")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N records")
    ap.add_argument("--reuse", action="store_true",
                    help="keep the features of labels already in clinical.npz; compute only new labels")
    args = ap.parse_args()
    d = REPO / "cache" / "revision" / args.setting
    unet_dir = REPO / "cache" / ("unet_fold" if args.setting == "3rhythm" else "unet_fold_IIonly")
    labels = args.method or ["physio", "core_prior", "template_replication", "beat_template",
                             "unet", "unet_projected"]
    paths = {}
    for lab in labels:
        p = {"unet": unet_dir / "pred_fold10.npy",
             "unet_projected": unet_dir / "pred_fold10_projected.npy",
             "unet_seed1": Path(f"{unet_dir}_seed1") / "pred_fold10.npy"}.get(lab, d / f"{lab}.npy")
        if p.exists():
            paths[lab] = p
    labels = list(paths)
    ids = np.load(d / "ecg_ids.npy")
    if args.limit:
        ids = ids[: args.limit]
    all_ids = np.load(str(DATA).replace(".npy", "_ids.npy"))
    data = np.load(DATA, mmap_mode="r")
    trows = np.searchsorted(all_ids, ids)
    mask = paper_mask(5000, 1250, rhythm=RHYTHM[args.setting])
    indep = np.zeros(12, bool)
    indep[list(INDEPENDENT_IDX)] = True
    unknown = ~determined_mask(mask) & indep
    rhythm_idx = [LEADS.index(k) for k in RHYTHM[args.setting]]
    N = len(ids)
    prev = {}
    if args.reuse and args.limit is None and (d / "clinical.npz").exists():
        z = np.load(d / "clinical.npz")
        if np.array_equal(z["ecg_ids"], ids):
            prev = {k: z[k] for k in z.files}
    todo = [lab for lab in labels if f"{lab}_qrs" not in prev]
    print("reusing:", [lab for lab in labels if lab not in todo], "computing:", todo, flush=True)
    mms = {lab: np.load(paths[lab], mmap_mode="r") for lab in todo}
    F = {f"{lab}_{f}": prev.get(f"{lab}_{f}", np.full((N, 12), np.nan))
         for lab in ["truth", *labels] for f in FEATURES}
    nb = prev.get("n_beats", np.zeros(N, int)).copy()
    with ProcessPoolExecutor(args.jobs) as ex:
        for c in (range(0, N, 128) if todo else []):
            rr = np.arange(c, min(c + 128, N))
            t = np.asarray(data[trows[rr]], dtype=np.float64)
            P = {lab: np.asarray(mm[rr], dtype=np.float64) for lab, mm in mms.items()}
            jobs = [(t[i], {lab: P[lab][i] for lab in todo}, unknown, rhythm_idx) for i in range(len(rr))]
            for i, (o, n) in zip(rr, ex.map(_record, jobs, chunksize=4)):
                nb[i] = n
                for lab, v in o.items():
                    for k, f in enumerate(FEATURES):
                        F[f"{lab}_{f}"][i] = v[:, k]
            print(f"{rr[-1] + 1}/{N}", flush=True)
    tag = "" if args.limit is None else "_debug"
    keep = {k: v for k, v in prev.items() if k not in F and k not in ("ecg_ids", "n_beats")}  # labels not requested
    np.savez(d / f"clinical{tag}.npz", ecg_ids=ids, n_beats=nb, **keep, **F)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from metrics_fold10 import strata  # same rhythm / superclass groups
    meta = pd.read_csv(META, index_col="ecg_id").loc[ids]
    groups = {"all": np.arange(N), **{g: np.flatnonzero(m) for g, m in strata(meta).items()}}
    res = {"n_records": N, "records_with_measurable_beats": int((nb > 0).sum()),
           "hidden_beats_total": int(nb.sum()),
           "summary": {g: summarise(F, labels, rows) for g, rows in groups.items()}}
    (d / f"clinical_summary{tag}.json").write_text(json.dumps(res, indent=1))
    for lab in labels:
        s = res["summary"]["all"][lab]
        print(f"{lab:>22}: QRS ratio {s['qrs_ratio_q'][1]:.2f} [{s['qrs_ratio_q'][0]:.2f}, {s['qrs_ratio_q'][2]:.2f}] "
              f"ST60 bias {s['st60']['bias']:+.3f} LoA [{s['st60']['loa'][0]:+.3f}, {s['st60']['loa'][1]:+.3f}] "
              f"within 0.05 {s['st60']['within_0.05mV']:.2f} | T bias {s['t']['bias']:+.3f} "
              f"polarity {s['t']['polarity_agreement_|T|>=0.1']:.3f}")


if __name__ == "__main__":
    main()
