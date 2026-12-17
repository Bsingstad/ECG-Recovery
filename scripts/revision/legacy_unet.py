"""Secondary analysis: the original U-Net's saved test arrays (4,368 records).

Changes from ``scripts/compare_unet.py`` requested in review:

* excluded rows: the 500 fold-9 records used for development and tuning; the
  records removed in PTB-XL 1.0.3; and every record whose signal is
  bit-identical to a record in the U-Net's training/validation part (found by
  hashing the full 1.0.1 signals);
* the population prior is fitted on training-cache records whose *patient*
  has no record in the U-Net test set (not only records outside it);
* scores on ``unknown`` samples (main outcome) and ``missing`` samples, for
  the U-Net as saved and after the same consistency step as the proposed
  method (``unet_projected``), with patient-cluster bootstrap intervals.

    python scripts/revision/legacy_unet.py --jobs 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_fold10 import VIEWS, consistency_project, paired_bootstrap, suff_stats, summary  # noqa: E402

from ecgrecon.data import load_cached  # noqa: E402
from ecgrecon.leads import INDEPENDENT_IDX  # noqa: E402
from ecgrecon.masking import apply_mask, determined_mask, paper_mask  # noqa: E402
from ecgrecon.methods import load_method  # noqa: E402
from ecgrecon.metrics import highpass  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ROOT101 = REPO / "ptb_xl" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
META103 = REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"


def _hash(path: str) -> str:
    import wfdb

    sig, _ = wfdb.rdsamp(path)
    return hashlib.sha1(np.round(sig * 1000).astype(np.int64).tobytes()).hexdigest()


_M = None


def _init(m):
    global _M
    _M = m


def _run(x):
    mask = paper_mask()
    return _M.reconstruct(apply_mask(x, mask), mask).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", default=str(REPO / "original.npy"))
    ap.add_argument("--reconstructed", default=str(REPO / "reconstructed.npy"))
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = REPO / "cache" / "revision" / "legacy"
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(ROOT101 / "ptbxl_database.csv", index_col="ecg_id")
    m103 = pd.read_csv(META103, index_col="ecg_id")
    ids = pd.read_csv(REPO / "results" / "unet_test_ecg_ids.csv").ecg_id.to_numpy()
    test_set = set(ids.tolist())

    # identical signals across the whole of PTB-XL 1.0.1
    hf = out / "signal_hashes.csv"
    if not hf.exists():
        with ProcessPoolExecutor(args.jobs) as ex:
            h = list(ex.map(_hash, [str(ROOT101 / p) for p in meta.filename_hr], chunksize=64))
        pd.DataFrame({"ecg_id": meta.index, "sha1": h}).to_csv(hf, index=False)
    hashes = pd.read_csv(hf, index_col="ecg_id").sha1
    groups = hashes.groupby(hashes).groups
    dup_groups = [list(g) for g in groups.values() if len(g) > 1]
    twin_outside = {e for g in dup_groups for e in g if e in test_set and any(o not in test_set for o in g)}

    _, val_ids = load_cached("val", 500)
    excl = {
        "fold9_tuning_records": set(val_ids.tolist()) & test_set,
        "removed_in_1.0.3": test_set - set(m103.index),
        "identical_signal_in_unet_train_or_val": twin_outside,
    }
    excluded = set().union(*excl.values())
    keep = np.array([e not in excluded for e in ids])
    seen_patients = set(meta.loc[~meta.index.isin(test_set)].patient_id.astype(int))
    pid = meta.patient_id.astype(int)
    unseen = np.array([int(pid.loc[e]) not in seen_patients for e in ids])
    print({k: len(v) for k, v in excl.items()}, "excluded total", len(excluded), "kept", int(keep.sum()),
          "duplicate groups in 1.0.1:", len(dup_groups), flush=True)

    # population prior without any U-Net test patient
    train, train_ids = load_cached("train", 2000)
    test_patients = set(pid.loc[list(test_set)])
    ok = np.array([int(pid.loc[e]) not in test_patients and e in m103.index for e in train_ids])
    model = load_method("physio").fit(train[ok])
    del train
    print("prior records:", int(ok.sum()), flush=True)

    orig = np.load(args.original, mmap_mode="r")
    unet = np.load(args.reconstructed, mmap_mode="r")
    rows = np.flatnonzero(keep)
    N = len(rows)
    mask = paper_mask()
    indep = np.zeros(12, bool)
    indep[list(INDEPENDENT_IDX)] = True
    sel = {"unknown": ~determined_mask(mask) & indep, "missing": ~mask}
    labels = ("physio", "unet", "unet_projected")
    stats = {lab: {v: np.zeros((N, 12, 7)) for v in VIEWS} for lab in labels}
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(model,)) as ex:
        for c in range(0, N, 128):
            rr = np.arange(c, min(c + 128, N))
            t = np.asarray(orig[rows[rr]], dtype=np.float64)
            u = np.asarray(unet[rows[rr]], dtype=np.float64)
            P = {"physio": np.stack(list(ex.map(_run, t, chunksize=4))).astype(np.float64), "unet": u,
                 "unet_projected": np.stack([consistency_project(p, apply_mask(x, mask), mask)
                                             for p, x in zip(u, t)])}
            ht = highpass(t)
            for lab, Pv in P.items():
                hp = highpass(Pv)
                for v in VIEWS:
                    base = "missing" if v == "shape" else v.replace("_shape", "")
                    a, b = (ht, hp) if v.endswith("shape") else (t, Pv)
                    stats[lab][v][rr] = suff_stats(a, b, np.broadcast_to(sel[base], t.shape))
            print(f"{rr[-1] + 1}/{N}", flush=True)

    patients = np.array([int(pid.loc[e]) for e in ids[rows]])
    grp = {"eligible": np.arange(N), "eligible_unseen_patients": np.flatnonzero(unseen[rows])}
    res = {"exclusions": {k: sorted(int(x) for x in v) for k, v in excl.items()},
           "n_excluded": len(excluded), "group_sizes": {g: int(len(r)) for g, r in grp.items()},
           "prior_records": int(ok.sum()), "summary": {}, "paired": {}}
    for g, r in grp.items():
        res["summary"][g] = {lab: {v: summary(stats[lab][v], r) for v in VIEWS} for lab in labels}
        res["paired"][g] = {f"physio - {lab}": {v: paired_bootstrap(stats["physio"][v], stats[lab][v], patients,
                                                                   args.n_boot, rows=r)
                                                for v in ("unknown", "missing")}
                            for lab in ("unet", "unet_projected")}
    (out / "legacy_summary.json").write_text(json.dumps(res, indent=1))
    for g in grp:
        for lab in labels:
            s = res["summary"][g][lab]
            print(g, lab, {v: (round(s[v]["pooled_r"], 3), round(s[v]["pooled_rmse"], 3),
                               round(s[v]["record_r_q"][1], 3)) for v in ("unknown", "missing")})


if __name__ == "__main__":
    main()
