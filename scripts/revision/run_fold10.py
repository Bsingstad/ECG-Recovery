"""Run reconstruction methods on PTB-XL 1.0.3 fold 10 and save predictions.

Settings
--------
``3rhythm`` : standard 3x4 layout with rhythm strips II, V1, V5 (main task).
``IIonly``  : the same layout with lead II as the only rhythm strip.

Population priors are fitted on the training cache (random 2000 records of
folds 1-8, seed 0) without the 5 records removed in PTB-XL 1.0.3. Folds are
patient-wise, so no fold-10 patient contributes to any prior. All settings of
all methods were frozen before this script was run (selection on fold 9).

Output: ``cache/revision/<setting>/<label>.npy`` (float32, rows = fold-10
records in ascending ecg_id), ``<label>.json`` (settings, timing, gate
diagnostics for physio variants).

    python scripts/revision/run_fold10.py --setting 3rhythm --jobs 12
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ecgrecon.data import load_cached
from ecgrecon.masking import apply_mask, paper_mask
from ecgrecon.methods import load_method

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "cache" / "ptbxl_v103_all.npy"
META = REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"
OLS = {"prior_scale": 1e6, "wander_prior_scale": 1e6}   # both priors made negligible
OLS_T = {"prior_scale": 1e6}                              # lead-transform prior negligible

# label: (registry name, kwargs, fit on training data?)
METHODS = {
    "3rhythm": {
        "physio": ("physio", {}, True),
        "core_ols": ("patient_regression", OLS, True),
        "core_prior": ("patient_regression", {}, True),
        "core_ols_residual": ("physio", OLS, True),
        "core_olsT": ("patient_regression", OLS_T, True),
        "core_olsT_residual": ("physio", OLS_T, True),
        "core_dower_prior": ("patient_regression", {}, False),
        "physio_ungated": ("physio", {"gate": "none"}, True),
        "template_replication": ("template_replication", {}, False),
        "beat_template": ("beat_template", {}, True),
        "spatiotemporal_gauss": ("spatiotemporal_gauss", {}, True),
        "patient_fa": ("patient_fa", {}, True),
        "population_gaussian": ("population_gaussian", {}, True),
        "dower_dipole": ("dower_dipole", {}, True),
    },
    "IIonly": {
        "physio": ("physio", {"rhythm": ["II"]}, True),
        "core_prior": ("patient_regression", {"rhythm": ["II"]}, True),
        "template_replication": ("template_replication", {}, False),
        "population_gaussian": ("population_gaussian", {}, True),
    },
}
RHYTHM = {"3rhythm": ("II", "V1", "V5"), "IIonly": ("II",)}

_M = None
_MASK = None


def _init(m, mask):
    global _M, _MASK
    _M, _MASK = m, mask


def _run(x):
    t0 = time.perf_counter()
    p = _M.reconstruct(apply_mask(x, _MASK), _MASK).astype(np.float32)
    dt = time.perf_counter() - t0
    alpha = {int(k): float(v) for k, v in getattr(_M, "last_alpha", {}).items()}
    src = {int(k): v for k, v in getattr(_M, "last_gate_source", {}).items()}
    return p, dt, alpha, src


def fold10_rows():
    ids = np.load(str(DATA).replace(".npy", "_ids.npy"))
    meta = pd.read_csv(META, index_col="ecg_id").loc[ids]
    return np.flatnonzero(meta.strat_fold.to_numpy() == 10), ids


def training_set():
    data = np.load(DATA, mmap_mode="r")
    _, ids = fold10_rows()
    _, train_ids = load_cached("train", 2000)
    keep = np.isin(train_ids, ids)
    rows = np.searchsorted(ids, train_ids[keep])
    return np.asarray(data[np.sort(rows)], dtype=np.float64), int((~keep).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="3rhythm", choices=list(METHODS))
    ap.add_argument("-m", "--method", action="append", default=None)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = REPO / "cache" / "revision" / args.setting
    out.mkdir(parents=True, exist_ok=True)
    rows, ids = fold10_rows()
    if args.limit:
        rows = rows[: args.limit]
    data = np.load(DATA, mmap_mode="r")
    truth = np.asarray(data[rows], dtype=np.float64)
    np.save(out / "ecg_ids.npy", ids[rows])
    mask = paper_mask(5000, 1250, rhythm=RHYTHM[args.setting])
    train, n_removed = training_set()
    print(f"fold 10: {len(rows)} records; prior training set: {len(train)} (dropped {n_removed} removed in 1.0.3)",
          flush=True)

    for label in args.method or list(METHODS[args.setting]):
        spec, kw, use_train = METHODS[args.setting][label]
        t0 = time.time()
        m = load_method(spec, **kw).fit(train if use_train else None)
        t_fit = time.time() - t0
        t0 = time.time()
        with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(m, mask)) as ex:
            res = list(ex.map(_run, truth, chunksize=4))
        wall = time.time() - t0
        pred = np.stack([r[0] for r in res])
        np.save(out / f"{label}.npy", pred)
        info = {"label": label, "spec": spec, "kwargs": kw, "fit_on_train": use_train,
                "n_train": int(len(train)) if use_train else 0, "n_records": int(len(rows)),
                "fit_seconds": t_fit, "wall_seconds": wall, "jobs": args.jobs,
                "per_record_seconds_worker_mean": float(np.mean([r[1] for r in res])),
                "per_record_seconds_worker_median": float(np.median([r[1] for r in res])),
                "platform": platform.platform(), "processor": platform.processor()}
        if any(r[2] for r in res):
            info["gate_alpha"] = [r[2] for r in res]
            info["gate_source"] = [r[3] for r in res]
        (out / f"{label}.json").write_text(json.dumps(info))
        print(f"{label}: fit {t_fit:.1f} s, predict {wall:.1f} s wall "
              f"({info['per_record_seconds_worker_mean']:.3f} s/record per worker)", flush=True)


if __name__ == "__main__":
    main()
