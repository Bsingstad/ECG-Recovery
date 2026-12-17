"""Sensitivity of the beat-locked residual to its settings.

Grid: morphology correlation threshold x maximum number of source beats, plus
the fallback gate weight used when no cross-validation pair exists. Scored on
``unknown`` samples. Run on the fold-9 development records (500, minus the 3
removed in PTB-XL 1.0.3) and, post hoc and not used for any choice, on fold 10.

    python scripts/revision/sensitivity.py --jobs 12
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_fold10 import suff_stats, summary  # noqa: E402
from run_fold10 import fold10_rows, training_set  # noqa: E402

from ecgrecon.data import load_cached  # noqa: E402
from ecgrecon.leads import INDEPENDENT_IDX  # noqa: E402
from ecgrecon.masking import apply_mask, determined_mask, paper_mask  # noqa: E402
from ecgrecon.methods import load_method  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
META = REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"
_M = None


def _init(m):
    global _M
    _M = m


def _run(x):
    mask = paper_mask()
    return _M.reconstruct(apply_mask(x, mask), mask).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    m103 = pd.read_csv(META, index_col="ecg_id")
    val, vids = load_cached("val", 500)
    val = val[np.isin(vids, m103.index)].astype(np.float64)
    rows, ids = fold10_rows()
    test = np.asarray(np.load(REPO / "cache" / "ptbxl_v103_all.npy", mmap_mode="r")[rows])  # float32
    train, _ = training_set()
    mask = paper_mask()
    indep = np.zeros(12, bool)
    indep[list(INDEPENDENT_IDX)] = True
    unk = np.broadcast_to(~determined_mask(mask) & indep, (5000, 12))

    grid = [{"corr_threshold": c, "n_match": n} for c in (0.8, 0.85, 0.9, 0.95) for n in (1, 2, 3, 4, 6)]
    grid += [{"gate_prior": g} for g in (0.0, 1.0)] + [{"residual": False}]
    res = []
    for kw in grid:
        m = load_method("physio", **kw).fit(train)
        row = {"kwargs": kw}
        for name, X in (("fold9_dev", val), ("fold10_posthoc", test)):
            with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(m,)) as ex:
                P = np.stack(list(ex.map(_run, X, chunksize=4)))
            S = np.concatenate([suff_stats(X[c:c + 100].astype(np.float64), P[c:c + 100].astype(np.float64), np.broadcast_to(unk, X[c:c + 100].shape))
                                for c in range(0, len(X), 100)])
            s = summary(S)
            row[name] = {"pooled_r": s["pooled_r"], "pooled_rmse": s["pooled_rmse"],
                         "median_record_r": s["record_r_q"][1], "median_record_rmse": s["record_rmse_q"][1]}
        res.append(row)
        print(json.dumps(row), flush=True)
    out = REPO / "cache" / "revision" / "sensitivity.json"
    out.write_text(json.dumps({"n_fold9": int(len(val)), "n_fold10": int(len(test)), "grid": res}, indent=1))


if __name__ == "__main__":
    main()
