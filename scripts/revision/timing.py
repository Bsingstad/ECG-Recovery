"""Single-process run time per record (fold 10, first 200 records).

Times file reading (wfdb, 500 Hz record) and reconstruction separately.
Reconstruction includes high-pass filtering, beat detection, the per-record
fits and the consistency step; fitting the population prior (once) is
reported separately. Run on an otherwise idle machine.

    python scripts/revision/timing.py
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecgrecon.masking import apply_mask, paper_mask  # noqa: E402
from ecgrecon.methods import load_method  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_fold10 import fold10_rows, training_set

    import wfdb

    rows, ids = fold10_rows()
    rows = rows[:200]
    meta = pd.read_csv(REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv", index_col="ecg_id")
    root = REPO / "ptb_xl" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
    t_read, sigs = [], []
    for e in ids[rows]:
        t0 = time.perf_counter()
        sig, _ = wfdb.rdsamp(str(root / meta.loc[e, "filename_hr"]))
        t_read.append(time.perf_counter() - t0)
        sigs.append(sig)
    train, _ = training_set()
    mask = paper_mask()
    res = {"n": len(rows), "read_s": {"mean": float(np.mean(t_read)), "median": float(np.median(t_read))},
           "machine": platform.platform(), "processor": platform.processor(), "threads": 1}
    for name in ("physio", "patient_regression", "template_replication", "beat_template"):
        t0 = time.perf_counter()
        m = load_method(name).fit(None if name == "template_replication" else train)
        t_fit = time.perf_counter() - t0
        tt = []
        for x in sigs:
            o = apply_mask(x, mask)
            t0 = time.perf_counter()
            m.reconstruct(o, mask)
            tt.append(time.perf_counter() - t0)
        res[name] = {"fit_s": t_fit, "mean_s": float(np.mean(tt)), "median_s": float(np.median(tt)),
                     "p95_s": float(np.percentile(tt, 95))}
        print(name, res[name], flush=True)
    (REPO / "cache" / "revision" / "timing.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
