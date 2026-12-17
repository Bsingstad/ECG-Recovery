"""Build one float32 memmap with every PTB-XL 1.0.3 record (500 Hz, mV).

PTB-XL 1.0.3 removed 38 records of 1.0.1 whose signals duplicated other
records; the remaining 21,799 signal files are byte-identical between the two
versions (checked against the PhysioNet SHA256SUMS of both releases, see
``check_versions.py``). We therefore read the signals from the local 1.0.1
copy and use the 1.0.3 metadata (``ptb_xl/v103_meta/1.0.3_ptbxl_database.csv``).

Output: ``cache/ptbxl_v103_all.npy`` (N, 5000, 12) float32 and
``cache/ptbxl_v103_all_ids.npy`` (ecg_id, sorted ascending).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
META103 = REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"
ROOT101 = REPO / "ptb_xl" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"


def load_meta103() -> pd.DataFrame:
    return pd.read_csv(META103, index_col="ecg_id")


def _read(path: str) -> np.ndarray:
    import wfdb

    sig, _ = wfdb.rdsamp(path)
    return sig.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=str(REPO / "cache" / "ptbxl_v103_all.npy"))
    args = ap.parse_args()
    meta = load_meta103().sort_index()
    ids = meta.index.to_numpy()
    paths = [str(ROOT101 / p) for p in meta.filename_hr]
    out = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float32, shape=(len(ids), 5000, 12))
    with ProcessPoolExecutor(args.jobs) as ex:
        for k, sig in enumerate(ex.map(_read, paths, chunksize=64)):
            out[k] = sig
            if k % 2000 == 0:
                print(k, flush=True)
    out.flush()
    np.save(args.out.replace(".npy", "_ids.npy"), ids)
    print("done", out.shape)


if __name__ == "__main__":
    main()
