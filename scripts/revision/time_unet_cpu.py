"""Single-core CPU inference time of the retrained U-Net (fold 10, first 200
records, one record per call), for comparison with ``timing.py``.

Run in the U-Net environment (KERAS_BACKEND=torch) on an otherwise idle machine:
    python scripts/revision/time_unet_cpu.py --model-dir cache/unet_fold
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import keras  # noqa: E402
from train_unet import SelfAttention1D, process_ecg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(REPO / "cache" / "unet_fold"))
    ap.add_argument("--rhythm", default="II,V1,V5", choices=["II,V1,V5", "II"])
    ap.add_argument("-n", type=int, default=200)
    args = ap.parse_args()
    data = np.load(REPO / "cache" / "ptbxl_v103_all.npy", mmap_mode="r")
    ids = np.load(REPO / "cache" / "ptbxl_v103_all_ids.npy")
    meta = pd.read_csv(REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv", index_col="ecg_id").loc[ids]
    rows = np.flatnonzero(meta.strat_fold.to_numpy() == 10)[: args.n]
    t0 = time.perf_counter()
    model = keras.saving.load_model(str(Path(args.model_dir) / "best_ecg_reconstruction_model.keras"),
                                    custom_objects={"SelfAttention1D": SelfAttention1D})
    t_load = time.perf_counter() - t0
    x0 = process_ecg(np.asarray(data[rows[:1]]), args.rhythm)
    model.predict(x0, verbose=0)                                  # warm-up
    tt = []
    for r in rows:
        x = process_ecg(np.asarray(data[[r]]), args.rhythm)
        t0 = time.perf_counter()
        model.predict(x, verbose=0)
        tt.append(time.perf_counter() - t0)
    res = {"n": len(rows), "device": "cpu", "torch_threads": torch.get_num_threads(), "load_s": t_load,
           "mean_s": float(np.mean(tt)), "median_s": float(np.median(tt)), "p95_s": float(np.percentile(tt, 95))}
    (REPO / "cache" / "revision" / "timing_unet_cpu.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
