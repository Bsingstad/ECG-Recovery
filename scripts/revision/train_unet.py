"""Retrain the U-Net of the original notebook on a patient-wise split.

Architecture, loss, optimiser, batch size, epochs and checkpointing are copied
from ``test-bench-ptb-xl-reconstruct-leads.ipynb`` (cells 8-18). The only
intended differences are

* the split: PTB-XL 1.0.3 ``strat_fold`` 1-8 = training, 9 = validation
  (checkpoint selection), 10 = test, instead of a random record-wise 70/10/20
  split of the 21,837 files of version 1.0.1;
* the backend: Keras 3 on PyTorch (CUDA) instead of Keras 3 on TensorFlow,
  because TensorFlow has no GPU support on native Windows. Layer definitions,
  initialisers and optimiser defaults are Keras', so the model is the same.

``--rhythm II`` trains the single-rhythm-lead variant: the input is the 12
masked leads plus the full lead II (13 channels) instead of 12 + V1, II, V5.

Usage (separate CUDA environment, KERAS_BACKEND=torch):
    python scripts/revision/train_unet.py --out-dir cache/unet_fold --epochs 100
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from keras import layers  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
QUARTILE = 1250


# ---------------------------------------------------------------- data
def process_ecg(x: np.ndarray, rhythm: str = "II,V1,V5") -> np.ndarray:
    """Notebook ``process_ecg`` for a batch ``(B, 5000, 12)``."""
    T = x.shape[1]
    extra = [6, 1, 10] if rhythm == "II,V1,V5" else [1]
    xi = x[:, :, list(range(12)) + extra].copy()
    xi[:, QUARTILE:, :3] = 0
    xi[:, np.r_[0:QUARTILE, 2 * QUARTILE:T], 3:6] = 0
    xi[:, np.r_[: 2 * QUARTILE, 3 * QUARTILE:T], 6:9] = 0
    xi[:, : 3 * QUARTILE, 9:12] = 0
    return xi


def batch_generator(data, rows, batch_size, rhythm):
    """Notebook ``batch_generator(generate_io(files))``: loops over ``rows``
    in a fixed order forever."""
    k = 0
    n = len(rows)
    while True:
        idx = [rows[(k + i) % n] for i in range(batch_size)]
        k = (k + batch_size) % n
        order = np.argsort(idx)                      # sorted reads from the memmap
        y = np.empty((batch_size, 5000, 12), np.float32)
        y[order] = data[np.asarray(idx)[order]]
        yield process_ecg(y, rhythm), y


# ---------------------------------------------------------------- model
@keras.saving.register_keras_serializable()
class SelfAttention1D(layers.Layer):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.query_dense = layers.Dense(channels)
        self.key_dense = layers.Dense(channels)
        self.value_dense = layers.Dense(channels)
        self.softmax = layers.Softmax(axis=-1)

    def call(self, inputs):
        q = self.query_dense(inputs)
        k = self.key_dense(inputs)
        v = self.value_dense(inputs)
        score = keras.ops.matmul(q, keras.ops.transpose(k, (0, 2, 1)))
        score = score / keras.ops.sqrt(keras.ops.cast(self.channels, "float32"))
        return keras.ops.matmul(self.softmax(score), v)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"channels": self.channels})
        return cfg


def build_unet_ecg(input_shape=(5000, 15)):
    C = layers
    inputs = keras.Input(shape=input_shape)
    e1 = C.ReLU()(C.BatchNormalization()(C.Conv1D(64, 3, padding="same")(inputs)))
    p1 = C.MaxPooling1D(2)(e1)
    e2 = C.ReLU()(C.BatchNormalization()(C.Conv1D(128, 3, padding="same")(p1)))
    p2 = C.MaxPooling1D(2)(e2)
    e3 = C.ReLU()(C.BatchNormalization()(C.Conv1D(256, 3, padding="same")(p2)))
    p3 = C.MaxPooling1D(2)(e3)
    e4 = C.ReLU()(C.BatchNormalization()(C.Conv1D(512, 3, padding="same")(p3)))
    e4 = SelfAttention1D(512)(e4)
    d1 = C.Conv1DTranspose(256, 3, strides=2, padding="same")(e4)
    d1 = C.Concatenate()([d1, e3])
    d1 = C.ReLU()(C.BatchNormalization()(C.Conv1D(256, 3, padding="same")(d1)))
    d2 = C.Conv1DTranspose(128, 3, strides=2, padding="same")(d1)
    d2 = C.Concatenate()([d2, e2])
    d2 = C.ReLU()(C.BatchNormalization()(C.Conv1D(128, 3, padding="same")(d2)))
    d3 = C.Conv1DTranspose(64, 3, strides=2, padding="same")(d2)
    d3 = C.Concatenate()([d3, e1])
    d3 = C.ReLU()(C.BatchNormalization()(C.Conv1D(64, 3, padding="same")(d3)))
    outputs = C.Conv1D(12, 1, activation="linear")(d3)
    return keras.Model(inputs, outputs)


class EpochLog(keras.callbacks.Callback):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        with open(self.path, "a") as f:
            f.write(json.dumps({"epoch": epoch + 1, "t": time.time() - self.t0,
                                **{k: float(v) for k, v in (logs or {}).items()}}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "cache" / "ptbxl_v103_all.npy"))
    ap.add_argument("--meta", default=str(REPO / "ptb_xl" / "v103_meta" / "1.0.3_ptbxl_database.csv"))
    ap.add_argument("--out-dir", default=str(REPO / "cache" / "unet_fold"))
    ap.add_argument("--rhythm", default="II,V1,V5", choices=["II,V1,V5", "II"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=None, help="debug: limit steps per epoch")
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data, mmap_mode="r")
    ids = np.load(args.data.replace(".npy", "_ids.npy"))
    meta = pd.read_csv(args.meta, index_col="ecg_id").loc[ids]
    fold = meta.strat_fold.to_numpy()
    rng = np.random.default_rng(args.seed)
    train_rows = rng.permutation(np.flatnonzero(fold <= 8)).tolist()   # one shuffle, as train_test_split
    val_rows = rng.permutation(np.flatnonzero(fold == 9)).tolist()
    test_rows = np.flatnonzero(fold == 10)
    n_in = 15 if args.rhythm == "II,V1,V5" else 13
    print(f"train {len(train_rows)}  val {len(val_rows)}  test {len(test_rows)}  input channels {n_in}", flush=True)

    keras.utils.set_random_seed(args.seed)
    ckpt = out / "best_ecg_reconstruction_model.keras"
    if not args.predict_only:
        model = build_unet_ecg((5000, n_in))
        model.compile(optimizer=keras.optimizers.AdamW(learning_rate=1e-4), loss="mse",
                      metrics=[keras.metrics.RootMeanSquaredError()])
        steps = len(train_rows) // args.batch
        vsteps = len(val_rows) // args.batch
        if args.max_steps:
            steps, vsteps = min(steps, args.max_steps), min(vsteps, args.max_steps)
        (out / "history.jsonl").unlink(missing_ok=True)
        model.fit(batch_generator(data, train_rows, args.batch, args.rhythm), steps_per_epoch=steps,
                  validation_data=batch_generator(data, val_rows, args.batch, args.rhythm),
                  validation_steps=vsteps, epochs=args.epochs,
                  callbacks=[keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss",
                                                             save_best_only=True, mode="min", verbose=1),
                             EpochLog(out / "history.jsonl")], verbose=2)

    best = keras.saving.load_model(str(ckpt), custom_objects={"SelfAttention1D": SelfAttention1D})
    pred = np.lib.format.open_memmap(out / "pred_fold10.npy", mode="w+", dtype=np.float32,
                                     shape=(len(test_rows), 5000, 12))
    t0 = time.time()
    for s in range(0, len(test_rows), 64):
        r = test_rows[s:s + 64]
        pred[s:s + len(r)] = best.predict(process_ecg(np.asarray(data[r]), args.rhythm), verbose=0)
    dt = time.time() - t0
    pred.flush()
    np.save(out / "pred_fold10_ids.npy", ids[test_rows])
    (out / "predict_timing.json").write_text(json.dumps({"n": int(len(test_rows)), "seconds": dt}))
    print(f"predicted {len(test_rows)} fold-10 records in {dt:.1f} s", flush=True)


if __name__ == "__main__":
    main()
