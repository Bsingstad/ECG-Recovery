"""Usage: python scripts/revision/score_unet_seed1.py

Score the seed-1 U-Net runs on fold 10 exactly as metrics_fold10.py scores
the seed-42 runs, and compare: seed 1 vs seed 42, and proposed vs each seed.
Writes metrics/unet_seed1*.npz and metrics/seed1_comparison.json next to the
existing metrics (existing files are not changed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "revision"))
sys.path.insert(0, str(REPO / "src"))
import metrics_fold10 as M  # noqa: E402

out_all = {}
for setting, udir in [("3rhythm", "unet_fold_seed1"), ("IIonly", "unet_fold_IIonly_seed1")]:
    d = REPO / "cache" / "revision" / setting
    md = d / "metrics"
    ids = np.load(d / "ecg_ids.npy")
    all_ids = np.load(str(M.DATA).replace(".npy", "_ids.npy"))
    data = np.load(M.DATA, mmap_mode="r")
    trows = np.searchsorted(all_ids, ids)
    N = len(ids)
    meta = pd.read_csv(M.META, index_col="ecg_id").loc[ids]
    patients = meta.patient_id.to_numpy().astype(np.int64)
    mask = M.paper_mask(5000, 1250, rhythm=M.RHYTHM[setting])
    indep = np.zeros(12, bool)
    indep[list(M.INDEPENDENT_IDX)] = True
    sel = {"unknown": ~M.determined_mask(mask) & indep, "missing": ~mask}
    up = REPO / "cache" / udir
    assert np.array_equal(np.load(up / "pred_fold10_ids.npy"), ids)
    P_mm = np.load(up / "pred_fold10.npy", mmap_mode="r")

    labs = ("unet_seed1", "unet_seed1_projected")
    if all((md / f"{l}.npz").exists() for l in labs):
        stats = {l: dict(np.load(md / f"{l}.npz")) for l in labs}
    else:
        stats = {l: {v: np.zeros((N, 12, 7)) for v in M.VIEWS} for l in labs}
        for c in range(0, N, 128):
            rr = np.arange(c, min(c + 128, N))
            t = np.asarray(data[trows[rr]], dtype=np.float64)
            ht = M.highpass(t)
            P = np.asarray(P_mm[rr], dtype=np.float64)
            Pp = np.stack([M.consistency_project(p, M.apply_mask(x, mask), mask) for p, x in zip(P, t)])
            for lv, Pv in (("unet_seed1", P), ("unet_seed1_projected", Pp)):
                hp = M.highpass(Pv)
                for v in M.VIEWS:
                    base = "missing" if v == "shape" else v.replace("_shape", "")
                    a, b = (ht, hp) if v.endswith("shape") else (t, Pv)
                    stats[lv][v][rr] = M.suff_stats(a, b, np.broadcast_to(sel[base], t.shape))
            print(setting, f"scored {rr[-1] + 1}/{N}", flush=True)
        for l in labs:
            np.savez(md / f"{l}.npz", **stats[l])

    S = {"physio": dict(np.load(md / "physio.npz")), "unet": dict(np.load(md / "unet.npz")),
         "unet_projected": dict(np.load(md / "unet_projected.npz")), **stats}
    if setting == "IIonly":
        S["template_replication"] = dict(np.load(md / "template_replication.npz"))
    res = {"summary": {l: {v: M.summary(S[l][v]) for v in ("unknown", "unknown_shape", "missing")}
                       for l in S}, "paired_unknown": {}}
    pairs = [("unet_seed1", "unet"), ("physio", "unet"), ("physio", "unet_seed1"),
             ("unet_seed1_projected", "unet_projected")]
    for a, b in pairs:
        res["paired_unknown"][f"{a} - {b}"] = M.paired_bootstrap(S[a]["unknown"], S[b]["unknown"], patients)
        print(setting, a, "-", b, "done", flush=True)
    out_all[setting] = res
    (md / "seed1_comparison.json").write_text(json.dumps(res, indent=1))

for setting, res in out_all.items():
    print(f"\n=== {setting}: unknown samples (pooled r / pooled RMSE / median per-record r)")
    for l, s in res["summary"].items():
        u, sh = s["unknown"], s["unknown_shape"]
        print(f"  {l:22s} {u['pooled_r']:.3f} / {u['pooled_rmse']:.3f} / {u['record_r_q'][1]:.3f}"
              f"   shape pooled r {sh['pooled_r']:.3f}")
    for k, p in res["paired_unknown"].items():
        f = lambda m: f"{p[m]['estimate']:+.3f} [{p[m]['lo']:+.3f}, {p[m]['hi']:+.3f}]"
        print(f"  {k:40s} pooled r {f('pooled_r')}  median rec r {f('median_record_r')}"
              f"  a lower r in {100 * p['share_records_a_lower_r']:.0f}%")
