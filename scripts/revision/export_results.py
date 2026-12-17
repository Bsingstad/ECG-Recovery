"""Copy the summary result files of the revision analyses into results/revision/.

Only small text files are copied (JSON summaries, training history, timings);
prediction arrays stay in cache/ and can be regenerated with the scripts.

    python scripts/revision/export_results.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
C = REPO / "cache"
OUT = REPO / "results" / "revision"


def main() -> None:
    files = {}
    for setting in ("3rhythm", "IIonly"):
        d = C / "revision" / setting
        files[d / "metrics" / "summary.json"] = f"{setting}/metrics_summary.json"
        files[d / "clinical_summary.json"] = f"{setting}/clinical_summary.json"
        for p in d.glob("*.json"):
            if not p.stem.startswith("clinical"):
                files[p] = f"{setting}/runs/{p.name}"          # per-method timing and gate diagnostics
    for name, sub in (("unet_fold", "3rhythm"), ("unet_fold_IIonly", "IIonly")):
        for f in ("history.jsonl", "predict_timing.json"):
            files[C / name / f] = f"{sub}/unet_{f}"
    files[C / "revision" / "legacy" / "legacy_summary.json"] = "legacy/legacy_summary.json"
    files[C / "revision" / "sensitivity.json"] = "sensitivity.json"
    files[C / "revision" / "timing.json"] = "timing.json"
    files[C / "revision" / "timing_unet_cpu.json"] = "timing_unet_cpu.json"
    n = 0
    for src, rel in files.items():
        if src.exists():
            dst = OUT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
        else:
            print("missing:", src.relative_to(REPO))
    print(f"copied {n} files to {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
