"""Write LaTeX table bodies for the revised manuscript from the result JSONs.

    python scripts/revision/make_tables.py --out <manuscript folder>/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
C = REPO / "cache" / "revision"

NAMES = {
    "physio": "Proposed method (full)",
    "core_olsT": "Patient transform, no prior on its weights",
    "core_olsT_residual": "\\quad + gated residual",
    "core_prior": "Patient transform + population prior",
    "core_dower_prior": "Patient transform, no training data$^{b}$",
    "physio_ungated": "Proposed, residual not gated",
    "core_ols": "Patient transform, no priors at all",
    "core_ols_residual": "\\quad + gated residual",
    "beat_template": "Beat-template variant (candidate)",
    "spatiotemporal_gauss": "Spatio-temporal Gaussian (candidate)",
    "patient_fa": "Patient factor analysis (candidate)",
    "template_replication": "Template replication$^{a}$",
    "unet": "U-Net, retrained on folds 1--8",
    "unet_projected": "\\quad + consistency step",
    "population_gaussian": "Population Gaussian",
    "dower_dipole": "Dower dipole",
}


def f3(x):
    return f"{x:.3f}"


def sgn(x, nd=3):
    """Signed number in LaTeX text mode; no sign when it rounds to zero."""
    s = f"{x:+.{nd}f}"
    if float(s) == 0:
        return f"{0:.{nd}f}"
    return ("$+$" if s[0] == "+" else "$-$") + s[1:]


def ci(d, k, nd=3):
    e = d[k]
    return f"{sgn(e['estimate'], nd)} [{sgn(e['lo'], nd)}, {sgn(e['hi'], nd)}]"


def iqr(q):
    return f"{q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}]"


#: row groups of Table 1 (separated by rules)
GROUPS = [["physio"],
          ["core_prior", "core_olsT", "core_olsT_residual", "core_dower_prior", "physio_ungated",
           "core_ols", "core_ols_residual"],
          ["unet", "unet_projected", "template_replication"],
          ["beat_template", "spatiotemporal_gauss", "patient_fa", "population_gaussian", "dower_dipole"]]


def main_table(summ, labels, view="unknown", group="all", paired_view="unknown"):
    S = summ["summary"][group]
    P = summ["paired"]
    lines = []
    starts = {g[0] for g in GROUPS[1:]}
    for lab in labels:
        if lab not in S:
            continue
        if lab in starts and lines:
            lines.append("\\midrule")
        s = S[lab][view]
        key = f"physio - {lab}"
        if lab == "physio":
            d = "reference"
        elif key in P:
            d = ci(P[key][group if group in P[key] else "all"][paired_view], "pooled_r")
        else:
            d = "--"
        lines.append(f"{NAMES.get(lab, lab)} & {f3(s['pooled_r'])} & {f3(s['pooled_rmse'])} & "
                     f"{iqr(s['record_r_q'])} & {d} \\\\")
    return "\n".join(lines)


def per_lead(summ, labels, view="unknown"):
    S = summ["summary"]["all"]
    leads = S["physio"][view]["leads"]
    head = " & " + " & ".join(leads) + " \\\\"
    rows = []
    for lab in labels:
        if lab in S:
            s = S[lab][view]
            rows.append(NAMES.get(lab, lab) + " & " + " & ".join(
                f"{r:.3f} / {e:.3f}" for r, e in zip(s["pooled_r_per_lead"], s["pooled_rmse_per_lead"])) + " \\\\")
    return head, "\n".join(rows)


def views_table(summ, labels, group="all"):
    S = summ["summary"][group]
    rows = []
    for lab in labels:
        if lab in S:
            cells = []
            for v in ("unknown", "unknown_shape", "missing", "shape"):
                s = S[lab][v]
                cells.append(f"{f3(s['pooled_r'])} / {f3(s['pooled_rmse'])} / {f3(s['record_r_q'][1])}")
            rows.append(NAMES.get(lab, lab) + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def strata_table(summ, labels):
    S = summ["summary"]
    groups = [g for g in S if ":" in g]
    rows = []
    for g in groups:
        n = summ["group_sizes"][g]
        name = g.split(":")[1].replace("_", " ")
        cells = [f"{S[g][lab]['unknown']['pooled_r']:.3f} / {S[g][lab]['unknown']['record_r_q'][1]:.3f}"
                 for lab in labels if lab in S[g]]
        rows.append(f"{name} & {n} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def clinical_table(cl, labels, group="all"):
    S = cl["summary"][group]
    rows = []
    for lab in labels:
        if lab not in S:
            continue
        s = S[lab]
        st, t = s["st60"], s["t"]
        sens = "--" if st["dev0.1_sens"] is None else f"{100 * st['dev0.1_sens']:.0f}"
        spec = "--" if st["dev0.1_spec"] is None else f"{100 * st['dev0.1_spec']:.0f}"
        rows.append(
            f"{NAMES.get(lab, lab)} & {s['qrs_ratio_q'][1]:.2f} [{s['qrs_ratio_q'][0]:.2f}, {s['qrs_ratio_q'][2]:.2f}] & "
            f"{sgn(st['bias'])} [{sgn(st['loa'][0])}, {sgn(st['loa'][1])}] & {100 * st['within_0.05mV']:.0f} & "
            f"{sens} / {spec} & {sgn(t['bias'])} [{sgn(t['loa'][0])}, {sgn(t['loa'][1])}] & "
            f"{100 * t['polarity_agreement_|T|>=0.1']:.1f} \\\\")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s3 = json.loads((C / "3rhythm" / "metrics" / "summary.json").read_text())
    main_labels = [lab for g in GROUPS for lab in g]
    (out / "t_main_unknown.tex").write_text(main_table(s3, main_labels))
    (out / "t_main_missing.tex").write_text(main_table(s3, main_labels, view="missing", paired_view="missing"))
    (out / "t_main_unknown_exart.tex").write_text(main_table(s3, main_labels, group="excl_artefacts"))
    head, body = per_lead(s3, main_labels)
    (out / "t_perlead_head.tex").write_text(head)
    (out / "t_perlead.tex").write_text(body)
    hm, bm = per_lead(s3, main_labels, view="missing")
    (out / "t_perlead_missing_head.tex").write_text(hm)
    (out / "t_perlead_missing.tex").write_text(bm)
    (out / "t_views.tex").write_text(views_table(s3, main_labels))
    strat_labels = ["physio", "core_prior", "beat_template", "template_replication", "unet", "unet_projected"]
    (out / "t_strata.tex").write_text(strata_table(s3, strat_labels))
    # paired bootstrap, all metrics
    rows = []
    for lab in main_labels:
        if f"physio - {lab}" not in s3["paired"]:
            continue
        a = s3["paired"][f"physio - {lab}"]["all"]["unknown"]
        rows.append(f"{NAMES.get(lab, lab)} & {ci(a, 'pooled_r')} & {ci(a, 'pooled_rmse')} & "
                    f"{ci(a, 'median_record_r')} & {100 * a['share_records_a_lower_r']:.1f} \\\\")
    (out / "t_paired.tex").write_text("\n".join(rows))
    # direct ablation contrasts
    cname = {"core_prior - core_olsT": "Population prior on the transform weights",
             "core_dower_prior - core_olsT": "Priors without training data (Dower transform prior, zero-mean baseline prior)",
             "core_olsT - core_ols": "Prior on the baseline regression",
             "core_olsT_residual - core_olsT": "Gated residual (no transform prior)",
             "unet_projected - unet": "Consistency step for the U-Net"}
    rows = []
    for k, name in cname.items():
        if k in s3.get("contrasts", {}):
            a = s3["contrasts"][k]["all"]["unknown"]
            e = s3["contrasts"][k]["excl_artefacts"]["unknown"]
            rows.append(f"{name} & {ci(a, 'pooled_r')} & {ci(e, 'pooled_r')} & {ci(a, 'median_record_r')} \\\\")
    (out / "t_contrasts.tex").write_text("\n".join(rows))
    p2 = C / "IIonly" / "metrics" / "summary.json"
    if p2.exists():
        s2 = json.loads(p2.read_text())
        (out / "t_IIonly.tex").write_text(main_table(s2, ["physio", "core_prior", "template_replication", "unet",
                                                          "unet_projected", "population_gaussian"]))
    for setting in ("3rhythm", "IIonly"):
        cp = C / setting / "clinical_summary.json"
        if cp.exists():
            cl = json.loads(cp.read_text())
            labs = ["physio", "core_prior", "beat_template", "template_replication", "unet", "unet_projected"]
            (out / f"t_clinical_{setting}.tex").write_text(clinical_table(cl, labs))
            for g in ("rhythm:af_or_flutter", "rhythm:ectopic_beats", "superclass:MI", "superclass:STTC"):
                (out / f"t_clinical_{setting}_{g.split(':')[1]}.tex").write_text(clinical_table(cl, labs, g))
    sp = C / "sensitivity.json"
    if sp.exists():
        sens = json.loads(sp.read_text())
        rows = []
        for g in sens["grid"]:
            kw = g["kwargs"]
            if "corr_threshold" in kw:
                name = f"threshold {kw['corr_threshold']}, at most {kw['n_match']} beats"
                if kw["corr_threshold"] == 0.9 and kw["n_match"] == 3:
                    name += " (used)"
            elif "gate_prior" in kw:
                name = f"fallback weight {kw['gate_prior']} (used: 0.5)"
            else:
                name = "no residual"
            cells = [f"{g[k]['pooled_r']:.3f} / {g[k]['pooled_rmse']:.3f} / {g[k]['median_record_r']:.3f}"
                     for k in ("fold9_dev", "fold10_posthoc")]
            rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
        (out / "t_sens.tex").write_text("\n".join(rows))
    lp = C / "legacy" / "legacy_summary.json"
    if lp.exists():
        L = json.loads(lp.read_text())
        rows = []
        gname = {"eligible": "All eligible", "eligible_unseen_patients": "Unseen patients"}
        for g in ("eligible", "eligible_unseen_patients"):
            n = L["group_sizes"][g]
            for k, lab in enumerate(("physio", "unet", "unet_projected")):
                s = L["summary"][g][lab]
                cells = [f"{s[v]['pooled_r']:.3f} / {s[v]['pooled_rmse']:.3f} / {s[v]['record_r_q'][1]:.3f}"
                         for v in ("unknown", "missing")]
                d = ("reference" if lab == "physio" else
                     ci(L["paired"][g][f"physio - {lab}"]["unknown"], "pooled_r"))
                first = f"{gname[g]} ({n:,})" if k == 0 else ""
                lname = {"physio": "Proposed", "unet": "U-Net (saved arrays)", "unet_projected": "\\quad + consistency step"}[lab]
                rows.append(f"{first} & {lname} & " + " & ".join(cells) + f" & {d} \\\\")
        (out / "t_legacy.tex").write_text("\n".join(rows))
    print("tables written to", out)


if __name__ == "__main__":
    main()
