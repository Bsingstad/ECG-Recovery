---
title: 'ecgrecon: Reconstructing complete 12-lead ECGs from paper printouts'
tags:
  - ECG
  - electrocardiography
  - signal reconstruction
  - digital signal processing
  - Python
authors:
  - name: Bjørn-Jostein Singstad
    affiliation: "1, 2, 3, 4"
affiliations:
  - index: 1
    name: Department of Electrical Engineering and Computer Science, University of South-Eastern Norway, Horten, Norway
  - index: 2
    name: Vestfold Hospital Trust, Tønsberg, Norway
  - index: 3
    name: Akershus University Hospital, Lørenskog, Norway
  - index: 4
    name: Department of Informatics, University of Oslo, Oslo, Norway
date: 27 November 2026
bibliography: paper.bib
---

## Summary

Printed 12-lead electrocardiograms (ECGs) show most leads for only 2.5 of the 10 recorded seconds, together with one or more full-length rhythm strips. Digitising a scanned printout therefore recovers only a quarter of the signal for most leads. `ecgrecon` is a Python package that fills in the missing samples of the standard 3×4 printout from its rhythm strips (II, V1 and V5, or lead II alone). Each missing lead is predicted by a linear lead transform fitted in the record's own printed window, plus a baseline term and a gated beat-locked residual. The limb leads III, aVR, aVL and aVF are then computed from I and II, so the output satisfies the Einthoven and Goldberger definitions exactly. The package also contains the evaluation code: simulated printouts from PTB-XL [@wagner2020], scoring of only those samples that cannot be derived from the printout, patient-cluster bootstrap intervals, and comparison methods.

On PTB-XL, `ecgrecon` did not outperform our earlier U-Net [@motroen2026] retrained on a patient-wise split: in two training runs the U-Net had higher pooled correlation and lower error. `ecgrecon` better preserved QRS amplitude and ST level, but so did a simpler template-replication method (see Validation).

## Statement of Need

Many hospitals hold their older ECGs only as paper or scanned images. Digitisation recovers the printed segments, but models and analyses built for 10-s 12-lead signals cannot use these fragments directly. `ecgrecon` reconstructs the full signal from the printed fragments. It depends only on NumPy and SciPy, takes about 0.3 s per record on one CPU core, and needs little training data: the population prior on the transform weights is optional, and a generic prior that uses no training data worked as well. It is intended for research on ECG archives, where it can be used alongside or instead of a trained network, and for benchmarking reconstruction methods with patient-wise evaluation on PTB-XL.

## Features

- **Reconstruction methods**: the proposed method (`physio`) and its ablations, a beat-template method, a re-implementation of template replication [@hassannia2026] from its published description, and population baselines (Dower matrix [@dower1980], population Gaussian)
- **Physiological consistency**: observed samples are kept and the derived limb leads are computed from I and II; this step can also be applied to the output of other methods, including a neural network
- **Printout simulation**: the standard 3×4 layout with three rhythm strips (II, V1, V5) or with lead II only
- **Evaluation**: pooled and per-record Pearson correlation and RMSE on unknown samples, on all missing samples, or after high-pass filtering; per-lead and stratified results; patient-cluster bootstrap; scripts for QRS amplitude, ST level and T-wave polarity agreement
- **Patient-wise data handling**: uses the patient-wise folds of PTB-XL

## Implementation

For each missing lead $j$, the method predicts

$$\hat{x}_j(t) = \sum_{k}\sum_{\ell} w_{jk\ell}\, h_k(t-\ell) + b_j(t) + r_j(t),$$

where $h_k$ are the rhythm strips, $\ell \in \{-16, -8, 0, 8, 16\}$ samples (at 500 Hz) are the lags of a short FIR filter, $b_j$ is a baseline term and $r_j$ is a beat-locked residual.

- The weights $w_{jk\ell}$ (15 per lead with three rhythm strips) are fitted by Bayesian linear regression in the 2.5-s window where lead $j$ is printed. A population prior learned from training records can be used; its scale is chosen by the model evidence.
- The baseline term regresses the slow components of lead $j$ on those of the rhythm strips, with a prior on the coefficients, and extrapolates the remainder with an Ornstein–Uhlenbeck model. This prior is essential: without it, pooled correlation fell from 0.774 to 0.566.
- The residual adds the lead's own non-dipolar beat shape from up to three observed beats whose rhythm-strip morphology matches (correlation ≥ 0.9). It is scaled by a weight estimated by leave-one-beat-out prediction of the observed beats.
- Finally, observed samples are restored and the derived limb leads are computed from I and II.

Fitting the transform to each record extends patient-specific reconstruction from reduced lead sets [@scherer1989; @nelwan2004] to the printed layout, where the calibration window is part of the record. The package is written in Python with NumPy and SciPy and has no deep-learning dependencies.

## Comparison with Related Work

Our earlier U-Net [@motroen2026] predicts the full signal from simulated printouts. Retrained unchanged on PTB-XL folds 1–8, it reconstructs slow signal components, mainly baseline wander, better than `ecgrecon`; `ecgrecon`'s small advantage in median per-record correlation was within the variation between two U-Net training runs. Template replication [@hassannia2026] is a training-free method that replicates lead-specific beat templates at lead-II R peaks. Compared with it, `ecgrecon` fits a lead transform to each record and can use several rhythm strips. With three rhythm strips, `ecgrecon` had higher pooled and per-record correlation than our re-implementation of template replication. With lead II only, it had higher pooled correlation, but the re-implementation had the higher per-record correlation on 64% of records.

## Validation and Performance

We used PTB-XL version 1.0.3 [@wagner2022v103]: the population prior was fitted on folds 1–8, settings were fixed on fold 9, and results are for the 2,198 records (1,904 patients) of fold 10. Scores cover only unknown samples, those that cannot be derived from the printout (lead I from 5 to 10 s and the unprinted parts of V2, V3, V4 and V6).

| Fold 10, unknown samples | `ecgrecon` | Retrained U-Net (run 1 / run 2) |
|---|---|---|
| Pooled Pearson r | 0.773 | 0.843 / 0.833 |
| RMSE (mV) | 0.184 | 0.149 / 0.153 |
| Median per-record r | 0.939 | 0.927 / 0.936 |
| Pooled r after 0.67-Hz high-pass filtering | 0.964 | 0.936 / 0.931 |
| Median QRS amplitude ratio | 0.99 | 0.95 / 0.91 |
| ST level at J+60 ms within 0.05 mV | 89% | 78% / 80% |
| Lead II only: pooled r / median per-record r | 0.731 / 0.909 | 0.818 / 0.913 and 0.810 / 0.911 |
| Time per record, one CPU core | 0.28 s (after 54 s to fit the prior) | 0.055 s (after about 7 h of GPU training) |

The U-Net's higher pooled correlation (difference −0.070; 95% patient-cluster bootstrap interval −0.098 to −0.046) comes from slow components, mainly the extrapolated baseline (run 2: −0.060; −0.081 to −0.037). The difference in median per-record correlation (0.012 against run 1, 0.003 against run 2) is no larger than the difference between the two U-Net runs, so it is not an advantage of `ecgrecon`. Template replication matched `ecgrecon` on QRS amplitude and ST level. The printouts were simulated from digital recordings, so digitisation errors are not included, and the method has not been tested on other datasets.

## Availability and Reproducibility

- **Repository**: https://github.com/Bsingstad/ECG-Recovery
- **Installation**: `pip install .` from the repository (distribution name `ecgrecovery`, import name `ecgrecon`); Python 3.10 or later
- **Tests**: 47 tests in `tests/` (pytest, synthetic data)
- **Reproduction**: the scripts in `scripts/revision/` reproduce the analyses above; summary results are in `results/revision/`
- **Data**: the public PTB-XL dataset [@wagner2020; @wagner2022v103]
- **Documentation**: README and docstrings

## AI Usage Disclosure

This software was produced to a large extent with an AI coding assistant (Claude Haiku 4.5, Anthropic, via Claude Code, November 2026), under the direction of the author. The assistant designed and wrote the package, scripts, tests and documentation, proposed the candidate reconstruction methods, ran the experiments, and drafted this paper. The later analyses (retraining and scoring the U-Net, ablations, the lead-II-only setting, waveform features, timing) and the revision of this paper were done with Claude Opus 5.5 (Anthropic, via Claude Code, December 2026). The author is responsible for the accuracy and correctness of the software and of this paper.

<!-- TODO (author): state what you reviewed and verified yourself (code, results, text), consistent with the README and the BMC Research Notes manuscript; confirm the model used in November 2026. -->

## References
