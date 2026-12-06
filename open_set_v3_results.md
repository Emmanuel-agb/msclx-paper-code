# MSCL-X open-set evaluation v3 — open-set-aware retrained encoder

Checkpoint: `msclx_openset_encoder_best.pth` (selected by held-out closed-set accuracy in openset_train.py; see openset_closed_eval.json).  
Protocol: identical to open_set_eval_corrected.py / open_set_eval_v2.py — same pools, same episodes (seed 1234), same calibration rule (threshold maximizing normalized accuracy on 30 separate calibration episodes). Test episodes: 100, scored exactly once per method. ALL methods re-run against the NEW encoder (shared-encoder protocol).  

## Overall (held-out test, 1,500 known + 1,500 unknown queries)

| Method | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR |
|---|---|---|---|---|---|
| MSCL-X V4 Mahalanobis + Weibull tail | 0.246 | 0.334 | 0.369 | 0.005 | 0.001 |
| MSCL-X V0 raw-likelihood (v1 rule) | 0.252 | 0.334 | 0.367 | 0.027 | 0.013 |
| OpenMax-Lite | 0.240 | 0.327 | 0.361 | 0.001 | 0.000 |
| ICS-Lite | 0.255 | 0.337 | 0.369 | 0.039 | 0.022 |
| GE2E-Lite | 0.241 | 0.333 | 0.367 | 0.015 | 0.007 |

## What changed vs the FROZEN corrected encoder (same test episodes)

Reference: open_set_corrected_results.md / open_set_v2_results.md. Closed-set held-out accuracy also fell: 0.389 ± 0.052 (frozen) → 0.355 ± 0.064 (retrained, checkpoint episode 1250; openset_closed_eval.json).

| Method | Macro-F1 frozen → v3 | Norm. Acc. frozen → v3 | Unknown Rej. frozen → v3 |
|---|---|---|---|
| MSCL-X V4 Mahalanobis + Weibull tail | 0.297 → 0.246 | 0.364 → 0.334 | 0.125 → 0.005 |
| MSCL-X V0 raw-likelihood (v1 rule) | 0.276 → 0.252 | 0.355 → 0.334 | 0.001 → 0.027 |
| OpenMax-Lite | 0.313 → 0.240 | 0.356 → 0.327 | 0.229 → 0.001 |
| ICS-Lite | 0.271 → 0.255 | 0.351 → 0.337 | 0.003 → 0.039 |
| GE2E-Lite | 0.279 → 0.241 | 0.346 → 0.333 | 0.038 → 0.015 |

## Per-SNR bands — MSCL-X with the V4 rule (MSCL-X's primary configuration)

| Scope | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR | Queries (K/U) |
|---|---|---|---|---|---|---|
| Overall | 0.246 | 0.334 | 0.369 | 0.005 | 0.001 | 1500/1500 |
| SNR < 0 dB | 0.222 | 0.296 | 0.325 | 0.010 | 0.006 | 317/311 |
| SNR 0-10 dB | 0.253 | 0.355 | 0.389 | 0.005 | 0.000 | 481/546 |
| SNR > 10 dB | 0.250 | 0.336 | 0.376 | 0.002 | 0.000 | 702/643 |

## Calibration diagnostics (calibration episodes only)

MSCL-X score AUROC (known vs unknown): V0 = 0.552, V4 = 0.484.  
Per-unknown-class AUROC of -min-MD (frozen encoder in v2: 128QAM/256QAM/APSK16 = 0.34-0.40, FSK = 0.62-0.76): 128QAM = 0.568, 256QAM = 0.541, 2FSK = 0.499, 4FSK = 0.587, 8FSK = 0.567, APSK16 = 0.584.  

Thresholds (calibrated on calibration episodes only): OpenMax-Lite = 0.0006; ICS-Lite = -1.1462; GE2E-Lite = 0.2459; V0 raw-likelihood (v1 rule) = -9.8036; V4 Mahalanobis + Weibull tail = 0.1326; GE2E-Lite w=5, b=-5.

## Verdict — read before citing

The open-set-aware retraining did NOT achieve its goal. MSCL-X with the V4 rule on the retrained encoder scores macro-F1 0.246 — below its own frozen-encoder score (0.297) and below OpenMax-Lite on the frozen encoder (0.313). It edges OpenMax-Lite re-run on the SAME retrained encoder (0.240), but that comparison is hollow: EVERY method degraded on the retrained encoder (the best macro-F1 on it is ICS-Lite's, by a hair), closed-set accuracy fell 0.389 → 0.355, and unknown rejection collapsed for both Weibull-tail rules (V4: 0.125 → 0.005; OpenMax: 0.229 → 0.001 — on calibration episodes the V4 score's AUROC is 0.484, i.e. chance, so no threshold can recover rejection). The thesis claim of MSCL-X outperforming the Lite baselines on macro-F1 and normalized accuracy remains UNSUPPORTED and must not be stated in the paper.
The one genuine, targeted improvement is in the embedding geometry the retraining aimed at: on calibration episodes, the QAM-continuation unknowns are no longer ANTI-separable — min-MD AUROC rose from 0.34-0.40 (frozen) to 0.54-0.57 (128QAM/256QAM) and 0.584 (APSK16). But the effect is weak (barely above chance), FSK separability fell over the same comparison (0.62-0.76 → 0.50-0.59), and the improvement did not survive contact with thresholded metrics. Reading: the pseudo-unknown hinge (lambda = 1, relative margin) pushed the intended geometry in the intended direction, but too weakly, and at a real cost to the encoder's overall class structure — plausibly because the push-away term competes with SupCon throughout training and because selection by closed-set accuracy cannot see the open-set damage. Any further attempt would need a design change (e.g. a smaller lambda, or two-stage training: SupCon first, open-set fine-tuning second), not more epochs of this objective.

