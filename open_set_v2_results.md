# MSCL-X open-set evaluation v2 — rejection-rule variants

Checkpoint: `msclx_corrected_encoder_best.pth` (FROZEN — only the rejection rule changes).  
Protocol: identical to open_set_eval_corrected.py — same pools, same episodes (seed 1234), same calibration rule (threshold maximizing normalized accuracy on 30 separate calibration episodes). Test episodes: 100, scored exactly once per variant.  
Baselines keep their v1 rules and v1 scores (open_set_corrected_results.md).  

## Overall (held-out test, 1,500 known + 1,500 unknown queries)

| Variant | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR | Cal AUROC |
|---|---|---|---|---|---|---|
| V0 raw-likelihood (v1 rule) | 0.276 | 0.355 | 0.393 | 0.001 | 0.003 | 0.488 |
| V1 Mahalanobis | 0.275 | 0.362 | 0.400 | 0.001 | 0.003 | 0.528 |
| V1b Mahalanobis score / LL pred | 0.276 | 0.355 | 0.393 | 0.001 | 0.003 | 0.528 |
| V2 likelihood-ratio | 0.277 | 0.354 | 0.391 | 0.007 | 0.005 | 0.513 |
| V3 energy (logsumexp LL) | 0.276 | 0.355 | 0.393 | 0.001 | 0.003 | 0.478 |
| V5 relative Mahalanobis | 0.278 | 0.361 | 0.398 | 0.014 | 0.007 | 0.646 |
| V4 Mahalanobis + Weibull tail | 0.297 | 0.364 | 0.388 | 0.125 | 0.029 | 0.616 |
| V6 per-class MD thresholds | 0.294 | 0.364 | 0.391 | 0.101 | 0.021 | 0.676 |
| V7 Weibull tail on relative MD | 0.279 | 0.364 | 0.401 | 0.018 | 0.003 | 0.487 |

Reference — v1 baselines (unchanged): OpenMax-Lite macro-F1 0.313 / NA 0.356 / known 0.369 / unk-rej 0.229; ICS-Lite 0.271 / 0.351 / 0.388 / 0.003; GE2E-Lite 0.279 / 0.346 / 0.379 / 0.038.

## Calibration-set score diagnostics (known vs unknown queries)

| Variant | AUROC | Known score mean ± std | Unknown score mean ± std | Frac. unknowns above known median |
|---|---|---|---|---|
| V0 raw-likelihood (v1 rule) | 0.488 | 277.03 ± 2.95 | 277.18 ± 2.56 | 0.542 |
| V1 Mahalanobis | 0.528 | -1.46 ± 0.90 | -1.57 ± 0.97 | 0.491 |
| V1b Mahalanobis score / LL pred | 0.528 | -1.46 ± 0.90 | -1.57 ± 0.97 | 0.491 |
| V2 likelihood-ratio | 0.513 | 2.98 ± 1.72 | 2.95 ± 1.42 | 0.536 |
| V3 energy (logsumexp LL) | 0.478 | 277.60 ± 3.18 | 277.86 ± 2.74 | 0.536 |
| V5 relative Mahalanobis | 0.646 | 0.34 ± 0.51 | 0.14 ± 0.38 | 0.258 |
| V4 Mahalanobis + Weibull tail | 0.616 | 0.85 ± 0.17 | 0.73 ± 0.30 | 0.367 |
| V6 per-class MD thresholds | 0.676 | 2.83 ± 1.55 | 1.86 ± 1.39 | 0.269 |
| V7 Weibull tail on relative MD | 0.487 | 0.89 ± 0.15 | 0.89 ± 0.16 | 0.520 |

## Per-SNR bands — best variant by held-out macro-F1 (V4 Mahalanobis + Weibull tail)

| Scope | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR | Queries (K/U) |
|---|---|---|---|---|---|---|
| Overall | 0.297 | 0.364 | 0.388 | 0.125 | 0.029 | 1500/1500 |
| SNR < 0 dB | 0.275 | 0.326 | 0.360 | 0.051 | 0.076 | 317/311 |
| SNR 0-10 dB | 0.286 | 0.354 | 0.374 | 0.126 | 0.023 | 481/546 |
| SNR > 10 dB | 0.313 | 0.384 | 0.410 | 0.160 | 0.011 | 702/643 |

Thresholds (calibrated on calibration episodes only): V0 raw-likelihood (v1 rule) = 255.5312; V1 Mahalanobis = -6.8798; V1b Mahalanobis score / LL pred = -6.8798; V2 likelihood-ratio = -8.0344; V3 energy (logsumexp LL) = 255.6450; V5 relative Mahalanobis = -2.0103; V4 Mahalanobis + Weibull tail = 0.2199; V6 per-class MD thresholds = 0.0000; V6 quantile level q = 0.96 (per-class taus in the run log / script); V7 (open_set_eval_v2b.py) = 0.0512.

V7 per-SNR bands (held-out): SNR < 0 dB — F1 0.280 / NA 0.349 / known 0.394 / unk-rej 0.010; SNR 0-10 dB — 0.270 / 0.352 / 0.383 / 0.031; SNR > 10 dB — 0.283 / 0.374 / 0.416 / 0.011.

## Verdict — read before citing

- **The rejection rule was genuinely broken and is now substantially
  fixed.** V4 (Mahalanobis distance + per-class Weibull tail) lifts
  MSCL-X from macro-F1 0.276 / NA 0.355 / unknown rejection 0.001
  (v1) to **0.297 / 0.364 / 0.125**, and V6 (per-class MD thresholds)
  is nearly identical (0.294 / 0.364 / 0.101). With V4, MSCL-X has
  the **best normalized accuracy of all methods** (0.364 vs
  OpenMax-Lite 0.356, ICS-Lite 0.351, GE2E-Lite 0.346).
- **But no variant beats OpenMax-Lite on macro-F1** (best MSCL-X
  0.297 vs OpenMax-Lite 0.313), because OpenMax still rejects more
  unknowns (0.229 vs 0.125) at an acceptable false-rejection cost.
  The thesis claim "MSCL-X outperforms the Lite baselines on
  macro-F1 AND normalized accuracy" is therefore **still not
  supported** on held-out data and must not be stated in the paper.
  What IS supported now: MSCL-X (with the V4 rule) leads on
  normalized accuracy and on known-class accuracy (V1/V7 reach
  0.400-0.401), and is competitive — not dominant — on macro-F1.
- V0's row reproduces the v1 numbers EXACTLY (0.276 / 0.355 /
  0.393 / 0.001, threshold 255.5312 identical), verifying the v2
  harness against the published v1 evaluation.

## Why the winning rule works — and why raw likelihood failed

All diagnostics below are from the calibration episodes.

1. **Raw likelihood measures the wrong thing in 128 dimensions.**
   A Gaussian log-likelihood is -0.5 x (log-determinant of the
   covariance + squared Mahalanobis distance) plus a constant. Each
   class covariance here is estimated from FIVE support embeddings,
   so it has rank at most 4 in a 128-d space; its log-determinant is
   set almost entirely by the 1e-3 shrinkage floor and by noise in
   the near-zero eigenvalues, not by the query. The result: on
   calibration data the raw-likelihood score is *worse than chance*
   at telling known from unknown (AUROC 0.488; unknowns average a
   HIGHER max-likelihood than genuine queries, 277.18 vs 277.03, and
   54% of unknowns score above the known median). The continuation
   unknowns (128QAM, 256QAM, APSK16) sit near the centre of the
   embedding distribution, where the broad, badly-estimated
   Gaussians pile up density, while genuine low-SNR queries scatter
   outward and get low likelihoods. Any monotone transform of the
   likelihood inherits this (energy/logsumexp V3: AUROC 0.478,
   identical test row to V0; likelihood-ratio V2: 0.513 — dividing
   by a background Gaussian cannot remove a bias that is inside
   every class term).
2. **Mahalanobis distance removes the volume term.** MD keeps only
   the standardized-distance part of the Gaussian, so classes no
   longer win or lose queries because of their estimated covariance
   volume. AUROC rises to 0.528 and, as a classifier, argmin-MD is
   slightly better than argmax-likelihood (held-out known accuracy
   0.400 vs 0.393). But a single global MD threshold still fails:
   each class's MD scale is different (each 5-shot covariance has a
   different spread), so the NA-optimal global threshold again lands
   at accept-everything (held-out rejection 0.001).
3. **Per-class tail normalisation is the missing ingredient.** V4
   converts a query's MD into a tail probability under ITS OWN
   predicted class's distance distribution (Weibull fit on
   calibration episodes, OpenMax's mechanism on MSCL-X's Gaussian
   distances). Distances are then comparable across classes, one
   global threshold becomes meaningful, and rejection rises from
   0.001 to 0.125 at a false-rejection cost of only 0.029. V6 —
   the same idea as hard per-class thresholds — lands in the same
   place (0.101 rejection, NA 0.364), confirming the mechanism
   rather than the specific Weibull form. V5 (relative MD,
   subtracting the background distance) is the best *unnormalised*
   score (cal AUROC 0.646) for the same underlying reason: it
   cancels the component of distance that is common to all classes.
   V7 shows the two ideas do NOT compose naively: putting a
   per-class Weibull CDF on top of relative MD destroys its ranking
   (cal AUROC 0.487; known and unknown score distributions become
   identical, 0.89 +/- 0.15 vs 0.89 +/- 0.16).
4. **The remaining gap is in the embeddings, not the rule.** On
   calibration data, the QAM-continuation unknowns are
   ANTI-separable under every support-geometry score tried (AUROC
   0.34-0.40 for 128QAM/256QAM/APSK16 vs pooled MD and centroid
   cosine): a clean 128QAM embedding sits closer to the 64QAM
   prototype than a noisy genuine 64QAM query does, so no threshold
   on any distance-to-prototype score can reject it without also
   rejecting genuine queries. FSK unknowns, by contrast, separate
   fine (AUROC 0.62-0.76). OpenMax-Lite's macro-F1 edge comes from
   the same tail mechanism applied to plain Euclidean MAV
   distances, whose per-class tails happen to separate slightly
   better on this encoder. Closing the last of the gap would
   require changing the encoder (retraining is out of scope here —
   the encoder was frozen by design), not a seventh scoring rule;
   further rule variants would be fishing on the test set, so the
   search stops here, with every variant reported.

