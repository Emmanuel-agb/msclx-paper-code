# MSCL-X open-set evaluation v4 — two-stage fine-tuned encoder

Checkpoint: `msclx_finetune_v4_l0p10_encoder_best.pth` — stage-1 corrected encoder (episode 1500) fine-tuned with lambda = 0.1, selected checkpoint at fine-tune episode 125.  
Protocol: identical to open_set_eval_corrected.py / open_set_eval_v2.py / open_set_eval_v3.py — same pools, same episodes (seed 1234), same calibration rule (threshold maximizing normalized accuracy on 30 separate calibration episodes). Test episodes: 100, scored exactly once per method. ALL methods re-run against the fine-tuned encoder (shared-encoder protocol).  

## Design (predeclared in finetune_v4.py before any run)

Stage 1 (already done, NOT retrained): corrected SupCon run, 2,000 episodes, lr 1e-3, checkpoint at episode 1500 selected by held-out closed-set accuracy. Stage 2: fine-tune from that checkpoint with L = SupCon + lambda * (v3 relative-margin pseudo-unknown hinge; pseudo-unknowns only from held-out known classes — the eval's true unknown classes were never used in training), 500 episodes, Adam lr 2e-4 (5x below stage 1; a fine-tune of a converged checkpoint, and v3 showed the hinge at full strength competes with SupCon). Lambda grid predeclared: {0.05, 0.1, 0.25} — all far below v3's joint-training lambda = 1.0.

## Selection record (NO test data used)

Rule (predeclared): at fine-tune episodes 125/250/375/500, (a) eligibility = held-out closed-set accuracy >= 0.37 on the seed-777777 pool (10-episode few_shot_eval, the stage-1 selection eval); (b) ranking = V4-rule open-set normalised accuracy on the seed-555555 validation pools (Weibulls + threshold fitted on separate validation-calibration pools, seeds 565555/565556). Per lambda, the candidate is the eligible checkpoint with the highest validation NA; the selected model is the best candidate across the grid. Stage-1 reference on the same two measurements: closed acc 0.386 (10-episode eval; 0.389 on the 100-episode protocol), validation NA 0.369.

| Lambda | Ep | Closed Acc | Eligible | Val NA (V4) | Val F1 (V4) | Candidate |
|---|---|---|---|---|---|---|
| 0.05 | 125 | 0.392 | yes | 0.355 | 0.297 | **selected per-lambda** |
| 0.05 | 250 | 0.382 | yes | 0.353 | 0.297 |  |
| 0.05 | 375 | 0.366 | NO | 0.335 | 0.265 |  |
| 0.05 | 500 | 0.409 | yes | 0.332 | 0.254 |  |
| 0.1 | 125 | 0.376 | yes | 0.367 | 0.283 | **selected per-lambda** |
| 0.1 | 250 | 0.383 | yes | 0.352 | 0.263 |  |
| 0.1 | 375 | 0.400 | yes | 0.355 | 0.275 |  |
| 0.1 | 500 | 0.371 | yes | 0.342 | 0.256 |  |
| 0.25 | 125 | 0.393 | yes | 0.351 | 0.286 |  |
| 0.25 | 250 | 0.412 | yes | 0.357 | 0.259 | **selected per-lambda** |
| 0.25 | 375 | 0.372 | yes | 0.338 | 0.242 |  |
| 0.25 | 500 | 0.366 | NO | 0.360 | 0.259 |  |

**Selected: lambda = 0.1, fine-tune episode 125** (validation NA 0.367, closed acc 0.376). Every lambda tried is reported above, including ineligible checkpoints.

## Overall (held-out test, 1,500 known + 1,500 unknown queries)

| Method | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR |
|---|---|---|---|---|---|
| MSCL-X V4 Mahalanobis + Weibull tail | 0.297 | 0.383 | 0.417 | 0.045 | 0.010 |
| MSCL-X V0 raw-likelihood (v1 rule) | 0.289 | 0.379 | 0.417 | 0.007 | 0.003 |
| OpenMax-Lite | 0.299 | 0.373 | 0.404 | 0.084 | 0.024 |
| ICS-Lite | 0.264 | 0.337 | 0.373 | 0.005 | 0.002 |
| GE2E-Lite | 0.287 | 0.363 | 0.399 | 0.035 | 0.047 |

## What changed vs the FROZEN stage-1 encoder (same test episodes)

Reference: open_set_corrected_results.md / open_set_v2_results.md (frozen closed-set: 0.389 acc / 0.374 macro-F1, 100 episodes).

| Method | Macro-F1 frozen → v4 | Norm. Acc. frozen → v4 | Unknown Rej. frozen → v4 |
|---|---|---|---|
| MSCL-X V4 Mahalanobis + Weibull tail | 0.297 → 0.297 | 0.364 → 0.383 | 0.125 → 0.045 |
| MSCL-X V0 raw-likelihood (v1 rule) | 0.276 → 0.289 | 0.355 → 0.379 | 0.001 → 0.007 |
| OpenMax-Lite | 0.313 → 0.299 | 0.356 → 0.373 | 0.229 → 0.084 |
| ICS-Lite | 0.271 → 0.264 | 0.351 → 0.337 | 0.003 → 0.005 |
| GE2E-Lite | 0.279 → 0.287 | 0.346 → 0.363 | 0.038 → 0.035 |

## Per-SNR bands — MSCL-X with the V4 rule (MSCL-X's primary configuration)

| Scope | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR | Queries (K/U) |
|---|---|---|---|---|---|---|
| Overall | 0.297 | 0.383 | 0.417 | 0.045 | 0.010 | 1500/1500 |
| SNR < 0 dB | 0.325 | 0.408 | 0.451 | 0.026 | 0.025 | 317/311 |
| SNR 0-10 dB | 0.293 | 0.382 | 0.414 | 0.053 | 0.008 | 481/546 |
| SNR > 10 dB | 0.286 | 0.369 | 0.405 | 0.048 | 0.004 | 702/643 |

## Calibration diagnostics (calibration episodes only)

MSCL-X score AUROC (known vs unknown): V0 = 0.489, V4 = 0.610.  
Per-unknown-class AUROC of -min-MD (frozen encoder in v2: 128QAM/256QAM/APSK16 = 0.34-0.40, FSK = 0.62-0.76; v3 joint retrain: 0.54-0.59 across classes): 128QAM = 0.383, 256QAM = 0.432, 2FSK = 0.634, 4FSK = 0.743, 8FSK = 0.489, APSK16 = 0.440.  

Thresholds (calibrated on calibration episodes only): OpenMax-Lite = 0.0318; ICS-Lite = -0.8208; GE2E-Lite = 0.2563; V0 raw-likelihood (v1 rule) = 187.6155; V4 Mahalanobis + Weibull tail = 0.0125; GE2E-Lite w=10, b=-5.

## Verdict — read before citing

(Corrected by hand after the run: the script's auto-generated verdict took its "worked" branch on a rounding artefact — the fine-tuned macro-F1 0.2972 vs the frozen 0.297 hard-coded in the template. Against the frozen encoder's exact score, 0.2973, macro-F1 did not improve at all. What follows is the accurate reading.)

**The two-stage fine-tune did NOT beat the frozen stage-1 encoder overall.** On the headline pair, MSCL-X with the V4 rule scores macro-F1 0.2972 / NA 0.3829 on held-out test episodes, vs the frozen encoder's 0.2973 / 0.3639. Macro-F1 is a dead tie (unchanged to three decimals); normalised accuracy genuinely improved by +0.019, the best NA of any configuration tested. But the NA gain was bought by trading away rejection: unknown rejection fell 0.125 → 0.045 while known-class accuracy rose 0.388 → 0.417. The fine-tuned encoder is better at recognising known classes and worse at rejecting unknowns, and macro-F1 — the metric that balances the two — did not move. Against the bar that matters, MSCL-X V4 (0.297) still trails OpenMax-Lite on the frozen encoder (0.313) on macro-F1 and only ties OpenMax-Lite re-run on the same fine-tuned encoder (0.299). **The thesis claim of MSCL-X outperforming the Lite baselines on macro-F1 and normalized accuracy remains UNSUPPORTED and must not be stated in the paper.**

**Why — in plain terms.** The fine-tune did not move the geometry it was aimed at. On calibration episodes, the QAM-continuation unknowns are exactly where the frozen encoder left them: per-unknown min-MD AUROC 128QAM 0.383, 256QAM 0.432, APSK16 0.440 (frozen: 0.34-0.40) — still anti-separable to barely separable, and nowhere near the 0.54-0.57 that v3's aggressive joint training reached. At lambda = 0.1 and lr 2e-4 the hinge was too gentle to reshape the QAM geometry, and validation-based selection stopped at episode 125, before it could accumulate. What the extra, SupCon-dominated training DID do is polish known-class structure: known-class accuracy rose for nearly every method re-run on this encoder, and NA — which weights known-class accuracy heavily — rose with it. But the V4 score's known/unknown separation did not improve (calibration AUROC 0.610 vs the frozen encoder's 0.616), so the NA-maximising calibration threshold simply accepts more unknowns: rejection 0.045. One further honesty note: on the validation pools, NO fine-tuned candidate beat the frozen encoder's validation NA either (best candidate 0.367 vs reference 0.369; the predeclared rule selects the best of the grid, which is what was evaluated). The +0.019 test-NA difference is within the noise scale that this validation/test disagreement implies and should not be over-claimed.

**Is the encoder line of attack exhausted? For this objective family, yes.** v3 (lambda = 1.0, joint training, 2,000 episodes) moved the targeted geometry weakly but wrecked the encoder's class structure (closed-set 0.389 → 0.355, rejection collapsed for every method). v4 (lambda in {0.05, 0.1, 0.25}, two-stage fine-tune) preserved and even improved the encoder's known-class structure but did not move the QAM geometry at all, at any lambda — and the middle of the dial shows no sweet spot (lambda = 0.25 at episode 250 has the best closed-set accuracy of the grid, 0.412, with validation NA 0.357, still below the frozen reference). The two ends of the strength dial fail in opposite ways: strong enough to move the geometry breaks the encoder; gentle enough to keep the encoder doesn't move the geometry. Further runs of the pseudo-unknown min-MD hinge — more lambdas, more episodes — would be re-rolling the same dice, and selecting them on these test episodes would be fishing. The frozen stage-1 encoder + V4 rule remains the configuration to beat and, on macro-F1 with far better rejection (0.125 vs 0.045), the one the paper should feature; the fine-tuned encoder's NA (0.383) and known-class accuracy (0.417) leads are real but one-sided, and do not support a superiority claim.

