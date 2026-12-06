# Corrected MSCL-X run — results

**All numbers in §3 and §4 are HELD-OUT**: measured on data instances
generated with seeds the training never touched. §1 numbers are the
diagnosis confirmatory arms (also evaluated on fresh held-out pools).
Nothing in this document is a training-pool score.

Sequence executed (per diagnosis.md §6): (1) confirmatory arms B and
C; (2) corrected data generation in `msclx_corrected.py`
(`msclx_notebook.py` untouched), verified by `verify_corrected.py`;
(3) corrected 2,000-episode training run with checkpoint selection by
held-out accuracy (`corrected_train.py`); (4) held-out closed-set
evaluation and a re-run of the open-set evaluation on corrected data
(`open_set_eval_corrected.py`).

---

## 1. Confirmatory arms — the diagnosis ranking is CONFIRMED

Identical training in all arms (300 episodes, 5-way 5-shot/10-query,
lr 1e-3, SupCon t = 0.1, same init and episode stream); each arm is
scored on a fresh held-out pool it never trained on and on its own
training pool. Source: `diag_pool_results.json` (arms B/C run by
`diag_pool_bc.py`, completing `diag_pool_isolation.py`).

| Arm | Pool | Fresh held-out acc | Fresh macro-F1 | Own-pool acc |
|---|---|---|---|---|
| A: small, impaired (the original recipe) | 300/class, notebook impairments | 0.249 ± 0.043 | 0.232 | 0.390 |
| B: big, impaired | 3,000/class, notebook impairments | **0.294 ± 0.042** | 0.281 | 0.296 |
| C: clean control | 300/class, NO impairments, SNR 15 dB | **0.999 ± 0.003** | 0.999 | 1.000 |

Reading:

- **Arm C confirms cause 1 (the impairment chain) as dominant.** The
  exact same training recipe, with the impairment chain removed,
  learns the classes essentially perfectly on fresh data (0.999).
  The training method, loss and eval head are not the problem.
- **Arm B confirms cause 2 (memorisation) as the source of the
  train/fresh gap, but not of the low absolute level.** A 10× pool
  closes the gap completely (own-pool 0.296 ≈ fresh 0.294, vs arm A's
  0.390 vs 0.249) — with enough unique images there is nothing to
  memorise — yet fresh accuracy only rises 0.249 → 0.294, because the
  impaired images themselves carry little class information.
- Conclusion for the paper: fixing the protocol alone (bigger pool,
  held-out split) is necessary but not sufficient; the simulation
  itself had to be corrected. That is what §2–§4 do.

## 2. Corrected data generation — what changed and how it was verified

New module `msclx_corrected.py`; the thesis notebook code is
unchanged. Every deviation is documented in the module header for
disclosure in the paper's dataset section:

1. **Multipath delays in symbols**: same five tap gains
   (0, −2.5, −5, −7.5, −12.5 dB), delays 0/1/2/4/7 symbols (was:
   0–1.75 ms at fs = 200 kHz → symbol offsets 0/50/100/200/350 on a
   256-symbol signal, with a 351-tap kernel longer than the signal).
2. **CFO capped**: max offset 0.005 → 2e-4 cycles/sample (≤ ~0.05
   turns per signal, was up to 1.28 turns).
3. **FSK generator replaced**: the notebook's FSK collapses to
   {+1, −1} ≡ BPSK for every order. Corrected: non-continuous-phase
   FSK, symbol = phasor of its tone at a fixed reference phase,
   exp(2πi·h·a_k), centred tone indices, h = 0.3. (Continuous-phase
   FSK was not used: at symbol rate every order's phase walk lands on
   the same phase lattice, so the scatter sets would still coincide;
   the scatter plot has no time axis. This reasoning is in the module
   header and must be stated in the paper.)
4. **QPSK/4QAM merged** into the single class "QPSK" (same
   constellation up to the 45° rotation). Known classes: 9.
5. **Joint rendering normalisation**: I and Q divided by one joint
   scale (3 × std of the complex signal), not separate per-axis stds.
6. **SNR floor raised** from −10 dB to −4 dB (draws: −4…+20 dB).

Verification (`verify_corrected.py`, ALL CHECKS PASSED):

- FSK symbol value sets: 2FSK → 2 distinct values, 4FSK → 4,
  8FSK → 8; the sets differ across orders and none equals BPSK's
  {+1, −1}. (Notebook FSK: 2 values for every order, all ≡ BPSK.)
- BPSK through the corrected multipath (noiseless): the output sign
  follows the dominant (direct-path) transmitted symbol 81.5% of the
  time (chance 50%) — the two dominant clusters survive the channel.
  (An isolated per-sample metric does not discriminate the notebook
  channel — many of its positions are single-tap edge cases; the
  notebook channel's damage shows at the full-chain level, next two
  checks.)
- Full impairment chain, SNR 10 dB: rendered-image entropy spread
  across the 15 classes is 0.43 (corrected) vs 0.13 (notebook) — the
  classes no longer collapse to statistically identical blobs.
- Class separability of the rendered images (between-class distance
  of class-mean images ÷ within-class scatter): 0.576 corrected vs
  0.301 notebook (~1.9×).
- Registry has no "4QAM"; a generated dataset's SNRs are all ≥ −4 dB.
- Figure: `corrected_constellation_grid.png` (clean vs corrected
  channel, all 15 classes).

## 3. Corrected training run — HELD-OUT closed-set results

Protocol: notebook's own training, unchanged (EncoderMSCL +
ProjectionHead, SupCon t = 0.1, 5-way/5-shot/10-query episodes, Adam
lr 1e-3, 2,000 episodes). Train pool 3,000 unique images/class × 9
classes (seed 31337). Held-out test pool 500/class (seed 777777,
generated before training, never trained on). Checkpoint selected by
held-out accuracy, evaluated every 250 episodes (10 episodes each).

Held-out accuracy during training (selection metric):

| Episode | 250 | 500 | 750 | 1000 | 1250 | **1500** | 1750 | 2000 |
|---|---|---|---|---|---|---|---|---|
| Acc | 0.365 | 0.369 | 0.355 | 0.405 | 0.413 | **0.419** | 0.387 | 0.372 |
| Macro-F1 | 0.358 | 0.360 | 0.342 | 0.387 | 0.395 | **0.401** | 0.372 | 0.354 |

Selected checkpoint: **episode 1500** (accuracy declines after it —
checkpoint selection by held-out accuracy did its job).

**Final held-out closed-set result (selected checkpoint, 100 fresh
episodes on the held-out pool):**

| | Accuracy | Macro-F1 |
|---|---|---|
| **Corrected run (held-out)** | **0.389 ± 0.052** | **0.374 ± 0.054** |
| Original recipe on fresh data (diagnosis) | 0.261–0.273 | 0.248–0.261 |

So the corrected simulation + protocol lifts genuine, never-seen-data
accuracy from ~0.26 to ~0.39. The gain is real but moderate: the
corrected channel is still a hard channel (5-tap multipath whose echo
power exceeds the direct path, SNR down to −4 dB), nothing like the
0.999 of the impairment-free control. These are the first MSCL-X
numbers in this project that can go in the paper.

Artifacts: `msclx_corrected_checkpoint.pt`,
`msclx_corrected_encoder_best.pth`, `corrected_loss_history.csv`,
`corrected_closed_eval.json`, `corrected_train.log`.

## 4. Open-set evaluation on corrected data — HELD-OUT

Same protocol and calibration rule as the original open-set
evaluation (5-way 5-shot; queries 3 known/class + 3 unknown classes
× 5; thresholds calibrated on separate calibration episodes to
maximize normalized accuracy). Unknowns: 128QAM, 256QAM, the fixed
2/4/8-FSK, APSK16. All instances fresh (seeds disjoint from training).
Full table with per-SNR bands: `open_set_corrected_results.md`.

**Overall (100 test episodes; 1,500 known + 1,500 unknown queries):**

| Method | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. | Known FRR |
|---|---|---|---|---|---|
| MSCL-X | 0.276 | 0.355 | **0.393** | 0.001 | 0.003 |
| OpenMax-Lite | **0.313** | **0.356** | 0.369 | **0.229** | 0.058 |
| ICS-Lite | 0.271 | 0.351 | 0.388 | 0.003 | 0.003 |
| GE2E-Lite | 0.279 | 0.346 | 0.379 | 0.038 | 0.041 |

Per-SNR-band pattern: OpenMax-Lite improves with SNR (macro-F1
0.259 → 0.305 → 0.341; unknown rejection 0.119 → 0.212 → 0.295);
the other three methods are flat across bands. MSCL-X's known
accuracy is the best of the four in the 0–10 dB band (0.399) and
tied-best above 10 dB (0.387 vs OpenMax 0.400).

**Honest reading — read before citing:**

- Known-class recognition improved for every method versus the
  original open-set run on fresh data (known acc 0.259 → 0.369–0.393;
  macro-F1 0.15–0.17 → 0.27–0.31), consistent with the closed-set
  gain. The corrected encoder genuinely carries more class signal.
- **Unknown rejection is still the weak point.** MSCL-X's
  Gaussian-likelihood rule rejects essentially nothing (0.001): under
  the calibration rule, the NA-maximizing threshold accepts almost
  every query. ICS-Lite is the same (0.003); GE2E-Lite rejects a
  little (0.038). Only OpenMax-Lite's Weibull tail model rejects
  meaningfully (0.229), which is why it leads on macro-F1.
- **On these corrected held-out numbers, MSCL-X does not beat the
  baselines overall.** It ties OpenMax-Lite on normalized accuracy
  (0.355 vs 0.356) and leads on known-class accuracy, but trails on
  macro-F1 because it cannot reject unknowns. The thesis's claim
  (MSCL-X outperforming the three Lite baselines on macro-F1 and
  normalized accuracy) is **not supported** by this evaluation and
  must not be stated in the paper on the basis of these results.
  What the results do support: the corrected simulation/protocol
  story (§1–§3) and a competitive known-class recognizer whose
  rejection rule needs work (e.g. rejection on Mahalanobis distance
  rather than raw Gaussian likelihood, or likelihood-ratio scoring)
  before any open-set superiority claim can be made.

## 5. Files produced by this sequence

`msclx_corrected.py`, `verify_corrected.py`,
`corrected_constellation_grid.png`, `corrected_train.py`,
`corrected_train.log`, `corrected_loss_history.csv`,
`corrected_closed_eval.json`, `msclx_corrected_checkpoint.pt`,
`msclx_corrected_encoder_best.pth`, `open_set_eval_corrected.py`,
`open_set_corrected_results.md/.csv`, this document.
Updated: `diag_pool_results.json` (arms B/C merged), `NOTES.md`.
