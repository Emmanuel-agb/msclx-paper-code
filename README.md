# MSCL-X Simulation Audit — Code

Code accompanying the paper by **Emmanuel Mawuli Agbator** (Rowan University, ECE):

> *A simulation audit of few-shot open-set modulation classification: how a miscalibrated synthetic channel hid the class signal, and the rejection rule that repairs Gaussian-prototype open-set recognition.*

## What this is

MSCL-X (Meta Supervised Contrastive Learning with Gaussian prototypes) is a
few-shot, open-set automatic modulation classification (AMC) method: a
convolutional encoder is trained episodically with a supervised contrastive
loss on constellation images, each class is represented by a Gaussian fitted
to a handful of support embeddings, and queries are classified — or rejected
as unknown — against those prototypes.

This repository is **not** the original MSCL-X release. It is an audit of the
simulation that the original thesis experiments were run on. The audit found
that the synthetic channel destroyed the class information before the model
ever saw it (see the corrections list below), that the evaluation protocol let
memorisation impersonate learning, and that the natural Gaussian-likelihood
rejection rule is worse than chance at separating known from unknown queries.
The paper corrects the simulation, re-runs everything under a fully held-out
protocol, and analyses a repaired rejection rule (Mahalanobis distance with
per-class Weibull tail normalisation, "V4"). With the corrected setup, MSCL-X
achieves the best normalised accuracy of the compared methods (0.364) and a
competitive macro-F1 (0.297 vs OpenMax-Lite's 0.313); two open-set-aware
retraining attempts reported in the paper did **not** improve on the frozen
corrected encoder, and are included here as documented negative results.

## Folder / file map

| File | What it is |
|---|---|
| `msclx_corrected.py` | **The paper's main code.** Corrected data generation (symbol generators, channel, constellation rendering). Every deviation from the original code is documented in its header. The encoder, projection head, SupCon loss and episodic protocol are imported unchanged from the original notebook code. |
| `corrected_train.py` | Corrected training run: 3,000 unique images/class (9 known classes), 2,000 episodes, checkpoint selected by held-out accuracy. Produces `msclx_corrected_encoder_best.pth` (selected at episode 1500). |
| `verify_corrected.py` | Sanity checks that each simulation correction does what the diagnosis requires (FSK distinctness, BPSK cluster survival, per-class entropy spread, QPSK/4QAM merge, SNR floor). Run this first. |
| `open_set_eval.py` | The original open-set evaluation harness and shared protocol code (episode construction, threshold calibration, metrics). The corrected runs reuse its protocol unchanged. |
| `open_set_eval_corrected.py` | Open-set evaluation of the corrected encoder on corrected data (the v1 rules: raw-likelihood MSCL-X vs OpenMax-Lite / ICS-Lite / GE2E-Lite). |
| `open_set_eval_v2.py` | Rejection-rule study on the frozen corrected encoder: variants V0–V6, including the paper's **V4** rule (Mahalanobis + per-class Weibull tail). |
| `open_set_eval_v2b.py` | The V7 fallback variant (Weibull tail on relative Mahalanobis distance), designed from calibration diagnostics only. |
| `explore_v2_cal.py` | Calibration-episodes-only exploration used to design the V4–V7 variants (candidate score AUROCs). Test episodes played no part in the design. |
| `diag_pool_isolation.py` | Confirmatory arms behind the audit section: A = 300/class impaired, B = 3,000/class impaired, C = 300/class with **no impairments** (clean control), identical training, each scored on a fresh pool and on its own pool. |
| `diag_pool_bc.py` | Follow-up that re-runs arms B and C only and merges them into the same results file. |
| `openset_train.py` | Negative result v3: open-set-aware retraining from scratch (SupCon + pseudo-unknown hinge, λ = 1.0, 2,000 episodes). Moved the targeted geometry but degraded everything else. |
| `finetune_v4.py` | Negative result v4: two-stage fine-tune of the frozen corrected encoder at small λ ({0.05, 0.1, 0.25}), predeclared selection on validation pools. Did not beat the frozen encoder. |
| `msclx_notebook.py` | **The ORIGINAL thesis simulation code, untouched.** This is the code the paper audits. It is included deliberately: the audit's findings are about this code, and the corrections in `msclx_corrected.py` are defined as deviations from it. |
| `diagnosis.md`, `corrected_run_results.md`, `open_set_v2_results.md`, `open_set_v3_results.md`, `open_set_v4_results.md` | The write-ups behind the paper's tables: `diagnosis.md` (the audit), `corrected_run_results.md` (confirmatory arms, held-out closed-set, v1 open-set), `open_set_v2_results.md` (rejection-rule study), `open_set_v3_results.md` / `open_set_v4_results.md` (the two negative results). |
| `requirements.txt` | Library versions used for the reported runs. |

No dataset files are included or needed: all data is synthetic and generated
on the fly by the code. No model checkpoints are shipped — training
(step 3 below) regenerates them.

## Setup

```bash
pip install -r requirements.txt
```

**Important — flat layout:** the scripts import each other as siblings and
`open_set_eval.py` loads the original notebook code by file path, so before
running anything, the original code already sits next to the scripts:

```bash
ls msclx_notebook.py   # already in place, no copy needed
```

(Run all commands from the repository root.)

## Reproducing the headline results

```bash
# 1. Verify the corrected simulation passes every audit check
python3 verify_corrected.py

# 2. Confirmatory arms (audit evidence): original recipe 0.249 fresh,
#    10x pool 0.294 fresh, no-impairment control 0.999 fresh
python3 diag_pool_isolation.py        # arms A, B, C
python3 diag_pool_bc.py               # optional: re-run arms B and C only

# 3. Train the corrected encoder (checkpoint selected by held-out accuracy;
#    writes msclx_corrected_encoder_best.pth)
python3 corrected_train.py

# 4. Open-set evaluation, v1 rules (corrected encoder, held-out episodes)
python3 open_set_eval_corrected.py --checkpoint msclx_corrected_encoder_best.pth

# 5. Calibration-only exploration behind the V4 rule's design
python3 explore_v2_cal.py

# 6. Rejection-rule study — V4 is the paper's configuration:
#    normalised accuracy 0.364 (best of four), macro-F1 0.297, rejection 0.125
python3 open_set_eval_v2.py

# 7. Negative results (optional; neither beats the frozen encoder)
python3 openset_train.py
python3 finetune_v4.py
```

Protocol guarantees, as reported in the paper: training, calibration and
test instances are generated from disjoint seeds; every rejection threshold
is calibrated on separate calibration episodes (maximising normalised
accuracy); test episodes are scored exactly once per configuration.

## Simulation corrections vs the original code

Each correction is documented in the header of `msclx_corrected.py` and
motivated in `diagnosis.md`:

1. **Multipath delays in symbols.** The original delays (specified for a
   200 kHz waveform) landed at symbol offsets 0/50/100/200/350 on a
   256-symbol signal, blending 2–4 independent symbols into every output
   sample. Corrected: same tap gains, delays at symbol offsets 0, 1, 2, 4, 7.
2. **Carrier frequency offset capped.** Original: up to ~1.28 full turns of
   rotation within one signal, erasing the absolute-angle cue that separates
   the PSK family. Corrected: at most ~0.05 turns per signal.
3. **FSK generator replaced.** The original produced symbols that are
   exactly +1 or −1 for 2/4/8-FSK alike — numerically identical to BPSK,
   which made a third of the open-set unknowns unrejectable in principle.
   Corrected: non-continuous-phase FSK with genuinely distinct tone phasors
   per order (continuous-phase FSK cannot work here: at symbol rate every
   order lands on the same phase lattice, and a scatter plot has no time
   axis). This representation choice is stated in the paper's dataset section.
4. **QPSK / 4QAM merged.** 4QAM is the QPSK constellation rotated by 45°;
   as separate classes they cap each other whenever rotation is present.
   The corrected registry has one 4-point class (9 known classes).
5. **Joint rendering normalisation.** The original normalised the I and Q
   axes by their separate per-image standard deviations, randomly stretching
   each image's geometry and discarding absolute amplitude. Corrected: one
   joint scale for both axes.
6. **SNR floor raised.** Original range reached −10 dB, so ~27% of images
   sat where the constellation is a noise blob whose only learnable content
   is a memorisable noise fingerprint. Corrected floor: −4 dB.

Not changed: the PSK / square-QAM / ASK / APSK generators, the cross-QAM
construction for non-square orders, the Doppler and IQ-imbalance settings
(the audit found them negligible/mild), and the model, loss and episodic
protocol themselves.

## Citation

The MSCL-X framework this work builds on is:

> Zhao, Wang, Peng & Yao, "Meta Supervised Contrastive Learning for
> Few-Shot Open-Set Modulation Classification With Signal Constellation,"
> *IEEE Communications Letters*, 28(4):837–841, 2024.
> DOI: [10.1109/LCOMM.2024.3363630](https://doi.org/10.1109/LCOMM.2024.3363630)

This repository accompanies Emmanuel Mawuli Agbator's follow-on audit paper,
which follows the Zhao et al. framework and contributes the simulation audit
and correction, the held-out evaluation protocol, and the rejection-rule
analysis. If you use this code, please cite both works.
