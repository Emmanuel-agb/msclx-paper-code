# Diagnosis: why the MSCL-X encoder does not generalise

**Question.** The 2,000-episode encoder scores 0.826 accuracy on its own
3,000 training images but only ~0.26 on freshly generated images of the
same classes. This document establishes *why*, with controlled evidence,
before any re-run.

**Headline answer.** Two independent problems stack on top of each other:

1. **The training images themselves carry very little class information.**
   The impairment chain (multipath + carrier frequency offset) scrambles
   each constellation so heavily that, after impairments, the images of
   all 16 modulation classes are statistically almost identical diffuse
   blobs. There is a low ceiling on what *any* model could learn from
   this data, no matter how it is trained.
2. **On top of that low ceiling, the model memorised its training set.**
   Training recycled the same 3,000 fixed images for 2,000 episodes
   (~50 viewings each) with no held-out data ever checked, so most of
   the 0.826 "training accuracy" is recognition of specific images —
   including their individual noise patterns — not knowledge about
   modulation classes. Fresh images share the class but not the noise,
   so the score collapses to ~0.26.

Either problem alone would hurt. Together they fully explain the
observed numbers. Details and evidence below; experiment status and one
environment blocker are noted at the end.

---

## 1. Confusion analysis (existing checkpoint, notebook protocol)

Method: `diag_confusion.py` — 5-way 5-shot closed-set eval, Gaussian
prototypes + Mahalanobis (the notebook's own rule), global class labels
tracked. Fresh pool: seed 999, 300/class, 60 episodes (5,600 queries).
Training pool: seed 0 (regenerates the conv run's exact data), 30
episodes. Full matrices in `diag_confusion_results.json`.

**Fresh pool: accuracy 0.261 ± 0.051, macro-F1 0.248** (chance = 0.20).
Per-class accuracy is uniformly poor — BPSK 0.329, QPSK 0.241, 8PSK
0.209, 16PSK 0.262, 4QAM 0.290, 16QAM 0.187, 32QAM 0.200, 64QAM 0.191,
4ASK 0.376, 8ASK 0.320. Errors are *diffuse*: no single dominant
confusion pair; every class leaks into almost every other. The largest
structured cluster is the real-axis family:

| confusion | share of true class |
|---|---|
| 8ASK → BPSK | 16.1% |
| 4ASK → BPSK | 15.6% |
| BPSK → 4ASK | 14.8% |
| BPSK → 8ASK | 14.2% |

followed by mutual confusion inside the PSK family (QPSK↔8PSK ≈ 13%
each way, 8PSK↔16PSK ≈ 13%) and QPSK↔16QAM ≈ 12–13%.

**Training pool: accuracy 0.810, macro-F1 0.803** — near-diagonal. The
same evaluation rule, the same checkpoint: the only difference is
whether the images were in the training set. This rules out the
evaluation head (5-shot Gaussian prototypes) as the cause of the gap.

Reading: diffuse fresh-data confusion + clean training-data confusion
is the signature of (a) weak class signal in the images and (b)
instance memorisation — not of one fixable class pair.

## 2. Data inspection (what the images actually contain)

Method: `diag_data_inspection.py`; figure `diag_constellation_grid.png`
(clean vs impaired image of every class).

- **Multipath is applied at the wrong time scale.** The tap delays
  (0–1.75 ms at fs = 200 kHz) land at symbol offsets 0, 50, 100, 200,
  350 — but a "signal" here is only 256 symbols at 1 sample/symbol.
  Every output sample is therefore a weighted sum of **2–4 independent
  symbols** (mean 2.75). A clean BPSK signal, which has exactly 2
  constellation points, comes out of the multipath step with **36+
  distinct amplitude levels**. Summing independent symbols drives every
  class's distribution toward the same Gaussian-like cloud (central
  limit effect): PSK rings, QAM grids and ASK level patterns are all
  smeared into similar blobs. This also mechanically explains the
  BPSK↔ASK confusion cluster: after superposition, BPSK *is* a
  multi-level real-axis signal, i.e. it looks like ASK.
- **CFO rotates up to 1.28 full turns across one signal**
  (offset up to 0.005 cycles/sample × 256 samples). The rendered image
  pools all 256 symbols, so each PSK constellation is smeared into a
  ring/arc — absolute angle information is destroyed. (Doppler, by
  contrast, contributes 0.04 rad — negligible, ruled out.)
- **Image statistics confirm the homogenisation.** Occupied-bin
  fraction / histogram entropy per class, clean → impaired (SNR 10 dB):
  clean images differ clearly by class (entropy 3.55–5.30); impaired
  images are nearly identical for all 16 classes (entropy 5.34–5.50,
  occupied fraction 0.059–0.066). Visually (grid figure), every impaired
  image is the same diffuse blob; every clean image is crisp and
  class-distinct.
- **Structurally identical classes exist.**
  - *FSK ≡ BPSK.* With modulation index h = 0.5, the FSK generator's
    phase steps are π·bit, so every FSK symbol is exactly +1 or −1 —
    for 2FSK, 4FSK and 8FSK alike (verified numerically: 2 unique
    values in 10,000 symbols). After the impairment chain, the average
    FSK image differs from the average BPSK image by 0.004 on a ~0.5
    scale — indistinguishable. FSK classes are open-set *unknowns*, so
    half the unknown set is mathematically identical to a known class:
    unknown rejection near zero is guaranteed for them, independent of
    the encoder.
  - *QPSK ≡ 4QAM up to a 45° rotation* (verified: point angles
    {0,90,180,270} vs {45,135,225,315}). The only distinguishing cue is
    absolute angle, which the CFO smearing destroys. Both are known
    classes, capping each other's accuracy in any episode containing
    both.
- **A third of the data is near-pure noise.** SNR is drawn uniformly
  from {−10, −7, …, +20} dB, so ~27% of images sit at ≤ −1 dB where the
  constellation is essentially a noise blob. The open-set results show
  the consequence (known accuracy 0.18 below 0 dB vs 0.35 above 10 dB).
  Worse, a low-SNR training image's only distinctive content is its
  *specific noise pattern* — a fingerprint the network can memorise
  but that never recurs in fresh data. This is a concrete channel by
  which training accuracy inflates while fresh accuracy does not.

## 3. Pool-size isolation (partial — see status note)

Method: `diag_pool_isolation.py` — identical init and episode stream,
300 episodes, three arms. **Arm A (the current recipe: 300/class
impaired pool) completed:**

| arm | own-pool acc | fresh acc |
|---|---|---|
| A: 300/class, 300 episodes | 0.390 ± 0.041 | **0.249 ± 0.043** |
| reference: 300/class, 2,000 episodes (existing checkpoint) | 0.810–0.826 | 0.261–0.273 |

Two conclusions already follow. (i) The memorisation gap opens early:
after only 300 episodes the model is already 14 points better on images
it trained on than on fresh ones. (ii) **6.7× more training on the same
pool bought nothing on fresh data** (0.249 → ~0.26): extra episodes
only deepen memorisation. This rules out "undertrained — just train
longer" as the fix and is consistent with a data-imposed ceiling.

**Status / blocker.** Arms B (3,000/class big pool) and C (clean,
no-impairment control) were interrupted when a service restart wiped
the VM's system Python packages (torch, scikit-learn). scikit-learn
has been reinstalled into `~/workspace/.pylibs`; the torch reinstall
failed on a network timeout and a subsequent approval request timed
out, so it was **not** retried. Arms B and C remain the two
confirmatory experiments: B tests whether a 10× pool lifts fresh
accuracy at equal compute (isolating pool size), C tests whether
removing impairments restores learnability (isolating the impairment
chain). The ranking below is supported by the completed evidence; B
and C would sharpen the relative weight of causes 1 and 2, and should
be run once torch is restored, before the corrected full run.

## 4. Code review (learnability audit)

- **Fixed pool, no augmentation, no held-out split** (notebook Cells
  5/8/11–12): 3,000 pre-rendered images; episodes resample the same
  arrays; training and "evaluation" draw from the same pool. Each image
  is seen ~50 times over 2,000 episodes. A 0.42M-parameter CNN can
  memorise 3,000 fixed images outright. This is the protocol flaw that
  let memorisation substitute for learning — and hid it, because no
  fresh-data check existed until the open-set diagnostic.
- **Impairment parameters are waveform-scale, data is symbol-scale**
  (Cell 3): multipath delays and CFO range are plausible for an
  oversampled waveform but destructive at 1 sample/symbol (see §2).
  This is the single largest information-destroying step.
- **FSK generator bug** (Cell 2): h = 0.5 with uncentred symbol values
  collapses all FSK orders onto {±1}. The generator does not produce
  FSK constellations at all.
- **Per-image, per-axis std normalisation** (Cell 4): I and Q are
  divided by their *separate* per-image standard deviations, randomly
  stretching each image's geometry; for ASK, the Q axis is pure noise
  amplified to full scale. Absolute amplitude information (an ASK cue)
  is discarded. Secondary, but it adds nuisance variation a small pool
  cannot average out.
- **SupCon training itself is sound** (Cell 7/8): standard loss,
  sensible episode composition (15 positives/anchor in a 75-image
  batch), temperature 0.1. The final loss (3.16, down from 4.27) is
  still high in absolute terms — the embeddings are mediocre even for
  the training distribution — but the loss is not the reason fresh
  accuracy collapses; the same head/protocol scores 0.81 on seen data.
- **Eval head is weak but exonerated**: a 128-dim covariance from 5
  support samples is rank-≤4 plus shrinkage, so Mahalanobis ≈ scaled
  Euclidean. It limits absolute numbers slightly, equally on both
  sides; it does not create the gap.
- Ruled out: Doppler (0.04 rad), IQ imbalance (mild, ±5% / 4°), the
  open-set module (reproduced the gap under the notebook's own
  closed-set protocol), and the cross-QAM fallback (32QAM behaves like
  its neighbours in the confusion matrix; its confusion pattern is the
  generic QAM-family blur, not a construction artefact).

## 5. Ranked causes

1. **Impairment chain destroys class information (sets the ceiling).**
   Multipath superposes 2–4 independent symbols per output sample and
   CFO smears phase over up to 1.28 turns; afterwards all classes have
   near-identical image statistics (entropy 5.34–5.50 for every class)
   and fresh-data confusion is diffuse across all pairs. Evidence:
   §2 statistics + grid figure + §1 diffuse confusion.
2. **Memorisation of a small, fixed, recycled pool (creates the
   train/fresh gap).** 3,000 images × ~50 viewings, no held-out check.
   Evidence: 0.81 train vs 0.26 fresh under identical protocol (§1);
   gap already open at 300 episodes and fresh accuracy flat from 300 →
   2,000 episodes (§3).
3. **Structurally identical / near-identical class pairs.**
   FSK ≡ BPSK exactly (generator bug); QPSK ≡ 4QAM up to the rotation
   that CFO erases; BPSK becomes ASK-like after multipath. Evidence:
   §2 analytic + numeric checks; §1 confusion clusters; explains the
   near-zero open-set unknown rejection for FSK unknowns.
4. **Low-SNR noise fraction.** ~27% of images at ≤ −1 dB are noise
   blobs whose only learnable content is a memorisable noise
   fingerprint. Evidence: SNR-band results (0.18 vs 0.35 known
   accuracy); §2.
5. **Rendering normalisation** (separate per-axis std, max
   normalisation): geometry jitter and lost amplitude cues. Secondary
   contributor; evidence is code-level (§4), not separately ablated.

## 6. Recommended corrected protocol

Fix the data first, then the protocol, then re-train — in that order,
because no training change can recover information the data lacks.

**Data generation fixes**
1. Multipath: express delays in *symbols* (e.g. taps at 0, 1, 2, 4
   symbols with decaying gains), or oversample the waveform
   (≥4 samples/symbol) so ms-scale delays are meaningful. Target: a
   clean BPSK signal should still show 2 dominant clusters after the
   channel, not 36 levels.
2. CFO: cap the total drift across a signal well below one turn
   (e.g. max offset ≈ 2e-4 cycles/sample, ≈ 0.05 turns/signal), or
   model CFO as one random phase per signal plus a small drift.
3. FSK: fix the generator (centred symbol values / proper continuous-
   phase FSK so different orders trace different constellations) — or
   drop FSK from the class set, since symbol-scatter images of FSK
   carry no frequency information without time ordering. Do not keep
   the current generator: its outputs are BPSK.
4. QPSK/4QAM: merge into one class (standard AMC practice treats them
   as the same constellation), or add a per-image random global phase
   and keep only one of them. Keeping both as separate classes under
   rotational smearing caps both.
5. Rendering: normalise I and Q by a *joint* scale (e.g. RMS of the
   complex signal) so geometry and relative amplitude survive.
6. SNR: raise the floor to −4 dB for the main experiments (keep a
   low-SNR stress band separately if wanted), and always report
   per-SNR-band results.

**Training / evaluation protocol**
7. Pool: generate ≥3,000 unique images/class (30,000 images build in
   ~20 s — there is no cost reason for a 300/class pool), or generate
   fresh images per episode. Never train and evaluate on the same
   images.
8. Split: a held-out test pool from a *different seed*, generated
   before training, touched only for reporting. Select checkpoints by
   held-out few-shot accuracy measured *during* training, not by
   training-pool accuracy.
9. Report only held-out numbers in the paper; state pool sizes, seeds
   and the split explicitly in the dataset section.
10. Before the full corrected run, re-run diagnosis arms B and C
    (once torch is restored) to confirm the cause ranking, then a
    short corrected-data run (300 episodes) whose fresh-pool accuracy
    should already clear the current 2,000-episode fresh numbers by a
    wide margin; only then scale up episodes.

**Artifacts from this diagnosis** (all in this folder):
`diag_data_inspection.py`, `diag_constellation_grid.png`,
`diag_confusion.py`, `diag_confusion_results.json`,
`diag_pool_isolation.py`, `diag_pool_bc.py`, `diag_pool_results.json`,
`diag_pool.log`.
