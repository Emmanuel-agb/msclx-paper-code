#!/usr/bin/env python3
"""
Open-set-aware MSCL-X retraining (v3) — pseudo-unknown episodic loss.

WHY THIS RUN EXISTS
-------------------
With the corrected encoder FROZEN, the v2 rejection-rule search
(open_set_v2_results.md) fixed MSCL-X's decision rule: V4
(Mahalanobis distance + per-class Weibull tail) reaches the best
normalized accuracy of all methods (0.364) and best known-class
accuracy, but macro-F1 still trails OpenMax-Lite (0.297 vs 0.313).
The v2 diagnosis showed the residual gap lives in the EMBEDDINGS, not
in any scoring rule: the QAM-continuation unknowns (128QAM/256QAM)
are anti-separable in the frozen embedding space (calibration AUROC
0.34-0.40) — a clean 128QAM embedding sits closer to the 64QAM
prototype than a noisy genuine 64QAM query does. No threshold on any
distance-to-prototype score can fix that; the encoder itself must be
trained so that classes outside an episode's support set embed AWAY
from that episode's prototypes. That is what this run does.

OBJECTIVE (exact)
-----------------
Per episode (5-way, 5-shot, 10 known queries/class — the notebook
protocol, unchanged):

  * Draw the 5 support classes from the 9 known classes. The
    remaining 4 known classes are this episode's PSEUDO-UNKNOWN
    classes; draw PSEUDO_PER_CLASS = 5 pseudo-unknown queries from
    each (20 per episode).
  * L_supcon: the notebook's supervised contrastive loss on the
    projector outputs of support + known queries (unchanged).
  * Fit per-class Gaussian prototypes (mean + covariance with the
    notebook's 1e-3 shrinkage) on the SUPPORT ENCODER embeddings
    (the 128-d space the decision rules operate in), with gradients
    flowing into the encoder.
  * For each pseudo-unknown encoder embedding z, let d_min(z) be its
    minimum Mahalanobis distance to the 5 episode prototypes. The
    open-set term is a bounded hinge on that distance against a
    PER-EPISODE RELATIVE margin:

        margin_ep = 90th percentile of THIS episode's known queries'
                    min-MD to the same prototypes (detached target)
        L_open    = mean_u  relu(margin_ep - d_min(z_u)) / margin_ep

    so L_open in [0, 1]: it is 1 when a pseudo-unknown sits ON a
    prototype and 0 once it is farther from every prototype than
    90% of the episode's genuine queries are from theirs. The term
    directly optimizes the ranking the decision rule depends on —
    pseudo-unknowns must out-distance genuine queries — in whatever
    MD geometry the encoder currently has.

    DESIGN HISTORY (documented, not hidden): the first version of
    this run (log: openset_train_v3a_aborted.log) used a FIXED
    margin of 3.14, set from training-side statistics of the FROZEN
    corrected encoder (explore_v3_margin.py: genuine queries'
    min-MD 95th percentile = 3.14 on a fresh pool, seed 424242).
    It was aborted at episode 300 on TRAINING-LOG evidence alone:
    the training-time pseudo-unknown d_min averaged 5.42 -> 5.76 ->
    6.28 over episodes 100-300 and L_open decayed 0.0056 -> 0.0013 —
    the hinge was essentially inactive, because the MD scale during
    training (train-mode BatchNorm, embeddings not yet concentrated
    on their low-dimensional manifold) is systematically larger than
    in the frozen encoder's eval geometry, and it drifts as training
    proceeds. A fixed margin calibrated on the final geometry does
    not transfer to the training trajectory. The relative margin
    above removes the absolute scale from the objective entirely.
    No calibration or test data played any part in this change —
    only the training run's own loss log.
  * Total loss:  L = L_supcon + LAMBDA_OPEN * L_open, LAMBDA_OPEN = 1.0
    (L_open is bounded in [0,1], so a unit weight keeps it on the
    same scale as a per-example contrastive term without letting it
    dominate; fixed a priori, not tuned).

WHY PSEUDO-UNKNOWNS COME ONLY FROM HELD-OUT KNOWN CLASSES
----------------------------------------------------------
The evaluation's unknown classes (128QAM, 256QAM, 2/4/8-FSK, APSK16)
are NEVER shown during training, in any form. Using them as training
outliers would destroy the open-set claim — rejecting a class the
encoder was trained to reject proves nothing. Held-out known classes
are the standard episodic substitute: in particular, when 64QAM is
in an episode's support, 16QAM/32QAM serve as continuation-like
pseudo-unknowns, teaching exactly the radial QAM-order separation
whose absence made 128QAM anti-separable at test time — without ever
touching 128QAM itself.

PROTOCOL (identical to corrected_train.py wherever it overlaps)
----------------------------------------------------------------
  * Data: msclx_corrected (corrected simulation). Train pool 3,000
    unique images/class x 9 known classes, seed 31337. Held-out
    closed-set test pool 500/class, seed 777777 (never trained on).
  * Encoder + ProjectionHead, Adam lr 1e-3, 2,000 episodes.
  * CHECKPOINT SELECTION — PREDECLARED: held-out CLOSED-SET accuracy
    (notebook few_shot_eval, 10 episodes) on the seed-777777 pool,
    evaluated every 250 episodes; best checkpoint kept. Identical
    rule to the corrected run, so the comparison is apples-to-apples.
  * Held-out open-set NA with the V4 rule is TRACKED at each
    selection point on a dedicated tracking pool (seed 555555,
    generated for this purpose only; Weibull tails + threshold
    fitted on tracking-calibration episodes, NA measured on separate
    tracking episodes). It is reported for information and plays NO
    part in checkpoint selection, and it is NOT the evaluation pool:
    the final open-set numbers come from open_set_eval_v3.py on the
    standard seed-1234 pools, touched once per method.
  * Final: 100-episode closed-set eval on the held-out pool with the
    selected checkpoint.

Outputs: msclx_openset_checkpoint.pt, msclx_openset_encoder_best.pth,
openset_loss_history.csv, openset_closed_eval.json, openset_train.log
(written by the shell redirect).
"""
import copy
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

import msclx_corrected as C
from open_set_eval import (Pool, calibrate_threshold, embed_all,
                           load_notebook_namespace, make_episodes,
                           records_to_metrics)
from open_set_eval_v2 import fit_md_weibulls, v4_records, episode_stats

SEED_TRAIN_POOL = 31337     # seed A (same as corrected run)
SEED_TEST_POOL = 777777     # seed B (held out; same as corrected run)
SEED_TRACK_POOL = 555555    # tracking-only pool (selection diagnostics)
TRAIN_PER_CLASS = 3000
TEST_PER_CLASS = 500
EPISODES = 2000
EVAL_EVERY = 250
EVAL_EPISODES = 10
FINAL_EVAL_EPISODES = 100
N_WAY, K_SHOT, Q_QUERY = 5, 5, 10
PSEUDO_PER_CLASS = 5        # pseudo-unknown queries per held-out class
MARGIN_QUANTILE = 0.90      # per-episode relative margin (see header)
LAMBDA_OPEN = 1.0
SHRINK = 1e-3               # notebook covariance shrinkage

ns = load_notebook_namespace()
Encoder, Projector = ns["EncoderMSCL"], ns["ProjectionHead"]
sample_episode = ns["sample_episode"]
supcon = ns["supervised_contrastive_loss"]
few_shot_eval = ns["few_shot_eval"]


def sample_episode_with_pseudo(dataset, n_way=N_WAY, k_shot=K_SHOT,
                               q_query=Q_QUERY,
                               pseudo_per_class=PSEUDO_PER_CLASS):
    """Notebook sample_episode, extended: also returns pseudo-unknown
    images drawn from the known classes NOT chosen for this episode.
    Returns (s_x, s_y, q_x, q_y, p_x, chosen_classes)."""
    X, y = dataset.samples, dataset.labels
    classes = np.unique(y)
    chosen = np.random.choice(classes, n_way, replace=False)
    held = [c for c in classes if c not in chosen]
    s_imgs, s_lab, q_imgs, q_lab, p_imgs = [], [], [], [], []
    for i, c in enumerate(chosen):
        idx = np.where(y == c)[0]
        pick = np.random.choice(idx, k_shot + q_query, replace=False)
        s_imgs.append(X[pick[:k_shot]])
        s_lab.append(np.full(k_shot, i))
        q_imgs.append(X[pick[k_shot:]])
        q_lab.append(np.full(q_query, i))
    for c in held:
        idx = np.where(y == c)[0]
        pick = np.random.choice(idx, pseudo_per_class, replace=False)
        p_imgs.append(X[pick])

    def to_t(a):
        return torch.from_numpy(np.concatenate(a)).float()

    s_x = to_t(s_imgs)[:, None]
    q_x = to_t(q_imgs)[:, None]
    p_x = to_t(p_imgs)[:, None]
    s_y = torch.from_numpy(np.concatenate(s_lab)).long()
    q_y = torch.from_numpy(np.concatenate(q_lab)).long()
    return s_x, s_y, q_x, q_y, p_x, chosen


def _min_md(sup_emb, sup_lab, emb, n_way):
    """Minimum Mahalanobis distance from each row of `emb` to the
    episode's Gaussian prototypes (fitted on sup_emb with the
    notebook's 1e-3 shrinkage + the eval's 1e-3 solve jitter).
    Float64 for stability (covariances are rank <= 4 in 128-d
    before shrinkage); gradients flow into the encoder."""
    d = sup_emb.shape[1]
    eye = torch.eye(d, dtype=torch.float64, device=sup_emb.device)
    sup64 = sup_emb.double()
    emb64 = emb.double()
    terms = []
    for c in range(n_way):
        feats = sup64[sup_lab == c]
        mu = feats.mean(dim=0)
        centred = feats - mu
        cov = centred.T @ centred / max(len(feats) - 1, 1) \
            + SHRINK * eye + 1e-3 * eye
        diff = emb64 - mu                                     # (N, d)
        sol = torch.linalg.solve(cov, diff.T).T               # (N, d)
        md = torch.sqrt(torch.clamp((diff * sol).sum(dim=1),
                                    min=0.0))
        terms.append(md)
    return torch.stack(terms, dim=1).min(dim=1).values        # (N,)


def open_set_loss(sup_emb, sup_lab, query_emb, pseudo_emb,
                  n_way=N_WAY, quantile=MARGIN_QUANTILE):
    """Bounded RELATIVE-margin hinge: pseudo-unknowns are pushed
    beyond the `quantile` of this episode's known queries' min-MD
    (a detached, per-episode target — see the module header for why
    a fixed margin was abandoned). Returns (loss, pseudo_d_min,
    margin_ep)."""
    known_dmin = _min_md(sup_emb, sup_lab, query_emb, n_way)
    pseudo_dmin = _min_md(sup_emb, sup_lab, pseudo_emb, n_way)
    margin_ep = torch.quantile(known_dmin.detach(), quantile)
    margin_ep = torch.clamp(margin_ep, min=1e-6)
    loss = (F.relu(margin_ep - pseudo_dmin) / margin_ep).mean()
    return loss, pseudo_dmin.detach(), float(margin_ep.detach())


def main():
    t_start = time.time()
    print("Building TRAIN pool: %d/class x %d classes (seed %d) ..."
          % (TRAIN_PER_CLASS, len(C.KNOWN_MODS), SEED_TRAIN_POOL),
          flush=True)
    train_ds = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, num_per_class=TRAIN_PER_CLASS,
        seed=SEED_TRAIN_POOL)
    print("  train pool: %d images in %.0fs"
          % (len(train_ds), time.time() - t_start), flush=True)

    print("Building HELD-OUT test pool: %d/class (seed %d) ..."
          % (TEST_PER_CLASS, SEED_TEST_POOL), flush=True)
    t0 = time.time()
    test_ds = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, num_per_class=TEST_PER_CLASS, seed=SEED_TEST_POOL)
    print("  test pool: %d images in %.0fs"
          % (len(test_ds), time.time() - t0), flush=True)

    print("Building TRACKING pools: 300/class (seed %d) ..."
          % SEED_TRACK_POOL, flush=True)
    t0 = time.time()
    track_known = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, 300, seed=SEED_TRACK_POOL)
    track_unk = C.CorrectedConstellationDataset(
        C.UNKNOWN_MODS, 300, seed=SEED_TRACK_POOL + 1)
    track_cal_known = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, 300, seed=SEED_TRACK_POOL + 10000)
    track_cal_unk = C.CorrectedConstellationDataset(
        C.UNKNOWN_MODS, 300, seed=SEED_TRACK_POOL + 10001)
    print("  tracking pools built in %.0fs" % (time.time() - t0),
          flush=True)
    proto = {"n_way": 5, "k_shot": 5, "q_known": 3,
             "u_way": 3, "q_unknown": 5}

    np.random.seed(0)
    torch.manual_seed(0)
    encoder = Encoder(emb_dim=128)
    projector = Projector(in_dim=128, proj_dim=64)
    opt = torch.optim.Adam(list(encoder.parameters())
                           + list(projector.parameters()), lr=1e-3)
    encoder.train()
    projector.train()

    def track_open_na():
        """V4-rule open-set NA on the TRACKING pools (never the eval
        pools). Weibulls + threshold fitted on tracking-calibration
        episodes; NA on separate tracking episodes. Information
        only — NOT used for checkpoint selection."""
        encoder.eval()
        cal_pools = (Pool(track_cal_known,
                          embed_all(encoder, track_cal_known)),
                     Pool(track_cal_unk,
                          embed_all(encoder, track_cal_unk)))
        tst_pools = (Pool(track_known, embed_all(encoder, track_known)),
                     Pool(track_unk, embed_all(encoder, track_unk)))
        cal_eps = make_episodes(
            np.random.default_rng(SEED_TRACK_POOL + 2),
            cal_pools[0], cal_pools[1], 30, proto)
        tst_eps = make_episodes(
            np.random.default_rng(SEED_TRACK_POOL + 1),
            tst_pools[0], tst_pools[1], 30, proto)
        cal_stats = [episode_stats(ep) for ep in cal_eps]
        weibulls = fit_md_weibulls(cal_eps, cal_stats)
        recs_cal = v4_records(cal_eps, cal_stats, weibulls)
        tau, _ = calibrate_threshold(recs_cal)
        tst_stats = [episode_stats(ep) for ep in tst_eps]
        recs_tst = v4_records(tst_eps, tst_stats, weibulls)
        m = records_to_metrics(recs_tst, tau)
        encoder.train()
        projector.train()
        return m["norm_acc"], m["macro_f1"]

    loss_hist = []
    eval_history = {}
    best = {"acc": -1.0, "f1": -1.0, "episode": -1}
    best_state = None

    for ep in range(1, EPISODES + 1):
        s_x, s_y, q_x, q_y, p_x, _ = sample_episode_with_pseudo(train_ds)
        all_x = torch.cat([s_x, q_x], dim=0)
        all_y = torch.cat([s_y, q_y], dim=0)
        emb_all = encoder(torch.cat([all_x, p_x], dim=0))
        z = projector(emb_all[:len(all_x)])
        loss_supcon = supcon(z, all_y)
        sup_emb = emb_all[:len(s_x)]
        query_emb = emb_all[len(s_x):len(all_x)]
        pseudo_emb = emb_all[len(all_x):]
        loss_open, d_min, margin_ep = open_set_loss(
            sup_emb, s_y, query_emb, pseudo_emb)
        loss = loss_supcon + LAMBDA_OPEN * loss_open
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_hist.append((loss.item(), loss_supcon.item(),
                          loss_open.item(), float(d_min.mean()),
                          margin_ep))

        if ep % 100 == 0:
            arr = np.array(loss_hist[-100:])
            print("[Episode %d/%d] total %.4f | supcon %.4f | "
                  "open %.4f | pseudo d_min mean %.2f | margin_ep "
                  "mean %.2f"
                  % (ep, EPISODES, arr[:, 0].mean(), arr[:, 1].mean(),
                     arr[:, 2].mean(), arr[:, 3].mean(),
                     arr[:, 4].mean()), flush=True)

        if ep % EVAL_EVERY == 0:
            accs, f1s = [], []
            for _ in range(EVAL_EPISODES):
                a, f, _, _ = few_shot_eval(encoder, test_ds, n_way=5,
                                           k_shot=5, q_query=20,
                                           device="cpu")
                accs.append(a)
                f1s.append(f)
            m_acc, m_f1 = float(np.mean(accs)), float(np.mean(f1s))
            na_trk, f1_trk = track_open_na()
            eval_history[ep] = {
                "acc_mean": m_acc, "acc_std": float(np.std(accs)),
                "f1_mean": m_f1, "f1_std": float(np.std(f1s)),
                "track_open_na_v4": na_trk, "track_open_f1_v4": f1_trk}
            print("[Held-out eval @ %d] closed acc %.3f +/- %.3f  "
                  "macroF1 %.3f | tracking open-set (V4) NA %.3f "
                  "F1 %.3f" % (ep, m_acc, np.std(accs), m_f1,
                               na_trk, f1_trk), flush=True)
            if m_acc > best["acc"]:
                best = {"acc": m_acc, "f1": m_f1, "episode": ep}
                best_state = (copy.deepcopy(encoder.state_dict()),
                              copy.deepcopy(projector.state_dict()))
                # Save-on-improvement: a service restart during the
                # first launch of this run (at ~episode 1600) lost
                # the in-memory best checkpoint; the best weights
                # now hit disk the moment they improve.
                torch.save(best_state[0],
                           "msclx_openset_encoder_best.pth")
                torch.save({"encoder": best_state[0],
                            "projector": best_state[1],
                            "episodes": EPISODES, "best_eval": best,
                            "eval_history": eval_history,
                            "seed_train_pool": SEED_TRAIN_POOL,
                            "seed_test_pool": SEED_TEST_POOL,
                            "margin_quantile": MARGIN_QUANTILE,
                            "lambda_open": LAMBDA_OPEN,
                            "pseudo_per_class": PSEUDO_PER_CLASS,
                            "partial": True},
                           "msclx_openset_checkpoint.pt")
                print("  -> new best held-out checkpoint (episode %d)"
                      " — saved to disk" % ep, flush=True)
            encoder.train()
            projector.train()

    print("Training done in %.0fs. Best held-out: episode %d, acc %.3f"
          % (time.time() - t_start, best["episode"], best["acc"]),
          flush=True)

    encoder.load_state_dict(best_state[0])
    projector.load_state_dict(best_state[1])

    torch.save({"encoder": best_state[0], "projector": best_state[1],
                "episodes": EPISODES, "best_eval": best,
                "eval_history": eval_history,
                "seed_train_pool": SEED_TRAIN_POOL,
                "seed_test_pool": SEED_TEST_POOL,
                "margin_quantile": MARGIN_QUANTILE,
                "lambda_open": LAMBDA_OPEN,
                "pseudo_per_class": PSEUDO_PER_CLASS},
               "msclx_openset_checkpoint.pt")
    torch.save(best_state[0], "msclx_openset_encoder_best.pth")
    print("Saved msclx_openset_checkpoint.pt + "
          "msclx_openset_encoder_best.pth", flush=True)

    with open("openset_loss_history.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "loss_total", "loss_supcon",
                    "loss_open", "pseudo_dmin_mean", "margin_ep"])
        for i, v in enumerate(loss_hist, start=1):
            w.writerow([i] + ["%.6f" % x for x in v])

    print("Final closed-set eval on HELD-OUT pool (%d episodes) ..."
          % FINAL_EVAL_EPISODES, flush=True)
    accs, f1s = [], []
    for _ in range(FINAL_EVAL_EPISODES):
        a, f, _, _ = few_shot_eval(encoder, test_ds, n_way=5, k_shot=5,
                                   q_query=20, device="cpu")
        accs.append(a)
        f1s.append(f)
    final = {"acc_mean": float(np.mean(accs)),
             "acc_std": float(np.std(accs)),
             "f1_mean": float(np.mean(f1s)),
             "f1_std": float(np.std(f1s)),
             "n_episodes": FINAL_EVAL_EPISODES,
             "checkpoint_episode": best["episode"]}
    print("HELD-OUT closed-set: acc %.3f +/- %.3f  macroF1 %.3f "
          "+/- %.3f" % (final["acc_mean"], final["acc_std"],
                        final["f1_mean"], final["f1_std"]), flush=True)

    with open("openset_closed_eval.json", "w") as fh:
        json.dump({"eval_history": eval_history, "final": final},
                  fh, indent=1)
    print("[TIMING] total wall: %.0fs" % (time.time() - t_start),
          flush=True)
    print("OPENSET TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
