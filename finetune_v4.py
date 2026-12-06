#!/usr/bin/env python3
"""
Two-stage fine-tune (v4) — stage 2 of the design change v3 called for.

STAGE 1 (DONE, not repeated): the corrected SupCon run
(corrected_train.py) — 2,000 episodes, lr 1e-3, checkpoint selected
at episode 1500 by held-out closed-set accuracy:
msclx_corrected_checkpoint.pt (encoder + projector). Frozen
reference: closed-set 0.389 / 0.374; open-set (V4 rule) F1 0.297 /
NA 0.364 / known 0.393 / rejection 0.125.

WHY THIS RUN EXISTS
-------------------
v3 trained SupCon + pseudo-unknown hinge JOINTLY from scratch at
lambda = 1.0 for 2,000 episodes. The hinge moved the targeted
geometry (QAM-continuation unknowns: anti-separable AUROC 0.34-0.40
-> barely separable 0.54-0.57) but degraded everything else
(closed-set 0.389 -> 0.355; MSCL-X V4 F1 0.297 -> 0.246; rejection
collapsed). v3's own conclusion: a further attempt needs a DESIGN
CHANGE — smaller lambda, or two-stage training (SupCon first,
open-set fine-tune second). This run is the two-stage version with
a small-lambda grid.

STAGE 2 DESIGN (predeclared — written here before any test data is
touched; this script NEVER touches the seed-1234 evaluation pools)
------------------------------------------------------------------
  * Init: encoder + projector loaded from the stage-1 best
    checkpoint (episode 1500). Stage 1 is NOT retrained.
  * Objective: L = L_supcon + lambda * L_open, with L_open the v3
    relative-margin hinge on pseudo-unknown min-Mahalanobis distance
    (per-episode margin = 90th percentile of the episode's known
    queries' min-MD, detached; pseudo-unknowns drawn ONLY from the
    known classes held out of each episode's support — the eval's
    true unknown classes are never used in training). Identical
    episode protocol to v3 (5-way, 5-shot, 10 known queries/class,
    5 pseudo-unknowns per held-out class), identical train pool
    (3,000/class x 9, seed 31337).
  * Lambda grid (predeclared): {0.05, 0.1, 0.25} — all far below
    v3's 1.0, bracketing "gentle nudge" to "quarter strength".
  * Budget: 500 fine-tune episodes per lambda.
  * Learning rate: Adam lr 2e-4 for both networks — 5x below stage
    1's 1e-3. Rationale: this is a fine-tune of a converged
    checkpoint, not a fresh optimisation; v3 showed the hinge at
    full strength competes with SupCon and costs class structure,
    so both the weight (lambda) and the step size are reduced.
  * Each lambda run is seeded independently (seed 2000 + grid
    index) and starts from a fresh copy of the stage-1 weights.

SELECTION RULE (predeclared — fixed before the runs start)
----------------------------------------------------------
Evaluation points: episodes 125, 250, 375, 500 of each lambda run.
At each point, two measurements, NEITHER on the evaluation pools:
  (a) ELIGIBILITY: held-out closed-set accuracy on the seed-777777
      pool, notebook few_shot_eval, 10 episodes — the identical
      selection eval used by stage 1 and v3. A checkpoint is
      ELIGIBLE only if this accuracy >= 0.37 (the stage-1 encoder
      scores 0.389 on the 100-episode version of this protocol;
      0.37 allows fine-tuning to give back at most ~2 points of
      closed-set accuracy in exchange for open-set gains).
  (b) RANKING: open-set normalised accuracy with the V4 rule
      (Mahalanobis + per-class Weibull tail) on the seed-555555
      VALIDATION pools — the identical tracking procedure v3 used
      for information only (Weibulls + threshold fitted on
      dedicated validation-calibration pools, seeds 565555/565556,
      30 episodes; NA measured on separate validation episodes,
      pools seeds 555555/555556, 30 episodes). Here, unlike v3,
      this number IS the ranking metric — that is the design
      change: selection can finally see open-set behaviour, but
      only on validation data, never on the test episodes.
  Per lambda, the CANDIDATE is the eligible checkpoint with the
  highest validation NA (ties -> earliest). The SELECTED model is
  the candidate with the highest validation NA across the grid.
  If no checkpoint of any lambda is eligible, NOTHING is selected
  and no final evaluation is run.
  The stage-1 (frozen) encoder is also measured on (a) and (b) as
  a reference row (lambda = 0); it is not a candidate.
  Persistence: the candidate checkpoint of each lambda is written
  to disk THE MOMENT it improves (save-on-improvement — a service
  restart destroyed v3's first launch), and the selection record
  JSON is rewritten after every evaluation point.
  LAUNCH HISTORY (reported, not hidden): the first launch was
  itself killed by a service restart during the lambda = 0.1 run,
  after lambda = 0.05 had completed and its candidate had been
  saved. The script was made resumable (completed lambda runs and
  the reference row are reused from the on-disk selection record;
  each run is independently seeded, so resuming changes no
  numbers) and relaunched. One casualty: lambda = 0.05's
  per-episode loss rows were only in the killed process's memory —
  its 100-episode loss summaries survive in finetune_v4.log, and
  finetune_v4_loss_history.csv therefore contains the resumed
  runs' rows only.

FINAL EVALUATION (separate script, open_set_eval_v4.py): the
selected encoder is scored ONCE on the standard 100 held-out test
episodes (seed 1234): MSCL-X with V4 and with V0, plus OpenMax-Lite,
ICS-Lite and GE2E-Lite re-run on the fine-tuned encoder with their
own rules — apples-to-apples with v3, compared against the frozen
reference (F1 0.297 / NA 0.364).

Outputs: msclx_finetune_v4_l{lam}_encoder_best.pth (candidate
encoder per lambda), msclx_finetune_v4_l{lam}_checkpoint.pt
(candidate encoder+projector+record), msclx_finetune_v4_l{lam}_
ep500.pth (final-episode encoder, kept for the record),
finetune_v4_selection.json, finetune_v4_loss_history.csv,
finetune_v4.log (shell redirect).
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

import msclx_corrected as C
from open_set_eval import (Pool, calibrate_threshold, embed_all,
                           load_notebook_namespace, make_episodes,
                           records_to_metrics)
from open_set_eval_v2 import fit_md_weibulls, v4_records, episode_stats
from openset_train import open_set_loss, sample_episode_with_pseudo

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

SEED_TRAIN_POOL = 31337     # seed A (same as stage 1 / v3)
SEED_TEST_POOL = 777777     # seed B (held out; eligibility eval)
SEED_VAL_POOL = 555555      # validation pools (v3 tracking pools)
TRAIN_PER_CLASS = 3000
TEST_PER_CLASS = 500
LAMBDAS = [0.05, 0.1, 0.25]
EPISODES = 500
LR = 2e-4
EVAL_EVERY = 125
CLOSED_EVAL_EPISODES = 10
ELIGIBILITY_MIN_ACC = 0.37
STAGE1_CKPT = "msclx_corrected_checkpoint.pt"

ns = load_notebook_namespace()
Encoder, Projector = ns["EncoderMSCL"], ns["ProjectionHead"]
supcon = ns["supervised_contrastive_loss"]
few_shot_eval = ns["few_shot_eval"]

VAL_PROTO = {"n_way": 5, "k_shot": 5, "q_known": 3,
             "u_way": 3, "q_unknown": 5}


def lam_tag(lam):
    return ("%.2f" % lam).replace(".", "p")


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

    print("Building HELD-OUT closed-set pool: %d/class (seed %d) ..."
          % (TEST_PER_CLASS, SEED_TEST_POOL), flush=True)
    t0 = time.time()
    test_ds = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, num_per_class=TEST_PER_CLASS, seed=SEED_TEST_POOL)
    print("  test pool: %d images in %.0fs"
          % (len(test_ds), time.time() - t0), flush=True)

    print("Building VALIDATION pools: 300/class (seed %d family) ..."
          % SEED_VAL_POOL, flush=True)
    t0 = time.time()
    val_known = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, 300, seed=SEED_VAL_POOL)
    val_unk = C.CorrectedConstellationDataset(
        C.UNKNOWN_MODS, 300, seed=SEED_VAL_POOL + 1)
    val_cal_known = C.CorrectedConstellationDataset(
        C.KNOWN_MODS, 300, seed=SEED_VAL_POOL + 10000)
    val_cal_unk = C.CorrectedConstellationDataset(
        C.UNKNOWN_MODS, 300, seed=SEED_VAL_POOL + 10001)
    print("  validation pools built in %.0fs" % (time.time() - t0),
          flush=True)

    stage1 = torch.load(STAGE1_CKPT, map_location="cpu",
                        weights_only=False)
    stage1_enc = stage1["encoder"]
    stage1_proj = stage1["projector"]
    print("Stage-1 checkpoint loaded (best_eval: %s)"
          % (stage1["best_eval"],), flush=True)

    def closed_acc(encoder):
        accs, f1s = [], []
        for _ in range(CLOSED_EVAL_EPISODES):
            a, f, _, _ = few_shot_eval(encoder, test_ds, n_way=5,
                                       k_shot=5, q_query=20,
                                       device="cpu")
            accs.append(a)
            f1s.append(f)
        return float(np.mean(accs)), float(np.std(accs)), \
            float(np.mean(f1s))

    def validation_na(encoder):
        """V4-rule open-set NA on the VALIDATION pools (v3 tracking
        procedure, verbatim). Weibulls + threshold fitted on the
        validation-CALIBRATION episodes only; NA measured on
        separate validation episodes. Never the test pools."""
        encoder.eval()
        cal_pools = (Pool(val_cal_known,
                          embed_all(encoder, val_cal_known)),
                     Pool(val_cal_unk,
                          embed_all(encoder, val_cal_unk)))
        tst_pools = (Pool(val_known, embed_all(encoder, val_known)),
                     Pool(val_unk, embed_all(encoder, val_unk)))
        cal_eps = make_episodes(
            np.random.default_rng(SEED_VAL_POOL + 2),
            cal_pools[0], cal_pools[1], 30, VAL_PROTO)
        tst_eps = make_episodes(
            np.random.default_rng(SEED_VAL_POOL + 1),
            tst_pools[0], tst_pools[1], 30, VAL_PROTO)
        cal_stats = [episode_stats(ep) for ep in cal_eps]
        weibulls = fit_md_weibulls(cal_eps, cal_stats)
        recs_cal = v4_records(cal_eps, cal_stats, weibulls)
        tau, _ = calibrate_threshold(recs_cal)
        tst_stats = [episode_stats(ep) for ep in tst_eps]
        recs_tst = v4_records(tst_eps, tst_stats, weibulls)
        m = records_to_metrics(recs_tst, tau)
        return m["norm_acc"], m["macro_f1"]

    selection = {
        "design": {
            "stage1_checkpoint": STAGE1_CKPT,
            "lambdas": LAMBDAS, "episodes_per_lambda": EPISODES,
            "lr": LR, "eval_every": EVAL_EVERY,
            "eligibility_min_closed_acc": ELIGIBILITY_MIN_ACC,
            "closed_eval_episodes": CLOSED_EVAL_EPISODES,
            "seed_train_pool": SEED_TRAIN_POOL,
            "seed_closed_pool": SEED_TEST_POOL,
            "seed_validation_pool": SEED_VAL_POOL},
        "reference_stage1": None,
        "runs": {},
        "selected": None}

    # RESUME support: the first launch of this script was killed by
    # a service restart during the lambda = 0.1 run (the same
    # failure that hit v3's first launch). Completed lambda runs
    # (all eval points present in the on-disk selection record, with
    # their candidate checkpoints already saved) are NOT re-run;
    # the reference row is likewise reused. Each lambda run is
    # independently seeded, so resuming changes no numbers.
    sel_file = "finetune_v4_selection.json"
    if os.path.exists(sel_file):
        with open(sel_file) as fh:
            prev = json.load(fh)
        if prev.get("design") == selection["design"]:
            selection = prev
            print("RESUME: loaded existing selection record "
                  "(reference: %s; completed runs: %s)"
                  % (selection["reference_stage1"] is not None,
                     [t for t, r in selection["runs"].items()
                      if len(r["eval_points"])
                      >= EPISODES // EVAL_EVERY]), flush=True)

    def save_selection():
        with open(sel_file, "w") as fh:
            json.dump(selection, fh, indent=1)

    # --- Reference row: the frozen stage-1 encoder on (a) and (b) ---
    if selection["reference_stage1"] is None:
        print("Measuring STAGE-1 reference (frozen encoder) ...",
              flush=True)
        ref_enc = Encoder(emb_dim=128)
        ref_enc.load_state_dict(stage1_enc)
        ref_enc.eval()
        r_acc, r_std, r_f1 = closed_acc(ref_enc)
        r_na, r_vf1 = validation_na(ref_enc)
        selection["reference_stage1"] = {
            "closed_acc": r_acc, "closed_acc_std": r_std,
            "closed_f1": r_f1, "validation_na_v4": r_na,
            "validation_f1_v4": r_vf1}
        print("  stage-1 reference: closed acc %.3f +/- %.3f | "
              "validation NA (V4) %.3f  F1 %.3f"
              % (r_acc, r_std, r_na, r_vf1), flush=True)
        save_selection()
        del ref_enc
    else:
        r = selection["reference_stage1"]
        print("  stage-1 reference (resumed): closed acc %.3f | "
              "validation NA (V4) %.3f"
              % (r["closed_acc"], r["validation_na_v4"]), flush=True)

    loss_rows = []
    for li, lam in enumerate(LAMBDAS):
        tag = lam_tag(lam)
        prev_run = selection["runs"].get(tag)
        if prev_run is not None and len(prev_run["eval_points"]) \
                >= EPISODES // EVAL_EVERY:
            print("RESUME: lambda %s already complete (candidate: "
                  "%s) — skipping." % (tag, prev_run["candidate"]),
                  flush=True)
            continue
        print("=" * 70, flush=True)
        print("FINE-TUNE lambda = %s (run seed %d) ..." % (lam, 2000 + li),
              flush=True)
        np.random.seed(2000 + li)
        torch.manual_seed(2000 + li)
        encoder = Encoder(emb_dim=128)
        projector = Projector(in_dim=128, proj_dim=64)
        encoder.load_state_dict(copy.deepcopy(stage1_enc))
        projector.load_state_dict(copy.deepcopy(stage1_proj))
        opt = torch.optim.Adam(list(encoder.parameters())
                               + list(projector.parameters()), lr=LR)
        encoder.train()
        projector.train()

        run_rec = {"lambda": lam, "eval_points": [],
                   "candidate": None}
        selection["runs"][tag] = run_rec
        best_val_na = -1.0

        for ep in range(1, EPISODES + 1):
            s_x, s_y, q_x, q_y, p_x, _ = \
                sample_episode_with_pseudo(train_ds)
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
            loss = loss_supcon + lam * loss_open
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_rows.append((tag, ep, loss.item(),
                              loss_supcon.item(), loss_open.item(),
                              float(d_min.mean()), margin_ep))

            if ep % 100 == 0:
                arr = np.array([r[2:] for r in loss_rows
                                if r[0] == tag][-100:])
                print("[lam %s ep %d/%d] total %.4f | supcon %.4f | "
                      "open %.4f | pseudo d_min %.2f | margin %.2f"
                      % (tag, ep, EPISODES, arr[:, 0].mean(),
                         arr[:, 1].mean(), arr[:, 2].mean(),
                         arr[:, 3].mean(), arr[:, 4].mean()),
                      flush=True)

            if ep % EVAL_EVERY == 0:
                encoder.eval()
                c_acc, c_std, c_f1 = closed_acc(encoder)
                v_na, v_f1 = validation_na(encoder)
                eligible = c_acc >= ELIGIBILITY_MIN_ACC
                point = {"episode": ep, "closed_acc": c_acc,
                         "closed_acc_std": c_std, "closed_f1": c_f1,
                         "validation_na_v4": v_na,
                         "validation_f1_v4": v_f1,
                         "eligible": bool(eligible)}
                run_rec["eval_points"].append(point)
                print("[lam %s eval @ %d] closed acc %.3f +/- %.3f | "
                      "validation NA (V4) %.3f  F1 %.3f | eligible: %s"
                      % (tag, ep, c_acc, c_std, v_na, v_f1,
                         eligible), flush=True)
                if eligible and v_na > best_val_na:
                    best_val_na = v_na
                    run_rec["candidate"] = dict(point)
                    # Save-on-improvement: candidate hits disk NOW.
                    torch.save(encoder.state_dict(),
                               "msclx_finetune_v4_l%s_encoder_best.pth"
                               % tag)
                    torch.save(
                        {"encoder": encoder.state_dict(),
                         "projector": projector.state_dict(),
                         "lambda": lam, "episode": ep,
                         "selection_point": dict(point),
                         "stage1_checkpoint": STAGE1_CKPT},
                        "msclx_finetune_v4_l%s_checkpoint.pt" % tag)
                    print("  -> new candidate for lambda %s (ep %d, "
                          "val NA %.3f) — saved to disk"
                          % (tag, ep, v_na), flush=True)
                save_selection()
                encoder.train()
                projector.train()

        torch.save(encoder.state_dict(),
                   "msclx_finetune_v4_l%s_ep500.pth" % tag)
        print("Lambda %s done. Candidate: %s"
              % (tag, run_rec["candidate"]), flush=True)
        save_selection()
        del encoder, projector, opt

    # --- Selection across the grid -----------------------------------
    best = None
    for tag, run_rec in selection["runs"].items():
        cand = run_rec["candidate"]
        if cand is None:
            continue
        if best is None or cand["validation_na_v4"] > \
                best["candidate"]["validation_na_v4"]:
            best = {"lambda_tag": tag, "lambda": run_rec["lambda"],
                    "candidate": cand,
                    "encoder_file":
                        "msclx_finetune_v4_l%s_encoder_best.pth" % tag,
                    "checkpoint_file":
                        "msclx_finetune_v4_l%s_checkpoint.pt" % tag}
    selection["selected"] = best
    save_selection()

    with open("finetune_v4_loss_history.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lambda", "episode", "loss_total", "loss_supcon",
                    "loss_open", "pseudo_dmin_mean", "margin_ep"])
        for row in loss_rows:
            w.writerow([row[0], row[1]] + ["%.6f" % x for x in row[2:]])

    if best is None:
        print("SELECTION: NO eligible candidate in any lambda run. "
              "No final evaluation will be run.", flush=True)
    else:
        print("SELECTION: lambda %s, checkpoint episode %d, "
              "validation NA %.3f, closed acc %.3f -> %s"
              % (best["lambda"], best["candidate"]["episode"],
                 best["candidate"]["validation_na_v4"],
                 best["candidate"]["closed_acc"],
                 best["encoder_file"]), flush=True)
    print("[TIMING] total wall: %.0fs" % (time.time() - t_start),
          flush=True)
    print("FINETUNE V4 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
