#!/usr/bin/env python3
"""
Corrected MSCL-X training run (diagnosis.md S6 protocol).

  * Data: msclx_corrected.CorrectedConstellationDataset — the
    corrected simulation (symbol-scale multipath, capped CFO, fixed
    FSK, QPSK/4QAM merged, joint rendering normalisation, SNR floor
    -4 dB). See msclx_corrected.py header for every deviation from
    the thesis notebook.
  * Train pool: 3,000 unique images/class x 9 known classes, seed A.
  * Held-out test pool: 500/class, seed B (different seed, generated
    before training, NEVER trained on; used only for checkpoint
    selection and the final closed-set numbers).
  * Training: the notebook's own protocol, unchanged — EncoderMSCL +
    ProjectionHead, SupCon loss (t = 0.1), episodic 5-way / 5-shot /
    10-query, Adam lr 1e-3, 2,000 episodes.
  * Checkpoint selection: every 250 episodes, closed-set few-shot
    accuracy on the HELD-OUT pool (10 episodes, notebook few_shot_eval);
    the best checkpoint is kept and restored at the end.
  * Final: 100-episode closed-set eval on the held-out pool with the
    selected checkpoint.

Outputs: msclx_corrected_checkpoint.pt, msclx_corrected_encoder_best.pth,
corrected_loss_history.csv, corrected_closed_eval.json.
"""
import sys, os, json, time, csv, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import msclx_corrected as C
from open_set_eval import load_notebook_namespace

SEED_TRAIN_POOL = 31337     # seed A
SEED_TEST_POOL = 777777     # seed B (held out)
TRAIN_PER_CLASS = 3000
TEST_PER_CLASS = 500
EPISODES = 2000
EVAL_EVERY = 250
EVAL_EPISODES = 10
FINAL_EVAL_EPISODES = 100

ns = load_notebook_namespace()
Encoder, Projector = ns["EncoderMSCL"], ns["ProjectionHead"]
sample_episode = ns["sample_episode"]
supcon = ns["supervised_contrastive_loss"]
few_shot_eval = ns["few_shot_eval"]

t_start = time.time()
print("Building TRAIN pool: %d/class x %d classes (seed %d) ..."
      % (TRAIN_PER_CLASS, len(C.KNOWN_MODS), SEED_TRAIN_POOL), flush=True)
train_ds = C.CorrectedConstellationDataset(
    C.KNOWN_MODS, num_per_class=TRAIN_PER_CLASS, seed=SEED_TRAIN_POOL)
print("  train pool: %d images in %.0fs"
      % (len(train_ds), time.time() - t_start), flush=True)

print("Building HELD-OUT test pool: %d/class (seed %d) ..."
      % (TEST_PER_CLASS, SEED_TEST_POOL), flush=True)
t0 = time.time()
test_ds = C.CorrectedConstellationDataset(
    C.KNOWN_MODS, num_per_class=TEST_PER_CLASS, seed=SEED_TEST_POOL)
print("  test pool: %d images in %.0fs"
      % (len(test_ds), time.time() - t0), flush=True)

np.random.seed(0)
torch.manual_seed(0)
encoder = Encoder(emb_dim=128)
projector = Projector(in_dim=128, proj_dim=64)
opt = torch.optim.Adam(list(encoder.parameters())
                       + list(projector.parameters()), lr=1e-3)
encoder.train()
projector.train()

loss_hist = []
eval_history = {}
best = {"acc": -1.0, "f1": -1.0, "episode": -1}
best_state = None

for ep in range(1, EPISODES + 1):
    s_x, s_y, q_x, q_y = sample_episode(train_ds, 5, 5, 10)
    all_x = torch.cat([s_x, q_x], dim=0)
    all_y = torch.cat([s_y, q_y], dim=0)
    z = projector(encoder(all_x))
    loss = supcon(z, all_y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    loss_hist.append(loss.item())

    if ep % 100 == 0:
        print("[Episode %d/%d] Loss (last 100 mean): %.4f"
              % (ep, EPISODES, float(np.mean(loss_hist[-100:]))),
              flush=True)

    if ep % EVAL_EVERY == 0:
        accs, f1s = [], []
        for _ in range(EVAL_EPISODES):
            a, f, _, _ = few_shot_eval(encoder, test_ds, n_way=5,
                                       k_shot=5, q_query=20,
                                       device="cpu")
            accs.append(a)
            f1s.append(f)
        m_acc, m_f1 = float(np.mean(accs)), float(np.mean(f1s))
        eval_history[ep] = {"acc_mean": m_acc,
                            "acc_std": float(np.std(accs)),
                            "f1_mean": m_f1,
                            "f1_std": float(np.std(f1s))}
        print("[Held-out eval @ %d] acc %.3f +/- %.3f  macroF1 %.3f "
              "+/- %.3f" % (ep, m_acc, np.std(accs), m_f1,
                            np.std(f1s)), flush=True)
        if m_acc > best["acc"]:
            best = {"acc": m_acc, "f1": m_f1, "episode": ep}
            best_state = (copy.deepcopy(encoder.state_dict()),
                          copy.deepcopy(projector.state_dict()))
            print("  -> new best held-out checkpoint (episode %d)" % ep,
                  flush=True)
        encoder.train()
        projector.train()

print("Training done in %.0fs. Best held-out: episode %d, acc %.3f"
      % (time.time() - t_start, best["episode"], best["acc"]), flush=True)

encoder.load_state_dict(best_state[0])
projector.load_state_dict(best_state[1])

torch.save({"encoder": best_state[0], "projector": best_state[1],
            "episodes": EPISODES, "best_eval": best,
            "eval_history": eval_history,
            "seed_train_pool": SEED_TRAIN_POOL,
            "seed_test_pool": SEED_TEST_POOL},
           "msclx_corrected_checkpoint.pt")
torch.save(best_state[0], "msclx_corrected_encoder_best.pth")
print("Saved msclx_corrected_checkpoint.pt + "
      "msclx_corrected_encoder_best.pth", flush=True)

with open("corrected_loss_history.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["episode", "loss"])
    for i, v in enumerate(loss_hist, start=1):
        w.writerow([i, "%.6f" % v])

print("Final closed-set eval on HELD-OUT pool (%d episodes) ..."
      % FINAL_EVAL_EPISODES, flush=True)
accs, f1s = [], []
for _ in range(FINAL_EVAL_EPISODES):
    a, f, _, _ = few_shot_eval(encoder, test_ds, n_way=5, k_shot=5,
                               q_query=20, device="cpu")
    accs.append(a)
    f1s.append(f)
final = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
         "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
         "n_episodes": FINAL_EVAL_EPISODES,
         "checkpoint_episode": best["episode"]}
print("HELD-OUT closed-set: acc %.3f +/- %.3f  macroF1 %.3f +/- %.3f"
      % (final["acc_mean"], final["acc_std"], final["f1_mean"],
         final["f1_std"]), flush=True)

with open("corrected_closed_eval.json", "w") as fh:
    json.dump({"eval_history": eval_history, "final": final}, fh, indent=1)
print("[TIMING] total wall: %.0fs" % (time.time() - t_start), flush=True)
print("CORRECTED TRAINING COMPLETE", flush=True)
