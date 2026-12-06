"""Diagnosis step 2: POOL-SIZE ISOLATION + IMPAIRMENT CONTROL.

Three arms, identical training (300 episodes, 5-way 5-shot/10-query,
lr 1e-3, SupCon t=0.1, same init seed, same episode RNG stream):
  A  small pool:   300/class impaired (the current recipe, fresh seed)
  B  big pool:   3,000/class impaired (10x unique images, fresh seed)
  C  clean control: 300/class, NO impairments, SNR fixed 15 dB
Each arm is evaluated with the notebook few_shot_eval (q_query=20) on
(a) a FRESH held-out pool it never trained on and (b) its OWN training
pool. A vs B isolates pool size / memorisation at equal compute;
C tests whether the impairment chain itself destroys the class signal.
Results are appended to diag_pool_results.json after every arm.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

from open_set_eval import load_notebook_namespace

ns = load_notebook_namespace()
CD = ns["ConstellationDataset"]
REG = ns["MOD_REGISTRY"]
Encoder, Projector = ns["EncoderMSCL"], ns["ProjectionHead"]
meta_train, few_shot_eval = ns["meta_train"], ns["few_shot_eval"]
render = ns["signal_to_constellation_image"]
TRAIN_MODS = ["BPSK", "QPSK", "8PSK", "16PSK",
              "4QAM", "16QAM", "32QAM", "64QAM", "4ASK", "8ASK"]
OUT = "diag_pool_results.json"
results = {}


class CleanDataset:
    """ConstellationDataset with impairments OFF and SNR fixed."""

    def __init__(self, mod_list, num_per_class=300, snr_db=15, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.samples, self.labels = [], []
        self.label_map = {m: i for i, m in enumerate(mod_list)}
        for m in mod_list:
            gen = REG[m]
            for _ in range(num_per_class):
                sig = gen(256)
                sig = ns["add_awgn"](sig, snr_db)
                self.samples.append(render(sig, img_size=64))
                self.labels.append(self.label_map[m])
        self.samples = np.stack(self.samples)
        self.labels = np.array(self.labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)


def evaluate(encoder, dataset, n_evals, tag):
    np.random.seed(777)  # same episode stream for every eval block
    accs, f1s = [], []
    for _ in range(n_evals):
        a, f, _, _ = few_shot_eval(encoder, dataset, n_way=5, k_shot=5,
                                   q_query=20, device="cpu")
        accs.append(a)
        f1s.append(f)
    out = {"acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
           "f1": float(np.mean(f1s)), "n": n_evals}
    print("  %s: acc %.3f +/- %.3f  macroF1 %.3f (n=%d)"
          % (tag, out["acc"], out["acc_std"], out["f1"], n_evals),
          flush=True)
    return out


def train_arm(pool, episodes=300):
    torch.manual_seed(7)          # identical init for every arm
    enc = Encoder(emb_dim=128)
    proj = Projector(in_dim=128, proj_dim=64)
    np.random.seed(123)           # identical episode stream for every arm
    t0 = time.time()
    meta_train(enc, proj, pool, n_way=5, k_shot=5, q_query=10,
               episodes=episodes, lr=1e-3, device="cpu")
    print("  trained %d episodes in %.0fs" % (episodes, time.time() - t0),
          flush=True)
    return enc


def save():
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1)


def main():
    print("Building shared FRESH impaired eval pool (seed 999) ...",
          flush=True)
    np.random.seed(999)
    fresh_imp = CD(TRAIN_MODS, num_per_class=300, snr_range=(-10, 20),
                   num_samples=256)

    print("\nARM A: small pool 300/class impaired, seed 2001", flush=True)
    np.random.seed(2001)
    pool_a = CD(TRAIN_MODS, num_per_class=300, snr_range=(-10, 20),
                num_samples=256)
    enc_a = train_arm(pool_a)
    results["A_small_impaired"] = {
        "fresh": evaluate(enc_a, fresh_imp, 40, "A on FRESH impaired"),
        "own_pool": evaluate(enc_a, pool_a, 25, "A on OWN pool")}
    save()

    print("\nARM B: big pool 3000/class impaired, seed 2002", flush=True)
    t0 = time.time()
    np.random.seed(2002)
    pool_b = CD(TRAIN_MODS, num_per_class=3000, snr_range=(-10, 20),
                num_samples=256)
    print("  big pool built: %d images in %.0fs"
          % (len(pool_b), time.time() - t0), flush=True)
    enc_b = train_arm(pool_b)
    results["B_big_impaired"] = {
        "fresh": evaluate(enc_b, fresh_imp, 40, "B on FRESH impaired"),
        "own_pool": evaluate(enc_b, pool_b, 25, "B on OWN pool")}
    save()
    del pool_b

    print("\nARM C: clean control 300/class, no impairments, SNR 15",
          flush=True)
    pool_c = CleanDataset(TRAIN_MODS, num_per_class=300, snr_db=15,
                          seed=2003)
    fresh_clean = CleanDataset(TRAIN_MODS, num_per_class=300, snr_db=15,
                               seed=2004)
    enc_c = train_arm(pool_c)
    results["C_small_clean"] = {
        "fresh": evaluate(enc_c, fresh_clean, 40, "C on FRESH clean"),
        "own_pool": evaluate(enc_c, pool_c, 25, "C on OWN pool")}
    save()
    print("\nALL ARMS DONE")


if __name__ == "__main__":
    main()
