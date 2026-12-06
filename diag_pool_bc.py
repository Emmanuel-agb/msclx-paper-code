"""Follow-up to diag_pool_isolation.py: runs arms B and C only (arm A
finished before a service restart killed the original process) and
merges results into diag_pool_results.json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import diag_pool_isolation as base

CD, TRAIN_MODS = base.CD, base.TRAIN_MODS
OUT = "diag_pool_results.json"
with open(OUT) as fh:
    results = json.load(fh)


def save():
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1)


print("Building shared FRESH impaired eval pool (seed 999) ...", flush=True)
np.random.seed(999)
fresh_imp = CD(TRAIN_MODS, num_per_class=300, snr_range=(-10, 20),
               num_samples=256)

print("\nARM B: big pool 3000/class impaired, seed 2002", flush=True)
t0 = time.time()
np.random.seed(2002)
pool_b = CD(TRAIN_MODS, num_per_class=3000, snr_range=(-10, 20),
            num_samples=256)
print("  big pool built: %d images in %.0fs" % (len(pool_b),
                                                time.time() - t0),
      flush=True)
enc_b = base.train_arm(pool_b)
results["B_big_impaired"] = {
    "fresh": base.evaluate(enc_b, fresh_imp, 40, "B on FRESH impaired"),
    "own_pool": base.evaluate(enc_b, pool_b, 25, "B on OWN pool")}
save()
del pool_b

print("\nARM C: clean control 300/class, no impairments, SNR 15",
      flush=True)
pool_c = base.CleanDataset(TRAIN_MODS, num_per_class=300, snr_db=15,
                           seed=2003)
fresh_clean = base.CleanDataset(TRAIN_MODS, num_per_class=300, snr_db=15,
                                seed=2004)
enc_c = base.train_arm(pool_c)
results["C_small_clean"] = {
    "fresh": base.evaluate(enc_c, fresh_clean, 40, "C on FRESH clean"),
    "own_pool": base.evaluate(enc_c, pool_c, 25, "C on OWN pool")}
save()
print("\nARMS B+C DONE", flush=True)
