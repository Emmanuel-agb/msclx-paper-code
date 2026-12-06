#!/usr/bin/env python3
"""Verification of msclx_corrected.py against the diagnosis.md S6 fixes.

Checks (all must PASS before the corrected training run):
  1. FSK: 2/4/8-FSK produce exactly 2/4/8 distinct symbol values; the
     sets differ across orders and none equals BPSK's {+1, -1}. (The
     notebook's FSK is shown for contrast: all orders collapse to
     {+1, -1}.)
  2. Multipath: a clean BPSK signal still shows two dominant clusters
     after the corrected channel — measured as the sign agreement
     between each transmitted symbol's sign and the received sample's
     sign (noiseless). Notebook multipath shown for contrast.
  3. Class information survives the corrected impairment chain: the
     per-class rendered-image entropy at SNR 10 dB varies by class
     (diagnosis: notebook-impaired entropy was 5.34-5.50 for EVERY
     class — statistically identical blobs).
  4. QPSK/4QAM merge: the corrected registry has no "4QAM".
  5. SNR floor: a corrected dataset's recorded SNRs are all >= -4 dB.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import msclx_corrected as C
from open_set_eval import load_notebook_namespace

ns = load_notebook_namespace()
ok = True


def check(name, cond, detail=""):
    global ok
    print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))
    ok = ok and cond


def uniq(symbols, nd=6):
    return set(map(tuple, np.round(
        np.stack([symbols.real, symbols.imag], axis=1), nd)))


print("1. FSK symbol value sets")
np.random.seed(0)
fsk_sets = {}
for M in (2, 4, 8):
    s = C.generate_fsk(20000, M)
    fsk_sets[M] = uniq(s)
    print("     corrected %dFSK: %d distinct symbol values" % (M, len(fsk_sets[M])))
bpsk_set = uniq(C.generate_psk(20000, 2))
print("     BPSK: %d distinct symbol values %s" % (len(bpsk_set), sorted(bpsk_set)))
check("counts are 2/4/8", [len(fsk_sets[M]) for M in (2, 4, 8)] == [2, 4, 8])
check("sets differ across orders",
      fsk_sets[2] != fsk_sets[4] and fsk_sets[4] != fsk_sets[8]
      and fsk_sets[2] != fsk_sets[8])
check("no FSK set equals BPSK's", all(fsk_sets[M] != bpsk_set for M in (2, 4, 8)))
np.random.seed(0)
old_sets = {M: uniq(ns["generate_fsk"](20000, M)) for M in (2, 4, 8)}
print("     (contrast) notebook FSK distinct values per order: %s — "
          "all equal to BPSK: %s"
          % ({M: len(old_sets[M]) for M in old_sets},
             all(old_sets[M] == bpsk_set for M in old_sets)))

print("2. BPSK two-cluster survival through multipath (noiseless)")
print("    Metric: for each output sample, find the DOMINANT contributing")
print("    transmitted symbol (largest convolution weight at that position,")
print("    computed exactly from the tap array and numpy's 'same' slicing)")
print("    and check whether the output's sign follows it. Applied PER")
print("    256-symbol signal, as the dataset generates them — this matters:")
print("    the notebook's 351-tap kernel is longer than the signal, so for")
print("    most output positions the direct (strongest) tap never lands")
print("    inside the signal at all.")


def notebook_taps():
    delays_ms = np.array([0.0, 0.25, 0.5, 1.0, 1.75])
    gains_db = np.array([0.0, -2.5, -5.0, -7.5, -12.5])
    gains = 10.0 ** (gains_db / 20.0)
    taps = np.zeros(int(delays_ms[-1] * 1e-3 * 200e3) + 1,
                    dtype=np.complex64)
    for d, g in zip(delays_ms, gains):
        taps[int(d * 1e-3 * 200e3)] += g
    return taps


def corrected_taps():
    gains = 10.0 ** (C.MULTIPATH_GAINS_DB / 20.0)
    taps = np.zeros(C.MULTIPATH_DELAYS_SYMBOLS[-1] + 1,
                    dtype=np.complex64)
    for d, g in zip(C.MULTIPATH_DELAYS_SYMBOLS, gains):
        taps[int(d)] += g
    return taps


def dominant_symbol_agreement(apply_fn, taps, n_signals=200, seed=1):
    np.random.seed(seed)
    agree, total = 0, 0
    L = 256
    full_len = L + len(taps) - 1
    same_len = max(L, len(taps))
    start = (full_len - same_len) // 2
    for _ in range(n_signals):
        tx = C.generate_psk(L, 2)
        rx = apply_fn(tx.copy())
        assert len(rx) == same_len
        for n in range(same_len):
            j = n + start                      # index into full conv
            ks = np.arange(L)
            tidx = j - ks
            valid = (tidx >= 0) & (tidx < len(taps))
            if not valid.any():
                continue
            w = np.abs(taps[tidx[valid]])
            k_star = ks[valid][int(np.argmax(w))]
            agree += float(np.sign(rx[n].real) == np.sign(tx[k_star].real))
            total += 1
    return agree / total


agree_new = dominant_symbol_agreement(C.apply_multipath, corrected_taps())
agree_old = dominant_symbol_agreement(ns["apply_multipath"], notebook_taps())
print("     dominant-symbol sign agreement: corrected %.3f | notebook "
          "%.3f (chance 0.50)" % (agree_new, agree_old))
print("     NOTE: this isolated per-sample metric does NOT discriminate")
print("     the two channels (both preserve the dominant symbol's sign")
print("     when it is present; the notebook kernel is so long that many")
print("     positions are single-tap edge cases, which trivially agree).")
print("     The notebook channel's damage is at the full-chain / image")
print("     level — position-dependent mixtures plus the CFO smearing —")
print("     which is what checks 3 and 3b measure. The assertion here is")
print("     only that the CORRECTED channel preserves BPSK's two")
print("     dominant clusters (agreement >> chance).")
check("corrected BPSK dominant-symbol agreement > 0.75", agree_new > 0.75)

print("3. Per-class image entropy at SNR 10 dB (mean of 30 images)")


def entropy(img):
    p = img.astype(np.float64).ravel()
    p = p / (p.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def class_entropies(gen_chain, render, registry, seed):
    np.random.seed(seed)
    out = {}
    for m in C.KNOWN_MODS + C.UNKNOWN_MODS:
        gen = registry[m]
        vals = []
        for _ in range(30):
            sig = gen(256)
            sig = gen_chain(sig)
            sig = ns["add_awgn"](sig, 10) if gen_chain is not None else sig
            vals.append(entropy(render(sig, img_size=64)))
        out[m] = float(np.mean(vals))
    return out


def corrected_chain(sig):
    sig = C.apply_multipath(sig)
    sig = C.apply_doppler(sig)
    sig = C.apply_cfo(sig)
    sig = C.apply_iq_imbalance(sig)
    return sig


def notebook_chain(sig):
    sig = ns["apply_multipath"](sig)
    sig = ns["apply_doppler"](sig)
    sig = ns["apply_cfo"](sig)
    sig = ns["apply_iq_imbalance"](sig)
    return sig


# NOTE: for the notebook chain/registry contrast, add_awgn is applied
# inside class_entropies via the notebook namespace (same function).
ent_new = class_entropies(corrected_chain, C.signal_to_constellation_image,
                          C.MOD_REGISTRY, seed=5)
ent_old = class_entropies(notebook_chain, ns["signal_to_constellation_image"],
                          ns["MOD_REGISTRY"], seed=5)
for m in C.KNOWN_MODS + C.UNKNOWN_MODS:
    old = ent_old.get(m, float("nan"))
    print("     %-7s corrected %.2f | notebook %.2f" % (m, ent_new[m], old))
spread_new = max(ent_new.values()) - min(ent_new.values())
spread_old = max(ent_old.values()) - min(ent_old.values())
print("     entropy spread across classes: corrected %.2f | notebook %.2f"
      % (spread_new, spread_old))
check("corrected entropy spread > 2x notebook spread",
      spread_new > 2 * spread_old)

print("3b. Class separability of the rendered images (Fisher-style ratio)")
print("    between-class distance of mean images / within-class scatter,")
print("    SNR 10 dB, 30 images/class. Ratio >> 1 = classes separable.")


def separability(gen_chain, render, registry, seed):
    np.random.seed(seed)
    mods = C.KNOWN_MODS + C.UNKNOWN_MODS
    imgs = {}
    for m in mods:
        gen = registry[m]
        arr = []
        for _ in range(30):
            sig = gen(256)
            sig = gen_chain(sig)
            sig = ns["add_awgn"](sig, 10)
            arr.append(render(sig, img_size=64).astype(np.float64))
        imgs[m] = np.stack(arr)
    means = {m: imgs[m].mean(axis=0) for m in mods}
    within = float(np.mean([np.sqrt(((imgs[m] - means[m]) ** 2)
                                     .sum(axis=(1, 2))).mean()
                            for m in mods]))
    dists = []
    for i, a in enumerate(mods):
        for b in mods[i + 1:]:
            dists.append(np.sqrt(((means[a] - means[b]) ** 2).sum()))
    between = float(np.mean(dists))
    return between, within, between / (within + 1e-12)


b_new, w_new, r_new = separability(corrected_chain,
                                   C.signal_to_constellation_image,
                                   C.MOD_REGISTRY, seed=6)
b_old, w_old, r_old = separability(notebook_chain,
                                   ns["signal_to_constellation_image"],
                                   ns["MOD_REGISTRY"], seed=6)
print("     corrected: between %.2f within %.2f ratio %.3f"
      % (b_new, w_new, r_new))
print("     notebook : between %.2f within %.2f ratio %.3f"
      % (b_old, w_old, r_old))
check("corrected separability ratio > 1.5x notebook ratio",
      r_new > 1.5 * r_old)

print("4. QPSK/4QAM merge")
check('"4QAM" absent from corrected registry', "4QAM" not in C.MOD_REGISTRY)
check('"QPSK" present', "QPSK" in C.MOD_REGISTRY)

print("5. SNR floor")
ds = C.CorrectedConstellationDataset(["BPSK", "QPSK"], num_per_class=60,
                                     seed=11)
print("     recorded SNRs: min %d, values %s"
          % (ds.snrs.min(), sorted(set(ds.snrs.tolist()))))
check("all SNRs >= -4 dB", ds.snrs.min() >= -4)

print("6. Saving corrected constellation grid figure")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
mods = C.KNOWN_MODS + C.UNKNOWN_MODS
fig, axes = plt.subplots(2, len(mods), figsize=(2.2 * len(mods), 4.6))
np.random.seed(7)
for j, m in enumerate(mods):
    gen = C.MOD_REGISTRY[m]
    sig = gen(256)
    axes[0, j].imshow(C.signal_to_constellation_image(sig),
                      cmap="viridis", origin="lower")
    axes[0, j].set_title(m, fontsize=8)
    sig2 = corrected_chain(gen(256))
    sig2 = ns["add_awgn"](sig2, 10)
    axes[1, j].imshow(C.signal_to_constellation_image(sig2),
                      cmap="viridis", origin="lower")
    for r in (0, 1):
        axes[r, j].axis("off")
axes[0, 0].set_ylabel("clean")
axes[1, 0].set_ylabel("corrected channel, 10 dB")
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "corrected_constellation_grid.png"), dpi=90)
plt.close(fig)
print("     saved corrected_constellation_grid.png")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
