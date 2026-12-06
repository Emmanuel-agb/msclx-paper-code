#!/usr/bin/env python3
"""
Open-set v2b — ONE further variant, composed from calibration
evidence only (see open_set_v2_results.md):

  V7  Weibull tail on RELATIVE Mahalanobis distance.
      Rationale, from calibration data alone: relative MD (V5) was
      the best raw distance separator on the calibration episodes
      (AUROC 0.646 vs 0.528 for plain MD), and per-class Weibull tail
      normalisation (V4) gave the best calibrated NA of the MD
      family (0.408). V7 composes the two: per-class Weibull fitted
      on calibration episodes to the largest-20 SELF relative MDs
      (MD to own class minus MD to the pooled background Gaussian);
      pred = argmin MD; score = 1 - WeibullCDF_pred(relMD_pred).

Honesty protocol identical to v2: threshold calibrated on the 30
calibration episodes only (max NA); the 100 held-out test episodes
(same seeds as v1/v2) are scored exactly once, for V7 only.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import msclx_corrected as C
from open_set_eval import (SNR_BANDS, UNKNOWN_LABEL, Pool,
                           calibrate_threshold, embed_all, fmt,
                           load_encoder, load_notebook_namespace,
                           make_episodes, records_to_metrics)
from open_set_eval_v2 import episode_stats, score_diagnostics

V7_NAME = "V7 Weibull tail on relative MD"
SEED = 1234


def self_relmd_per_class(episodes, stats_cache):
    per_class = {}
    for i, ep in enumerate(episodes):
        _, MD, _, bg_md = stats_cache[i]
        for qi, (true_name, is_known) in enumerate(
                zip(ep["q_true"], ep["q_known"])):
            if not is_known:
                continue
            local = ep["ep_classes"].index(true_name)
            per_class.setdefault(true_name, []).append(
                float(MD[qi, local] - bg_md[qi]))
    return per_class


def fit_relmd_weibulls(episodes, stats_cache, tail_size=20):
    from scipy import stats
    weibulls, shifts = {}, {}
    for cname, ds in self_relmd_per_class(episodes,
                                          stats_cache).items():
        ds = np.sort(np.array(ds))
        shift = max(0.0, -float(ds.min()) + 1e-6)
        tail = (ds + shift)[-min(tail_size, len(ds)):]
        if len(tail) >= 3 and tail.max() > 0:
            shape, _loc, scale = stats.weibull_min.fit(tail, floc=0)
        else:
            shape, scale = 1.0, max(float(tail.max()), 1e-6)
        weibulls[cname] = (float(shape), float(scale))
        shifts[cname] = shift
    return weibulls, shifts


def v7_records(episodes, stats_cache, weibulls, shifts):
    from scipy import stats
    records = []
    for i, ep in enumerate(episodes):
        _, MD, _, bg_md = stats_cache[i]
        pred_local = MD.argmin(axis=1)
        for qi, p in enumerate(pred_local):
            cname = ep["ep_classes"][int(p)]
            shape, scale = weibulls.get(cname, (1.0, 1.0))
            rel = MD[qi, p] - bg_md[qi] + shifts.get(cname, 0.0)
            score = 1.0 - stats.weibull_min.cdf(max(rel, 0.0), shape,
                                                scale=scale)
            true_name = ep["q_true"][qi]
            is_known = bool(ep["q_known"][qi])
            records.append({
                "pred": cname, "score": float(score),
                "true": true_name if is_known else UNKNOWN_LABEL,
                "is_known": is_known, "snr": int(ep["q_snr"][qi])})
    return records


def main():
    ns = load_notebook_namespace()
    encoder = load_encoder(ns, os.path.join(
        HERE, "msclx_corrected_encoder_best.pth"))
    proto = {"n_way": 5, "k_shot": 5, "q_known": 3,
             "u_way": 3, "q_unknown": 5}

    t0 = time.time()
    pools = {}
    for tag, seed in (("test", SEED), ("cal", SEED + 10000)):
        known_ds = C.CorrectedConstellationDataset(C.KNOWN_MODS, 300,
                                                   seed=seed)
        unk_ds = C.CorrectedConstellationDataset(C.UNKNOWN_MODS, 300,
                                                 seed=seed + 1)
        pools[tag] = (Pool(known_ds, embed_all(encoder, known_ds)),
                      Pool(unk_ds, embed_all(encoder, unk_ds)))
        print("  %s pools embedded" % tag)

    cal_eps = make_episodes(np.random.default_rng(SEED + 2),
                            pools["cal"][0], pools["cal"][1], 30, proto)
    cal_stats = [episode_stats(ep) for ep in cal_eps]
    weibulls, shifts = fit_relmd_weibulls(cal_eps, cal_stats)
    cal_recs = v7_records(cal_eps, cal_stats, weibulls, shifts)
    tau, cal_na = calibrate_threshold(cal_recs)
    d = score_diagnostics(cal_recs)
    print("  %s tau=%.4f (cal NA=%.3f) cal AUROC=%.3f"
          % (V7_NAME, tau, cal_na, d["auroc"]))

    test_eps = make_episodes(np.random.default_rng(SEED + 1),
                             pools["test"][0], pools["test"][1], 100,
                             proto)
    test_stats = [episode_stats(ep) for ep in test_eps]
    recs = v7_records(test_eps, test_stats, weibulls, shifts)
    scopes = [("Overall", recs)]
    for band_name, in_band in SNR_BANDS:
        scopes.append((band_name,
                       [r for r in recs if in_band(r["snr"])]))
    out = ["| %s | Scope | Macro-F1 | Norm. Acc. | Known Acc. | "
           "Unknown Rej. | Known FRR | Queries (K/U) |" % V7_NAME,
           "|---|---|---|---|---|---|---|---|"]
    for scope, srecs in scopes:
        m = records_to_metrics(srecs, tau)
        print("  %-34s %-12s macro-F1=%s NA=%s AKS=%s AUS=%s FRR=%s"
              % (V7_NAME, scope, fmt(m["macro_f1"]), fmt(m["norm_acc"]),
                 fmt(m["known_acc"]), fmt(m["unknown_rej"]),
                 fmt(m["known_frr"])))
        out.append("| %s | %s | %s | %s | %s | %s | %s | %d/%d |"
                   % (V7_NAME, scope, fmt(m["macro_f1"]),
                      fmt(m["norm_acc"]), fmt(m["known_acc"]),
                      fmt(m["unknown_rej"]), fmt(m["known_frr"]),
                      m["n_known"], m["n_unknown"]))
    with open(os.path.join(HERE, "open_set_v2b_v7.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("tau=%.4f calNA=%.3f calAUROC=%.3f (%.1fs)"
          % (tau, cal_na, d["auroc"], time.time() - t0))


if __name__ == "__main__":
    main()
