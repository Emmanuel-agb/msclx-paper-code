#!/usr/bin/env python3
"""
Open-set evaluation of the CORRECTED MSCL-X encoder, on corrected data.

Identical protocol and decision rules to open_set_eval.py (5-way
5-shot support from known classes; queries = 3 known/class + 3 unknown
classes x 5; per-method rejection thresholds calibrated on separate
calibration episodes by maximizing normalized accuracy; GE2E-Lite
w/b grid; metrics overall and per SNR band) — the ONLY changes are:

  * the encoder is the corrected-run checkpoint (selected by held-out
    accuracy in corrected_train.py);
  * the data comes from msclx_corrected (corrected simulation:
    symbol-scale multipath, capped CFO, fixed FSK, joint rendering
    normalisation, SNR floor -4 dB);
  * the known class set is the corrected 9 classes (QPSK/4QAM merged);
  * the unknown set is 128QAM, 256QAM, the FIXED 2/4/8-FSK (now
    genuinely distinct from BPSK) and APSK16.

All evaluation data instances are generated with seeds disjoint from
the corrected training pool (31337) and the closed-set held-out pool
(777777): these are fresh instances the encoder never trained on.

Usage:
  python3 open_set_eval_corrected.py \
      --checkpoint msclx_corrected_encoder_best.pth
Outputs: open_set_corrected_results.md / .csv
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import msclx_corrected as C
from open_set_eval import (METHODS, SNR_BANDS, Pool, calibrate_threshold,
                           collect_records, embed_all, fmt, load_encoder,
                           load_notebook_namespace, make_episodes,
                           openmax_fit_weibulls, records_to_metrics)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint",
                    default=os.path.join(HERE,
                                         "msclx_corrected_encoder_best.pth"))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--cal-episodes", type=int, default=30)
    ap.add_argument("--num-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--out-prefix", default="open_set_corrected")
    args = ap.parse_args()

    ns = load_notebook_namespace()
    encoder = load_encoder(ns, args.checkpoint)

    proto = {"n_way": 5, "k_shot": 5, "q_known": 3,
             "u_way": 3, "q_unknown": 5}

    t0 = time.time()
    print("Generating corrected datasets (num_per_class=%d) ..."
          % args.num_per_class)
    pools = {}
    for tag, seed in (("test", args.seed), ("cal", args.seed + 10000)):
        known_ds = C.CorrectedConstellationDataset(
            C.KNOWN_MODS, args.num_per_class, seed=seed)
        unk_ds = C.CorrectedConstellationDataset(
            C.UNKNOWN_MODS, args.num_per_class, seed=seed + 1)
        pools[tag] = (Pool(known_ds, embed_all(encoder, known_ds)),
                      Pool(unk_ds, embed_all(encoder, unk_ds)))
        print("  %s pools embedded: %d known + %d unknown samples"
              % (tag, len(known_ds), len(unk_ds)))

    cal_eps = make_episodes(np.random.default_rng(args.seed + 2),
                            pools["cal"][0], pools["cal"][1],
                            args.cal_episodes, proto)
    test_eps = make_episodes(np.random.default_rng(args.seed + 1),
                             pools["test"][0], pools["test"][1],
                             args.episodes, proto)

    print("Fitting OpenMax-Lite Weibull tails on calibration episodes ...")
    weibulls = openmax_fit_weibulls(cal_eps)
    thresholds, ge2e_wb = {}, (10.0, -5.0)
    for method in METHODS:
        if method == "GE2E-Lite":
            best = None
            for w in (5.0, 10.0, 15.0, 20.0):
                for b in (-5.0, -2.0, 0.0):
                    recs = collect_records(method, cal_eps,
                                           ge2e_wb=(w, b))
                    tau, na = calibrate_threshold(recs)
                    if best is None or na > best[2]:
                        best = (w, b, na, tau)
            ge2e_wb = (best[0], best[1])
            thresholds[method] = best[3]
            print("  GE2E-Lite: w=%.0f b=%.0f, threshold=%.4f "
                  "(cal NA=%.3f)" % (best[0], best[1], best[3], best[2]))
        else:
            recs = collect_records(method, cal_eps, weibulls=weibulls)
            tau, na = calibrate_threshold(recs)
            thresholds[method] = tau
            print("  %s: threshold=%.4f (cal NA=%.3f)" % (method, tau, na))

    rows = []
    for method in METHODS:
        recs = collect_records(method, test_eps, weibulls=weibulls,
                               ge2e_wb=ge2e_wb)
        scopes = [("Overall", recs)]
        for band_name, in_band in SNR_BANDS:
            scopes.append((band_name,
                           [r for r in recs if in_band(r["snr"])]))
        for scope, srecs in scopes:
            m = records_to_metrics(srecs, thresholds[method])
            m.update({"method": method, "scope": scope})
            rows.append(m)
            print("  %-12s %-12s macro-F1=%s NA=%s AKS=%s AUS=%s"
                  % (method, scope, fmt(m["macro_f1"]),
                     fmt(m["norm_acc"]), fmt(m["known_acc"]),
                     fmt(m["unknown_rej"])))

    header = [
        "# MSCL-X open-set evaluation — CORRECTED data, held-out instances",
        "",
        "Checkpoint: `%s`  " % os.path.basename(args.checkpoint),
        "Encoder: corrected run (msclx_corrected simulation), selected "
        "by held-out closed-set accuracy.  ",
        "Protocol: %d-way %d-shot support (known classes only); queries "
        "= %d known/class + %d unknown classes x %d. Test episodes: %d; "
        "calibration episodes: %d (separate data instances).  "
        % (proto["n_way"], proto["k_shot"], proto["q_known"],
           proto["u_way"], proto["q_unknown"], args.episodes,
           args.cal_episodes),
        "Known classes (9, QPSK/4QAM merged): %s  "
        % ", ".join(C.KNOWN_MODS),
        "Unknown classes: %s  " % ", ".join(C.UNKNOWN_MODS),
        "Data: corrected simulation (symbol-scale multipath, CFO "
        "<= 2e-4 cyc/sample, fixed FSK, joint rendering normalisation, "
        "SNR -4..20 dB); generation seeds disjoint from the training "
        "pool — all instances held out.  ",
        "Calibration rule: per-method rejection threshold maximizing "
        "normalized accuracy on the calibration episodes"
        + ("; GE2E-Lite w=%.0f, b=%.0f." % ge2e_wb),
        "Thresholds: " + "; ".join(
            "%s = %.4f" % (m, thresholds[m]) for m in METHODS),
        "",
        "| Method | Scope | Macro-F1 | Norm. Acc. | Known Acc. | "
        "Unknown Rej. | Known FRR | Queries (K/U) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        header.append("| %s | %s | %s | %s | %s | %s | %s | %d/%d |"
                      % (r["method"], r["scope"], fmt(r["macro_f1"]),
                         fmt(r["norm_acc"]), fmt(r["known_acc"]),
                         fmt(r["unknown_rej"]), fmt(r["known_frr"]),
                         r["n_known"], r["n_unknown"]))
    md_path = os.path.join(args.out_dir, args.out_prefix + "_results.md")
    with open(md_path, "w") as fh:
        fh.write("\n".join(header) + "\n")

    csv_path = os.path.join(args.out_dir, args.out_prefix + "_results.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "scope", "macro_f1", "norm_acc",
                    "known_acc", "unknown_rej", "known_frr",
                    "n_known_queries", "n_unknown_queries"])
        for r in rows:
            w.writerow([r["method"], r["scope"], "%.4f" % r["macro_f1"],
                        "%.4f" % r["norm_acc"], "%.4f" % r["known_acc"],
                        "%.4f" % r["unknown_rej"], "%.4f" % r["known_frr"],
                        r["n_known"], r["n_unknown"]])
    print("Wrote %s and %s (%.1fs total)"
          % (md_path, csv_path, time.time() - t0))


if __name__ == "__main__":
    main()
