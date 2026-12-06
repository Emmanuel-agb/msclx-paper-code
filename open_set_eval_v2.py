#!/usr/bin/env python3
"""
Open-set evaluation v2 — fixing MSCL-X's REJECTION RULE only.

The corrected encoder (msclx_corrected_encoder_best.pth, selected at
episode 1500) is FROZEN. The baselines (OpenMax-Lite / ICS-Lite /
GE2E-Lite) keep their v1 rules and scores (open_set_corrected_results
.md). The only thing that changes is how MSCL-X turns its per-class
Gaussian prototypes into an acceptance/rejection decision.

Why a v2 is needed: in v1, MSCL-X classified knowns best of all four
methods (known acc 0.393) but its raw Gaussian log-likelihood
rejection rule rejected almost nothing (unknown rejection 0.001), so
it trailed OpenMax-Lite on macro-F1 (0.276 vs 0.313).

Variants (all fitted on the SAME per-episode support Gaussians as v1:
mean + covariance with the notebook's 1e-3 shrinkage; LL = per-class
Gaussian log-likelihood matrix, MD = per-class Mahalanobis distance):

  V0  raw likelihood (v1 rule, reproduced as a harness check):
      pred = argmax LL, score = max LL.
  V1  Mahalanobis: pred = argmin MD, score = -min MD.
      (CHANGES the classifier as well as the score — documented.)
  V1b Mahalanobis score, likelihood prediction:
      pred = argmax LL, score = -min MD. Isolates the effect of the
      score alone.
  V2  likelihood-ratio: pred = argmax LL,
      score = max LL - loglik under a single background Gaussian
      fitted on ALL support embeddings of the episode.
  V3  energy-style: pred = argmax LL, score = logsumexp_c LL_c
      (i.e. the negative energy of the Gaussian mixture with uniform
      class priors, up to the -log(n_way) constant).

Fallback variants, designed from CALIBRATION diagnostics only
(explore_v2_cal.py; the test episodes played no part in their
design): every global score above sits at cal AUROC 0.47-0.53, while
OpenMax-Lite's per-class Weibull-tail score reaches 0.624 on the
same calibration episodes, and the per-unknown-class breakdown shows
the QAM-continuation unknowns (128QAM/256QAM/APSK16) are
ANTI-separable under any raw distance (AUROC 0.34-0.40 — they sit
closer to the class prototypes than scattered genuine queries do),
while FSK unknowns separate fine (0.62-0.76). The ingredient the
plain scores lack is per-class tail normalisation, so:

  V4  Mahalanobis + Weibull tail: pred = argmin MD; score =
      1 - WeibullCDF_pred(MD_pred), with a per-class Weibull fitted
      on calibration episodes to the largest-20 MDs of that class's
      known queries to their own class Gaussian (OpenMax's tail
      mechanism transplanted onto MSCL-X's Gaussian distances).
  V5  relative Mahalanobis (distance analogue of V2):
      pred = argmin MD, score = -(min_c MD_c - MD_background), the
      background being the pooled support Gaussian.
  V6  per-class Mahalanobis thresholds: pred = argmin MD; a query
      predicted as class c is accepted iff MD_c <= tau_c, where
      tau_c is the q-quantile of class c's calibration MDs (known
      queries to their own Gaussian) and the single level q is
      selected on calibration NA. Implemented as score =
      tau_pred - MD_pred with a fixed 0 threshold so the metric
      machinery is unchanged.

HONESTY PROTOCOL (same as v1, non-negotiable):
  * Every threshold is calibrated ONLY on the calibration episodes
    (30, separate data instances), maximizing normalized accuracy —
    the identical rule used for every method in v1.
  * The 100 held-out test episodes (identical pools/episodes to
    open_set_eval_corrected.py — same seeds, so the comparison with
    the published baseline scores is exact) are scored exactly ONCE
    per variant, for the final numbers.
  * Score-distribution diagnostics (AUROC etc.) are computed on the
    CALIBRATION episodes only.
  * Every variant tried is reported, win or lose.

Usage:
  python3 open_set_eval_v2.py [--cal-only]
Outputs: open_set_v2_results.md / .csv (unless --cal-only).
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
from open_set_eval import (SNR_BANDS, UNKNOWN_LABEL, Pool,
                           _gaussian_loglik, calibrate_threshold,
                           compute_metrics, embed_all, fmt,
                           load_encoder, load_notebook_namespace,
                           make_episodes, records_to_metrics)

SHRINK = 1e-3  # notebook covariance shrinkage, as in open_set_eval.msclx_scores


# --------------------------------------------------------------------------
# Per-episode Gaussian statistics (single fit, shared by all variants)
# --------------------------------------------------------------------------

def fit_class_gaussians(sup_emb, sup_lab, n_way, shrink=SHRINK):
    means, covs = [], []
    d = sup_emb.shape[1]
    for c in range(n_way):
        feats = sup_emb[sup_lab == c]
        means.append(feats.mean(axis=0))
        if len(feats) > 1:
            covs.append(np.cov(feats.T) + shrink * np.eye(d))
        else:
            covs.append(np.eye(d) * shrink)
    return means, covs


def maha_distance(z, mu, cov):
    """Mahalanobis distance with the same jitter escalation as
    open_set_eval._gaussian_loglik, so MD and LL use the same
    regularized covariance."""
    d = z.shape[0]
    diff = z - mu
    jitter = 1e-3
    for _ in range(5):
        try:
            c = cov + jitter * np.eye(d)
            sol = np.linalg.solve(c, diff)
            return float(np.sqrt(max(diff @ sol, 0.0)))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    var = np.diag(cov) + 1e-2
    return float(np.sqrt(np.sum(diff ** 2 / var)))


def episode_stats(ep):
    """Compute LL and MD matrices (n_queries x n_way), the
    background-Gaussian log-likelihood vector, and the background
    Mahalanobis distance vector for one episode."""
    sup_emb, sup_lab, q_emb = ep["sup_emb"], ep["sup_lab"], ep["q_emb"]
    n_way = len(ep["ep_classes"])
    means, covs = fit_class_gaussians(sup_emb, sup_lab, n_way)
    LL = np.array([[_gaussian_loglik(z, means[c], covs[c])
                    for c in range(n_way)] for z in q_emb])
    MD = np.array([[maha_distance(z, means[c], covs[c])
                    for c in range(n_way)] for z in q_emb])
    d = sup_emb.shape[1]
    bg_mu = sup_emb.mean(axis=0)
    bg_cov = np.cov(sup_emb.T) + SHRINK * np.eye(d)
    bg_ll = np.array([_gaussian_loglik(z, bg_mu, bg_cov) for z in q_emb])
    bg_md = np.array([maha_distance(z, bg_mu, bg_cov) for z in q_emb])
    return LL, MD, bg_ll, bg_md


def logsumexp(a, axis=1):
    m = a.max(axis=axis, keepdims=True)
    out = np.log(np.exp(a - m).sum(axis=axis)) + m[:, 0]
    return out


# Variant registry: name -> stats -> (pred_local, scores)
def _v0(st):
    LL, MD, bg_ll, bg_md = st
    return LL.argmax(axis=1), LL.max(axis=1)


def _v1(st):
    LL, MD, bg_ll, bg_md = st
    return MD.argmin(axis=1), -MD.min(axis=1)


def _v1b(st):
    LL, MD, bg_ll, bg_md = st
    return LL.argmax(axis=1), -MD.min(axis=1)


def _v2(st):
    LL, MD, bg_ll, bg_md = st
    return LL.argmax(axis=1), LL.max(axis=1) - bg_ll


def _v3(st):
    LL, MD, bg_ll, bg_md = st
    return LL.argmax(axis=1), logsumexp(LL, axis=1)


def _v5(st):
    LL, MD, bg_ll, bg_md = st
    return MD.argmin(axis=1), -(MD.min(axis=1) - bg_md)


VARIANTS = [
    ("V0 raw-likelihood (v1 rule)", _v0),
    ("V1 Mahalanobis", _v1),
    ("V1b Mahalanobis score / LL pred", _v1b),
    ("V2 likelihood-ratio", _v2),
    ("V3 energy (logsumexp LL)", _v3),
    ("V5 relative Mahalanobis", _v5),
]

# Variants needing cross-episode calibration artifacts (V4, V6) are
# handled separately in main(); their names:
V4_NAME = "V4 Mahalanobis + Weibull tail"
V6_NAME = "V6 per-class MD thresholds"


def collect_variant_records(variant_fn, episodes, stats_cache):
    records = []
    for i, ep in enumerate(episodes):
        pred_local, scores = variant_fn(stats_cache[i])
        pred_names = [ep["ep_classes"][int(p)] for p in pred_local]
        for pred, s, true_name, is_known, snr in zip(
                pred_names, scores, ep["q_true"], ep["q_known"],
                ep["q_snr"]):
            records.append({
                "pred": pred, "score": float(s),
                "true": true_name if is_known else UNKNOWN_LABEL,
                "is_known": bool(is_known), "snr": int(snr)})
    return records


def self_md_per_class(episodes, stats_cache):
    """For every KNOWN query in the given episodes: its Mahalanobis
    distance to its OWN class's Gaussian, grouped by class name.
    Used to fit V4's Weibull tails and V6's per-class thresholds —
    calibration episodes only."""
    per_class = {}
    for i, ep in enumerate(episodes):
        _, MD, _, _ = stats_cache[i]
        for qi, (true_name, is_known) in enumerate(
                zip(ep["q_true"], ep["q_known"])):
            if not is_known:
                continue
            local = ep["ep_classes"].index(true_name)
            per_class.setdefault(true_name, []).append(
                float(MD[qi, local]))
    return per_class


def fit_md_weibulls(episodes, stats_cache, tail_size=20):
    """V4 calibration: per-class Weibull fit on the largest
    `tail_size` self-MDs from the calibration episodes (mirrors
    open_set_eval.openmax_fit_weibulls, on Mahalanobis distances)."""
    from scipy import stats
    weibulls = {}
    for cname, ds in self_md_per_class(episodes, stats_cache).items():
        ds = np.sort(np.array(ds))
        tail = ds[-min(tail_size, len(ds)):]
        if len(tail) >= 3 and tail.max() > 0:
            shape, _loc, scale = stats.weibull_min.fit(tail, floc=0)
        else:
            shape, scale = 1.0, max(float(ds.max()), 1e-6)
        weibulls[cname] = (float(shape), float(scale))
    return weibulls


def v4_records(episodes, stats_cache, weibulls):
    from scipy import stats
    records = []
    for i, ep in enumerate(episodes):
        _, MD, _, _ = stats_cache[i]
        pred_local = MD.argmin(axis=1)
        for qi, p in enumerate(pred_local):
            cname = ep["ep_classes"][int(p)]
            shape, scale = weibulls.get(cname, (1.0, 1.0))
            score = 1.0 - stats.weibull_min.cdf(MD[qi, p], shape,
                                                scale=scale)
            true_name = ep["q_true"][qi]
            is_known = bool(ep["q_known"][qi])
            records.append({
                "pred": cname, "score": float(score),
                "true": true_name if is_known else UNKNOWN_LABEL,
                "is_known": is_known, "snr": int(ep["q_snr"][qi])})
    return records


def v6_taus(episodes, stats_cache, q):
    per_class = self_md_per_class(episodes, stats_cache)
    return {c: float(np.quantile(np.array(ds), q))
            for c, ds in per_class.items()}


def v6_records(episodes, stats_cache, taus):
    """Score = tau_pred - MD_pred; acceptance is score >= 0."""
    records = []
    for i, ep in enumerate(episodes):
        _, MD, _, _ = stats_cache[i]
        pred_local = MD.argmin(axis=1)
        for qi, p in enumerate(pred_local):
            cname = ep["ep_classes"][int(p)]
            score = taus.get(cname, 0.0) - MD[qi, p]
            true_name = ep["q_true"][qi]
            is_known = bool(ep["q_known"][qi])
            records.append({
                "pred": cname, "score": float(score),
                "true": true_name if is_known else UNKNOWN_LABEL,
                "is_known": is_known, "snr": int(ep["q_snr"][qi])})
    return records


def score_diagnostics(records):
    """Known-vs-unknown separation of a variant's score, computed on
    CALIBRATION records only."""
    from sklearn.metrics import roc_auc_score
    ks = np.array([r["score"] for r in records if r["is_known"]])
    us = np.array([r["score"] for r in records if not r["is_known"]])
    y = np.array([1] * len(ks) + [0] * len(us))
    s = np.concatenate([ks, us])
    auroc = float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")
    return {
        "auroc": auroc,
        "known_mean": float(ks.mean()), "known_std": float(ks.std()),
        "unk_mean": float(us.mean()), "unk_std": float(us.std()),
        "frac_unk_above_known_median":
            float(np.mean(us > np.median(ks))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint",
                    default=os.path.join(
                        HERE, "msclx_corrected_encoder_best.pth"))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--cal-episodes", type=int, default=30)
    ap.add_argument("--num-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--cal-only", action="store_true",
                    help="calibration + diagnostics only; never touches "
                         "the test episodes")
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
    print("Computing per-episode Gaussian statistics (calibration) ...")
    cal_stats = [episode_stats(ep) for ep in cal_eps]

    thresholds, diags = {}, {}
    cal_records = {}
    all_names = [n for n, _ in VARIANTS] + [V4_NAME, V6_NAME]
    for name, fn in VARIANTS:
        recs = collect_variant_records(fn, cal_eps, cal_stats)
        cal_records[name] = recs
        tau, na = calibrate_threshold(recs)
        thresholds[name] = tau
        diags[name] = score_diagnostics(recs)
        print("  %-34s tau=%12.4f (cal NA=%.3f)  cal AUROC=%.3f"
              % (name, tau, na, diags[name]["auroc"]))

    # V4: fit per-class Weibull tails on calibration self-MDs, then
    # calibrate its global threshold on calibration records.
    md_weibulls = fit_md_weibulls(cal_eps, cal_stats)
    recs4 = v4_records(cal_eps, cal_stats, md_weibulls)
    cal_records[V4_NAME] = recs4
    tau, na = calibrate_threshold(recs4)
    thresholds[V4_NAME] = tau
    diags[V4_NAME] = score_diagnostics(recs4)
    print("  %-34s tau=%12.4f (cal NA=%.3f)  cal AUROC=%.3f"
          % (V4_NAME, tau, na, diags[V4_NAME]["auroc"]))

    # V6: select the per-class threshold quantile level q on
    # calibration NA; acceptance is score >= 0 by construction.
    best_q, best_na = None, -1.0
    for q in np.linspace(0.50, 1.00, 26):
        taus_q = v6_taus(cal_eps, cal_stats, float(q))
        recs_q = v6_records(cal_eps, cal_stats, taus_q)
        na_q = records_to_metrics(recs_q, 0.0)["norm_acc"]
        if na_q > best_na:
            best_q, best_na, v6_tau_map = float(q), na_q, taus_q
    recs6 = v6_records(cal_eps, cal_stats, v6_tau_map)
    cal_records[V6_NAME] = recs6
    thresholds[V6_NAME] = 0.0
    diags[V6_NAME] = score_diagnostics(recs6)
    print("  %-34s q=%.2f (cal NA=%.3f)  cal AUROC=%.3f"
          % (V6_NAME, best_q, best_na, diags[V6_NAME]["auroc"]))

    if args.cal_only:
        print("--cal-only: test episodes untouched. (%.1fs)"
              % (time.time() - t0))
        return

    # --- Test: each variant scored exactly once --------------------------
    test_eps = make_episodes(np.random.default_rng(args.seed + 1),
                             pools["test"][0], pools["test"][1],
                             args.episodes, proto)
    print("Computing per-episode Gaussian statistics (test) ...")
    test_stats = [episode_stats(ep) for ep in test_eps]

    rows = []
    test_records = {}
    for name, fn in VARIANTS:
        test_records[name] = collect_variant_records(fn, test_eps,
                                                     test_stats)
    test_records[V4_NAME] = v4_records(test_eps, test_stats, md_weibulls)
    test_records[V6_NAME] = v6_records(test_eps, test_stats, v6_tau_map)
    for name in all_names:
        recs = test_records[name]
        scopes = [("Overall", recs)]
        for band_name, in_band in SNR_BANDS:
            scopes.append((band_name,
                           [r for r in recs if in_band(r["snr"])]))
        for scope, srecs in scopes:
            m = records_to_metrics(srecs, thresholds[name])
            m.update({"variant": name, "scope": scope})
            rows.append(m)
            print("  %-34s %-12s macro-F1=%s NA=%s AKS=%s AUS=%s"
                  % (name, scope, fmt(m["macro_f1"]), fmt(m["norm_acc"]),
                     fmt(m["known_acc"]), fmt(m["unknown_rej"])))

    np.savez(os.path.join(args.out_dir, "open_set_v2_scores.npz"),
             **{"cal::" + n: np.array([r["score"] for r in cal_records[n]])
                for n in all_names},
             **{"cal_known::" + n: np.array(
                 [r["is_known"] for r in cal_records[n]])
                for n in all_names})

    # --- Results document -------------------------------------------------
    overall = {r["variant"]: r for r in rows if r["scope"] == "Overall"}
    best_name = max(all_names[1:], key=lambda n: overall[n]["macro_f1"])
    lines = [
        "# MSCL-X open-set evaluation v2 — rejection-rule variants",
        "",
        "Checkpoint: `%s` (FROZEN — only the rejection rule changes).  "
        % os.path.basename(args.checkpoint),
        "Protocol: identical to open_set_eval_corrected.py — same "
        "pools, same episodes (seed %d), same calibration rule "
        "(threshold maximizing normalized accuracy on %d separate "
        "calibration episodes). Test episodes: %d, scored exactly once "
        "per variant.  " % (args.seed, args.cal_episodes, args.episodes),
        "Baselines keep their v1 rules and v1 scores "
        "(open_set_corrected_results.md).  ",
        "",
        "## Overall (held-out test, 1,500 known + 1,500 unknown queries)",
        "",
        "| Variant | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. "
        "| Known FRR | Cal AUROC |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in all_names:
        r = overall[name]
        lines.append("| %s | %s | %s | %s | %s | %s | %.3f |"
                     % (name, fmt(r["macro_f1"]), fmt(r["norm_acc"]),
                        fmt(r["known_acc"]), fmt(r["unknown_rej"]),
                        fmt(r["known_frr"]), diags[name]["auroc"]))
    lines += [
        "",
        "Reference — v1 baselines (unchanged): OpenMax-Lite macro-F1 "
        "0.313 / NA 0.356 / known 0.369 / unk-rej 0.229; ICS-Lite "
        "0.271 / 0.351 / 0.388 / 0.003; GE2E-Lite 0.279 / 0.346 / "
        "0.379 / 0.038.",
        "",
        "## Calibration-set score diagnostics (known vs unknown queries)",
        "",
        "| Variant | AUROC | Known score mean ± std | Unknown score "
        "mean ± std | Frac. unknowns above known median |",
        "|---|---|---|---|---|",
    ]
    for name in all_names:
        d = diags[name]
        lines.append("| %s | %.3f | %.2f ± %.2f | %.2f ± %.2f | %.3f |"
                     % (name, d["auroc"], d["known_mean"], d["known_std"],
                        d["unk_mean"], d["unk_std"],
                        d["frac_unk_above_known_median"]))
    lines += [
        "",
        "## Per-SNR bands — best variant by held-out macro-F1 (%s)"
        % best_name,
        "",
        "| Scope | Macro-F1 | Norm. Acc. | Known Acc. | Unknown Rej. "
        "| Known FRR | Queries (K/U) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["variant"] == best_name:
            lines.append("| %s | %s | %s | %s | %s | %s | %d/%d |"
                         % (r["scope"], fmt(r["macro_f1"]),
                            fmt(r["norm_acc"]), fmt(r["known_acc"]),
                            fmt(r["unknown_rej"]), fmt(r["known_frr"]),
                            r["n_known"], r["n_unknown"]))
    lines += [
        "",
        "Thresholds (calibrated on calibration episodes only): "
        + "; ".join("%s = %.4f" % (n, thresholds[n]) for n in all_names)
        + "; V6 quantile level q = %.2f (per-class taus in the run "
        "log / script)." % best_q,
        "",
    ]
    md_path = os.path.join(args.out_dir, "open_set_v2_results.md")
    with open(md_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    csv_path = os.path.join(args.out_dir, "open_set_v2_results.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "scope", "macro_f1", "norm_acc",
                    "known_acc", "unknown_rej", "known_frr",
                    "n_known_queries", "n_unknown_queries",
                    "cal_auroc"])
        for r in rows:
            w.writerow([r["variant"], r["scope"], "%.4f" % r["macro_f1"],
                        "%.4f" % r["norm_acc"], "%.4f" % r["known_acc"],
                        "%.4f" % r["unknown_rej"], "%.4f" % r["known_frr"],
                        r["n_known"], r["n_unknown"],
                        "%.4f" % diags[r["variant"]]["auroc"]])
    print("Wrote %s and %s (%.1fs total)"
          % (md_path, csv_path, time.time() - t0))


if __name__ == "__main__":
    main()
