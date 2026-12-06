#!/usr/bin/env python3
"""
CALIBRATION-ONLY exploration for open-set v2 fallback variants.

Motivation (from open_set_eval_v2.py --cal-only): the v1 Gaussians
(5 support samples per class in 128-d, rank <= 4 covariance) give
known-vs-unknown score AUROCs of 0.48-0.53 on calibration episodes
for every scoring rule tried (raw LL, Mahalanobis, LR, energy). The
score family, not the threshold, is the problem. This script measures
candidate replacement scores on the CALIBRATION episodes ONLY:

  * OpenMax-Lite's own score (reference: what does the winning v1
    baseline's score achieve on cal?)
  * pooled-covariance Mahalanobis (one covariance from all 25 support
    residuals — LDA-style)
  * per-class Mahalanobis with tuned shrinkage lambda (grid)
  * nearest-centroid cosine (no covariance at all)
  * kNN distance to support embeddings
  * projection-space (64-d, SupCon head) versions of the above
  * per-unknown-class AUROC breakdown for the most promising scores

Nothing here touches the test episodes. Designs/hyperparameters
chosen from these numbers are then frozen into open_set_eval_v2.py
and scored on test exactly once.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import msclx_corrected as C
from open_set_eval import (Pool, calibrate_threshold, embed_all,
                           load_encoder, load_notebook_namespace,
                           make_episodes, openmax_fit_weibulls,
                           openmax_scores)
from open_set_eval_v2 import episode_stats, fit_class_gaussians, logsumexp

SEED = 1234
N_CAL = 30


def auroc(records):
    from sklearn.metrics import roc_auc_score
    y = np.array([r["is_known"] for r in records])
    s = np.array([r["score"] for r in records])
    return float(roc_auc_score(y, s))


def make_records(episodes, fn):
    recs = []
    for ep in episodes:
        pred_names, scores = fn(ep)
        for pred, s, true_name, is_known, snr in zip(
                pred_names, scores, ep["q_true"], ep["q_known"],
                ep["q_snr"]):
            recs.append({"pred": pred, "score": float(s),
                         "true_mod": true_name,
                         "true": true_name if is_known else "UNKNOWN",
                         "is_known": bool(is_known), "snr": int(snr)})
    return recs


def report(tag, recs):
    tau, na = calibrate_threshold(recs)
    print("  %-44s calNA=%.3f  AUROC=%.3f  (tau=%.4g)"
          % (tag, na, auroc(recs), tau))
    return na, auroc(recs)


def md_matrix(sup_emb, sup_lab, q_emb, n_way, shrink=1e-3, pooled=False,
              jitter0=1e-3):
    d = sup_emb.shape[1]
    means, _ = fit_class_gaussians(sup_emb, sup_lab, n_way)
    if pooled:
        resid = sup_emb - np.stack([means[c] for c in sup_lab])
        covs = [np.cov(resid.T) + shrink * np.eye(d)] * n_way
    else:
        _, covs = fit_class_gaussians(sup_emb, sup_lab, n_way,
                                      shrink=shrink)
    MD = np.empty((len(q_emb), n_way))
    for c in range(n_way):
        diff = q_emb - means[c]
        jitter = jitter0
        for _ in range(5):
            try:
                sol = np.linalg.solve(covs[c] + jitter * np.eye(d),
                                      diff.T).T
                MD[:, c] = np.sqrt(np.maximum(
                    np.einsum("ij,ij->i", diff, sol), 0.0))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
    return MD, means


def main():
    ns = load_notebook_namespace()
    encoder = load_encoder(ns, os.path.join(
        HERE, "msclx_corrected_encoder_best.pth"))

    import torch
    proj = ns["ProjectionHead"](128, 64)
    ckpt = torch.load(os.path.join(HERE, "msclx_corrected_checkpoint.pt"),
                      map_location="cpu", weights_only=False)
    proj.load_state_dict(ckpt["projector"])
    proj.eval()

    def project(embs):
        with torch.no_grad():
            return proj(torch.from_numpy(embs).float()).numpy()

    proto = {"n_way": 5, "k_shot": 5, "q_known": 3,
             "u_way": 3, "q_unknown": 5}
    known_ds = C.CorrectedConstellationDataset(C.KNOWN_MODS, 300,
                                               seed=SEED + 10000)
    unk_ds = C.CorrectedConstellationDataset(C.UNKNOWN_MODS, 300,
                                             seed=SEED + 10001)
    enc_known = embed_all(encoder, known_ds)
    enc_unk = embed_all(encoder, unk_ds)

    cal_eps = make_episodes(np.random.default_rng(SEED + 2),
                            Pool(known_ds, enc_known),
                            Pool(unk_ds, enc_unk), N_CAL, proto)
    cal_eps_proj = make_episodes(np.random.default_rng(SEED + 2),
                                 Pool(known_ds, project(enc_known)),
                                 Pool(unk_ds, project(enc_unk)),
                                 N_CAL, proto)
    print("episode composition identical across spaces:",
          all((a["q_true"] == b["q_true"]) and
              (a["sup_lab"] == b["sup_lab"]).all()
              for a, b in zip(cal_eps, cal_eps_proj)))

    print("\n-- reference: OpenMax-Lite score on cal --")
    weibulls = openmax_fit_weibulls(cal_eps)

    def openmax_named(ep):
        pred_local, scores = openmax_scores(
            ep["sup_emb"], ep["sup_lab"], ep["q_emb"],
            len(ep["ep_classes"]), ep["ep_classes"], weibulls)
        return [ep["ep_classes"][int(p)] for p in pred_local], scores
    report("OpenMax-Lite (v1 rule)", make_records(cal_eps, openmax_named))

    print("\n-- encoder space (128-d) --")

    def pooled_md(ep):
        MD, _ = md_matrix(ep["sup_emb"], ep["sup_lab"], ep["q_emb"],
                          len(ep["ep_classes"]), pooled=True)
        names = ep["ep_classes"]
        return [names[i] for i in MD.argmin(axis=1)], -MD.min(axis=1)
    report("pooled-cov Mahalanobis", make_records(cal_eps, pooled_md))

    for lam in (3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
        def shrunk_md(ep, lam=lam):
            MD, _ = md_matrix(ep["sup_emb"], ep["sup_lab"], ep["q_emb"],
                              len(ep["ep_classes"]), shrink=lam)
            names = ep["ep_classes"]
            return [names[i] for i in MD.argmin(axis=1)], -MD.min(axis=1)
        report("per-class Mahalanobis shrink=%.3g" % lam,
               make_records(cal_eps, shrunk_md))

    def cosine_centroid(ep):
        sup, lab, q = ep["sup_emb"], ep["sup_lab"], ep["q_emb"]
        n = len(ep["ep_classes"])
        cents = np.stack([sup[lab == c].mean(axis=0) for c in range(n)])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-12
        sims = q @ cents.T
        names = ep["ep_classes"]
        return [names[i] for i in sims.argmax(axis=1)], sims.max(axis=1)
    cos_recs = make_records(cal_eps, cosine_centroid)
    report("nearest-centroid cosine", cos_recs)

    def euclid_centroid(ep):
        sup, lab, q = ep["sup_emb"], ep["sup_lab"], ep["q_emb"]
        n = len(ep["ep_classes"])
        cents = np.stack([sup[lab == c].mean(axis=0) for c in range(n)])
        D = np.linalg.norm(q[:, None, :] - cents[None, :, :], axis=2)
        names = ep["ep_classes"]
        return [names[i] for i in D.argmin(axis=1)], -D.min(axis=1)
    report("nearest-centroid Euclidean", make_records(cal_eps,
                                                      euclid_centroid))

    for k in (1, 3, 5):
        def knn(ep, k=k):
            sup, lab, q = ep["sup_emb"], ep["sup_lab"], ep["q_emb"]
            D = np.linalg.norm(q[:, None, :] - sup[None, :, :], axis=2)
            Ds = np.sort(D, axis=1)
            names = ep["ep_classes"]
            pred = [names[int(lab[j])] for j in D.argmin(axis=1)]
            return pred, -Ds[:, k - 1]
        report("kNN distance k=%d" % k, make_records(cal_eps, knn))

    print("\n-- projection space (64-d) --")
    report("proj pooled-cov Mahalanobis", make_records(
        cal_eps_proj, pooled_md))
    for lam in (1e-2, 1e-1, 1.0):
        def shrunk_md_p(ep, lam=lam):
            MD, _ = md_matrix(ep["sup_emb"], ep["sup_lab"], ep["q_emb"],
                              len(ep["ep_classes"]), shrink=lam)
            names = ep["ep_classes"]
            return [names[i] for i in MD.argmin(axis=1)], -MD.min(axis=1)
        report("proj per-class Mahalanobis shrink=%.3g" % lam,
               make_records(cal_eps_proj, shrunk_md_p))
    report("proj nearest-centroid cosine",
           make_records(cal_eps_proj, cosine_centroid))

    print("\n-- per-unknown-class AUROC (encoder space, cal) --")
    # score = -min pooled MD and cosine; break unknowns down by class
    def per_class_auroc(records_fn, tag):
        recs = records_fn()
        ks = np.array([r["score"] for r in recs if r["is_known"]])
        print("  %s:" % tag)
        for mod in C.UNKNOWN_MODS:
            us = np.array([r["score"] for r in recs
                           if not r["is_known"] and r["true_mod"] == mod])
            if len(us):
                from sklearn.metrics import roc_auc_score
                y = np.array([1] * len(ks) + [0] * len(us))
                a = roc_auc_score(y, np.concatenate([ks, us]))
                print("    vs %-7s n=%3d  AUROC=%.3f" % (mod, len(us), a))
    per_class_auroc(lambda: make_records(cal_eps, pooled_md),
                    "pooled Mahalanobis")
    per_class_auroc(lambda: cos_recs, "centroid cosine")


if __name__ == "__main__":
    main()
