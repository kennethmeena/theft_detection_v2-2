#!/usr/bin/env python3
"""
Ablation A2 - replace the hand-set rule weights with fitted ones.

Mode 'dev' (default, the one to report): fit on a development subset of the
UCF-Crime TRAINING videos. Those only have video-level labels (anomalous or
normal), so the model is fitted at video level on
    x_k = max over frames of the score of event type k
and then applied frame by frame as S(t) = sigmoid(b + sum_k w_k * x_k(t)),
the usual max-pooling MIL assumption. The test set is never touched.

    python experiments/calibrate.py --mode dev --events events_dev/ \
        --categories theft --out weights_tier1.json

    # --categories theft : positives = Burglary/Robbery/Shoplifting/Stealing
    # --categories all   : positives = every anomaly category (for Tier 2)

Mode 'test-cv' (an optimistic reference only - it uses test labels): k-fold
cross-validation over TEST videos with frame-level labels. Every video is
scored by a model that never saw it. Report it only as an upper-bound
reference, clearly labelled.

    python experiments/calibrate.py --mode test-cv --events events/ --tier 1 \
        --frame-counts cache/frame_counts.json --folds 5
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rule_weights import ALL_EVENT_TYPES  # noqa: E402
from scoring import load_events, type_matrix, score_matrix_columns  # noqa: E402
from ucf_crime_utils import (ALL_ANOMALY_CATEGORIES, DEFAULT_ANNOTATION, THEFT_CATEGORIES,  # noqa: E402
                             category_from_filename, filter_by_tier, load_annotations,
                             load_frame_counts)


def video_features(events_dir, backend, types):
    X, cats, names = [], [], []
    for fn in sorted(os.listdir(events_dir)):
        if not fn.endswith('.events.json'):
            continue
        d, ev = load_events(os.path.join(events_dir, fn), backend)
        M = type_matrix(d['num_frames'], ev, types)
        X.append(M.max(axis=0) if len(M) else np.zeros(len(types)))
        cats.append(category_from_filename(d['video']))
        names.append(d['video'])
    return np.asarray(X), cats, names


def fit_dev(args, types):
    X, cats, names = video_features(args.events, args.backend, types)
    pos = THEFT_CATEGORIES if args.categories == 'theft' else ALL_ANOMALY_CATEGORIES
    keep = [i for i, c in enumerate(cats) if c in pos or c == 'Normal']
    X, y = X[keep], np.asarray([1 if cats[i] in pos else 0 for i in keep])
    print(f"[CAL] dev videos: {len(y)} ({y.sum()} anomalous, {len(y) - y.sum()} normal)")
    if y.min() == y.max():
        raise SystemExit("need both anomalous and normal dev videos")
    lr = LogisticRegression(C=args.C, class_weight='balanced', max_iter=2000)
    lr.fit(X, y)
    try:
        print(f"[CAL] dev video-level AUC (in-sample): {roc_auc_score(y, lr.decision_function(X)):.4f}")
    except ValueError:
        pass
    model = {'model': 'logistic', 'fitted_on': 'ucf_crime_train_dev',
             'categories': args.categories, 'backend': args.backend,
             'types': list(types), 'coef': lr.coef_[0].round(6).tolist(),
             'intercept': float(lr.intercept_[0]), 'C': args.C,
             'num_dev_videos': int(len(y)), 'num_dev_anomalous': int(y.sum())}
    for t, w in zip(types, model['coef']):
        print(f"   {t:<22} {w:+.3f}")
    return model


def test_cv(args, types):
    counts = load_frame_counts(args.frame_counts)
    ann = filter_by_tier(load_annotations(args.annotation), args.tier)
    vids, feats, labs = [], [], []
    for fn in sorted(os.listdir(args.events)):
        if not fn.endswith('.events.json'):
            continue
        d, ev = load_events(os.path.join(args.events, fn), args.backend)
        k = d['video']
        if k not in ann or k not in counts:
            continue
        n = counts[k]
        M = score_matrix_columns(type_matrix(n, ev, types), args.decay_window, 'linear', 0)
        vids.append(k); feats.append(M); labs.append(ann[k].to_frame_labels(n))
    rng = np.random.default_rng(0)
    # stratified folds: anomalous and normal videos are split separately
    anom = [i for i, k in enumerate(vids) if ann[k].is_anomalous]
    norm = [i for i, k in enumerate(vids) if not ann[k].is_anomalous]
    folds = [np.concatenate(p).astype(int) for p in zip(np.array_split(rng.permutation(anom), args.folds),
                                             np.array_split(rng.permutation(norm), args.folds))]
    order = np.concatenate(folds)
    preds = [None] * len(vids)
    for fi, test_idx in enumerate(folds):
        held = set(test_idx.tolist())
        tr = [i for i in order if i not in held]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([labs[i] for i in tr])
        if len(ytr) > 400000:   # subsample to keep it fast
            sel = rng.choice(len(ytr), 400000, replace=False)
            Xtr, ytr = Xtr[sel], ytr[sel]
        if ytr.min() == ytr.max():
            raise SystemExit(f"fold {fi}: training frames contain one class only; "
                             f"use fewer --folds or more videos")
        lr = LogisticRegression(C=args.C, class_weight='balanced', max_iter=2000).fit(Xtr, ytr)
        for i in test_idx:
            preds[i] = lr.decision_function(feats[i])
    s = np.concatenate(preds); y = np.concatenate(labs)
    auc = roc_auc_score(y, s)
    print(f"[CAL] test {args.folds}-fold CV frame AUC (tier {args.tier}, decay {args.decay_window}): "
          f"{auc:.4f}  <- uses test labels; report only as a labelled upper-bound reference")
    return {'mode': 'test-cv', 'tier': args.tier, 'folds': args.folds,
            'decay_window': args.decay_window, 'auc': float(auc), 'backend': args.backend}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['dev', 'test-cv'], default='dev')
    ap.add_argument('--events', required=True)
    ap.add_argument('--backend', default='prolog')
    ap.add_argument('--categories', choices=['theft', 'all'], default='theft')
    ap.add_argument('--C', type=float, default=1.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--tier', type=int, choices=[1, 2], default=1)
    ap.add_argument('--frame-counts', default=None)
    ap.add_argument('--annotation', default=DEFAULT_ANNOTATION)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--decay-window', type=int, default=30)
    args = ap.parse_args()

    types = list(ALL_EVENT_TYPES)
    res = fit_dev(args, types) if args.mode == 'dev' else test_cv(args, types)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=1)
        print(f"[CAL] saved {args.out}")


if __name__ == '__main__':
    main()
