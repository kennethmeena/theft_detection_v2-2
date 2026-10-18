#!/usr/bin/env python3
"""
Step 3 - turn fired events into one anomaly score per frame.

Each event at frame t0 with score C spreads forward over a window of W frames:
    linear:   S(t) = C * (1 - (t - t0) / W)      for t0 <= t < t0 + W
    constant: S(t) = C                            for t0 <= t < t0 + W
and optionally backwards over P frames (--pre-window, linear ramp-up), which
is legitimate for OFFLINE evaluation (EventVAD also scores whole segments
after seeing them). Overlapping contributions combine by pointwise max.
Frames with no event score 0.

Rule weights can be replaced without re-running the rules: --weights takes a
JSON {event_type: score}. For 'pickpocket' (whose score comes from a formula)
the given value MULTIPLIES the formula score. --weights also accepts the
logistic model written by calibrate.py (ablation A2), in which case
S(t) = sigmoid(b + sum_k w_k * x_k(t)) over the decayed per-type scores.

    python experiments/scoring.py --events events/ --out scores/ \
        --backend prolog --decay-window 30

Output: scores/<stem>.json  {"video", "num_frames", "frame_scores", "params"}
(the same schema the EventVAD adapter writes, so evaluate_auc.py treats
both systems identically).
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rule_weights import ALL_EVENT_TYPES  # noqa: E402


def load_events(path: str, backend: str = 'prolog'):
    with open(path) as f:
        d = json.load(f)
    if backend not in d['backends']:
        raise KeyError(f"{path}: backend '{backend}' not present "
                       f"(available: {list(d['backends'])})")
    return d, d['backends'][backend]['events']


def event_score(ev, weights: Optional[Dict[str, float]]) -> float:
    frame, etype, score = ev[0], ev[1], ev[2]
    if not weights or etype not in weights:
        return float(score)
    if etype == 'pickpocket':
        return float(score) * float(weights[etype])
    return float(weights[etype])


def raw_scores(num_frames: int, events: List, weights=None,
               types: Optional[set] = None) -> np.ndarray:
    raw = np.zeros(num_frames, dtype=np.float64)
    for ev in events:
        if types is not None and ev[1] not in types:
            continue
        f = int(ev[0])
        if 0 <= f < num_frames:
            s = event_score(ev, weights)
            if s > raw[f]:
                raw[f] = s
    return raw


def type_matrix(num_frames: int, events: List, types=ALL_EVENT_TYPES) -> np.ndarray:
    """(num_frames x K) max raw score per event type; used by calibrate.py."""
    idx = {t: i for i, t in enumerate(types)}
    M = np.zeros((num_frames, len(types)), dtype=np.float32)
    for ev in events:
        f, t = int(ev[0]), ev[1]
        if t in idx and 0 <= f < num_frames:
            M[f, idx[t]] = max(M[f, idx[t]], float(ev[2]))
    return M


def apply_decay(raw: np.ndarray, window: int, mode: str = 'linear',
                pre_window: int = 0) -> np.ndarray:
    """Max-propagate each fired score forward (and optionally backward).
    Vectorised over offsets: O((window + pre_window) * n)."""
    raw = np.asarray(raw, dtype=np.float64)
    n = len(raw)
    out = raw.copy()
    window = max(1, int(window))
    for k in range(1, window):
        w = 1.0 if mode == 'constant' else 1.0 - k / window
        if w <= 0:
            break
        np.maximum(out[k:], raw[:n - k] * w, out=out[k:])
    for k in range(1, int(pre_window) + 1):
        w = 1.0 if mode == 'constant' else 1.0 - k / (pre_window + 1)
        np.maximum(out[:n - k], raw[k:] * w, out=out[:n - k])
    return out


def score_matrix_columns(M: np.ndarray, window: int, mode: str, pre_window: int) -> np.ndarray:
    return np.stack([apply_decay(M[:, j], window, mode, pre_window)
                     for j in range(M.shape[1])], axis=1) if M.size else M


def logistic_scores(num_frames: int, events: List, model: Dict, window: int,
                    mode: str, pre_window: int = 0) -> np.ndarray:
    """Calibrated variant (ablation A2): sigmoid(b + sum_k w_k * x_k(t)) where
    x_k(t) is the decayed score of event type k at frame t. `model` is the
    JSON written by calibrate.py."""
    types = model['types']
    M = type_matrix(num_frames, events, types)
    Md = score_matrix_columns(M, window, mode, pre_window)
    z = Md @ np.asarray(model['coef'], dtype=np.float64) + float(model['intercept'])
    return 1.0 / (1.0 + np.exp(-z))


def frame_scores_for(path: str, backend: str, window: int, mode: str,
                     pre_window: int = 0, weights=None, types=None):
    d, events = load_events(path, backend)
    if types is not None:
        events = [e for e in events if e[1] in types]
    if weights and weights.get('model') == 'logistic':
        return d, logistic_scores(d['num_frames'], events, weights, window, mode, pre_window)
    raw = raw_scores(d['num_frames'], events, weights)
    return d, apply_decay(raw, window, mode, pre_window)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--events', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--backend', default='prolog')
    ap.add_argument('--decay-window', type=int, default=30)
    ap.add_argument('--decay-mode', choices=['linear', 'constant'], default='linear')
    ap.add_argument('--pre-window', type=int, default=0)
    ap.add_argument('--weights', default=None, help="JSON file {event_type: score}")
    ap.add_argument('--types', default=None, help="comma-separated event types to keep (default all)")
    args = ap.parse_args()

    weights = None
    if args.weights:
        with open(args.weights) as f:
            weights = json.load(f)
            if weights.get('model') != 'logistic':
                weights = weights.get('weights', weights)
    types = set(args.types.split(',')) if args.types else None
    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in os.listdir(args.events) if f.endswith('.events.json'))
    for fn in files:
        d, s = frame_scores_for(os.path.join(args.events, fn), args.backend, args.decay_window,
                                args.decay_mode, args.pre_window, weights, types)
        out = {'video': d['video'], 'num_frames': d['num_frames'],
               'frame_scores': np.round(s, 5).tolist(),
               'params': {'system': 'neuro-symbolic', 'backend': args.backend,
                          'decay_window': args.decay_window, 'decay_mode': args.decay_mode,
                          'pre_window': args.pre_window, 'weights': weights,
                          'types': sorted(types) if types else None}}
        with open(os.path.join(args.out, fn.replace('.events.json', '.json')), 'w') as f:
            json.dump(out, f)
    print(f"[SCORE] wrote {len(files)} score files to {args.out}")


if __name__ == '__main__':
    main()
