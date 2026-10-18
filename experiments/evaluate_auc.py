#!/usr/bin/env python3
"""
Step 4 - frame-level AUC-ROC on UCF-Crime, Tier 1 / Tier 2, for one or
more systems, with video-level bootstrap confidence intervals.

Protocol (identical to EventVAD's evaluate.py and the standard Sultani et
al. protocol): per-frame scores and 0/1 labels are concatenated over all
videos of the tier and a single roc_auc_score is computed. Labels come from
the official annotation (0-based, end frame inclusive). Label length = the
number of frames actually decoded (frame_counts.json from step 1), so both
systems are scored against exactly the same frames; a system's score array
is truncated / zero-padded to that length (with a warning if they differ by
more than 1%).

    python experiments/evaluate_auc.py --tier 1 \
        --frame-counts cache/frame_counts.json \
        --system Ours=scores/ --system EventVAD=scores_eventvad/ \
        --bootstrap 1000 --output results/tier1.json

Reports, per system: AUC-ROC, AP (average precision), per-category AUC
(each category's videos + all Normal videos of the tier), and 95% bootstrap
CIs (videos resampled with replacement, anomalous and normal separately).
With 2+ systems it also reports the paired bootstrap CI of the AUC
difference (system - first system).

Note on per-category numbers: Robbery and Stealing have only 5 test videos
each, so their per-category AUCs have wide intervals - report the CIs.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ucf_crime_utils import (DEFAULT_ANNOTATION, VideoAnnotation, filter_by_tier,  # noqa: E402
                             load_annotations, load_frame_counts, video_key)


def load_scores_dir(scores_dir: str) -> Dict[str, np.ndarray]:
    out = {}
    for fn in os.listdir(scores_dir):
        if not fn.endswith('.json') or fn.endswith('.meta.json') or fn == 'run_config.json':
            continue
        with open(os.path.join(scores_dir, fn)) as f:
            d = json.load(f)
        if 'frame_scores' not in d:
            continue
        out[video_key(d['video'])] = np.asarray(d['frame_scores'], dtype=np.float64)
    return out


def build_labels(ann: Dict[str, VideoAnnotation], counts: Dict[str, int],
                 strict: bool = True) -> Dict[str, np.ndarray]:
    labels, missing = {}, []
    for k, a in ann.items():
        if k not in counts:
            missing.append(k)
            continue
        labels[k] = a.to_frame_labels(counts[k])
    if missing:
        msg = f"{len(missing)} tier videos have no frame count (not extracted?): {missing[:5]}"
        if strict:
            raise RuntimeError(msg + "  (use --allow-missing to evaluate the rest)")
        print("[EVAL] WARNING:", msg)
    return labels


def align(scores: Dict[str, np.ndarray], labels: Dict[str, np.ndarray], name: str,
          strict: bool = True) -> Dict[str, np.ndarray]:
    out, missing, mism = {}, [], []
    for k, lab in labels.items():
        if k not in scores:
            missing.append(k)
            continue
        s = scores[k]
        n = len(lab)
        if abs(len(s) - n) > max(2, 0.01 * n):
            mism.append((k, len(s), n))
        out[k] = s[:n] if len(s) >= n else np.concatenate([s, np.zeros(n - len(s))])
    if mism:
        print(f"[EVAL] {name}: {len(mism)} videos with >1% frame-count mismatch "
              f"(scores vs labels), e.g. {mism[:3]} - padded/truncated")
    if missing:
        msg = f"{name}: {len(missing)} videos have no scores: {missing[:5]}"
        if strict:
            raise RuntimeError(msg + "  (use --allow-missing to evaluate the rest)")
        print("[EVAL] WARNING:", msg)
    return out


def _concat(keys, scores, labels):
    s = np.concatenate([scores[k] for k in keys])
    y = np.concatenate([labels[k] for k in keys])
    return s, y


def auc_ap(keys, scores, labels) -> Tuple[float, float]:
    s, y = _concat(keys, scores, labels)
    if y.min() == y.max():
        return float('nan'), float('nan')
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def per_category(keys, ann, scores, labels) -> Dict[str, Dict]:
    normals = [k for k in keys if ann[k].category == 'Normal']
    cats = sorted({ann[k].category for k in keys} - {'Normal'})
    out = {}
    for c in cats:
        ck = [k for k in keys if ann[k].category == c]
        auc, ap = auc_ap(ck + normals, scores, labels)
        out[c] = {'auc': auc, 'ap': ap, 'num_videos': len(ck)}
    return out


def bootstrap(keys, ann, systems: Dict[str, Dict[str, np.ndarray]], labels, B: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    anom = [k for k in keys if ann[k].is_anomalous]
    norm = [k for k in keys if not ann[k].is_anomalous]
    names = list(systems)
    samples = {n: [] for n in names}
    for _ in range(B):
        ks = list(rng.choice(anom, len(anom))) + list(rng.choice(norm, len(norm)))
        y = np.concatenate([labels[k] for k in ks])
        for n in names:
            s = np.concatenate([systems[n][k] for k in ks])
            samples[n].append(roc_auc_score(y, s))
    res = {}
    for n in names:
        a = np.asarray(samples[n])
        res[n] = {'auc_ci95': [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]}
        if n != names[0]:
            d = a - np.asarray(samples[names[0]])
            res[n]['diff_vs_' + names[0]] = {
                'mean': float(d.mean()),
                'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                'p_le_0': float((d <= 0).mean())}
    return res


def evaluate(tier: int, frame_counts: Dict[str, int], systems: Dict[str, str],
             annotation: str = DEFAULT_ANNOTATION, B: int = 0, strict: bool = True,
             score_arrays: Dict[str, Dict[str, np.ndarray]] = None, verbose: bool = True):
    ann = filter_by_tier(load_annotations(annotation), tier, verbose=verbose)
    labels = build_labels(ann, frame_counts, strict)
    aligned = {}
    for name, path in systems.items():
        sc = score_arrays[name] if score_arrays and name in score_arrays else load_scores_dir(path)
        aligned[name] = align(sc, labels, name, strict)
    common = sorted(set.intersection(*[set(a) for a in aligned.values()]))
    if len(common) < len(labels):
        print(f"[EVAL] evaluating on {len(common)}/{len(labels)} videos present for every system")
    out = {'tier': tier, 'num_videos': len(common),
           'num_anomalous_videos': sum(ann[k].is_anomalous for k in common),
           'num_frames': int(sum(len(labels[k]) for k in common)),
           'num_anomalous_frames': int(sum(labels[k].sum() for k in common)),
           'systems': {}}
    for name, sc in aligned.items():
        auc, ap = auc_ap(common, sc, labels)
        out['systems'][name] = {'auc': auc, 'ap': ap,
                                'per_category': per_category(common, ann, sc, labels)}
    if B > 0:
        bs = bootstrap(common, ann, aligned, labels, B)
        for name in aligned:
            out['systems'][name].update(bs[name])
    return out


def print_report(res: Dict):
    print(f"\n=== Tier {res['tier']}: {res['num_videos']} videos "
          f"({res['num_anomalous_videos']} anomalous), {res['num_frames']:,} frames "
          f"({res['num_anomalous_frames']:,} anomalous) ===")
    for name, r in res['systems'].items():
        ci = r.get('auc_ci95')
        ci_s = f"  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ''
        print(f"{name:>14}: AUC {r['auc']:.4f}{ci_s}   AP {r['ap']:.4f}")
        for k, v in r.items():
            if k.startswith('diff_vs_'):
                print(f"{'':>16}AUC difference vs {k[8:]}: {v['mean']:+.4f} "
                      f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    cats = sorted({c for r in res['systems'].values() for c in r['per_category']})
    if cats:
        names = list(res['systems'])
        print("\nPer-category AUC (category videos + all Normal videos):")
        print(f"{'category':<15}{'n':>4} " + " ".join(f"{n:>12}" for n in names))
        for c in cats:
            n = res['systems'][names[0]]['per_category'].get(c, {}).get('num_videos', 0)
            vals = [res['systems'][s]['per_category'].get(c, {}).get('auc', float('nan')) for s in names]
            print(f"{c:<15}{n:>4} " + " ".join(f"{v:>12.4f}" for v in vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tier', type=int, choices=[1, 2], required=True)
    ap.add_argument('--frame-counts', required=True, help="cache/frame_counts.json from step 1")
    ap.add_argument('--system', action='append', required=True, help="LABEL=scores_dir (repeatable)")
    ap.add_argument('--annotation', default=DEFAULT_ANNOTATION)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    systems = dict(s.split('=', 1) for s in args.system)
    res = evaluate(args.tier, load_frame_counts(args.frame_counts), systems, args.annotation,
                   args.bootstrap, strict=not args.allow_missing)
    print_report(res)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(res, f, indent=1)
        print(f"\nSaved {args.output}")


if __name__ == '__main__':
    main()
