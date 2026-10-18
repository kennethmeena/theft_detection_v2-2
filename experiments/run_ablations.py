#!/usr/bin/env python3
"""
Run the planned ablations from cached events (no YOLO re-run needed).

  A1  reasoning backend   Prolog vs Python on the same facts
                          (needs events produced with --backend both)
  A2  rule weights        hand-set priors vs calibrate.py model(s)
  A3  decay window        W in --windows, linear vs constant, optional pre-window
  A4  YOLO confidence     re-runs step 2 at each --confs value (from the same
                          detection cache), then scores and evaluates
  A5  per-rule analysis   AUC using each event type alone, and leaving each out

    python experiments/run_ablations.py --events events_both/ --cache cache/ \
        --tier 1 --tier 2 --weights weights_tier1.json --out results/ablations

Writes <out>.json and <out>.md (tables ready to paste into Chapter 4).
AUCs here have no bootstrap CIs (to keep it fast); run evaluate_auc.py on
the configurations you report for CIs.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from rule_weights import ALL_EVENT_TYPES  # noqa: E402
from scoring import frame_scores_for  # noqa: E402
from evaluate_auc import evaluate  # noqa: E402
from ucf_crime_utils import load_frame_counts  # noqa: E402


def scores_from_events(events_dir, backend='prolog', window=30, mode='linear', pre=0,
                       weights=None, types=None):
    out = {}
    for fn in os.listdir(events_dir):
        if fn.endswith('.events.json'):
            d, s = frame_scores_for(os.path.join(events_dir, fn), backend, window, mode,
                                    pre, weights, types)
            out[d['video']] = s
    return out


def auc_of(score_dict, tier, counts, label='sys'):
    r = evaluate(tier, counts, {label: ''}, score_arrays={label: score_dict},
                 B=0, strict=False, verbose=False)
    s = r['systems'][label]
    return {'auc': s['auc'], 'ap': s['ap'],
            'per_category': {k: v['auc'] for k, v in s['per_category'].items()},
            'num_videos': r['num_videos']}


def backends_in(events_dir):
    for fn in os.listdir(events_dir):
        if fn.endswith('.events.json'):
            with open(os.path.join(events_dir, fn)) as f:
                return list(json.load(f)['backends'])
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--events', required=True, help="events dir (ideally from --backend both)")
    ap.add_argument('--cache', required=True, help="detection cache (for frame counts and A4)")
    ap.add_argument('--tier', type=int, action='append', choices=[1, 2])
    ap.add_argument('--backend', default='prolog', help="backend used for A2-A5")
    ap.add_argument('--window', type=int, default=30, help="decay window for A1, A2, A4, A5")
    ap.add_argument('--windows', default='10,20,30,45,60,90,150')
    ap.add_argument('--pre-windows', default='0,30')
    ap.add_argument('--weights', action='append', default=[], help="calibrated model JSON (A2)")
    ap.add_argument('--confs', default='0.25,0.35,0.45', help="A4 thresholds ('' to skip)")
    ap.add_argument('--a4-backend', default='prolog')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', required=True, help="output path prefix")
    args = ap.parse_args()

    tiers = args.tier or [1, 2]
    counts = load_frame_counts(os.path.join(args.cache, 'frame_counts.json'))
    res = {'config': vars(args)}
    md = []

    # ---------------- A1 ----------------
    bks = backends_in(args.events)
    if set(bks) >= {'prolog', 'python'}:
        mism, secs = 0, {b: 0.0 for b in bks}
        for fn in os.listdir(args.events):
            if fn.endswith('.events.json'):
                with open(os.path.join(args.events, fn)) as f:
                    d = json.load(f)
                mism += d.get('num_mismatch_frames', 0)
                for b in bks:
                    secs[b] += d['backends'][b]['seconds']
        res['A1'] = {'mismatch_frames': mism, 'reasoning_seconds': secs, 'tiers': {}}
        md += ["## A1 - Reasoning backend", "",
               f"Frames where Prolog and Python disagree: **{mism}**", "",
               "| Tier | Prolog AUC | Python AUC | Prolog time (s) | Python time (s) |",
               "|---|---|---|---|---|"]
        for t in tiers:
            a = {b: auc_of(scores_from_events(args.events, b, args.window), t, counts) for b in ('prolog', 'python')}
            res['A1']['tiers'][t] = a
            md.append(f"| {t} | {a['prolog']['auc']:.4f} | {a['python']['auc']:.4f} | "
                      f"{secs['prolog']:.1f} | {secs['python']:.1f} |")
        md.append("")
    else:
        md += ["## A1 - skipped (events were not produced with --backend both)", ""]

    # ---------------- A2 ----------------
    res['A2'] = {}
    md += ["## A2 - Rule weights", "", "| Weights | " + " | ".join(f"Tier {t} AUC" for t in tiers) + " |",
           "|---|" + "---|" * len(tiers)]
    variants = [('hand-set prior', None)]
    for w in args.weights:
        with open(w) as f:
            variants.append((os.path.basename(w), json.load(f)))
    for name, w in variants:
        row = {t: auc_of(scores_from_events(args.events, args.backend, args.window, weights=w), t, counts)
               for t in tiers}
        res['A2'][name] = row
        md.append(f"| {name} | " + " | ".join(f"{row[t]['auc']:.4f}" for t in tiers) + " |")
    md.append("")

    # ---------------- A3 ----------------
    res['A3'] = []
    md += ["## A3 - Decay window (frames)", "",
           "| W | mode | pre | " + " | ".join(f"Tier {t}" for t in tiers) + " |",
           "|---|---|---|" + "---|" * len(tiers)]
    for W in [int(x) for x in args.windows.split(',') if x]:
        for mode in ('linear', 'constant'):
            for pre in [int(x) for x in args.pre_windows.split(',') if x != '']:
                row = {t: auc_of(scores_from_events(args.events, args.backend, W, mode, pre), t, counts)['auc']
                       for t in tiers}
                res['A3'].append({'window': W, 'mode': mode, 'pre': pre, **{f'tier{t}': v for t, v in row.items()}})
                md.append(f"| {W} | {mode} | {pre} | " + " | ".join(f"{row[t]:.4f}" for t in tiers) + " |")
    md.append("")

    # ---------------- A4 ----------------
    res['A4'] = {}
    confs = [float(x) for x in args.confs.split(',') if x]
    if confs:
        md += ["## A4 - YOLO confidence threshold", "",
               "| conf | " + " | ".join(f"Tier {t}" for t in tiers) + " |", "|---|" + "---|" * len(tiers)]
        base = os.path.dirname(os.path.abspath(args.out))
        for c in confs:
            ev_dir = os.path.join(base, f"events_conf{c:.2f}")
            cmd = [sys.executable, os.path.join(HERE, 'run_reasoning.py'), '--cache', args.cache,
                   '--out', ev_dir, '--backend', args.a4_backend, '--workers', str(args.workers),
                   '--set', f'detection_confidence={c}']
            print("[A4]", " ".join(cmd))
            subprocess.run(cmd, check=True)
            row = {t: auc_of(scores_from_events(ev_dir, args.a4_backend, args.window), t, counts)['auc']
                   for t in tiers}
            res['A4'][c] = row
            md.append(f"| {c:.2f} | " + " | ".join(f"{row[t]:.4f}" for t in tiers) + " |")
        md.append("")

    # ---------------- A5 ----------------
    res['A5'] = {'only': {}, 'without': {}}
    md += ["## A5 - Per-rule analysis", "",
           "| Event type | " + " | ".join(f"only (T{t})" for t in tiers) + " | "
           + " | ".join(f"without (T{t})" for t in tiers) + " |",
           "|---|" + "---|" * (2 * len(tiers))]
    for et in ALL_EVENT_TYPES:
        only = {t: auc_of(scores_from_events(args.events, args.backend, args.window, types={et}), t, counts)['auc']
                for t in tiers}
        rest = set(ALL_EVENT_TYPES) - {et}
        wo = {t: auc_of(scores_from_events(args.events, args.backend, args.window, types=rest), t, counts)['auc']
              for t in tiers}
        res['A5']['only'][et], res['A5']['without'][et] = only, wo
        md.append(f"| {et} | " + " | ".join(f"{only[t]:.4f}" for t in tiers) + " | "
                  + " | ".join(f"{wo[t]:.4f}" for t in tiers) + " |")
    md.append("")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + '.json', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    with open(args.out + '.md', 'w') as f:
        f.write("# Ablation results\n\n" + "\n".join(md))
    print("\n".join(md))
    print(f"\nSaved {args.out}.json and {args.out}.md")


if __name__ == '__main__':
    main()
