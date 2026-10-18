#!/usr/bin/env python3
"""
Pick a reproducible development subset of UCF-Crime TRAINING videos, used
only for calibration (calibrate.py --mode dev) and parameter tuning. The
test split is never used for tuning.

    python experiments/make_dev_split.py --per-category 10 --normal 40 \
        --out data/dev_split.txt

Default: 10 videos from each theft category (Burglary, Robbery, Shoplifting,
Stealing) + 40 Normal = 80 videos. Add --all-categories to also take
--per-category videos from every other anomaly category (for Tier 2
calibration). The list holds paths relative to the UCF-Crime root, e.g.
'Shoplifting/Shoplifting005_x264.mp4'; download only those files.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ucf_crime_utils import (ALL_ANOMALY_CATEGORIES, DEFAULT_TRAIN_LIST,  # noqa: E402
                             THEFT_CATEGORIES, load_train_list)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-list', default=DEFAULT_TRAIN_LIST)
    ap.add_argument('--per-category', type=int, default=10)
    ap.add_argument('--normal', type=int, default=40)
    ap.add_argument('--all-categories', action='store_true')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    by_cat = {}
    for rel, cat in load_train_list(args.train_list):
        by_cat.setdefault(cat, []).append(rel)
    cats = ALL_ANOMALY_CATEGORIES if args.all_categories else THEFT_CATEGORIES
    chosen = []
    for c in sorted(cats):
        pool = sorted(by_cat.get(c, []))
        k = min(args.per_category, len(pool))
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), k, replace=False))]
        print(f"{c:<15} {k:>3} / {len(pool)}")
    normals = sorted(by_cat.get('Normal', []))
    k = min(args.normal, len(normals))
    chosen += [normals[i] for i in sorted(rng.choice(len(normals), k, replace=False))]
    print(f"{'Normal':<15} {k:>3} / {len(normals)}")
    with open(args.out, 'w') as f:
        f.write("\n".join(chosen) + "\n")
    print(f"{len(chosen)} dev videos -> {args.out}")


if __name__ == '__main__':
    main()
