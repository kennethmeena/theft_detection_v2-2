#!/usr/bin/env python3
"""
Detection-quality pilot (run on ~10 cached videos before the full run).

For each video: detections per frame and class, how often a person / a
valuable is visible, the person-box height distribution, and how many
person boxes the validation filter would reject (too small / wrong aspect
ratio) at the current config. Also writes a contact sheet of sampled
frames with boxes drawn, so you can eyeball YOLO on grainy CCTV.

    python experiments/pilot_yolo.py --cache cache/ --videos-dir /data/UCF_Crime/test \
        --only Shoplifting001_x264,Robbery048_x264,Normal_Videos_003_x264 --out results/pilot

Use it to decide whether the YOLO threshold (0.35), person threshold (0.5)
and person-size filter need adjusting BEFORE the main run; record what you
change (and why) for the methods chapter.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from pipeline import load_config  # noqa: E402
from pruning import resolution_scale  # noqa: E402
from run_reasoning import TARGET_CLASSES, load_cache  # noqa: E402

COLORS = {'person': (0, 255, 0), 'car': (255, 128, 0), 'backpack': (0, 200, 255),
          'handbag': (0, 128, 255), 'tv': (255, 0, 255), 'laptop': (0, 0, 255),
          'cell phone': (255, 255, 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--videos-dir', default=None, help="needed for the contact sheet")
    ap.add_argument('--only', default=None, help="comma-separated stems (default: all cached)")
    ap.add_argument('--samples', type=int, default=6, help="frames per video in the contact sheet")
    ap.add_argument('--config', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    stems = sorted(f[:-10] for f in os.listdir(args.cache) if f.endswith('.meta.json'))
    if args.only:
        keep = set(args.only.split(','))
        stems = [s for s in stems if s in keep]
    os.makedirs(args.out, exist_ok=True)
    report, tiles = {}, []
    for s in stems:
        meta, fr, cl, cf, bx = load_cache(args.cache, s)
        n = max(1, meta['processed_frames'])
        keep = cf >= cfg['detection_confidence']
        is_p = cl == 0
        keep &= ~is_p | (cf >= cfg['person_confidence'])
        fr, cl, cf, bx = fr[keep], cl[keep], cf[keep], bx[keep]
        scale = resolution_scale(meta['width'], meta['height'])
        per_class = {TARGET_CLASSES[c]: round(float((cl == c).sum()) / n, 3) for c in TARGET_CLASSES}
        h = bx[:, 3] - bx[:, 1]
        w = np.maximum(1, bx[:, 2] - bx[:, 0])
        ph, pa = h[cl == 0], (h / w)[cl == 0]
        min_h = cfg['person_min_height'] * scale
        rep = {
            'size': [meta['width'], meta['height']], 'frames': meta['num_frames'],
            'dets_per_frame': per_class,
            'frac_frames_with_person': round(len(set(fr[cl == 0].tolist())) / n, 3),
            'frac_frames_with_valuable': round(len(set(fr[np.isin(cl, [2, 24, 26, 62, 63, 67])].tolist())) / n, 3),
            'person_height_px': ({'p10': float(np.percentile(ph, 10)), 'median': float(np.median(ph)),
                                  'p90': float(np.percentile(ph, 90))} if len(ph) else None),
            'person_min_height_px_at_this_res': round(min_h, 1),
            'frac_person_boxes_too_small': round(float((ph < min_h).mean()), 3) if len(ph) else None,
            'frac_person_boxes_bad_aspect': round(float(((pa < cfg['person_aspect_min']) |
                                                          (pa > cfg['person_aspect_max'])).mean()), 3) if len(ph) else None,
        }
        report[s] = rep
        print(f"{s}: person in {rep['frac_frames_with_person']:.0%} of frames, valuable in "
              f"{rep['frac_frames_with_valuable']:.0%}; person boxes too small "
              f"{rep['frac_person_boxes_too_small']}, bad aspect {rep['frac_person_boxes_bad_aspect']}")

        if args.videos_dir:
            path = meta['path'] if os.path.exists(meta['path']) else os.path.join(args.videos_dir, meta['video'])
            cap = cv2.VideoCapture(path)
            for fi in np.linspace(0, meta['num_frames'] - 1, args.samples).astype(int):
                fi -= fi % max(1, meta.get('stride', 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, img = cap.read()
                if not ok:
                    continue
                for k in np.flatnonzero(fr == fi):
                    name = TARGET_CLASSES[int(cl[k])]
                    x1, y1, x2, y2 = bx[k].astype(int)
                    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[name], 1)
                    cv2.putText(img, f"{name} {cf[k]:.2f}", (x1, max(8, y1 - 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLORS[name], 1)
                cv2.putText(img, f"{s} #{fi}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                tiles.append(cv2.resize(img, (320, 240)))
            cap.release()

    with open(os.path.join(args.out, 'pilot_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    if tiles:
        cols = args.samples
        rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
                for i in range(0, len(tiles), cols)]
        cv2.imwrite(os.path.join(args.out, 'contact_sheet.jpg'), np.vstack(rows))
    print(f"Saved {args.out}/pilot_report.json" + (" and contact_sheet.jpg" if tiles else ""))


if __name__ == '__main__':
    main()
