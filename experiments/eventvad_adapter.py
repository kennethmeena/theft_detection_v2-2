#!/usr/bin/env python3
"""
Convert EventVAD output into the shared per-frame score format.

EventVAD's scoring stage writes one line per event segment:
    /abs/path/<video_stem>_segments/segment_0003.mp4  <start>  <end>  <score>
(score -1 = the MLLM call failed or returned no number).

This script reproduces EventVAD's own evaluate.py exactly (score[s:end] =
score, where end = min(e, max_end), segments in start order, so later
segments overwrite the boundary frame; frames after the last segment end
score 0) and writes scores_eventvad/<stem>.json with the same schema as our
scoring.py, so evaluate_auc.py scores both systems on identical labels and
frame counts.

    python experiments/eventvad_adapter.py --scored eventvad_out/scored.txt \
        --frame-counts cache/frame_counts.json --out scores_eventvad/

--failed keep    (default, faithful): failed segments keep score -1
--failed zero    : failed segments -> 0
--failed median  : failed segments -> median of the video's valid segments
The number of failed segments is printed and saved; report it.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ucf_crime_utils import load_frame_counts  # noqa: E402


def video_name_from_segment(path: str, ext: str = '.mp4') -> str:
    d = os.path.basename(os.path.dirname(path))
    return (d[:-len('_segments')] if d.endswith('_segments') else d) + ext


def parse_scored(path: str, ext: str = '.mp4'):
    vids = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 4 or not p[1].lstrip('-').isdigit():
                continue
            vids[video_name_from_segment(p[0], ext)].append((int(p[1]), int(p[2]), float(p[3])))
    return vids


def segments_to_frames(segs, num_frames: int, failed: str = 'keep') -> np.ndarray:
    valid = [s for _, _, s in segs if s >= 0]
    fill = {'keep': None, 'zero': 0.0,
            'median': float(np.median(valid)) if valid else 0.0}[failed]
    max_end = max(e for _, e, _ in segs)
    n = max(num_frames, 1)
    scores = np.zeros(n, dtype=np.float64)
    for s, e, sc in sorted(segs, key=lambda x: x[0]):
        if sc < 0 and fill is not None:
            sc = fill
        end = min(e, max_end, n)
        if s < end:
            scores[s:end] = sc
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scored', required=True, help="EventVAD scored manifest (output of event_score.py)")
    ap.add_argument('--frame-counts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--failed', choices=['keep', 'zero', 'median'], default='keep')
    ap.add_argument('--ext', default='.mp4')
    args = ap.parse_args()

    counts = load_frame_counts(args.frame_counts)
    vids = parse_scored(args.scored, args.ext)
    os.makedirs(args.out, exist_ok=True)
    n_fail = n_seg = 0
    unknown = []
    for v, segs in sorted(vids.items()):
        n_seg += len(segs)
        n_fail += sum(1 for *_, s in segs if s < 0)
        if v not in counts:
            unknown.append(v)
            n = max(e for _, e, _ in segs)
        else:
            n = counts[v]
        sc = segments_to_frames(segs, n, args.failed)
        with open(os.path.join(args.out, os.path.splitext(v)[0] + '.json'), 'w') as f:
            json.dump({'video': v, 'num_frames': int(n), 'frame_scores': np.round(sc, 5).tolist(),
                       'params': {'system': 'EventVAD', 'failed': args.failed,
                                  'num_segments': len(segs),
                                  'num_failed_segments': sum(1 for *_, s in segs if s < 0)}}, f)
    summary = {'videos': len(vids), 'segments': n_seg, 'failed_segments': n_fail,
               'failed_policy': args.failed, 'videos_without_frame_count': unknown}
    with open(os.path.join(args.out, 'adapter_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(f"[ADAPT] {len(vids)} videos, {n_seg} segments, {n_fail} failed "
          f"({100 * n_fail / max(1, n_seg):.1f}%), policy={args.failed}")
    if unknown:
        print(f"[ADAPT] WARNING: {len(unknown)} videos not in frame_counts.json: {unknown[:5]}")


if __name__ == '__main__':
    main()
