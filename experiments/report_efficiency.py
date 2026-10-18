#!/usr/bin/env python3
"""
Efficiency comparison: parameters, time per video, throughput, peak memory.

    python experiments/report_efficiency.py --cache cache/ --events events/ \
        --eventvad-timing eventvad_out/timing.jsonl --out results/efficiency

Ours: YOLO time and memory come from the detection cache metadata (step 1),
reasoning time from the events files (step 2). EventVAD: timing.jsonl is
written by the patched EventVAD scripts (one JSON line per video and stage,
with seconds, frames, peak GPU memory and parameter counts).

Report the hardware next to the numbers: ours on the M1 Pro, EventVAD on
whatever GPU the notebook ran on. Different hardware is fine for an
efficiency table as long as it is stated.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np


def summarize(vals):
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return None
    return {'mean': float(a.mean()), 'median': float(np.median(a)), 'total': float(a.sum()),
            'max': float(a.max()), 'n': int(a.size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--events', default=None)
    ap.add_argument('--backend', default='prolog')
    ap.add_argument('--eventvad-timing', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    metas = []
    for fn in os.listdir(args.cache):
        if fn.endswith('.meta.json'):
            with open(os.path.join(args.cache, fn)) as f:
                metas.append(json.load(f))
    reason = {}
    if args.events:
        for fn in os.listdir(args.events):
            if fn.endswith('.events.json'):
                with open(os.path.join(args.events, fn)) as f:
                    d = json.load(f)
                b = d['backends'].get(args.backend)
                if b:
                    reason[d['video']] = b['seconds'] + d.get('tracking_seconds', 0.0)

    frames = sum(m['num_frames'] for m in metas)
    per_video = [m['yolo_seconds'] + reason.get(m['video'], 0.0) for m in metas]
    ours = {
        'params': metas[0]['model_params'] if metas else None,
        'device': metas[0]['device'] if metas else None,
        'videos': len(metas), 'frames': frames,
        'yolo_seconds': summarize([m['yolo_seconds'] for m in metas]),
        'reasoning_seconds': summarize(list(reason.values())),
        'seconds_per_video': summarize(per_video),
        'frames_per_second': frames / max(1e-9, sum(per_video)),
        'peak_rss_mb': max((m['peak_rss_mb'] for m in metas), default=None),
        'peak_device_mem_mb': max((m['peak_device_mem_mb'] for m in metas), default=None),
    }
    res = {'ours': ours}

    if args.eventvad_timing and os.path.exists(args.eventvad_timing):
        stage = defaultdict(dict)
        params, peak, dev = {}, defaultdict(float), set()
        with open(args.eventvad_timing) as f:
            for line in f:
                r = json.loads(line)
                stage[r['stage']][r['video']] = r['seconds']
                peak[r['stage']] = max(peak[r['stage']], r.get('peak_gpu_mem_mb') or 0)
                params.update(r.get('params', {}))
                dev.add(r.get('device', '?'))
        vids = set().union(*[set(v) for v in stage.values()]) if stage else set()
        total = [sum(stage[s].get(v, 0.0) for s in stage) for v in vids]
        res['eventvad'] = {
            'params': params, 'total_params': int(sum(params.values())) if params else None,
            'device': sorted(dev), 'videos': len(vids),
            'per_stage_seconds': {s: summarize(list(v.values())) for s, v in stage.items()},
            'seconds_per_video': summarize(total),
            'peak_gpu_mem_mb': dict(peak),
        }

    md = ["| | Ours (YOLO11m + rules) | EventVAD |", "|---|---|---|"]
    ev = res.get('eventvad', {})

    def g(d, *ks):
        for k in ks:
            if d is None:
                return None
            d = d.get(k) if isinstance(d, dict) else None
        return d

    rows = [
        ('Parameters', ours['params'], ev.get('total_params')),
        ('Device', ours['device'], ', '.join(ev.get('device', [])) or None),
        ('Videos timed', ours['videos'], ev.get('videos')),
        ('Mean s / video', g(ours, 'seconds_per_video', 'mean'), g(ev, 'seconds_per_video', 'mean')),
        ('Median s / video', g(ours, 'seconds_per_video', 'median'), g(ev, 'seconds_per_video', 'median')),
        ('Total hours', (g(ours, 'seconds_per_video', 'total') or 0) / 3600,
         (g(ev, 'seconds_per_video', 'total') or 0) / 3600 if ev else None),
        ('Peak memory (MB)', ours['peak_device_mem_mb'] or ours['peak_rss_mb'],
         max(ev.get('peak_gpu_mem_mb', {}).values(), default=None) if ev else None),
    ]
    for name, a, b in rows:
        fa = f"{a:,.2f}" if isinstance(a, float) else (f"{a:,}" if isinstance(a, int) else (a or '-'))
        fb = f"{b:,.2f}" if isinstance(b, float) else (f"{b:,}" if isinstance(b, int) else (b or '-'))
        md.append(f"| {name} | {fa} | {fb} |")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + '.json', 'w') as f:
        json.dump(res, f, indent=1)
    with open(args.out + '.md', 'w') as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == '__main__':
    main()
