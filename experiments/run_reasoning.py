#!/usr/bin/env python3
"""
Step 2 - replay cached detections through tracking + scene graph + rules,
and save every fired event.

    python experiments/run_reasoning.py --cache cache/ --out events/ --backend both

--backend both runs SWI-Prolog AND the Python rule engine on exactly the
same facts in one pass (ablation A1) and reports any frame where they
disagree. Parameters come from config.yaml; override any of them with
--set, e.g.  --set detection_confidence=0.45 --set near_max=150

Output per video: <stem>.events.json
    {"video", "num_frames", "fps", "params", "backends": {
        "prolog": {"events": [[frame, type, score, person_id, object_id], ...],
                   "seconds": reasoning time},
        "python": {...}},
     "mismatch_frames": [...], "track_stats": {...}}

Turning events into per-frame scores happens in step 3 (score_events.py),
so decay windows and rule weights can be swept without re-running this.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import FramePipeline, load_config   # noqa: E402
from scene_graph import solutions_to_events        # noqa: E402

TARGET_CLASSES = {0: 'person', 2: 'car', 24: 'backpack', 26: 'handbag',
                  62: 'tv', 63: 'laptop', 67: 'cell phone'}


def load_cache(cache_dir: str, stem: str):
    with open(os.path.join(cache_dir, stem + '.meta.json')) as f:
        meta = json.load(f)
    d = np.load(os.path.join(cache_dir, stem + '.npz'))
    return meta, d['frame'], d['cls'], d['conf'], d['box']


def detections_by_frame(frames, cls, conf, box):
    order = np.argsort(frames, kind='stable')
    frames, cls, conf, box = frames[order], cls[order], conf[order], box[order]
    out = {}
    if len(frames) == 0:
        return out
    bounds = np.flatnonzero(np.diff(frames)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(frames)]])
    for s, e in zip(starts, ends):
        dets = []
        for k in range(s, e):
            x1, y1, x2, y2 = (int(round(v)) for v in box[k])
            c = int(cls[k])
            dets.append({'class_id': c, 'class_name': TARGET_CLASSES.get(c, str(c)),
                         'bbox': [x1, y1, x2, y2], 'confidence': float(conf[k]),
                         'center': ((x1 + x2) // 2, (y1 + y2) // 2)})
        out[int(frames[s])] = dets
    return out


def process_video(stem: str, cache_dir: str, cfg: dict, backends, out_dir: str) -> dict:
    meta, frames, cls, conf, box = load_cache(cache_dir, stem)
    if cfg['detection_confidence'] < meta['conf_floor'] - 1e-9:
        raise ValueError(f"detection_confidence {cfg['detection_confidence']} is below the "
                         f"cache floor {meta['conf_floor']}; re-extract with a lower --conf")
    by_frame = detections_by_frame(frames, cls, conf, box)
    stride = int(meta.get('stride', 1))
    pipe = FramePipeline(cfg, meta['width'], meta['height'], stride=stride,
                         backends=backends, verbose=False)
    for name, r in pipe.reasoners.items():
        if r.mode != name:
            raise RuntimeError(f"backend '{name}' requested but running '{r.mode}'")

    events = {b: [] for b in backends}
    secs = {b: 0.0 for b in backends}
    mismatch = []
    t_track = 0.0
    n_tracks = 0
    for fi in range(0, meta['num_frames'], stride):
        t0 = time.time()
        dets = pipe.filter_detections(by_frame.get(fi, []))
        tracks = pipe.pruner.update(dets, fi)
        facts = pipe.scene_graph.extract_facts(tracks, fi)
        pick = pipe.scene_graph.detect_pickpocket(tracks, fi) if cfg['enable_pickpocket'] else []
        t_track += time.time() - t0
        n_tracks += len(tracks)
        sols = {}
        for name, r in pipe.reasoners.items():
            t1 = time.time()
            sols[name] = r.solve(facts)
            evs = solutions_to_events(sols[name], facts, pipe.weights)
            secs[name] += time.time() - t1
            for e in evs + pick:
                events[name].append([fi, e['type'], round(float(e['score']), 4),
                                     e.get('person_id'), e.get('object_id')])
        if len(sols) == 2:
            a, b = sols.values()
            if a != b:
                mismatch.append(fi)

    params = {k: v for k, v in cfg.items() if k not in ('rules_file',)}
    result = {
        'video': meta['video'], 'num_frames': meta['num_frames'], 'fps': meta['fps'],
        'width': meta['width'], 'height': meta['height'], 'stride': stride,
        'scale': round(pipe.scale, 4), 'params': params,
        'backends': {b: {'events': events[b], 'seconds': round(secs[b], 3)} for b in backends},
        'tracking_seconds': round(t_track, 3),
        'mismatch_frames': mismatch[:1000], 'num_mismatch_frames': len(mismatch),
        'track_stats': {**pipe.pruner.get_statistics(),
                        'mean_tracks_per_frame': round(n_tracks / max(1, meta['processed_frames']), 3)},
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    tmp = os.path.join(out_dir, stem + '.events.tmp')
    with open(tmp, 'w') as f:
        json.dump(result, f)
    os.replace(tmp, os.path.join(out_dir, stem + '.events.json'))
    return result


def _worker(job):
    stem, cache_dir, cfg, backends, out_dir = job
    try:
        r = process_video(stem, cache_dir, cfg, backends, out_dir)
        n = {b: len(v['events']) for b, v in r['backends'].items()}
        return stem, None, n, r['num_mismatch_frames']
    except Exception as e:
        import traceback
        return stem, f"{e}\n{traceback.format_exc(limit=3)}", None, None


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default=None, help="YAML config (default: project config.yaml)")
    ap.add_argument('--set', action='append', help="override a parameter, key=value")
    ap.add_argument('--backend', choices=['prolog', 'python', 'both'], default='prolog')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--only', default=None, help="comma-separated stems to process")
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    cfg = load_config(args.config, parse_set(args.set))
    backends = ['prolog', 'python'] if args.backend == 'both' else [args.backend]
    cfg['reasoning_backend'] = backends[0]
    os.makedirs(args.out, exist_ok=True)

    stems = sorted(f[:-len('.meta.json')] for f in os.listdir(args.cache) if f.endswith('.meta.json'))
    if args.only:
        keep = set(args.only.split(','))
        stems = [s for s in stems if s in keep]
    if not args.overwrite:
        stems = [s for s in stems if not os.path.exists(os.path.join(args.out, s + '.events.json'))]
    with open(os.path.join(args.out, 'run_config.json'), 'w') as f:
        json.dump({'cfg': {k: v for k, v in cfg.items()}, 'backends': backends,
                   'cache': os.path.abspath(args.cache)}, f, indent=1)
    print(f"[REASON] {len(stems)} videos, backends={backends}, workers={args.workers}")

    jobs = [(s, args.cache, cfg, backends, args.out) for s in stems]
    t0 = time.time()
    total_mismatch = 0
    if args.workers > 1:
        ctx = mp.get_context('spawn')
        with ctx.Pool(args.workers) as pool:
            results = pool.imap_unordered(_worker, jobs)
            for i, (s, err, n, mm) in enumerate(results, 1):
                total_mismatch += mm or 0
                print(f"[{i}/{len(jobs)}] {s}: " + (f"FAILED {err}" if err else f"events={n} mismatch={mm}"))
    else:
        for i, job in enumerate(jobs, 1):
            s, err, n, mm = _worker(job)
            total_mismatch += mm or 0
            print(f"[{i}/{len(jobs)}] {s}: " + (f"FAILED {err}" if err else f"events={n} mismatch={mm}"))
    print(f"[REASON] done in {(time.time() - t0) / 60:.1f} min"
          + (f"; Prolog/Python mismatching frames: {total_mismatch}" if len(backends) == 2 else ""))


if __name__ == '__main__':
    main()
