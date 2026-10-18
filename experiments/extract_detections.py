#!/usr/bin/env python3
"""
Step 1 - run YOLO once per video and cache every detection.

Detections are stored at a LOW confidence floor (default 0.25), so later
steps can apply any threshold >= 0.25 (ablation A4) and re-run tracking /
rules / scoring without touching the GPU again.

    python experiments/extract_detections.py \
        --videos-dir /data/UCF_Crime/test --out cache/ --tier 2

Output per video (in --out):
    <stem>.npz        frame, cls, conf, box[x1,y1,x2,y2] arrays
    <stem>.meta.json  frame count, fps, size, timings, memory, model info
and a merged frame_counts.json {video file name: decoded frame count}.

Re-running skips videos that are already cached, so an interrupted run
can simply be restarted.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ucf_crime_utils import (DEFAULT_ANNOTATION, filter_by_tier, list_videos,
                             load_annotations, stem, video_key)


class PeakMemory:
    def __init__(self, device: str):
        import psutil
        self.proc = psutil.Process()
        self.device = device
        self.peak_rss = 0
        self.peak_dev = 0

    def sample(self):
        self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
        try:
            import torch
            if self.device == 'cuda':
                self.peak_dev = max(self.peak_dev, torch.cuda.max_memory_allocated())
            elif self.device == 'mps':
                self.peak_dev = max(self.peak_dev, torch.mps.driver_allocated_memory())
        except Exception:
            pass


def extract_one(detector, path: str, out_dir: str, conf: float, batch: int,
                stride: int, limit_frames: int = 0) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    meta_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    mem = PeakMemory(detector.device)
    F, C, S, B = [], [], [], []
    buf, buf_idx = [], []
    t_start = time.time()
    t_yolo = 0.0
    n = 0
    processed = 0

    def flush():
        nonlocal t_yolo
        if not buf:
            return
        t0 = time.time()
        results = detector.detect_batch(buf, conf)
        t_yolo += time.time() - t0
        for fi, dets in zip(buf_idx, results):
            for d in dets:
                F.append(fi); C.append(d['class_id']); S.append(d['confidence'])
                B.append(d['bbox'])
        buf.clear(); buf_idx.clear()
        mem.sample()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % stride == 0:
            buf.append(frame); buf_idx.append(n)
            processed += 1
            if len(buf) >= batch:
                flush()
        n += 1
        if limit_frames and n >= limit_frames:
            break
    flush()
    cap.release()
    wall = time.time() - t_start

    s = stem(path)
    np.savez_compressed(os.path.join(out_dir, s + '.tmp.npz'),
                        frame=np.asarray(F, np.int32), cls=np.asarray(C, np.int16),
                        conf=np.asarray(S, np.float32),
                        box=np.asarray(B, np.float32).reshape(-1, 4))
    os.replace(os.path.join(out_dir, s + '.tmp.npz'), os.path.join(out_dir, s + '.npz'))
    meta = {
        'video': video_key(path), 'path': os.path.abspath(path),
        'num_frames': n, 'container_frame_count': meta_count, 'fps': fps,
        'width': width, 'height': height, 'stride': stride,
        'processed_frames': processed, 'num_detections': len(F),
        'conf_floor': conf, 'model': detector.model_path, 'device': detector.device,
        'imgsz': detector.imgsz, 'batch': batch, 'model_params': detector.num_parameters(),
        'yolo_seconds': round(t_yolo, 3), 'wall_seconds': round(wall, 3),
        'yolo_fps': round(processed / t_yolo, 2) if t_yolo > 0 else None,
        'peak_rss_mb': round(mem.peak_rss / 2**20, 1),
        'peak_device_mem_mb': round(mem.peak_dev / 2**20, 1),
        'truncated': bool(limit_frames),
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(os.path.join(out_dir, s + '.meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return meta


def update_frame_counts(out_dir: str):
    counts = {}
    for f in os.listdir(out_dir):
        if f.endswith('.meta.json'):
            with open(os.path.join(out_dir, f)) as fh:
                m = json.load(fh)
            counts[m['video']] = m['num_frames']
    with open(os.path.join(out_dir, 'frame_counts.json'), 'w') as f:
        json.dump(counts, f, indent=1, sort_keys=True)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--videos-dir', required=True, help="folder of videos (searched recursively)")
    ap.add_argument('--out', required=True, help="cache folder")
    ap.add_argument('--annotation', default=DEFAULT_ANNOTATION)
    ap.add_argument('--tier', type=int, choices=[1, 2], default=None,
                    help="only videos in this test tier (needs --annotation)")
    ap.add_argument('--list', default=None, help="text file of video file names to process")
    ap.add_argument('--model', default='yolo11m.pt')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.25, help="confidence floor stored in the cache")
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--stride', type=int, default=1, help="process every Nth frame (1 = all)")
    ap.add_argument('--limit-frames', type=int, default=0, help="debug: stop after N frames")
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    videos = list_videos(args.videos_dir)
    if args.tier:
        ann = filter_by_tier(load_annotations(args.annotation), args.tier)
        videos = [v for v in videos if video_key(v) in ann]
        missing = sorted(set(ann) - {video_key(v) for v in videos})
        if missing:
            print(f"[EXTRACT] WARNING: {len(missing)} tier-{args.tier} videos not found "
                  f"in {args.videos_dir}: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if args.list:
        with open(args.list) as f:
            wanted = {os.path.basename(l.strip()) for l in f if l.strip()}
        videos = [v for v in videos if video_key(v) in wanted]
    os.makedirs(args.out, exist_ok=True)
    print(f"[EXTRACT] {len(videos)} videos -> {args.out}")

    from gluecode import YOLODetector   # imported late so --help works without torch
    detector = YOLODetector(args.model, confidence=args.conf, person_confidence=None,
                            device=args.device, imgsz=args.imgsz)
    t_all = time.time()
    done = 0
    for i, v in enumerate(videos, 1):
        meta_path = os.path.join(args.out, stem(v) + '.meta.json')
        if os.path.exists(meta_path) and not args.overwrite:
            continue
        try:
            m = extract_one(detector, v, args.out, args.conf, args.batch, args.stride,
                            args.limit_frames)
            done += 1
            el = time.time() - t_all
            print(f"[{i}/{len(videos)}] {m['video']}: {m['num_frames']} frames, "
                  f"{m['num_detections']} dets, {m['yolo_fps']} fps, "
                  f"{m['wall_seconds']:.0f}s (elapsed {el / 60:.1f} min)")
        except Exception as e:
            print(f"[{i}/{len(videos)}] FAILED {v}: {e}")
    counts = update_frame_counts(args.out)
    print(f"[EXTRACT] done: {done} new, {len(counts)} cached in total")


if __name__ == '__main__':
    main()
