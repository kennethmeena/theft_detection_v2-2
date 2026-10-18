#!/usr/bin/env python3
"""
UCF-Crime utilities: annotation parsing, tiers, dataset lists.

The annotation format was VERIFIED against the official file
(data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt, from
github.com/WaqasSultani/AnomalyDetectionCVPR2018): 290 lines,
whitespace-separated, exactly 6 fields:

    <video>.mp4  <Category>  <start1> <end1> <start2> <end2>

with -1 for "no interval". Normal videos are 'Normal' with all four -1.
Frame indices are 0-based and the end frame is inclusive - the same
convention EventVAD's evaluate.py uses (labels[s:e+1] = 1).

Test split: 150 Normal + 140 anomalous. Anomalous counts per category:
  Abuse 2, Arrest 5, Arson 9, Assault 3, Burglary 13, Explosion 21,
  Fighting 5, RoadAccidents 23, Robbery 5, Shooting 23, Shoplifting 21,
  Stealing 5, Vandalism 5.
Tier 1 (theft) = Burglary 13 + Robbery 5 + Shoplifting 21 + Stealing 5
               = 44 anomalous videos, + 150 Normal = 194 videos.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), 'data')
DEFAULT_ANNOTATION = os.path.join(DATA_DIR, 'Temporal_Anomaly_Annotation_for_Testing_Videos.txt')
DEFAULT_TRAIN_LIST = os.path.join(DATA_DIR, 'Anomaly_Train.txt')

THEFT_CATEGORIES = {'Burglary', 'Robbery', 'Shoplifting', 'Stealing'}
ALL_ANOMALY_CATEGORIES = {
    'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion', 'Fighting',
    'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism'}
TIER1_CATEGORIES = THEFT_CATEGORIES | {'Normal'}
TIER2_CATEGORIES = ALL_ANOMALY_CATEGORIES | {'Normal'}
TIERS = {1: TIER1_CATEGORIES, 2: TIER2_CATEGORIES}


class VideoAnnotation:
    def __init__(self, filename: str, category: str, intervals: List[Tuple[int, int]],
                 total_frames: Optional[int] = None):
        self.filename = filename
        self.category = category
        self.intervals = intervals
        self.total_frames = total_frames

    @property
    def is_anomalous(self) -> bool:
        return self.category != 'Normal'

    def to_frame_labels(self, num_frames: Optional[int] = None) -> np.ndarray:
        n = num_frames if num_frames is not None else self.total_frames
        if n is None:
            raise ValueError(f"num_frames unknown for {self.filename}")
        labels = np.zeros(n, dtype=np.int8)
        for s, e in self.intervals:
            s, e = max(0, s), min(n - 1, e)
            if e >= s:
                labels[s:e + 1] = 1
        return labels


def parse_annotation_line(line: str):
    parts = line.split()
    if len(parts) < 6:
        return None
    fname, cat = parts[0], parts[1]
    nums = [int(x) for x in parts[2:6]]
    intervals = [(nums[i], nums[i + 1]) for i in (0, 2)
                 if nums[i] != -1 and nums[i + 1] != -1]
    return fname, cat, intervals


def load_annotations(path: str = DEFAULT_ANNOTATION,
                     frame_counts: Optional[Dict[str, int]] = None) -> Dict[str, VideoAnnotation]:
    out = {}
    with open(path) as f:
        for line in f:
            p = parse_annotation_line(line)
            if p is None:
                continue
            fname, cat, iv = p
            n = frame_counts.get(fname) if frame_counts else None
            out[fname] = VideoAnnotation(fname, cat, iv, n)
    return out


def filter_by_tier(annotations: Dict[str, VideoAnnotation], tier: int,
                   verbose: bool = True) -> Dict[str, VideoAnnotation]:
    cats = TIERS[tier]
    out = {k: v for k, v in annotations.items() if v.category in cats}
    if verbose:
        n_anom = sum(v.is_anomalous for v in out.values())
        print(f"[UCF] Tier {tier}: {len(out)} videos ({n_anom} anomalous, "
              f"{len(out) - n_anom} normal)")
    return out


def category_from_filename(fname: str) -> str:
    """'Shoplifting012_x264.mp4' -> 'Shoplifting'; 'Normal_Videos_003_x264.mp4'
    and 'Normal_Videos308_x264.mp4' -> 'Normal'."""
    base = os.path.basename(fname)
    if base.startswith('Normal'):
        return 'Normal'
    m = re.match(r'([A-Za-z]+?)\d+_x264', base)
    return m.group(1) if m else 'Unknown'


def load_train_list(path: str = DEFAULT_TRAIN_LIST) -> List[Tuple[str, str]]:
    """Returns [(relative_path, category)] for the 1610 training videos."""
    out = []
    with open(path) as f:
        for line in f:
            rel = line.strip()
            if rel:
                out.append((rel, category_from_filename(rel)))
    return out


def video_key(path_or_name: str) -> str:
    """Canonical key used everywhere: the bare file name, e.g. 'Abuse028_x264.mp4'."""
    return os.path.basename(path_or_name)


def stem(path_or_name: str) -> str:
    return os.path.splitext(os.path.basename(path_or_name))[0]


def list_videos(video_dir: str) -> List[str]:
    out = []
    for root, _, files in os.walk(video_dir):
        for f in files:
            if f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov')):
                out.append(os.path.join(root, f))
    return sorted(out)


def load_frame_counts(path: str) -> Dict[str, int]:
    """frame_counts.json written by extract_detections.py (decoded frame counts)."""
    with open(path) as f:
        return json.load(f)
