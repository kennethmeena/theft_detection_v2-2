#!/usr/bin/env python3
"""
Spatio-Temporal Pruning Module
==============================

Turns per-frame YOLO detections into persistent, validated tracks.

  * Spatial pruning  : optional ROI polygon (Shapely).
  * Association      : one-to-one greedy matching on centre distance, same class
                       only, globally sorted by distance (each track and each
                       detection is used at most once per frame).
  * Occlusion        : an unmatched track is coasted on its last velocity for up
                       to `max_missed` updates, then deleted.
  * Temporal pruning : a track is only reported once lifetime >= min_lifetime.
  * Motion state     : net displacement over the last 5 positions, divided by
                       the number of steps (robust to box jitter, unlike the
                       path-length average used before v2.0).
  * Static history   : `was_static` becomes True once the object has been
                       stationary for `static_min_frames` consecutive updates.
                       Used by the rules to tell "an object at rest was picked
                       up" apart from "a person walking with their own bag".

All pixel thresholds are specified at a 1280x720 reference resolution and
multiplied by `scale` (= frame diagonal / 1468.6), so the same configuration
behaves consistently on 320x240 UCF-Crime CCTV and on 720p/1080p footage.
Per-step thresholds are also multiplied by `stride` when frames are skipped.

v2.0 fixes (see CHANGES_v2.md):
  - is_moving was forced to False for every non-person object and every
    validated person, so the core theft rule could never fire.
  - two detections could be matched to the same track in one frame, merging
    nearby objects of the same class into one track.
  - the person-validation height (80 px) and all other thresholds were
    absolute pixels, rejecting most people in 320x240 video.
  - unreachable code after `return` removed.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Point, Polygon

REFERENCE_DIAGONAL = math.hypot(1280, 720)


def resolution_scale(width: int, height: int) -> float:
    """Scale factor for pixel thresholds tuned at 1280x720."""
    return math.hypot(width, height) / REFERENCE_DIAGONAL


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Track:

    def __init__(self, track_id: int, class_id: int, class_name: str,
                 bbox: List[int], center: Tuple[int, int], frame: int,
                 motion_threshold: float = 2.0, motion_window: int = 5,
                 static_min_frames: int = 10, max_missed: int = 10,
                 history_len: int = 30):
        self.track_id = track_id
        self.class_id = class_id
        self.class_name = class_name
        self.birth_frame = frame
        self.last_seen_frame = frame       # last frame with a real detection
        self.last_update_frame = frame     # last frame updated (real or predicted)
        self.lifetime = 1

        self.current_bbox = list(bbox)
        self.current_center = tuple(center)
        self.position_history = [tuple(center)]
        self.history_len = history_len

        self.velocity = (0.0, 0.0)
        self.is_moving = False
        self.motion_threshold = motion_threshold   # px per frame-step (already scaled)
        self.motion_window = motion_window

        self.initial_position = tuple(center)
        self.missed_detections = 0
        self.max_missed = max_missed
        self.is_predicted = False

        self.ever_moved = False
        self.stationary_frames = 0          # consecutive stationary updates
        self.static_min_frames = static_min_frames
        self.was_static = False
        self.total_displacement = 0.0

        self.confidence_history = []

    # ------------------------------------------------------------------
    def update(self, bbox: List[int], center: Tuple[int, int], frame: int,
               confidence: float, predicted: bool = False):
        prev_center = self.current_center
        self.current_bbox = list(bbox)
        self.current_center = tuple(center)
        self.position_history.append(tuple(center))
        if len(self.position_history) > self.history_len:
            self.position_history.pop(0)

        self.last_update_frame = frame
        if not predicted:
            self.last_seen_frame = frame
        self.is_predicted = predicted
        self.lifetime = frame - self.birth_frame + 1

        self._update_motion_state(prev_center, tuple(center), predicted)

        if not predicted:
            self.confidence_history.append(confidence)
            if len(self.confidence_history) > self.history_len:
                self.confidence_history.pop(0)

    def _update_motion_state(self, prev_center, curr_center, predicted):
        if not predicted:
            self.velocity = (curr_center[0] - prev_center[0],
                             curr_center[1] - prev_center[1])
        step = _dist(prev_center, curr_center)
        self.total_displacement += step

        hist = self.position_history[-self.motion_window:]
        if len(hist) >= 2:
            net = _dist(hist[0], hist[-1]) / (len(hist) - 1)
            self.is_moving = net > self.motion_threshold
        else:
            self.is_moving = False

        if self.is_moving:
            self.ever_moved = True
            self.stationary_frames = 0
        else:
            self.stationary_frames += 1
            if self.stationary_frames >= self.static_min_frames:
                self.was_static = True

    # ------------------------------------------------------------------
    def get_state(self) -> str:
        return 'moving' if self.is_moving else 'stationary'

    def to_dict(self) -> Dict:
        return {
            'track_id': self.track_id,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'bbox': self.current_bbox,
            'center': self.current_center,
            'lifetime': self.lifetime,
            'state': self.get_state(),
            'velocity': self.velocity,
            'is_moving': self.is_moving,
            'was_static': self.was_static,
            'is_predicted': self.is_predicted,
            'missed': self.missed_detections,
            'birth_frame': self.birth_frame,
        }


class SpatioTemporalPruner:
    """Spatio-temporal filtering + lightweight tracking."""

    def __init__(self,
                 min_lifetime: int = 5,
                 max_distance: float = 100.0,
                 roi_polygon: Optional[List[Tuple[int, int]]] = None,
                 scale: float = 1.0,
                 stride: int = 1,
                 motion_threshold: float = 2.0,
                 static_min_frames: int = 10,
                 max_missed: int = 10,
                 person_min_height: float = 80.0,
                 person_aspect_range: Tuple[float, float] = (1.5, 3.5),
                 person_static_reject_frames: int = 100,
                 validate_persons: bool = True,
                 verbose: bool = True):
        """
        Args (pixel values are at the 1280x720 reference; multiplied by `scale`):
            min_lifetime: frames a track must exist before being reported
            max_distance: max centre distance (px per frame-step) for association
            roi_polygon:  optional list of (x, y) vertices (in actual pixels)
            scale:        resolution scale, see resolution_scale()
            stride:       process every `stride`-th frame (per-step thresholds
                          are multiplied by stride, max_missed divided by it)
            motion_threshold: net px/frame above which an object is 'moving'
            static_min_frames: consecutive stationary frames before was_static
            max_missed:   frames a lost track is coasted before deletion
            person_min_height: minimum person box height (px at reference)
            person_aspect_range: allowed height/width ratio for persons
            person_static_reject_frames: reject a 'person' that never moved
                          after this many frames (poles, mannequins)
        """
        stride = max(1, int(stride))
        self.scale = float(scale)
        self.stride = stride
        self.min_lifetime = min_lifetime
        self.max_distance = max_distance * self.scale * stride
        self.motion_threshold = motion_threshold * self.scale * stride
        self.static_min_steps = max(2, int(math.ceil(static_min_frames / stride)))
        self.max_missed = max(1, int(math.ceil(max_missed / stride)))
        self.person_min_height = person_min_height * self.scale
        self.person_aspect_range = person_aspect_range
        self.person_static_reject_frames = person_static_reject_frames
        self.validate_persons = validate_persons
        self.static_jitter = 5.0 * self.scale   # px; total displacement for "ever moved"

        self.roi_polygon = roi_polygon
        self.roi_shape = None
        if roi_polygon and len(roi_polygon) >= 3:
            self.roi_shape = Polygon(roi_polygon)

        self.active_tracks: Dict[int, Track] = {}
        self.next_track_id = 1

        self.total_detections = 0
        self.spatial_rejections = 0
        self.temporal_rejections = 0
        self.person_rejections = 0

        if verbose:
            print(f"[PRUNER] min_lifetime={min_lifetime}, scale={self.scale:.3f}, "
                  f"stride={stride}, max_distance={self.max_distance:.1f}px, "
                  f"motion_threshold={self.motion_threshold:.2f}px/step"
                  + (f", ROI with {len(roi_polygon)} vertices" if self.roi_shape else ""))

    # ------------------------------------------------------------------
    def update(self, detections: List[Dict], frame: int) -> Dict[int, Dict]:
        self.total_detections += len(detections)
        roi_detections = self._spatial_prune(detections)
        self._associate_detections(roi_detections, frame)
        return self._temporal_prune()

    def _spatial_prune(self, detections: List[Dict]) -> List[Dict]:
        if not self.roi_shape:
            return detections
        kept = []
        for det in detections:
            if self.roi_shape.contains(Point(det['center'][0], det['center'][1])):
                kept.append(det)
            else:
                self.spatial_rejections += 1
        return kept

    def _new_track(self, det: Dict, frame: int) -> Track:
        track = Track(track_id=self.next_track_id, class_id=det['class_id'],
                      class_name=det['class_name'], bbox=det['bbox'],
                      center=det['center'], frame=frame,
                      motion_threshold=self.motion_threshold,
                      static_min_frames=self.static_min_steps,
                      max_missed=self.max_missed)
        track.confidence_history.append(det.get('confidence', 1.0))
        self.active_tracks[self.next_track_id] = track
        self.next_track_id += 1
        return track

    def _associate_detections(self, detections: List[Dict], frame: int):
        # All same-class (track, detection) pairs within the gate, nearest first.
        candidates = []
        for di, det in enumerate(detections):
            for tid, track in self.active_tracks.items():
                if track.class_id != det['class_id']:
                    continue
                d = _dist(track.current_center, det['center'])
                if d < self.max_distance:
                    candidates.append((d, tid, di))
        candidates.sort(key=lambda c: c[0])

        used_tracks, used_dets = set(), set()
        for d, tid, di in candidates:
            if tid in used_tracks or di in used_dets:
                continue
            det = detections[di]
            track = self.active_tracks[tid]
            track.update(det['bbox'], det['center'], frame, det.get('confidence', 1.0))
            track.missed_detections = 0
            used_tracks.add(tid)
            used_dets.add(di)

        # Unmatched tracks: coast or delete.
        for tid, track in list(self.active_tracks.items()):
            if tid in used_tracks:
                continue
            track.missed_detections += 1
            if track.missed_detections > track.max_missed:
                del self.active_tracks[tid]
                continue
            pc = self._predict_position(track)
            track.update(self._predict_bbox(track, pc), pc, frame, 0.0, predicted=True)

        # Unmatched detections start new tracks (after matching, so a new track
        # can never steal a detection in the same frame).
        for di, det in enumerate(detections):
            if di not in used_dets:
                self._new_track(det, frame)

    @staticmethod
    def _predict_position(track: Track):
        vx, vy = track.velocity
        px, py = track.current_center
        return (int(round(px + vx)), int(round(py + vy)))

    @staticmethod
    def _predict_bbox(track: Track, predicted_center):
        x1, y1, x2, y2 = track.current_bbox
        w, h = x2 - x1, y2 - y1
        cx, cy = predicted_center
        return [cx - w // 2, cy - h // 2, cx + (w - w // 2), cy + (h - h // 2)]

    def _temporal_prune(self) -> Dict[int, Dict]:
        validated = {}
        for tid, track in self.active_tracks.items():
            if track.lifetime < self.min_lifetime:
                self.temporal_rejections += 1
                continue
            if track.class_name == 'person' and self.validate_persons:
                if not self._validate_person_detection(track):
                    self.person_rejections += 1
                    continue
            validated[tid] = track.to_dict()
        return validated

    def _validate_person_detection(self, track: Track) -> bool:
        x1, y1, x2, y2 = track.current_bbox
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            return False
        if height < getattr(self, 'person_min_height', 80.0):
            return False
        lo, hi = getattr(self, 'person_aspect_range', (1.5, 3.5))
        aspect = height / width
        if aspect < lo or aspect > hi:
            return False
        reject_after = getattr(self, 'person_static_reject_frames', 100)
        jitter = getattr(self, 'static_jitter', 5.0)
        if (track.lifetime > reject_after and not track.ever_moved
                and track.total_displacement < jitter):
            return False
        return True

    # ------------------------------------------------------------------
    def reset(self):
        self.active_tracks.clear()
        self.next_track_id = 1
        self.total_detections = 0
        self.spatial_rejections = 0
        self.temporal_rejections = 0
        self.person_rejections = 0

    def get_statistics(self) -> Dict:
        return {
            'total_detections': self.total_detections,
            'spatial_rejections': self.spatial_rejections,
            'temporal_rejections': self.temporal_rejections,
            'person_rejections': self.person_rejections,
            'active_tracks': len(self.active_tracks),
            'validated_tracks': len([t for t in self.active_tracks.values()
                                     if t.lifetime >= self.min_lifetime]),
        }


if __name__ == '__main__':
    pruner = SpatioTemporalPruner(min_lifetime=3)
    for f in range(1, 21):
        x = 300 + 10 * f
        dets = [{'class_id': 63, 'class_name': 'laptop', 'bbox': [x, 300, x + 60, 340],
                 'center': (x + 30, 320), 'confidence': 0.9},
                {'class_id': 63, 'class_name': 'laptop', 'bbox': [x + 40, 300, x + 100, 340],
                 'center': (x + 70, 320), 'confidence': 0.9}]
        tracks = pruner.update(dets, f)
    for tid, t in tracks.items():
        print(tid, t['class_name'], t['state'], t['center'])
    print(pruner.get_statistics())
