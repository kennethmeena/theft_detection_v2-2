#!/usr/bin/env python3
"""
Single source of truth for pipeline parameters and construction.

    cfg = load_config('config.yaml')              # defaults + YAML overrides
    pipe = FramePipeline(cfg, width, height)      # pruner + scene graph + reasoner
    tracks, facts, events = pipe.process(detections, frame_idx)

Used by gluecode.py (desktop GUI), detection_worker.py (web app) and every
script in experiments/, so all of them run exactly the same logic.
"""

import os
import copy
from typing import Dict, List, Optional, Tuple

from pruning import SpatioTemporalPruner, resolution_scale
from scene_graph import SceneGraphGenerator, PrologReasoner
from rule_weights import RULE_WEIGHTS

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULTS: Dict = {
    # --- input / perception ------------------------------------------------
    'video_source': '0',
    'yolo_model': 'yolo11m.pt',
    'detection_confidence': 0.35,   # YOLO threshold for all target classes
    'person_confidence': 0.50,      # extra threshold for 'person'
    'device': 'auto',               # auto | mps | cuda | cpu
    'imgsz': 640,
    'roi_polygon': None,            # [[x, y], ...] in pixels, or null

    # --- tracking / pruning (pixels at 1280x720, auto-scaled) --------------
    'auto_scale': True,             # scale pixel thresholds with resolution
    'min_lifetime': 5,
    'max_distance': 100.0,
    'motion_threshold': 2.0,
    'static_min_frames': 10,
    'max_missed': 10,
    'validate_persons': True,
    'person_min_height': 80.0,
    'person_aspect_min': 1.5,
    'person_aspect_max': 3.5,
    'person_static_reject_frames': 100,

    # --- scene graph (pixels at 1280x720, auto-scaled) ---------------------
    'distance_mode': 'gap',         # gap (box-to-box) | center
    'near_max': 100.0,
    'contact_max': 10.0,
    'movement_threshold': 30.0,
    'teleport_distance': 200.0,
    'proximity_window': 20,
    'reappear_window': 30,
    'border_margin': 0.03,

    # --- reasoning ---------------------------------------------------------
    'reasoning_backend': 'auto',    # auto | prolog | python
    'rules_file': os.path.join(HERE, 'surveillance_rules.pl'),
    'enable_pickpocket': True,
    'rule_weights': None,           # dict overriding rule_weights.RULE_WEIGHTS

    # --- display (GUI / web app only) --------------------------------------
    'alert_threshold': 0.5,
    'spotlight_size': 250,
    'alert_duration': 5.0,
}

# Upper-case YAML keys from the old config.yaml map onto these names.
_LEGACY_KEYS = {
    'VIDEO_SOURCE': 'video_source', 'YOLO_MODEL_PATH': 'yolo_model',
    'DETECTION_CONFIDENCE': 'detection_confidence', 'MIN_TRACK_LIFETIME': 'min_lifetime',
    'MAX_ASSOCIATION_DISTANCE': 'max_distance', 'ROI_POLYGON': 'roi_polygon',
    'MOTION_THRESHOLD': 'motion_threshold', 'PROLOG_RULES_FILE': 'rules_file',
    'SPOTLIGHT_SIZE': 'spotlight_size', 'ALERT_DURATION': 'alert_duration',
    'DEVICE_PREFERENCE': 'device',
}


def load_config(path: Optional[str] = None, overrides: Optional[Dict] = None) -> Dict:
    """Defaults <- YAML file (if it exists) <- overrides dict."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is None:
        path = os.path.join(HERE, 'config.yaml')
    if path and os.path.exists(path):
        try:
            import yaml
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        except ImportError:
            print("[CONFIG] PyYAML not installed; using built-in defaults")
            data = {}
        for k, v in data.items():
            key = _LEGACY_KEYS.get(k, k.lower())
            if key in cfg:
                cfg[key] = v
            else:
                print(f"[CONFIG] Unknown key ignored: {k}")
        if 'ENABLE_PROLOG' in data and data['ENABLE_PROLOG'] is False:
            cfg['reasoning_backend'] = 'python'
    if overrides:
        for k, v in overrides.items():
            if k not in cfg:
                raise KeyError(f"Unknown pipeline parameter: {k}")
            cfg[k] = v
    if cfg['rules_file'] and not os.path.isabs(cfg['rules_file']):
        cand = os.path.join(HERE, cfg['rules_file'])
        if os.path.exists(cand):
            cfg['rules_file'] = cand
    return cfg


class FramePipeline:
    """Pruner + scene graph + reasoner(s) for one video stream."""

    def __init__(self, cfg: Dict, width: int, height: int, stride: int = 1,
                 backends: Optional[List[str]] = None, verbose: bool = False):
        self.cfg = cfg
        self.width, self.height = width, height
        self.scale = resolution_scale(width, height) if cfg['auto_scale'] else 1.0
        roi = cfg['roi_polygon']
        roi = [tuple(p) for p in roi] if roi else None
        self.pruner = SpatioTemporalPruner(
            min_lifetime=cfg['min_lifetime'], max_distance=cfg['max_distance'],
            roi_polygon=roi, scale=self.scale, stride=stride,
            motion_threshold=cfg['motion_threshold'],
            static_min_frames=cfg['static_min_frames'], max_missed=cfg['max_missed'],
            person_min_height=cfg['person_min_height'],
            person_aspect_range=(cfg['person_aspect_min'], cfg['person_aspect_max']),
            person_static_reject_frames=cfg['person_static_reject_frames'],
            validate_persons=cfg['validate_persons'], verbose=verbose)
        self.scene_graph = SceneGraphGenerator(
            scale=self.scale, distance_mode=cfg['distance_mode'],
            near_max=cfg['near_max'], contact_max=cfg['contact_max'],
            movement_threshold=cfg['movement_threshold'],
            teleport_distance=cfg['teleport_distance'],
            proximity_window=cfg['proximity_window'],
            reappear_window=cfg['reappear_window'],
            border_margin=cfg['border_margin'], frame_size=(width, height),
            verbose=verbose)
        backends = backends or [cfg['reasoning_backend']]
        self.reasoners = {b: PrologReasoner(cfg['rules_file'], backend=b, verbose=verbose)
                          for b in backends}
        self.weights = dict(RULE_WEIGHTS)
        if cfg.get('rule_weights'):
            self.weights.update(cfg['rule_weights'])

    @property
    def reasoner(self) -> PrologReasoner:
        return next(iter(self.reasoners.values()))

    def filter_detections(self, detections: List[Dict]) -> List[Dict]:
        out = []
        for d in detections:
            if d['confidence'] < self.cfg['detection_confidence']:
                continue
            if d['class_name'] == 'person' and d['confidence'] < self.cfg['person_confidence']:
                continue
            out.append(d)
        return out

    def process(self, detections: List[Dict], frame: int, prefiltered: bool = False):
        """Returns (tracks, facts, {backend: events})."""
        dets = detections if prefiltered else self.filter_detections(detections)
        tracks = self.pruner.update(dets, frame)
        facts = self.scene_graph.extract_facts(tracks, frame)
        pick = self.scene_graph.detect_pickpocket(tracks, frame) if self.cfg['enable_pickpocket'] else []
        events = {}
        for name, r in self.reasoners.items():
            ev = r.detect_anomalies(facts, self.weights)
            events[name] = ev + [dict(e) for e in pick]
        return tracks, facts, events

    def reset(self):
        self.pruner.reset()
        self.scene_graph.reset(verbose=False)
