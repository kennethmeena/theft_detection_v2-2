#!/usr/bin/env python3
"""
Neuro-Symbolic Home Theft Detection System - Desktop GUI  (v2.0)
================================================================

    python gluecode.py --video path/to/video.mp4
    python gluecode.py --video 0                      # webcam
    python gluecode.py --video clip.mp4 --backend prolog --gt ground_truth.json

All parameters come from config.yaml (see pipeline.py). Pixel thresholds are
scaled to the video's resolution automatically once the first frame is read.
"""

import argparse
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline import FramePipeline, load_config
from evaluation import EvaluationEngine


def select_device(preference: str = 'auto') -> str:
    import torch
    if preference and preference != 'auto':
        return preference
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


class YOLODetector:
    """YOLO11 perception layer (MPS > CUDA > CPU)."""

    TARGET_CLASSES = {
        0: 'person',
        2: 'car',
        24: 'backpack',
        26: 'handbag',
        62: 'tv',
        63: 'laptop',
        67: 'cell phone',
    }

    def __init__(self, model_path: str = 'yolo11m.pt', confidence: float = 0.35,
                 person_confidence: float = 0.5, device: str = 'auto',
                 imgsz: int = 640, verbose: bool = True):
        self.confidence = confidence
        self.person_confidence = person_confidence
        self.imgsz = imgsz
        self.device = select_device(device)
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")
        self.model = YOLO(model_path)
        self.model_path = model_path
        if verbose:
            print(f"[PERCEPTION] {model_path} on {self.device}, conf={confidence}, "
                  f"person_conf={person_confidence}")

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.model.parameters()))

    def _to_dets(self, result, conf_floor: float, person_floor: Optional[float]) -> List[Dict]:
        dets = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c, s in zip(xyxy, cls, conf):
            if c not in self.TARGET_CLASSES or s < conf_floor:
                continue
            name = self.TARGET_CLASSES[c]
            if person_floor is not None and name == 'person' and s < person_floor:
                continue
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            dets.append({'class_id': int(c), 'class_name': name,
                         'bbox': [x1, y1, x2, y2], 'confidence': float(s),
                         'center': ((x1 + x2) // 2, (y1 + y2) // 2)})
        return dets

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Detections above `confidence` (and `person_confidence` for people)."""
        r = self.model(frame, conf=self.confidence, imgsz=self.imgsz,
                       device=self.device, verbose=False,
                       classes=list(self.TARGET_CLASSES))[0]
        return self._to_dets(r, self.confidence, self.person_confidence)

    def detect_batch(self, frames: List[np.ndarray], conf: float) -> List[List[Dict]]:
        """Raw detections (no person floor) for several frames at once; used
        to build the detection cache at a low threshold."""
        results = self.model(frames, conf=conf, imgsz=self.imgsz, device=self.device,
                             verbose=False, classes=list(self.TARGET_CLASSES))
        return [self._to_dets(r, conf, None) for r in results]


class SpotlightManager:
    """Click an object to show a zoomed crop in the top-right corner."""

    def __init__(self, crop_size: int = 250):
        self.crop_size = crop_size
        self.selected_id = None
        self.click_position = None

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_position = (x, y)

    def update_selection(self, click_pos: Tuple[int, int], tracked_objects: Dict):
        for obj_id, obj in tracked_objects.items():
            x1, y1, x2, y2 = obj['bbox']
            if x1 <= click_pos[0] <= x2 and y1 <= click_pos[1] <= y2:
                self.selected_id = obj_id
                return

    def render_spotlight(self, frame: np.ndarray, tracked_objects: Dict) -> np.ndarray:
        if self.selected_id is None or self.selected_id not in tracked_objects:
            return frame
        obj = tracked_objects[self.selected_id]
        x1, y1, x2, y2 = obj['bbox']
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return frame
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return frame
        size = min(self.crop_size, w - 20, h - 20)
        if size <= 0:
            return frame
        try:
            crop = cv2.resize(crop, (size, size))
            xs, ys = w - size - 10, 10
            cv2.rectangle(frame, (xs - 2, ys - 2), (xs + size + 2, ys + size + 2), (0, 255, 255), 2)
            frame[ys:ys + size, xs:xs + size] = crop
            cv2.putText(frame, f"ID: {self.selected_id} ({obj['class_name']})", (xs, ys + size + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        except Exception:
            pass
        return frame


ALERT_TITLES = {
    'pickpocket': "!!! PICKPOCKET DETECTED !!!",
    'theft_movement': "!!! THEFT - OBJECT MOVED !!!",
    'theft_disappearance': "!!! THEFT - OBJECT VANISHED !!!",
    'theft_teleport': "!!! THEFT - SUSPICIOUS JUMP !!!",
    'car_theft': "!!! CAR THEFT !!!",
    'car_break_in': "!!! POSSIBLE CAR BREAK-IN !!!",
    'multiple_theft': "!!! MULTIPLE ITEMS TAKEN !!!",
    'contact_theft': "!!! THEFT ALERT !!!",
    'theft': "!!! THEFT ALERT !!!",
}


class TheftDetectionSystem:
    """Desktop orchestration: video -> YOLO -> pipeline -> display."""

    def __init__(self, video_source: str = '0', cfg: Optional[Dict] = None,
                 ground_truth_path: Optional[str] = None,
                 roi_polygon: Optional[List[Tuple[int, int]]] = None):
        print("[SYSTEM] Initializing Neuro-Symbolic Theft Detection System...")
        self.cfg = cfg or load_config()
        if roi_polygon is not None:
            self.cfg['roi_polygon'] = roi_polygon
        self.detector = YOLODetector(self.cfg['yolo_model'], self.cfg['detection_confidence'],
                                     self.cfg['person_confidence'], self.cfg['device'],
                                     self.cfg['imgsz'])
        self.spotlight = SpotlightManager(self.cfg['spotlight_size'])
        self.evaluator = EvaluationEngine(ground_truth_path) if ground_truth_path else None
        self.video_source = video_source
        self.pipeline: Optional[FramePipeline] = None
        self.cap = None
        self.frame_count = 0
        self.fps = 0.0
        self.alerts: List[Dict] = []

    def start(self):
        src = int(self.video_source) if str(self.video_source).isdigit() else self.video_source
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.video_source}")
        ok, first = self.cap.read()
        if not ok:
            raise RuntimeError("Could not read the first frame")
        h, w = first.shape[:2]
        self.pipeline = FramePipeline(self.cfg, w, h, verbose=True)
        print(f"[SYSTEM] {w}x{h}, threshold scale {self.pipeline.scale:.3f}, "
              f"reasoning={self.pipeline.reasoner.mode}")

        window = 'Neuro-Symbolic Theft Detection'
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, self.spotlight.mouse_callback)
        print("[SYSTEM] Press 'q' to quit, 'r' to reset")
        frame = first
        try:
            while True:
                t0 = time.time()
                annotated = self._process_frame(frame)
                self.fps = 1.0 / max(time.time() - t0, 1e-6)
                self._render_ui(annotated)
                cv2.imshow(window, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    self._reset()
                ok, frame = self.cap.read()
                if not ok:
                    print("[SYSTEM] End of video stream")
                    break
        finally:
            self._cleanup()

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        self.frame_count += 1
        detections = self.detector.detect(frame)
        tracks, facts, events = self.pipeline.process(detections, self.frame_count,
                                                      prefiltered=True)
        anomalies = [e for e in next(iter(events.values()))
                     if e['score'] >= self.cfg['alert_threshold']]
        self._update_alerts(anomalies)
        if self.evaluator:
            self.evaluator.update(self.frame_count, tracks, anomalies)
        annotated = self._annotate_frame(frame.copy(), tracks, anomalies)
        if self.spotlight.click_position:
            self.spotlight.update_selection(self.spotlight.click_position, tracks)
            self.spotlight.click_position = None
        return self.spotlight.render_spotlight(annotated, tracks)

    def _annotate_frame(self, frame, tracks: Dict, anomalies: List[Dict]):
        roi = self.cfg['roi_polygon']
        if roi:
            cv2.polylines(frame, [np.array(roi, np.int32)], True, (255, 255, 0), 2)
        flagged = set()
        for a in anomalies:
            for k in ('person_id', 'object_id'):
                if a.get(k) is not None:
                    flagged.add(a[k])
        for oid, o in tracks.items():
            x1, y1, x2, y2 = o['bbox']
            hot = oid in flagged
            color = (0, 0, 255) if hot else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if hot else 2)
            cv2.putText(frame, f"ID:{oid} {o['class_name']}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, o.get('state', ''), (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return frame

    def _render_ui(self, frame):
        h, w = frame.shape[:2]
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {self.frame_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if self.alerts:
            a = max(self.alerts, key=lambda x: x['score'])
            cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 255), -1)
            title = ALERT_TITLES.get(a['type'], "!!! THEFT ALERT !!!")
            cv2.putText(frame, title, (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            obj = a.get('object_class') or 'item'
            who = a.get('person_id')
            text = f"{a['rule']}: person {who} / {obj}" if who is not None else f"{a['rule']}: {obj}"
            cv2.putText(frame, text, (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if self.evaluator and self.evaluator.total_frames > 0:
            m = self.evaluator.get_current_metrics()
            for i, k in enumerate(('precision', 'recall', 'f1_score')):
                cv2.putText(frame, f"{k}: {m[k]:.2f}", (10, 90 + 25 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    def _update_alerts(self, anomalies: List[Dict]):
        now = time.time()
        for a in anomalies:
            a = dict(a)
            a['timestamp'] = now
            self.alerts.append(a)
        self.alerts = [a for a in self.alerts if now - a['timestamp'] < self.cfg['alert_duration']]

    def _reset(self):
        print("[SYSTEM] Resetting system state...")
        self.frame_count = 0
        self.alerts.clear()
        self.pipeline.reset()
        if self.evaluator:
            self.evaluator.reset()

    def _cleanup(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        if self.evaluator:
            print(self.evaluator.generate_report())
        print("[SYSTEM] Shutdown complete.")


def main():
    ap = argparse.ArgumentParser(description="Neuro-symbolic theft detection (desktop GUI)")
    ap.add_argument('--video', default=None,
                    help="video file path or camera index (default: video_source in config.yaml)")
    ap.add_argument('--config', default=None, help="config YAML (default: ./config.yaml)")
    ap.add_argument('--backend', choices=['auto', 'prolog', 'python'], default=None)
    ap.add_argument('--gt', default=None, help="optional ground-truth JSON for live metrics")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg['reasoning_backend'] = args.backend
    source = args.video if args.video is not None else str(cfg['video_source'])
    TheftDetectionSystem(video_source=source, cfg=cfg, ground_truth_path=args.gt).start()


if __name__ == '__main__':
    main()
