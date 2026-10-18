#!/usr/bin/env python3
"""Background detection thread for the Flask web app (v2.0).

Uses the same pipeline (pipeline.FramePipeline) and config.yaml as the
desktop GUI and the experiment scripts.

v2.0 fixes: duplicate detections are now actually de-duplicated (the old
check compared whole dicts including a unique id and a wall-clock time, so
it never matched); camera indices given as strings ("0", "1") are opened as
cameras; only events scoring >= alert_threshold are recorded.
"""
import base64
import json
import os
import threading
import time
from datetime import datetime

import cv2

from gluecode import YOLODetector
from pipeline import FramePipeline, load_config


class DetectionWorker:

    def __init__(self, config_path=None):
        self.cfg = load_config(config_path)
        self.running = False
        self.thread = None
        self.cap = None
        self.detector = None
        self.pipeline = None
        self.frame_lock = threading.Lock()
        self.detections = []
        self._seen_keys = set()
        self.frame_count = 0
        self.fps = 0.0
        self.video_fps = 0.0
        self.total_frames = 0
        self.latest_frame_jpg = None

    @staticmethod
    def _resolve_source(video_source):
        if video_source in (None, '', 'webcam'):
            return 0
        if isinstance(video_source, str) and video_source.isdigit():
            return int(video_source)
        return video_source

    def start(self, video_source):
        if self.running:
            self.stop()
        self.video_source = self._resolve_source(video_source)
        self.running = True
        self.detections = []
        self._seen_keys = set()
        self.frame_count = 0
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        print(f"[WORKER] Started detection on: {self.video_source}")

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        print("[WORKER] Detection stopped")

    def _detection_loop(self):
        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            print(f"[WORKER] Failed to open: {self.video_source}")
            self.running = False
            return
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.detector is None:
            c = self.cfg
            self.detector = YOLODetector(c['yolo_model'], c['detection_confidence'],
                                         c['person_confidence'], c['device'], c['imgsz'])
        self.pipeline = None
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                print("[WORKER] End of video")
                self.running = False
                break
            if self.pipeline is None:
                h, w = frame.shape[:2]
                self.pipeline = FramePipeline(self.cfg, w, h)
            self.frame_count += 1
            t0 = time.time()
            annotated = self._process_frame(frame)
            with self.frame_lock:
                ok, buf = cv2.imencode('.jpg', annotated)
                if ok:
                    self.latest_frame_jpg = buf.tobytes()
            self.fps = 1.0 / max(time.time() - t0, 1e-6)
        self.cap.release()

    def _process_frame(self, frame):
        dets = self.detector.detect(frame)
        tracks, facts, events = self.pipeline.process(dets, self.frame_count, prefiltered=True)
        anomalies = [e for e in next(iter(events.values()))
                     if e['score'] >= self.cfg['alert_threshold']]
        if anomalies:
            self._record_detection(frame, anomalies, tracks)
        return self._annotate_frame(frame.copy(), tracks, anomalies)

    def _record_detection(self, frame, anomalies, tracks):
        ts = self.frame_count / self.video_fps if self.video_fps > 0 else 0
        for a in anomalies:
            # One table row per (type, person, object); repeats on later frames are dropped.
            key = (a.get('type'), a.get('person_id'), a.get('object_id'))
            if key in self._seen_keys:
                continue
            self._seen_keys.add(key)
            pid = a.get('person_id')
            crop_img = None
            if pid is not None and pid in tracks:
                x1, y1, x2, y2 = tracks[pid]['bbox']
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    ok, buf = cv2.imencode('.jpg', crop)
                    if ok:
                        crop_img = base64.b64encode(buf).decode('utf-8')
            det = {
                'id': len(self.detections) + 1,
                'timestamp': f"{int(ts // 60):02d}:{int(ts % 60):02d}",
                'frame': self.frame_count,
                'type': a.get('type', 'theft'),
                'person_id': pid,
                'object_class': a.get('object_class') or 'unknown',
                'crop_image': crop_img,
                'detected_at': datetime.now().strftime('%H:%M:%S'),
            }
            self.detections.append(det)
            print(f"[DETECTION] {det['type']} at {det['timestamp']} (frame {det['frame']})")

    def _annotate_frame(self, frame, tracks, anomalies):
        h, w = frame.shape[:2]
        flagged = {a[k] for a in anomalies for k in ('person_id', 'object_id')
                   if a.get(k) is not None}
        for oid, o in tracks.items():
            x1, y1, x2, y2 = o['bbox']
            color = (0, 0, 255) if oid in flagged else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if oid in flagged else 2)
            cv2.putText(frame, f"ID:{oid} {o['class_name']}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"FPS: {self.fps:.1f} | Frame: {self.frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if anomalies:
            cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 255), -1)
            cv2.putText(frame, "ALERT DETECTED!", (w // 2 - 100, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return frame

    def get_status(self):
        return {'running': self.running, 'frame_count': self.frame_count,
                'fps': round(self.fps, 1), 'total_detections': len(self.detections),
                'video_fps': self.video_fps, 'total_frames': self.total_frames}

    def get_detections(self):
        return {'detections': self.detections}

    def get_frame_stream(self):
        while True:
            with self.frame_lock:
                frame_bytes = self.latest_frame_jpg
            if frame_bytes is None:
                time.sleep(0.1)
                continue
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03)

    def generate_report(self):
        if not self.detections:
            return None
        os.makedirs('outputs', exist_ok=True)
        path = f"outputs/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(path, 'w') as f:
            json.dump({'total_detections': len(self.detections), 'detections': self.detections,
                       'generated_at': datetime.now().isoformat()}, f, indent=2)
        return path
