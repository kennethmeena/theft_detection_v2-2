#!/usr/bin/env python3
"""
Demo Script for Neuro-Symbolic Theft Detection System
=======================================================
Tests system components without requiring camera or video file.
Generates synthetic tracking data to demonstrate the pipeline.

"""

import numpy as np
import cv2
from typing import List, Tuple
import time

from pruning import SpatioTemporalPruner
from scene_graph import SceneGraphGenerator, PrologReasoner
from evaluation import EvaluationEngine


class SyntheticDataGenerator:
    """Generates synthetic tracking data for testing."""
    
    def __init__(self, frame_width: int = 1280, frame_height: int = 720):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Create synthetic scenario: Person walks toward laptop and picks it up
        self.scenario_frames = 100
        
    def generate_frame(self, frame_num: int) -> Tuple[np.ndarray, List[dict]]:
        """
        Generate synthetic frame with detections.
        
        Args:
            frame_num: Current frame number
            
        Returns:
            Tuple of (frame image, detections list)
        """
        # Create blank frame
        frame = np.ones((self.frame_height, self.frame_width, 3), dtype=np.uint8) * 240
        
        # Draw grid for reference
        for i in range(0, self.frame_width, 100):
            cv2.line(frame, (i, 0), (i, self.frame_height), (200, 200, 200), 1)
        for i in range(0, self.frame_height, 100):
            cv2.line(frame, (0, i), (self.frame_width, i), (200, 200, 200), 1)
        
        detections = []
        
        # Scenario progression
        progress = frame_num / self.scenario_frames
        
        # Person walking toward laptop (starts at x=200, moves to x=500)
        person_x = int(200 + 300 * min(progress, 1.0))
        person_y = 300
        person_bbox = [person_x, person_y, person_x + 80, person_y + 180]
        
        detections.append({
            'class_id': 0,
            'class_name': 'person',
            'bbox': person_bbox,
            'center': (person_x + 40, person_y + 90),
            'confidence': 0.95
        })
        
        # Draw person
        cv2.rectangle(frame, 
                     (person_bbox[0], person_bbox[1]),
                     (person_bbox[2], person_bbox[3]),
                     (0, 255, 0), 2)
        cv2.putText(frame, 'Person', (person_bbox[0], person_bbox[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Laptop position (stationary until person reaches it)
        laptop_x = 500
        laptop_y = 350
        
        # After frame 50, laptop starts moving with person
        if frame_num > 50:
            laptop_x = person_x + 10
            laptop_y = person_y + 140
        
        laptop_bbox = [laptop_x, laptop_y, laptop_x + 60, laptop_y + 40]
        
        detections.append({
            'class_id': 63,
            'class_name': 'laptop',
            'bbox': laptop_bbox,
            'center': (laptop_x + 30, laptop_y + 20),
            'confidence': 0.92
        })
        
        # Draw laptop
        cv2.rectangle(frame,
                     (laptop_bbox[0], laptop_bbox[1]),
                     (laptop_bbox[2], laptop_bbox[3]),
                     (255, 0, 0), 2)
        cv2.putText(frame, 'Laptop', (laptop_bbox[0], laptop_bbox[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # Add backpack (stationary throughout)
        backpack_x = 900
        backpack_y = 400
        backpack_bbox = [backpack_x, backpack_y, backpack_x + 50, backpack_y + 60]
        
        detections.append({
            'class_id': 24,
            'class_name': 'backpack',
            'bbox': backpack_bbox,
            'center': (backpack_x + 25, backpack_y + 30),
            'confidence': 0.88
        })
        
        # Draw backpack
        cv2.rectangle(frame,
                     (backpack_bbox[0], backpack_bbox[1]),
                     (backpack_bbox[2], backpack_bbox[3]),
                     (0, 255, 255), 2)
        cv2.putText(frame, 'Backpack', (backpack_bbox[0], backpack_bbox[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Add frame info
        cv2.putText(frame, f'Frame: {frame_num}', (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        
        if frame_num <= 50:
            cv2.putText(frame, 'Person approaching laptop...', (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(frame, 'THEFT IN PROGRESS!', (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return frame, detections


def run_demo():
    """Run complete demo of the system."""
    print("="*70)
    print("Neuro-Symbolic Theft Detection System - DEMO MODE")
    print("="*70)
    print("\nThis demo generates synthetic data to demonstrate the system.")
    print("Watch as a person approaches a laptop and picks it up!")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press SPACE to pause/resume")
    print("="*70)
    
    # Initialize components
    print("\n[1/5] Initializing components...")
    
    # Define ROI
    roi_polygon = [
        (100, 100),
        (1180, 100),
        (1180, 620),
        (100, 620)
    ]
    
    pruner = SpatioTemporalPruner(
        min_lifetime=5,
        roi_polygon=roi_polygon
    )
    
    scene_graph = SceneGraphGenerator()
    reasoner = PrologReasoner('surveillance_rules.pl')
    
    # For evaluation, we'll track metrics manually
    total_detections = 0
    total_anomalies = 0
    theft_detected_frame = None
    
    print("[2/5] Generating synthetic data...")
    data_gen = SyntheticDataGenerator()
    
    print("[3/5] Starting detection loop...")
    print("\nProcessing frames...\n")
    
    # Create window
    window_name = 'Theft Detection Demo'
    cv2.namedWindow(window_name)
    
    paused = False
    
    for frame_num in range(1, 101):
        # Generate synthetic frame and detections
        frame, detections = data_gen.generate_frame(frame_num)
        
        # Process through pipeline
        tracks = pruner.update(detections, frame_num)
        total_detections += len(tracks)
        
        # Extract facts and reason
        facts = scene_graph.extract_facts(tracks, frame_num)
        anomalies = reasoner.detect_anomalies(facts)
        
        if anomalies and theft_detected_frame is None:
            theft_detected_frame = frame_num
            total_anomalies += len(anomalies)
        
        # Visualize
        # Draw ROI
        pts = np.array(roi_polygon, np.int32)
        cv2.polylines(frame, [pts], True, (255, 255, 0), 2)
        
        # Draw tracked objects with anomaly highlighting
        anomaly_ids = set()
        for anomaly in anomalies:
            if 'person_id' in anomaly:
                anomaly_ids.add(anomaly['person_id'])
            if 'object_id' in anomaly:
                anomaly_ids.add(anomaly['object_id'])
        
        for track_id, track_data in tracks.items():
            bbox = track_data['bbox']
            x1, y1, x2, y2 = bbox
            
            # Red for anomalies, green for normal
            color = (0, 0, 255) if track_id in anomaly_ids else (0, 255, 0)
            thickness = 3 if track_id in anomaly_ids else 2
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            label = f"ID:{track_id} {track_data['class_name']}"
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # State
            state = track_data.get('state', 'unknown')
            cv2.putText(frame, state, (x1, y2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw alert banner if anomalies detected
        if anomalies:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 255), -1)
            cv2.putText(frame, "!!! THEFT ALERT !!!", (w//2 - 150, h - 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, f"Person near laptop (moving)", (20, h - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow(window_name, frame)
        
        # Handle keyboard input
        key = cv2.waitKey(50) & 0xFF  # 20 FPS
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
            while paused:
                key = cv2.waitKey(10) & 0xFF
                if key == ord(' '):
                    paused = False
                elif key == ord('q'):
                    break
        
        # Print progress
        if frame_num % 10 == 0:
            print(f"  Frame {frame_num:3d}/100 | "
                  f"Tracks: {len(tracks)} | "
                  f"Anomalies: {len(anomalies)}")
    
    cv2.destroyAllWindows()
    
    # Print statistics
    print("\n" + "="*70)
    print("DEMO COMPLETE - STATISTICS")
    print("="*70)
    print(f"Total frames processed: 100")
    print(f"Total detections: {total_detections}")
    print(f"Theft first detected at frame: {theft_detected_frame}")
    print(f"Total anomalies detected: {total_anomalies}")
    
    # Pruning statistics
    stats = pruner.get_statistics()
    print("\nPruning Statistics:")
    print(f"  Spatial rejections: {stats['spatial_rejections']}")
    print(f"  Temporal rejections: {stats['temporal_rejections']}")
    print(f"  Active tracks: {stats['active_tracks']}")
    
    print("\n" + "="*70)
    print("Demo interpretation:")
    print("  - Frames 1-50: Person approaches laptop (normal behavior)")
    print("  - Frame ~50: Person reaches laptop")
    print("  - Frames 51-100: Laptop moving with person (THEFT detected!)")
    print("="*70)
    
    print("\nThank you for trying the demo!")
    print("To use with real video: python gluecode.py --video path/to/video.mp4")


if __name__ == '__main__':
    try:
        run_demo()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n\nError during demo: {e}")
        import traceback
        traceback.print_exc()
        cv2.destroyAllWindows()
