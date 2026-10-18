#!/usr/bin/env python3
"""
Evaluation Engine Module
=========================
Real-time evaluation of detection system performance against ground truth.
Calculates Precision, Recall, and F1-Score metrics.

"""

import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from pathlib import Path


class EvaluationEngine:
    """
    Evaluates detection and anomaly detection performance in real-time.
    
    Compares system outputs against ground truth annotations to compute:
    - Detection metrics: Precision, Recall, F1 for object detection
    - Anomaly metrics: Precision, Recall, F1 for theft detection
    """
    
    def __init__(self, ground_truth_path: str, iou_threshold: float = 0.5):
        """
        Initialize evaluation engine.
        
        Args:
            ground_truth_path: Path to JSON ground truth file
            iou_threshold: IoU threshold for detection matching (default: 0.5)
        """
        self.ground_truth_path = ground_truth_path
        self.iou_threshold = iou_threshold
        
        # Load ground truth
        self.ground_truth = self._load_ground_truth(ground_truth_path)
        
        # Metrics accumulators
        self.detection_tp = 0  # True positives
        self.detection_fp = 0  # False positives
        self.detection_fn = 0  # False negatives
        
        self.anomaly_tp = 0
        self.anomaly_fp = 0
        self.anomaly_fn = 0
        
        # Frame tracking
        self.total_frames = 0
        self.evaluated_frames = set()
        
        print(f"[EVALUATION] Loaded ground truth from {ground_truth_path}")
        print(f"[EVALUATION] Ground truth contains {len(self.ground_truth)} frames")
    
    def _load_ground_truth(self, path: str) -> Dict:
        """
        Load ground truth from JSON file.
        
        Expected format:
        {
            "frame_1": {
                "detections": [
                    {
                        "class_name": "person",
                        "bbox": [x1, y1, x2, y2],
                        "track_id": 1
                    }
                ],
                "anomalies": [
                    {
                        "type": "theft",
                        "person_id": 1,
                        "object_id": 2
                    }
                ]
            }
        }
        
        Args:
            path: Path to JSON file
            
        Returns:
            Dictionary mapping frame numbers to ground truth data
        """
        try:
            with open(path, 'r') as f:
                raw_data = json.load(f)
            
            # Convert frame keys to integers
            ground_truth = {}
            for frame_key, frame_data in raw_data.items():
                frame_num = int(frame_key.replace('frame_', ''))
                ground_truth[frame_num] = frame_data
            
            return ground_truth
        
        except FileNotFoundError:
            print(f"[EVALUATION] Warning: Ground truth file not found: {path}")
            return {}
        except json.JSONDecodeError as e:
            print(f"[EVALUATION] Error parsing ground truth JSON: {e}")
            return {}
        except Exception as e:
            print(f"[EVALUATION] Error loading ground truth: {e}")
            return {}
    
    def update(self, frame: int, detections: Dict[int, Dict], 
               anomalies: List[Dict]):
        """
        Update evaluation metrics for current frame.
        
        Args:
            frame: Current frame number
            detections: Dictionary of detected tracks
            anomalies: List of detected anomalies
        """
        self.total_frames += 1
        
        # Skip if frame not in ground truth
        if frame not in self.ground_truth:
            return
        
        self.evaluated_frames.add(frame)
        gt_frame = self.ground_truth[frame]
        
        # Evaluate detections
        if 'detections' in gt_frame:
            self._evaluate_detections(detections, gt_frame['detections'])
        
        # Evaluate anomalies
        if 'anomalies' in gt_frame:
            self._evaluate_anomalies(anomalies, gt_frame['anomalies'])
    
    def _evaluate_detections(self, pred_detections: Dict[int, Dict], 
                            gt_detections: List[Dict]):
        """
        Evaluate object detection performance.
        
        Args:
            pred_detections: Predicted detections (track dictionary)
            gt_detections: Ground truth detections
        """
        # Convert predicted detections to list
        pred_list = list(pred_detections.values())
        
        # Track which predictions and GT have been matched
        matched_preds = set()
        matched_gts = set()
        
        # Match predictions to ground truth using IoU
        for i, gt in enumerate(gt_detections):
            gt_bbox = gt['bbox']
            gt_class = gt.get('class_name', 'unknown')
            
            best_iou = 0
            best_pred_idx = None
            
            for j, pred in enumerate(pred_list):
                if j in matched_preds:
                    continue
                
                # Only match same class
                if pred['class_name'] != gt_class:
                    continue
                
                pred_bbox = pred['bbox']
                iou = self._calculate_iou(pred_bbox, gt_bbox)
                
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_pred_idx = j
            
            # Record match
            if best_pred_idx is not None:
                matched_preds.add(best_pred_idx)
                matched_gts.add(i)
        
        # Calculate metrics
        tp = len(matched_preds)
        fp = len(pred_list) - len(matched_preds)
        fn = len(gt_detections) - len(matched_gts)
        
        self.detection_tp += tp
        self.detection_fp += fp
        self.detection_fn += fn
    
    def _evaluate_anomalies(self, pred_anomalies: List[Dict], 
                           gt_anomalies: List[Dict]):
        """
        Evaluate anomaly detection performance.
        
        Args:
            pred_anomalies: Predicted anomalies
            gt_anomalies: Ground truth anomalies
        """
        # Match predicted anomalies to ground truth
        matched_preds = set()
        matched_gts = set()
        
        for i, gt in enumerate(gt_anomalies):
            gt_type = gt.get('type', 'theft')
            gt_person = gt.get('person_id')
            gt_object = gt.get('object_id')
            
            for j, pred in enumerate(pred_anomalies):
                if j in matched_preds:
                    continue
                
                # Check if anomaly matches
                if (pred.get('type') == gt_type and
                    pred.get('person_id') == gt_person and
                    pred.get('object_id') == gt_object):
                    matched_preds.add(j)
                    matched_gts.add(i)
                    break
        
        # Calculate metrics
        tp = len(matched_preds)
        fp = len(pred_anomalies) - len(matched_preds)
        fn = len(gt_anomalies) - len(matched_gts)
        
        self.anomaly_tp += tp
        self.anomaly_fp += fp
        self.anomaly_fn += fn
    
    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        
        Args:
            bbox1: First bbox [x1, y1, x2, y2]
            bbox2: Second bbox [x1, y1, x2, y2]
            
        Returns:
            IoU value between 0 and 1
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0  # No intersection
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_metrics(self, tp: int, fp: int, fn: int) -> Dict[str, float]:
        """
        Calculate precision, recall, and F1-score.
        
        Args:
            tp: True positives
            fp: False positives
            fn: False negatives
            
        Returns:
            Dictionary with precision, recall, and f1_score
        """
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (2 * precision * recall / (precision + recall) 
                   if (precision + recall) > 0 else 0.0)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }
    
    def get_current_metrics(self) -> Dict[str, float]:
        """
        Get current evaluation metrics.
        
        Returns:
            Dictionary with detection and anomaly metrics
        """
        detection_metrics = self._calculate_metrics(
            self.detection_tp, self.detection_fp, self.detection_fn
        )
        
        anomaly_metrics = self._calculate_metrics(
            self.anomaly_tp, self.anomaly_fp, self.anomaly_fn
        )
        
        return {
            'detection': detection_metrics,
            'anomaly': anomaly_metrics,
            # Overall metrics (average)
            'precision': (detection_metrics['precision'] + 
                         anomaly_metrics['precision']) / 2,
            'recall': (detection_metrics['recall'] + 
                      anomaly_metrics['recall']) / 2,
            'f1_score': (detection_metrics['f1_score'] + 
                        anomaly_metrics['f1_score']) / 2
        }
    
    def generate_report(self) -> str:
        """
        Generate detailed evaluation report.
        
        Returns:
            Formatted string report
        """
        metrics = self.get_current_metrics()
        
        report = []
        report.append("=" * 60)
        report.append("EVALUATION REPORT")
        report.append("=" * 60)
        report.append(f"Total Frames Processed: {self.total_frames}")
        report.append(f"Frames with Ground Truth: {len(self.evaluated_frames)}")
        report.append("")
        
        # Detection metrics
        report.append("OBJECT DETECTION METRICS")
        report.append("-" * 60)
        det = metrics['detection']
        report.append(f"  Precision:  {det['precision']:.4f}")
        report.append(f"  Recall:     {det['recall']:.4f}")
        report.append(f"  F1-Score:   {det['f1_score']:.4f}")
        report.append(f"  TP/FP/FN:   {det['tp']}/{det['fp']}/{det['fn']}")
        report.append("")
        
        # Anomaly metrics
        report.append("ANOMALY DETECTION METRICS")
        report.append("-" * 60)
        anom = metrics['anomaly']
        report.append(f"  Precision:  {anom['precision']:.4f}")
        report.append(f"  Recall:     {anom['recall']:.4f}")
        report.append(f"  F1-Score:   {anom['f1_score']:.4f}")
        report.append(f"  TP/FP/FN:   {anom['tp']}/{anom['fp']}/{anom['fn']}")
        report.append("")
        
        # Overall metrics
        report.append("OVERALL METRICS")
        report.append("-" * 60)
        report.append(f"  Precision:  {metrics['precision']:.4f}")
        report.append(f"  Recall:     {metrics['recall']:.4f}")
        report.append(f"  F1-Score:   {metrics['f1_score']:.4f}")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def reset(self):
        """Reset all metrics."""
        self.detection_tp = 0
        self.detection_fp = 0
        self.detection_fn = 0
        self.anomaly_tp = 0
        self.anomaly_fp = 0
        self.anomaly_fn = 0
        self.total_frames = 0
        self.evaluated_frames.clear()
        print("[EVALUATION] Metrics reset")
    
    def export_results(self, output_path: str):
        """
        Export evaluation results to JSON file.
        
        Args:
            output_path: Path to save results
        """
        metrics = self.get_current_metrics()
        
        results = {
            'summary': {
                'total_frames': self.total_frames,
                'evaluated_frames': len(self.evaluated_frames),
                'overall_precision': metrics['precision'],
                'overall_recall': metrics['recall'],
                'overall_f1_score': metrics['f1_score']
            },
            'detection': metrics['detection'],
            'anomaly': metrics['anomaly']
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"[EVALUATION] Results exported to {output_path}")


def create_sample_ground_truth(output_path: str = 'ground_truth_sample.json'):
    """
    Create a sample ground truth file for testing.
    
    Args:
        output_path: Path to save sample file
    """
    sample_gt = {
        "frame_10": {
            "detections": [
                {
                    "class_name": "person",
                    "bbox": [200, 200, 300, 400],
                    "track_id": 1
                },
                {
                    "class_name": "laptop",
                    "bbox": [320, 350, 420, 450],
                    "track_id": 2
                }
            ],
            "anomalies": []
        },
        "frame_50": {
            "detections": [
                {
                    "class_name": "person",
                    "bbox": [250, 220, 350, 420],
                    "track_id": 1
                },
                {
                    "class_name": "laptop",
                    "bbox": [270, 370, 370, 470],
                    "track_id": 2
                }
            ],
            "anomalies": [
                {
                    "type": "theft",
                    "person_id": 1,
                    "object_id": 2
                }
            ]
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(sample_gt, f, indent=2)
    
    print(f"Sample ground truth created at: {output_path}")


# Unit test
if __name__ == '__main__':
    print("Testing Evaluation Engine...")
    
    # Create sample ground truth
    create_sample_ground_truth('test_gt.json')
    
    # Initialize evaluator
    evaluator = EvaluationEngine('test_gt.json')
    
    # Mock predictions for frame 10
    pred_detections_10 = {
        1: {
            'class_name': 'person',
            'bbox': [205, 205, 305, 405],
            'track_id': 1
        },
        2: {
            'class_name': 'laptop',
            'bbox': [315, 345, 415, 445],
            'track_id': 2
        }
    }
    
    evaluator.update(10, pred_detections_10, [])
    
    # Mock predictions for frame 50
    pred_detections_50 = {
        1: {
            'class_name': 'person',
            'bbox': [248, 218, 348, 418],
            'track_id': 1
        },
        2: {
            'class_name': 'laptop',
            'bbox': [268, 368, 368, 468],
            'track_id': 2
        }
    }
    
    pred_anomalies_50 = [
        {
            'type': 'theft',
            'person_id': 1,
            'object_id': 2
        }
    ]
    
    evaluator.update(50, pred_detections_50, pred_anomalies_50)
    
    # Print report
    print("\n" + evaluator.generate_report())
    
    # Export results
    evaluator.export_results('test_results.json')
