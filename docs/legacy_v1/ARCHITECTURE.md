# System Architecture Documentation
# Neuro-Symbolic Theft Detection System

## Overview

This document provides detailed technical architecture of the neuro-symbolic theft detection system, explaining how each component interacts and the design decisions behind the implementation.

---

## 1. High-Level Architecture


┌──────────────────────────────────────────────────────────────────┐
│                         VIDEO INPUT LAYER                         │
│  • Webcam (cv2.VideoCapture)                                     │
│  • Video File                                                     │
│  • RTSP Stream (future)                                          │
└────────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│                    PERCEPTION LAYER (Neural)                      │
│  Component: YOLODetector (gluecode.py)                           │
│  Technology: YOLO11m + PyTorch                                   │
│  • Device: MPS (Apple Silicon) > CUDA > CPU                      │
│  • Classes: {0: person, 24: backpack, 26: handbag,              │
│              63: laptop, 62: tv}                                 │
│  Output: List[{class_id, bbox, center, confidence}]             │
└────────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│              SPATIAL-TEMPORAL PRUNING LAYER                       │
│  Component: SpatioTemporalPruner (pruning.py)                    │
│  Technology: Shapely + Scipy                                     │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ SPATIAL FILTER                                            │   │
│  │ • ROI Polygon Check (Shapely Point-in-Polygon)           │   │
│  │ • Rejection: detections outside ROI                       │   │
│  └────────────┬─────────────────────────────────────────────┘   │
│               ▼                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ TRACKING ENGINE                                           │   │
│  │ • Algorithm: Nearest Neighbor Association                 │   │
│  │ • Distance Metric: Euclidean (centers)                    │   │
│  │ • Same-Class Constraint                                   │   │
│  │ • Track State: {position_history, velocity, lifetime}    │   │
│  └────────────┬─────────────────────────────────────────────┘   │
│               ▼                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ TEMPORAL FILTER                                           │   │
│  │ • Ghost Detection Removal                                 │   │
│  │ • Rule: lifetime >= min_lifetime (default: 5 frames)     │   │
│  │ • Stale Track Removal: >30 frames unseen                 │   │
│  └──────────────────────────────────────────────────────────┘   │
│  Output: Dict[track_id, {bbox, center, state, velocity}]        │
└────────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│                  SYMBOLIC EXTRACTION LAYER                        │
│  Component: SceneGraphGenerator (scene_graph.py)                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ FACT GENERATORS                                           │   │
│  │                                                            │   │
│  │ 1. Existence Facts                                        │   │
│  │    exists(Class, ID, Frame)                               │   │
│  │    Example: exists('person', 1, 100)                      │   │
│  │                                                            │   │
│  │ 2. Spatial Relations                                      │   │
│  │    near(ID1, ID2, Distance)                               │   │
│  │    Threshold: 150-300 pixels                              │   │
│  │    Symmetric: near(A,B) ↔ near(B,A)                       │   │
│  │                                                            │   │
│  │ 3. Motion State                                           │   │
│  │    moving(ID) | stationary(ID)                            │   │
│  │    Threshold: avg_displacement > 2.0 pixels/frame         │   │
│  │    Window: last 5 frames                                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│  Output: List[str] (Prolog fact strings)                         │
└────────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│                   REASONING LAYER (Symbolic)                      │
│  Component: PrologReasoner (scene_graph.py)                      │
│  Technology: PySwip + SWI-Prolog                                 │
│  Rules File: surveillance_rules.pl                               │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ KNOWLEDGE BASE OPERATIONS                                 │   │
│  │ 1. assertz(fact): Add facts to KB                         │   │
│  │ 2. query(goal): Find anomalies                            │   │
│  │ 3. retract(fact): Clean KB after query                    │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ THEFT DETECTION LOGIC                                     │   │
│  │                                                            │   │
│  │ theft(PersonID, ObjectID, Frame) :-                       │   │
│  │     is_person(PersonID),                                  │   │
│  │     is_valuable(ObjectID, _),                             │   │
│  │     is_nearby(PersonID, ObjectID),                        │   │
│  │     recently_moved(ObjectID).                             │   │
│  │                                                            │   │
│  │ Valuable Classes: {backpack, handbag, laptop, tv}        │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ FALLBACK MODE                                             │   │
│  │ If PySwip unavailable → Python-based mock reasoning       │   │
│  │ Implements same logic in Python                           │   │
│  └──────────────────────────────────────────────────────────┘   │
│  Output: List[{type, person_id, object_id, confidence}]         │
└────────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│                      VISUALIZATION LAYER                          │
│  Component: TheftDetectionSystem + SpotlightManager              │
│  Technology: OpenCV                                               │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ BOUNDING BOX RENDERING                                    │   │
│  │ • Normal: Green (0,255,0), thickness=2                    │   │
│  │ • Anomaly: Red (0,0,255), thickness=3                     │   │
│  │ • Labels: ID + class_name + motion_state                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ ALERT SYSTEM                                              │   │
│  │ • Banner: Red overlay at bottom (80px height)             │   │
│  │ • Text: "!!! THEFT ALERT !!!"                             │   │
│  │ • Details: Person ID + Object class                       │   │
│  │ • Duration: 5 seconds (configurable)                      │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ SPOTLIGHT FEATURE                                         │   │
│  │ • Trigger: Mouse click on tracked object                  │   │
│  │ • Crop: Extract bbox region                               │   │
│  │ • Resize: 250x250 pixels                                  │   │
│  │ • Position: Top-right corner with 10px margin            │   │
│  │ • Border: Cyan (0,255,255), 2px thickness                │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ OVERLAY ELEMENTS                                          │   │
│  │ • ROI Polygon (yellow)                                    │   │
│  │ • FPS Counter                                             │   │
│  │ • Frame Number                                            │   │
│  │ • Real-time Metrics (if evaluation enabled)              │   │
│  └──────────────────────────────────────────────────────────┘   │
└────────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│                      EVALUATION LAYER                             │
│  Component: EvaluationEngine (evaluation.py)                     │
│  Technology: IoU matching + Confusion matrix                     │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ DETECTION EVALUATION                                      │   │
│  │ • Matching: IoU threshold (default: 0.5)                  │   │
│  │ • Same-class constraint                                   │   │
│  │ • Metrics: TP, FP, FN                                     │   │
│  │ • Output: Precision, Recall, F1-Score                     │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ ANOMALY EVALUATION                                        │   │
│  │ • Matching: (type, person_id, object_id) exact match     │   │
│  │ • Metrics: TP, FP, FN                                     │   │
│  │ • Output: Precision, Recall, F1-Score                     │   │
│  └──────────────────────────────────────────────────────────┘   │
│  Ground Truth Format: JSON                                       │
│  Real-time Updates: Per-frame metric computation                 │
└──────────────────────────────────────────────────────────────────┘
```

---

## 2. Data Flow

### 2.1 Per-Frame Processing Pipeline

```python
# Simplified code flow per frame:

1. frame = video_capture.read()

2. detections = detector.detect(frame)
   # Output: [{'class_id': 0, 'bbox': [...], 'center': (...), 'confidence': 0.9}]

3. tracks = pruner.update(detections, frame_num)
   # Spatial filter → Track association → Temporal filter
   # Output: {1: {'class_name': 'person', 'bbox': [...], 'state': 'moving'}}

4. facts = scene_graph.extract_facts(tracks, frame_num)
   # Output: ['exists(\'person\', 1, 100)', 'near(1, 2, 50.0)', 'moving(2)']

5. anomalies = reasoner.detect_anomalies(facts)
   # Output: [{'type': 'theft', 'person_id': 1, 'object_id': 2}]

6. annotated_frame = annotate(frame, tracks, anomalies)

7. evaluator.update(frame_num, tracks, anomalies)  # If enabled

8. cv2.imshow(window, annotated_frame)
```

### 2.2 Timing Analysis (Typical)

```
Component              | Time (ms) | % Total
-----------------------|-----------|--------
YOLO Detection         |    40-50  |   70%
Spatial Filtering      |     1-2   |    3%
Track Association      |     2-3   |    5%
Temporal Filtering     |     <1    |    2%
Fact Extraction        |     1-2   |    3%
Prolog Reasoning       |     5-8   |   12%
Visualization          |     2-3   |    5%
-----------------------|-----------|--------
TOTAL                  |   51-69   |  100%

FPS: ~15-20 (MacBook Pro M3)
```

---

## 3. Component Details

### 3.1 YOLODetector

**Purpose**: Neural perception layer for object detection

**Technology Stack**:
- Framework: Ultralytics YOLO11
- Model: yolo11m.pt (medium variant)
- Optimization: Apple MPS, CUDA, CPU backends

**Device Selection Logic**:
```python
def _select_device():
    if torch.backends.mps.is_available():
        return 'mps'  # Apple Silicon M1/M2/M3
    elif torch.cuda.is_available():
        return 'cuda'  # NVIDIA GPU
    return 'cpu'  # Fallback
```

**Class Filtering**:
- Only processes 5 target classes (reduces false positives)
- Classes: Person (0), Backpack (24), Handbag (26), Laptop (63), TV (62)

### 3.2 SpatioTemporalPruner

**Purpose**: Robust tracking with ghost detection removal

**Spatial Pruning**:
```python
def _spatial_prune(detections):
    for detection in detections:
        point = Point(detection['center'])
        if roi_shape.contains(point):
            yield detection  # Pass
        else:
            reject(detection)  # Outside ROI
```

**Tracking Algorithm**:
```python
# Simplified nearest neighbor
for detection in current_frame:
    best_track = None
    best_distance = float('inf')
    
    for track in active_tracks:
        if track.class_id != detection.class_id:
            continue  # Same class only
        
        distance = euclidean(track.center, detection.center)
        if distance < max_distance and distance < best_distance:
            best_track = track
            best_distance = distance
    
    if best_track:
        best_track.update(detection)
    else:
        create_new_track(detection)
```

**Temporal Pruning**:
```python
# Ghost detection removal
validated_tracks = {
    track_id: track 
    for track_id, track in active_tracks.items()
    if track.lifetime >= min_lifetime  # Default: 5 frames
}
```

**Motion Detection**:
```python
# Average displacement over last 5 frames
positions = track.position_history[-5:]
total_displacement = sum(
    euclidean(positions[i], positions[i+1])
    for i in range(len(positions)-1)
)
avg_displacement = total_displacement / (len(positions)-1)
is_moving = avg_displacement > 2.0  # pixels/frame
```

### 3.3 SceneGraphGenerator

**Purpose**: Transform numeric coordinates to symbolic facts

**Fact Extraction Pipeline**:

1. **Existence Facts**:
   ```python
   for track_id, track in tracks.items():
       fact = f"exists('{track['class_name']}', {track_id}, {frame})"
       facts.append(fact)
   ```

2. **Spatial Relations**:
   ```python
   for id1, id2 in combinations(tracks.keys(), 2):
       distance = euclidean(
           tracks[id1]['center'],
           tracks[id2]['center']
       )
       if near_min <= distance <= near_max:
           facts.append(f"near({id1}, {id2}, {distance:.1f})")
           facts.append(f"near({id2}, {id1}, {distance:.1f})")  # Symmetric
   ```

3. **Motion State**:
   ```python
   for track_id, track in tracks.items():
       if track['is_moving']:
           facts.append(f"moving({track_id})")
       else:
           facts.append(f"stationary({track_id})")
   ```

### 3.4 PrologReasoner

**Purpose**: Logic-based anomaly detection

**Knowledge Base Lifecycle**:
```python
# 1. Assert facts
for fact in facts:
    prolog.assertz(fact)

# 2. Query for anomalies
results = list(prolog.query("theft(PersonID, ObjectID, Frame)"))

# 3. Clean up
for fact in facts:
    prolog.retract(fact)
```

**Core Rules** (from surveillance_rules.pl):
```prolog
% Helper predicates
is_person(ID) :- exists('person', ID, _).
is_valuable(ID, Class) :- 
    exists(Class, ID, _),
    member(Class, ['backpack', 'handbag', 'laptop', 'tv']).
is_nearby(ID1, ID2) :- near(ID1, ID2, _).
recently_moved(ID) :- moving(ID).

% Main theft detection
theft(PersonID, ObjectID, Frame) :-
    is_person(PersonID),
    is_valuable(ObjectID, _),
    is_nearby(PersonID, ObjectID),
    recently_moved(ObjectID),
    exists('person', PersonID, Frame).
```

**Fallback Mode** (Python-based when Prolog unavailable):
```python
def _mock_reasoning(facts):
    # Parse facts into structured data
    persons = {id for class_name, id, _ in exists_facts if class_name == 'person'}
    valuables = {id for class_name, id, _ in exists_facts if class_name in VALUABLE_CLASSES}
    near_pairs = {(id1, id2) for id1, id2, _ in near_facts}
    moving_objects = {id for id in moving_facts}
    
    # Detect theft
    anomalies = []
    for person_id in persons:
        for object_id in valuables:
            if (person_id, object_id) in near_pairs and object_id in moving_objects:
                anomalies.append({
                    'type': 'theft',
                    'person_id': person_id,
                    'object_id': object_id
                })
    
    return anomalies
```

### 3.5 EvaluationEngine

**Purpose**: Real-time performance measurement

**IoU Calculation**:
```python
def calculate_iou(bbox1, bbox2):
    x1_i = max(bbox1[0], bbox2[0])
    y1_i = max(bbox1[1], bbox2[1])
    x2_i = min(bbox1[2], bbox2[2])
    y2_i = min(bbox1[3], bbox2[3])
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    union = (bbox1_area + bbox2_area - intersection)
    
    return intersection / union
```

**Matching Algorithm**:
```python
# For each ground truth detection
for gt in ground_truth_detections:
    best_iou = 0
    best_pred = None
    
    for pred in predictions:
        if pred.class_name != gt.class_name:
            continue
        
        iou = calculate_iou(pred.bbox, gt.bbox)
        if iou > threshold and iou > best_iou:
            best_iou = iou
            best_pred = pred
    
    if best_pred:
        TP += 1
    else:
        FN += 1

FP = len(predictions) - TP
```

**Metrics**:
```python
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

---

## 4. Design Decisions

### 4.1 Why YOLO11m?

- **Speed**: 40-50ms per frame on Apple Silicon
- **Accuracy**: Medium model balances speed/accuracy
- **Compatibility**: Works across MPS, CUDA, CPU

### 4.2 Why Simple Tracking?

- **Simplicity**: Nearest neighbor is easy to debug
- **Speed**: No deep learning overhead
- **Sufficient**: For controlled surveillance scenarios
- **Upgrade Path**: Can swap in DeepSORT/ByteTrack later

### 4.3 Why Prolog?

- **Explainability**: Rules are human-readable
- **Flexibility**: Easy to add new rules without retraining
- **Debugging**: Can query intermediate predicates
- **Modularity**: Rules separate from perception

### 4.4 Why Temporal Pruning?

- **Ghost Detection**: Eliminates spurious detections
- **Confidence**: Require 5-frame observation window
- **Stability**: Reduces jitter in tracking

---

## 5. Extension Points

### 5.1 Adding New Object Classes

```python
# In gluecode.py
TARGET_CLASSES = {
    0: 'person',
    24: 'backpack',
    # Add new classes:
    67: 'cell phone',
    73: 'book',
}

# In scene_graph.py
VALUABLE_CLASSES = {'backpack', 'handbag', 'laptop', 'tv', 'cell phone'}
```

### 5.2 Custom Prolog Rules

```prolog
% In surveillance_rules.pl

% Detect multiple people near same valuable
suspicious_group(Obj, Frame) :-
    is_valuable(Obj, _),
    is_person(P1),
    is_person(P2),
    P1 \= P2,
    is_nearby(P1, Obj),
    is_nearby(P2, Obj),
    exists('person', P1, Frame).
```

### 5.3 Advanced Tracking

Replace `SpatioTemporalPruner` with:
- DeepSORT (appearance-based)
- ByteTrack (IoU-based)
- StrongSORT (SOTA)

---

## 6. Performance Optimization

### 6.1 GPU Utilization

```python
# Batch processing (for pre-recorded video)
frames = [frame1, frame2, ..., frame32]  # Batch of 32
results = model(frames)  # Process all at once
```

### 6.2 Frame Skipping

```python
# Process every Nth frame
if frame_num % 2 == 0:  # Process every 2nd frame
    process_frame(frame)
else:
    skip_frame()
```

### 6.3 ROI-Based Optimization

```python
# Crop frame to ROI before YOLO
roi_mask = create_mask(roi_polygon)
cropped_frame = frame[roi_mask]
detections = detector.detect(cropped_frame)
```

---

## 7. Failure Modes & Recovery

### 7.1 PySwip Failure
- **Detection**: Try to import pyswip at initialization
- **Recovery**: Fall back to Python-based mock reasoning
- **User Notice**: Print warning message

### 7.2 YOLO Download Failure
- **Detection**: Model file not found
- **Recovery**: Ultralytics auto-downloads on first inference
- **User Notice**: Progress bar during download

### 7.3 Camera Access Failure
- **Detection**: cv2.VideoCapture returns None
- **Recovery**: Raise RuntimeError with clear message
- **User Action**: Check camera permissions

---

## 8. Security Considerations

### Production Deployment:
1. **Authentication**: Add user authentication for web interface
2. **Encryption**: Encrypt video streams (HTTPS/RTSP-TLS)
3. **Privacy**: Implement face blurring for non-targets
4. **Logging**: Audit trail for all alerts
5. **Access Control**: Role-based permissions

---

**Document Version**: 1.0  
**Last Updated**: February 2026  
**Author**: Senior AI Architect Team
