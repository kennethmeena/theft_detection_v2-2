# Training Guide: Improving Theft Detection Accuracy
**Neuro-Symbolic Home Theft Detection System**

---

## 🎯 Current System Limitations

### Why Accuracy May Be Poor

The current system uses a **pre-trained YOLO11m model** that was trained on the general COCO dataset. This causes several issues:

1. **Generic Object Detection**: YOLO was trained on everyday scenes, not theft scenarios
2. **No Theft-Specific Features**: The model doesn't recognize suspicious behaviors
3. **Simple Logic Rules**: Basic "person near moving object" logic misses nuanced theft patterns
4. **No Temporal Context**: Doesn't understand sequences of actions over time
5. **Fixed Thresholds**: Distance and motion thresholds may not match your environment

---

## 📊 Three Approaches to Improve Accuracy

### **Approach 1: Fine-Tune YOLO for Your Environment** (Recommended)
**Effort**: Medium | **Impact**: High | **Cost**: Low

### **Approach 2: Improve Logic Rules** (Quick Win)
**Effort**: Low | **Impact**: Medium | **Cost**: None

### **Approach 3: Add Behavior Recognition Model** (Advanced)
**Effort**: High | **Impact**: Very High | **Cost**: High

---

## 🔧 Approach 1: Fine-Tune YOLO Detection

### Step 1: Collect Labeled Data

#### 1.1 Record Surveillance Footage
```bash
# Record from your actual camera location
python gluecode.py  # Let it record for several hours

# Capture different scenarios:
- Normal activities (people walking, sitting, working)
- Suspicious activities (loitering, examining objects)
- Actual theft events (picking up and leaving with objects)
- Different times of day (morning, afternoon, evening, night)
- Different lighting conditions
- Different people (various clothing, sizes, postures)
```

**Target**: 1000-2000 images minimum (more is better)

#### 1.2 Annotate Images

Use **Roboflow** (easiest) or **LabelImg**:

```bash
# Install LabelImg
pip install labelImg

# Launch annotation tool
labelImg
```

**Annotation Guidelines**:
- Draw bounding boxes around all objects: person, laptop, backpack, etc.
- Label each box with correct class name
- Be consistent with box boundaries (include entire object)
- Annotate partially visible objects
- Save in YOLO format

**Example Directory Structure**:
```
theft_dataset/
├── images/
│   ├── train/
│   │   ├── scene_001.jpg
│   │   ├── scene_002.jpg
│   │   └── ...
│   └── val/
│       ├── scene_test_001.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── scene_001.txt
    │   ├── scene_002.txt
    │   └── ...
    └── val/
        ├── scene_test_001.txt
        └── ...
```

**Label Format** (YOLO format):
```
# scene_001.txt
0 0.5234 0.6123 0.1234 0.2345  # person: class_id x_center y_center width height
63 0.3456 0.4567 0.0876 0.1234 # laptop
```

### Step 2: Create Dataset Configuration

Create `theft_data.yaml`:
```yaml
# Dataset paths
path: /path/to/theft_dataset
train: images/train
val: images/val

# Classes (match your TARGET_CLASSES)
names:
  0: person
  2: car
  24: backpack
  26: handbag
  62: tv
  63: laptop
  67: cell phone
```

### Step 3: Fine-Tune YOLO

Create `train_yolo.py`:
```python
from ultralytics import YOLO

# Load pre-trained model
model = YOLO('yolo11m.pt')

# Fine-tune on your data
results = model.train(
    data='theft_data.yaml',
    epochs=50,              # More epochs if you have lots of data
    imgsz=640,              # Image size
    batch=16,               # Adjust based on GPU memory
    device='mps',           # or 'cuda' or 'cpu'
    patience=10,            # Early stopping
    save=True,
    project='theft_detection',
    name='custom_yolo',
    
    # Data augmentation (helps with varied conditions)
    hsv_h=0.015,            # Hue variation
    hsv_s=0.7,              # Saturation
    hsv_v=0.4,              # Brightness
    degrees=10,             # Rotation
    translate=0.1,          # Translation
    scale=0.5,              # Scaling
    shear=0.0,              # Shear
    perspective=0.0,        # Perspective
    flipud=0.0,             # Flip upside down
    fliplr=0.5,             # Flip left-right
    mosaic=1.0,             # Mosaic augmentation
)

# Validate
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")

# Export best model
best_model = YOLO('theft_detection/custom_yolo/weights/best.pt')
```

### Step 4: Use Your Custom Model

Update `gluecode.py`:
```python
# Change this line:
model = YOLO('yolo11m.pt')

# To:
model = YOLO('theft_detection/custom_yolo/weights/best.pt')
```

**Expected Improvements**:
- Better detection of objects in your specific environment
- Fewer false positives (phantom detections)
- Better handling of occlusions and lighting
- Improved detection at your specific camera angles

---

## 🧠 Approach 2: Improve Logic Rules

### Step 1: Analyze False Positives

Track what triggers false alarms:
```python
# Add logging to gluecode.py
if anomalies:
    print(f"ALERT at frame {frame_num}:")
    for a in anomalies:
        print(f"  Person {a['person_id']} near {a['object_class']} (dist={a.get('distance', 'N/A')})")
        # Record these to analyze patterns
```

### Step 2: Add Temporal Context Rules

Create `enhanced_rules.pl`:
```prolog
% Track how long person has been near object
persistent_proximity(PersonID, ObjectID, Duration) :-
    is_person(PersonID),
    is_valuable(ObjectID, _),
    is_nearby(PersonID, ObjectID),
    % Check person was near object for last N frames
    % This requires temporal history in Python layer
    frame_history(PersonID, ObjectID, Duration),
    Duration > 5.  % Must be near for 5+ frames

% Detect if person approaches then leaves with object
theft_sequence(PersonID, ObjectID, Frame) :-
    is_person(PersonID),
    is_valuable(ObjectID, _),
    was_stationary(ObjectID),      % Object was stationary
    is_nearby(PersonID, ObjectID),  % Person got close
    recently_moved(ObjectID),       % Now object is moving
    moving(PersonID).               % Person is also moving

% Exclude normal activities
not_theft(PersonID, ObjectID) :-
    is_person(PersonID),
    is_valuable(ObjectID, laptop),
    % If person was already working (laptop was moving before person arrived)
    % Add your exclusion logic here
    false.  % Placeholder

% High-confidence theft (multiple signals)
high_confidence_theft(PersonID, ObjectID, Frame) :-
    theft_sequence(PersonID, ObjectID, Frame),
    too_close(PersonID, ObjectID),  % Very close proximity
    not(not_theft(PersonID, ObjectID)).
```

### Step 3: Implement Temporal History

Update `scene_graph.py` to track frame history:
```python
class SceneGraphGenerator:
    def __init__(self):
        self.proximity_history = defaultdict(list)  # (person_id, object_id) -> [frames]
        
    def extract_facts(self, tracks, frame):
        facts = []
        
        # Track proximity over time
        for id1, id2 in near_pairs:
            class1 = tracks[id1]['class_name']
            class2 = tracks[id2]['class_name']
            
            if class1 == 'person' and class2 in VALUABLE_CLASSES:
                key = (id1, id2)
                self.proximity_history[key].append(frame)
                
                # Keep only recent history (last 30 frames)
                self.proximity_history[key] = [
                    f for f in self.proximity_history[key] 
                    if frame - f < 30
                ]
                
                # Add duration fact
                duration = len(self.proximity_history[key])
                facts.append(f"proximity_duration({id1}, {id2}, {duration})")
        
        return facts
```

### Step 4: Adjust Thresholds

Fine-tune detection parameters:
```python
# In config.yaml
NEAR_DISTANCE_MIN: 100    # Decrease to require closer proximity
NEAR_DISTANCE_MAX: 200    # Decrease to reduce false positives
MOTION_THRESHOLD: 3.0     # Increase to require more obvious movement
MIN_TRACK_LIFETIME: 8     # Increase to filter more noise

# In scene_graph.py
PROXIMITY_DURATION: 10    # Require 10+ frames of proximity before alert
```

---

## 🤖 Approach 3: Add Behavior Recognition Model

### Overview
Train a deep learning model specifically for theft behavior recognition.

### Step 1: Collect Behavior Data

Need **video sequences** (not just images):
```
theft_behaviors/
├── theft/
│   ├── video_001.mp4  (person picks up laptop and walks away)
│   ├── video_002.mp4  (person takes backpack)
│   └── ...
├── suspicious/
│   ├── video_010.mp4  (person examines items)
│   ├── video_011.mp4  (loitering near valuables)
│   └── ...
└── normal/
    ├── video_020.mp4  (person working on laptop)
    ├── video_021.mp4  (person walking through)
    └── ...
```

**Target**: 200+ videos per class, 5-10 seconds each

### Step 2: Train Action Recognition Model

Use **SlowFast** or **I3D** architecture:

```python
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18

# Load pre-trained 3D CNN
model = r3d_18(pretrained=True)

# Replace classifier for 3 classes
model.fc = nn.Linear(model.fc.in_features, 3)  # theft, suspicious, normal

# Training loop
for epoch in range(50):
    for video_batch, labels in train_loader:
        # video_batch: (batch, channels, frames, height, width)
        predictions = model(video_batch)
        loss = criterion(predictions, labels)
        # ... backprop and optimize
```

### Step 3: Integrate into Pipeline

Update `gluecode.py`:
```python
class BehaviorClassifier:
    def __init__(self):
        self.model = torch.load('behavior_model.pt')
        self.frame_buffer = []
        
    def classify(self, frames):
        """Classify behavior from last N frames"""
        if len(frames) < 16:
            return 'normal'
        
        # Stack frames and run through model
        video_tensor = torch.stack(frames[-16:])
        prediction = self.model(video_tensor)
        
        classes = ['normal', 'suspicious', 'theft']
        return classes[prediction.argmax()]

# In main loop
behavior = behavior_classifier.classify(recent_frames)
if behavior == 'theft':
    trigger_alert()
```

---

## 📈 Performance Metrics & Evaluation

### Track These Metrics

```python
# After each deployment/change, measure:
metrics = {
    'true_positives': 0,   # Correctly detected thefts
    'false_positives': 0,  # False alarms
    'true_negatives': 0,   # Correctly ignored normal activity
    'false_negatives': 0,  # Missed thefts
}

# Calculate:
precision = TP / (TP + FP)    # How many alerts are real?
recall = TP / (TP + FN)       # How many thefts did we catch?
f1_score = 2 * P * R / (P + R)

# Target: 
# - Precision > 0.80 (80% of alerts are real)
# - Recall > 0.90 (catch 90% of thefts)
```

### A/B Testing

Test improvements systematically:
```python
# Version A: Current system
# Version B: With improvement X

# Run both on same test videos
results_A = test_system(system_A, test_videos)
results_B = test_system(system_B, test_videos)

# Compare F1 scores
if results_B['f1'] > results_A['f1']:
    deploy_improvement()
```

---

## 🎯 Recommended Action Plan

### Phase 1: Quick Wins (1-2 days)
1. ✅ Adjust thresholds in `config.yaml`
2. ✅ Add temporal proximity rules
3. ✅ Implement alert filtering (require 3+ consecutive frames)
4. ✅ Test on your environment

**Expected Improvement**: 10-20% reduction in false positives

### Phase 2: Data Collection (1-2 weeks)
1. 📹 Record 1000+ images from your cameras
2. 🏷️ Annotate using Roboflow/LabelImg
3. 📊 Split into train/val sets (80/20)
4. ✅ Verify annotation quality

### Phase 3: Model Fine-Tuning (3-5 days)
1. 🔧 Fine-tune YOLO on your data
2. 📊 Validate on held-out test set
3. 🚀 Deploy custom model
4. 📈 Measure improvement

**Expected Improvement**: 30-50% better detection accuracy

### Phase 4: Advanced (Optional, 2-4 weeks)
1. 🎬 Collect behavior video sequences
2. 🤖 Train action recognition model
3. 🔗 Integrate into pipeline
4. 📊 Full system evaluation

**Expected Improvement**: 60-80% overall system accuracy

---

## 🛠️ Practical Example: Training on Your Data

### Complete Training Script

```python
#!/usr/bin/env python3
"""
Custom YOLO Training for Theft Detection
Run this after collecting and annotating your data
"""

from ultralytics import YOLO
import yaml

# 1. Create dataset config
dataset_config = {
    'path': './theft_dataset',
    'train': 'images/train',
    'val': 'images/val',
    'names': {
        0: 'person',
        2: 'car',
        24: 'backpack',
        26: 'handbag',
        62: 'tv',
        63: 'laptop',
        67: 'cell phone'
    }
}

with open('theft_data.yaml', 'w') as f:
    yaml.dump(dataset_config, f)

# 2. Load base model
model = YOLO('yolo11m.pt')

# 3. Train
print("Starting training...")
results = model.train(
    data='theft_data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device='mps',  # or 'cuda'
    patience=15,
    save=True,
    project='theft_models',
    name='run1',
    
    # Augmentation for robustness
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,
    translate=0.1,
    scale=0.5,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
)

# 4. Evaluate
print("\nEvaluating model...")
metrics = model.val()
print(f"\nResults:")
print(f"  mAP50: {metrics.box.map50:.4f}")
print(f"  mAP50-95: {metrics.box.map:.4f}")
print(f"  Precision: {metrics.box.p:.4f}")
print(f"  Recall: {metrics.box.r:.4f}")

# 5. Test on sample image
print("\nTesting on sample image...")
results = model.predict('test_image.jpg', save=True)

print("\n✅ Training complete!")
print(f"Best model saved at: theft_models/run1/weights/best.pt")
print("\nNext steps:")
print("1. Update gluecode.py to use: YOLO('theft_models/run1/weights/best.pt')")
print("2. Test on live camera feed")
print("3. Measure real-world performance")
```

---

## 📝 Common Issues & Solutions

### Issue 1: Too Many False Positives
**Solution**: 
- Increase `NEAR_DISTANCE_MIN` (require closer proximity)
- Increase `MIN_TRACK_LIFETIME` (require longer observation)
- Add temporal rules (require 5+ frames of proximity)

### Issue 2: Missing Real Thefts
**Solution**:
- Decrease `DETECTION_CONFIDENCE` in YOLO (catch more objects)
- Increase `NEAR_DISTANCE_MAX` (allow farther proximity)
- Review missed cases and annotate similar scenarios

### Issue 3: Poor Detection in Low Light
**Solution**:
- Collect nighttime training data
- Use data augmentation (brightness variation)
- Consider upgrading camera hardware (better low-light sensor)

### Issue 4: Can't Detect Partially Visible Objects
**Solution**:
- Annotate partially visible objects in training data
- Use YOLO's `iou_threshold` parameter during training
- Consider using YOLOv8 or YOLOv9 (better occlusion handling)

---

## 📚 Resources

### Annotation Tools
- **Roboflow**: https://roboflow.com (easiest, cloud-based)
- **LabelImg**: https://github.com/heartexlabs/labelImg (local, free)
- **CVAT**: https://cvat.org (advanced, team collaboration)

### Datasets for Pre-training
- **COCO**: General objects (what YOLO uses)
- **VisDrone**: Aerial surveillance
- **MOT Challenge**: Multi-object tracking
- **AVA**: Human actions

### Model Architectures
- **YOLOv11**: Fast, accurate object detection
- **YOLOv8/v9**: Latest versions with better accuracy
- **SlowFast**: Video action recognition
- **I3D**: Inflated 3D ConvNets for video

### Papers to Read
1. "YOLO: Real-Time Object Detection" - Redmon et al.
2. "SlowFast Networks for Video Recognition" - Feichtenhofer et al.
3. "Temporal Segment Networks" - Wang et al.

---

## 🎯 Expected Timeline & Results

| Phase | Duration | Effort | Expected F1 Improvement |
|-------|----------|--------|------------------------|
| **Threshold Tuning** | 1 day | Low | +10-15% |
| **Enhanced Rules** | 2 days | Medium | +15-25% |
| **Custom YOLO** | 1 week | Medium | +30-50% |
| **Behavior Model** | 3 weeks | High | +60-80% |

**Starting Point**: F1 ≈ 0.40-0.50 (current system)  
**After All Phases**: F1 ≈ 0.85-0.95 (production-ready)

---

## ✅ Final Checklist

Before deploying to production:
- [ ] Collected 1000+ annotated images
- [ ] Fine-tuned YOLO on your environment
- [ ] Tested on 100+ real scenarios
- [ ] Achieved Precision > 0.80, Recall > 0.85
- [ ] Added temporal context rules
- [ ] Implemented alert filtering
- [ ] Set up logging and monitoring
- [ ] Documented edge cases
- [ ] Created backup detection logic
- [ ] Tested under various lighting conditions

---
