# Neuro-Symbolic Home Theft Detection System

**Senior AI Architect Implementation**

A cutting-edge surveillance system that combines deep learning perception (YOLO11) with symbolic logic reasoning (Prolog) to detect theft anomalies in real-time. Features temporal filtering, spatial reasoning, interactive visualization, and comprehensive evaluation metrics.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT VIDEO STREAM                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  PERCEPTION LAYER (gluecode.py)                              │
│  • YOLO11m Object Detection                                  │
│  • Apple Silicon (MPS) Optimized                             │
│  • Target Classes: Person, Backpack, Handbag, Laptop, TV     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  SPATIO-TEMPORAL PRUNING (pruning.py)                        │
│  • Temporal: Filter tracks < 5 frames (ghost removal)        │
│  • Spatial: ROI polygon filtering (Shapely)                  │
│  • Simple tracker: Nearest neighbor association              │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  SCENE GRAPH GENERATION (scene_graph.py)                     │
│  • Extract symbolic facts:                                   │
│    - exists(Class, ID, Frame)                                │
│    - near(ID1, ID2, Distance)                                │
│    - moving(ID) / stationary(ID)                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  LOGIC REASONING (scene_graph.py + surveillance_rules.pl)    │
│  • Prolog rule engine (PySwip)                               │
│  • Theft detection logic:                                    │
│    IF person NEAR valuable AND valuable MOVING              │
│    THEN theft_alert                                          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  VISUALIZATION & ALERTS (gluecode.py)                        │
│  • RED bounding boxes for anomalies                          │
│  • THEFT ALERT banner                                        │
│  • Spotlight feature (250x250 zoom on click)                 │
│  • Real-time FPS & metrics display                           │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  EVALUATION ENGINE (evaluation.py)                           │
│  • Real-time Precision, Recall, F1-Score                     │
│  • Compare against JSON ground truth                         │
│  • Detection & anomaly metrics                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+**
2. **SWI-Prolog** (for symbolic reasoning)
   - **macOS**: `brew install swi-prolog`
   - **Windows**: Download from [swi-prolog.org](https://www.swi-prolog.org/download/stable)
   - **Linux**: `sudo apt-get install swi-prolog`

### Installation

```bash
# Clone or download the system files
cd neuro-symbolic-theft-detection

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download YOLO11m weights (will auto-download on first run)
# Or manually: wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo11m.pt
```

### Basic Usage

```bash
# Run with webcam
python gluecode.py

# Run with video file
# Edit gluecode.py main() function:
# video_source='path/to/your/video.mp4'
python gluecode.py
```

### Controls

- **Mouse Click**: Select object for spotlight zoom
- **'Q' Key**: Quit application
- **'R' Key**: Reset system state

---

## 📊 Features

### 1. **Perception Layer (YOLO11m)**
- Optimized for Apple Silicon (MPS), with CUDA and CPU fallback
- Detects **7 target classes**: 
  - **Person** (0) - for tracking individuals
  - **Car** (2) - for tracking stationary and moving vehicles
  - **Backpack** (24) - portable valuable
  - **Handbag** (26) - portable valuable
  - **TV** (62) - large home device
  - **Laptop** (63) - home/office device
  - **Cell Phone** (67) - small portable device
- Configurable confidence threshold
- **Special handling for cars**: Separate rules for vehicle theft vs. break-ins

### 2. **Spatio-Temporal Pruning**
- **Temporal Pruning**: Eliminates "ghost" detections (min 5 frames lifetime)
- **Spatial Pruning**: Restricts detection to user-defined ROI polygon
- **Simple Tracking**: Associates detections across frames using nearest neighbor

### 3. **Symbolic Fact Extraction**
Converts raw coordinates into logical facts:
```prolog
exists('person', 1, 100).
exists('laptop', 2, 100).
near(1, 2, 45.0).
moving(2).
stationary(1).
```

### 4. **Logic-Based Reasoning**
Prolog rule engine detects anomalies:
```prolog
theft(PersonID, ObjectID, Frame) :-
    is_person(PersonID),
    is_valuable(ObjectID, _),
    is_nearby(PersonID, ObjectID),
    recently_moved(ObjectID).
```

### 5. **Interactive Visualization**
- **Color-coded bounding boxes**: Green (normal), Red (anomaly)
- **Theft alert banner**: Red overlay with warning message
- **Spotlight feature**: Click any object to zoom 250x250 in top-right corner
- **Real-time metrics**: FPS, frame count, precision, recall, F1-score

### 6. **Comprehensive Evaluation**
- Real-time comparison against ground truth JSON
- Separate metrics for detection and anomaly detection
- IoU-based detection matching (threshold: 0.5)
- Exportable results in JSON format

---

## 📁 File Structure

```
neuro-symbolic-theft-detection/
├── gluecode.py               # Main orchestration & visualization
├── pruning.py                # Spatio-temporal filtering
├── scene_graph.py            # Fact extraction & Prolog reasoning
├── evaluation.py             # Real-time metrics engine
├── surveillance_rules.pl     # Prolog theft detection rules
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── ground_truth_sample.json  # Sample ground truth (optional)
```

---

## 🎯 Configuration

### Define Region of Interest (ROI)

Edit `gluecode.py` main function:

```python
roi_polygon = [
    (100, 100),   # Top-left
    (1180, 100),  # Top-right
    (1180, 620),  # Bottom-right
    (100, 620)    # Bottom-left
]
```

### Adjust Detection Parameters

```python
# In gluecode.py
detector = YOLODetector(confidence=0.5)  # Detection threshold

# In pruning.py
pruner = SpatioTemporalPruner(
    min_lifetime=5,        # Minimum frames to survive
    max_distance=100.0,    # Max pixels for track association
    roi_polygon=roi
)

# In scene_graph.py
scene_graph = SceneGraphGenerator(
    near_threshold=(150, 300)  # Min/max pixels for 'near' relation
)
```

---

## 📈 Ground Truth Format

For evaluation, create a JSON file:

```json
{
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
```

Enable evaluation:

```python
system = TheftDetectionSystem(
    video_source='test_video.mp4',
    ground_truth_path='ground_truth.json'
)
```

---

## 🧪 Testing Individual Modules

### Test Pruning Module
```bash
python pruning.py
```

### Test Scene Graph & Reasoning
```bash
python scene_graph.py
```

### Test Evaluation Engine
```bash
python evaluation.py
```

---

## 🎯 Improving Detection Accuracy

The current system uses a **pre-trained YOLO model** that provides baseline detection. For production deployment with higher accuracy:

### Quick Improvements (No Training Required)
1. **Adjust thresholds** in `config.yaml`:
   - Increase `MIN_TRACK_LIFETIME` to reduce false positives
   - Adjust `NEAR_DISTANCE_MIN/MAX` for your environment
   - Tune `MOTION_THRESHOLD` for sensitivity
2. **Enhance Prolog rules** in `surveillance_rules.pl`
3. **Define precise ROI** for your surveillance area

### Advanced Improvements (Training Required)
1. **Fine-tune YOLO** on your specific environment:
   - Collect 1000+ annotated images from your cameras
   - Train using transfer learning
   - **Expected improvement**: 30-50% better accuracy
2. **Add behavior recognition** model:
   - Train on video sequences of theft vs. normal activity
   - **Expected improvement**: 60-80% overall accuracy

**📚 See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for complete step-by-step instructions** on:
- Data collection and annotation
- YOLO fine-tuning script
- Temporal logic improvements
- Behavior recognition model
- Performance benchmarking

---

## 🐛 Troubleshooting

### Issue: Blue Square Appearing on Screen
**Fixed in v1.1**: Spotlight feature now only renders when object is selected via mouse click.

### Issue: Objects Not Being Tracked

If Prolog integration fails, the system automatically falls back to **mock reasoning** mode (Python-based logic). To enable full Prolog:

1. Install SWI-Prolog system-wide
2. Verify installation: `swipl --version`
3. Set environment variable (if needed):
   ```bash
   # macOS/Linux
   export SWI_HOME_DIR=/usr/local/lib/swipl
   
   # Windows
   set SWI_HOME_DIR=C:\Program Files\swipl
   ```

### YOLO Model Download

If YOLO weights don't auto-download:
```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo11m.pt
```

### Apple Silicon (M1/M2/M3) Optimization

System automatically uses MPS backend. Verify:
```python
import torch
print(torch.backends.mps.is_available())  # Should return True
```

---

## 📊 Performance Metrics

### Expected Performance (MacBook Pro M3):
- **FPS**: 15-25 (MPS), 8-12 (CPU)
- **Detection Latency**: 40-60ms per frame
- **Memory Usage**: ~2GB (with YOLO loaded)

### Optimization Tips:
1. Lower YOLO confidence threshold for fewer false positives
2. Reduce `max_distance` in pruner for stricter tracking
3. Increase `min_lifetime` to filter more aggressively
4. Use smaller ROI polygon to reduce processing area

---

## 🎓 Advanced Usage

### Custom Prolog Rules

Edit `surveillance_rules.pl` to add custom logic:

```prolog
% Detect loitering (person near valuable for 10+ frames)
extended_loitering(PersonID, ObjectID) :-
    is_person(PersonID),
    is_valuable(ObjectID, _),
    is_nearby(PersonID, ObjectID),
    frame_count(PersonID, Count),
    Count > 10.
```

### Export Evaluation Results

```python
# In gluecode.py, after system.start()
if system.evaluator:
    system.evaluator.export_results('results.json')
```

### Multi-Camera Setup

```python
# Create multiple system instances
camera1 = TheftDetectionSystem(video_source='0', roi_polygon=roi1)
camera2 = TheftDetectionSystem(video_source='1', roi_polygon=roi2)

# Run in separate threads
import threading
t1 = threading.Thread(target=camera1.start)
t2 = threading.Thread(target=camera2.start)
t1.start()
t2.start()
```

---

## 🐛 Known Limitations

1. **PySwip Dependency**: Requires SWI-Prolog system installation
2. **Single Object Tracking**: Uses simple nearest-neighbor (consider DeepSORT for production)
3. **2D Spatial Reasoning**: No depth perception (requires stereo cameras)
4. **Real-time Constraints**: Performance depends on hardware

---

## 📚 Research References

1. **YOLO**: Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection"
2. **Neuro-Symbolic AI**: Garcez et al., "Neural-Symbolic Learning and Reasoning"
3. **Shapely**: Gillies et al., "Shapely: Manipulation and analysis of geometric objects"
4. **PySwip**: Prolog integration for Python

---

## 📄 License

MIT License - See individual module headers for details.

---

## 🤝 Contributing

For production deployment considerations:
- Integrate with alerting systems (email, SMS, push notifications)
- Add database logging for audit trails
- Implement multi-object tracking (SORT/DeepSORT)
- Add temporal reasoning over extended time windows
- Integrate with access control systems

---

## 📧 Support

For questions or issues:
1. Check troubleshooting section above
2. Review module-level documentation in source files
3. Run unit tests: `python -m pytest` (if pytest installed)

---

**Built with ❤️ by Kenny!!!**

*Combining the power of neural perception with symbolic reasoning for intelligent surveillance.*
