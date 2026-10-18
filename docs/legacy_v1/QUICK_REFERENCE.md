# Quick Reference Guide
# Neuro-Symbolic Home Theft Detection System

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
brew install swi-prolog  # macOS (optional, for full Prolog support)
```

### Step 2: Test Setup
```bash
python setup_check.py
```

### Step 3: Run Demo or Live System
```bash
# Option A: Run synthetic demo (no camera needed)
python demo.py

# Option B: Run with webcam
python gluecode.py
```

---

## 📁 File Overview

| File | Purpose |
|------|---------|
| `gluecode.py` | Main orchestration, YOLO detection, visualization |
| `pruning.py` | Spatio-temporal filtering (ghost removal + ROI) |
| `scene_graph.py` | Fact extraction + Prolog reasoning |
| `evaluation.py` | Real-time metrics (Precision/Recall/F1) |
| `surveillance_rules.pl` | Prolog theft detection rules |
| `demo.py` | Synthetic data demo (no camera required) |
| `setup_check.py` | Verify installation |
| `config.yaml` | System parameters |

---

## ⚙️ Key Parameters to Tune

### In config.yaml:
```yaml
DETECTION_CONFIDENCE: 0.5      # ↑ = fewer detections
MIN_TRACK_LIFETIME: 5          # ↑ = stricter filtering
NEAR_DISTANCE_MIN: 150         # ↑ = require closer proximity
NEAR_DISTANCE_MAX: 300         # ↑ = allow farther proximity
```

### In gluecode.py (main function):
```python
roi_polygon = [(100,100), (1180,100), (1180,620), (100,620)]  # Define surveillance area
video_source = '0'  # '0' = webcam, 'video.mp4' = file
```

---

## 🎮 Runtime Controls

| Key | Action |
|-----|--------|
| **Mouse Click** | Select object for spotlight zoom |
| **Q** | Quit application |
| **R** | Reset system state |
| **SPACE** | Pause/Resume (in demo) |

---

## 📊 Understanding the Output

### Color Coding:
- **Green boxes** = Normal tracked objects
- **Red boxes** = Anomaly detected (theft alert)
- **Yellow polygon** = Region of Interest (ROI)
- **Cyan box** = Spotlight zoom window

### On-Screen Metrics:
- **FPS**: Processing speed
- **Frame**: Current frame number
- **Precision/Recall/F1**: Real-time accuracy (if ground truth provided)

---

## 🔧 Troubleshooting

### "PySwip not found"
- System falls back to Python-based reasoning (still works!)
- For full Prolog: Install SWI-Prolog system-wide

### "YOLO model not found"
- Will auto-download on first run
- Or manually: `wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo11m.pt`

### Poor Performance
1. Lower `DETECTION_CONFIDENCE` in config.yaml
2. Increase `FRAME_SKIP` (process every Nth frame)
3. Use smaller video resolution
4. Reduce ROI polygon size

### False Positives
1. Increase `MIN_TRACK_LIFETIME` (require longer observation)
2. Decrease `NEAR_DISTANCE_MAX` (require closer proximity)
3. Adjust Prolog rules in `surveillance_rules.pl`

---

## 📈 Evaluation Mode

### Create Ground Truth:
```json
{
  "frame_10": {
    "detections": [{"class_name": "person", "bbox": [x1,y1,x2,y2], "track_id": 1}],
    "anomalies": []
  },
  "frame_50": {
    "detections": [...],
    "anomalies": [{"type": "theft", "person_id": 1, "object_id": 2}]
  }
}
```

### Enable Evaluation:
```python
system = TheftDetectionSystem(
    video_source='test_video.mp4',
    ground_truth_path='ground_truth.json'  # Add this line
)
```

---

## 🎯 System Pipeline Flow

```
Video Frame
    ↓
YOLO Detection (5 classes: person, backpack, handbag, laptop, tv)
    ↓
Spatial Filtering (ROI polygon check)
    ↓
Temporal Filtering (min 5 frames lifetime)
    ↓
Fact Extraction (exists, near, moving/stationary)
    ↓
Prolog Reasoning (theft detection rules)
    ↓
Visualization (red boxes + alert banner)
    ↓
Evaluation (compare to ground truth)
```

---

## 🧪 Testing Individual Components

```bash
# Test spatial-temporal pruning
python pruning.py

# Test scene graph + reasoning
python scene_graph.py

# Test evaluation engine
python evaluation.py

# Run full demo
python demo.py
```

---

## 🔬 Custom Prolog Rules

Edit `surveillance_rules.pl` to add custom logic:

```prolog
% Example: Detect if person loiters near multiple valuables
suspicious_behavior(PersonID, Frame) :-
    is_person(PersonID),
    is_valuable(Obj1, _),
    is_valuable(Obj2, _),
    Obj1 \= Obj2,
    is_nearby(PersonID, Obj1),
    is_nearby(PersonID, Obj2),
    exists('person', PersonID, Frame).
```

---

## 📞 Support Checklist

Before asking for help:
1. ✓ Run `python setup_check.py`
2. ✓ Try the demo: `python demo.py`
3. ✓ Check config.yaml parameters
4. ✓ Review error messages in console
5. ✓ Test with sample video/webcam

---

## 🎓 Architecture Highlights

- **Modular Design**: Each component can be tested independently
- **Cross-Platform**: Works on macOS (MPS), Windows/Linux (CUDA/CPU)
- **Fallback Modes**: Prolog optional, uses Python reasoning if unavailable
- **Real-Time**: Optimized for live video processing
- **Explainable**: Symbolic rules make decisions transparent

---

## 📚 Additional Resources

- YOLO Documentation: https://docs.ultralytics.com/
- PySwip Guide: https://github.com/yuce/pyswip
- Shapely Docs: https://shapely.readthedocs.io/
- Prolog Tutorial: https://www.swi-prolog.org/pldoc/man?section=quickstart

---

**Built by Senior AI Architect Team**
*Combining neural perception with symbolic reasoning for intelligent surveillance*
