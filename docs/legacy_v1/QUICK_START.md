# 🚀 Quick Start Guide - v1.4

## ✅ What's Been Fixed

### Issue 1: False Person Detections ✓
- Mailboxes, poles, and stationary objects no longer detected as people
- Person confidence threshold: 50%
- Aspect ratio validation: 1.5 to 3.5
- Minimum height: 80 pixels
- Movement validation: filters completely stationary objects

### Issue 2: Car Movement Detection ✓
- Car theft detected when person drives away
- Tracks initial position of valuable objects
- Alerts when object moves 30+ pixels (~1 meter) from origin
- New detection type: "theft_movement"

### Issue 3: Confidence Removed ✓
- No confidence percentages anywhere
- Clean UI and alerts
- Simplified JSON output

---

## 📁 Files Updated

**Core System:**
- ✅ `gluecode.py` - Higher person confidence threshold
- ✅ `pruning.py` - Person validation and movement tracking
- ✅ `scene_graph.py` - Initial position tracking, movement detection
- ✅ `surveillance_rules.pl` - Movement from origin rules

**Web Application:**
- ✅ `detection_worker.py` - Confidence removed
- ✅ `templates/index.html` - UI without confidence column

**New Files:**
- ✅ `config.py` - Configuration for different scenarios
- ✅ `test_fixes.py` - Test script to verify fixes
- ✅ `FINAL_IMPROVEMENTS_V14.md` - Complete documentation

---

## 🎬 How to Use

### Option 1: Command Line (OpenCV UI)

```bash
python gluecode.py
```

**Controls:**
- Mouse click: Spotlight zoom (250×250 crop)
- ESC: Exit
- Space: Pause/Resume

### Option 2: Web Interface

```bash
python app.py
```

Then open: http://localhost:5000

**Features:**
- Live video feed
- Real-time detection table
- Download JSON reports
- Upload video files

---

## ⚙️ Configure for Your Use Case

### Step 1: Edit `config.py`

```python
# Choose your scenario:
ACTIVE_CONFIG = PARKING_LOT      # Car theft detection
ACTIVE_CONFIG = RETAIL_STORE     # Laptop/phone theft
ACTIVE_CONFIG = WAREHOUSE        # Large item theft
ACTIVE_CONFIG = HOME             # General home surveillance
```

### Step 2: Available Scenarios

**PARKING_LOT:**
- Movement threshold: 25px (very sensitive)
- Best for: Car theft detection
- Alerts on any vehicle movement

**RETAIL_STORE:**
- Movement threshold: 40px (normal)
- Best for: Laptop, phone, item theft
- Balanced sensitivity

**WAREHOUSE:**
- Movement threshold: 60px (less sensitive)
- Best for: Large equipment theft
- Filters small movements

**HOME:**
- Movement threshold: 50px
- Best for: General surveillance
- TV, laptop, phone theft

---

## 🧪 Test the System

### Run Test Suite:

```bash
python test_fixes.py
```

This tests:
1. ✅ Person validation (mailbox filtering)
2. ✅ Movement tracking (car theft)
3. ✅ Confidence removal

**Expected output:**
```
✅ Person Validation    PASS
✅ Movement Tracking    PASS
✅ Confidence Removal   PASS

Total: 3/3 passed
```

---

## 📊 Detection Types

| Type | Description | Example |
|------|-------------|---------|
| **theft** | Person near moving object | Person picks up laptop |
| **theft_movement** | Object moves from origin | Car drives away (NEW!) |
| **theft_disappearance** | Object vanishes | Item put in bag |
| **theft_teleport** | Suspicious position jump | Rapid movement |

---

## 🎯 Testing with Your Video

### With Your Uploaded Video:

```python
# In gluecode.py, find main() function and change:
video_source = 'Theftlaptop.mp4'

# Then run:
python gluecode.py
```

### Expected Behavior:

**Car Parked (Frames 1-50):**
- Car detected
- Initial position recorded
- No alerts

**Person Approaches (Frame 60):**
- Person detected
- Proximity tracked
- No alerts yet

**Person Enters Car (Frame 70):**
- Person near car
- Still monitoring

**Car Moves (Frame 80+):**
- **ALERT: "theft_movement - Car moved from original position"**
- Red bounding box
- Alert banner displayed

---

## 🔧 Troubleshooting

### Too Many False Person Detections?

```python
# In gluecode.py, line ~106:
if class_name == 'person' and confidence < 0.60:  # Increase to 0.60
    continue
```

### Car Theft Not Detected?

Check these:
1. Car was stationary for 5+ frames (initial position recorded)
2. Car moved >30 pixels from origin
3. Look for terminal output: `[SCENE_GRAPH] Movement detection threshold: 30px`

### Missing Real Detections?

```python
# In gluecode.py, line ~106:
if class_name == 'person' and confidence < 0.40:  # Lower to 0.40
    continue

# In config.py:
movement_threshold: 20  # Lower to 20px
```

---

## 📝 Key Parameters

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `person_confidence` | 0.50 | Filter false person detections |
| `movement_threshold` | 30px | Distance to trigger movement alert |
| `aspect_ratio` | 1.5-3.5 | Valid person shape |
| `min_height` | 80px | Minimum person height |

---

## 💡 Tips

1. **For parking lots:** Use `movement_threshold = 25` for maximum sensitivity
2. **For stores:** Use `movement_threshold = 40` for balanced detection
3. **Reduce false positives:** Increase `person_confidence` to 0.55-0.60
4. **Catch all people:** Lower `person_confidence` to 0.40-0.45

---

## 📞 Need Help?

**System not detecting car theft?**
- Verify car is stationary first (5+ frames)
- Check movement threshold in config.py
- Look for "moved_from_origin" in terminal output

**Too many mailbox detections?**
- Increase person confidence to 0.55-0.60
- Check aspect ratio validation is enabled

**Missing real detections?**
- Lower person confidence to 0.40
- Lower movement threshold to 20px
- Check stationary_filter_frames setting

---

## ✅ Checklist

Before running:
- [ ] Updated all .py files
- [ ] Updated surveillance_rules.pl
- [ ] Updated templates/index.html
- [ ] Configured config.py for your use case
- [ ] Ran test_fixes.py (all tests pass)

Ready to run:
- [ ] `python test_fixes.py` (verify system)
- [ ] `python gluecode.py` (command line)
- [ ] `python app.py` (web interface)

---

**Everything is ready! Your system now detects car theft, filters false positives, and shows clean alerts.** 🎉

Questions? Check FINAL_IMPROVEMENTS_V14.md for detailed documentation.
