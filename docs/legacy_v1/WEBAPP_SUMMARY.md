# 🌐 Web Application Setup - Complete Guide

## ✅ What I Built for You

A **complete web application** that runs your theft detection system through a browser interface!

---

## 📦 Files You Received

### Core Web App Files:
1. **app.py** (2.5KB) - Flask web server
2. **detection_worker.py** (8.6KB) - Detection engine bridge
3. **templates/index.html** (15KB) - Web interface
4. **requirements_webapp.txt** - Python packages needed

### Startup Scripts:
5. **start_webapp.sh** - Linux/Mac launcher
6. **start_webapp.bat** - Windows launcher

### Documentation:
7. **WEBAPP_README.md** (9KB) - Complete feature guide
8. **INSTALLATION.md** (5.6KB) - Quick setup instructions

### Required Core Files (Already have):
- gluecode.py
- pruning.py
- scene_graph.py
- surveillance_rules.pl

---

## 🚀 Quick Start (3 Steps)

### Step 1: Organize Files

Put these files in ONE folder:
```
my-webapp-folder/
├── app.py                    ← Web app files
├── detection_worker.py       ← Web app files
├── gluecode.py              ← Detection files
├── pruning.py               ← Detection files
├── scene_graph.py           ← Detection files
├── surveillance_rules.pl    ← Detection files
└── templates/               ← Web app folder
    └── index.html           ← Inside templates!
```

### Step 2: Install

```bash
pip install Flask opencv-python ultralytics torch
```

### Step 3: Run

**Linux/Mac:**
```bash
chmod +x start_webapp.sh
./start_webapp.sh
```

**Windows:**
```bash
start_webapp.bat
```

**Or manually:**
```bash
python app.py
```

### Step 4: Open Browser

Go to: **http://localhost:5000**

---

## 🎨 What the Interface Looks Like

```
┌─────────────────────────────────────────────────────┐
│ 🛡️ Neuro-Symbolic Theft Detection System          │
│    Real-time AI-powered surveillance               │
├─────────────────────────────────────────────────────┤
│                                                     │
│  VIDEO SOURCE          │  SYSTEM STATUS             │
│  ─────────────────────────────────────────────────  │
│  📹 Select Source:    │  Status: Running 🟢        │
│  [Webcam ▼]           │  Frame: 1245               │
│                       │  FPS: 18.5                 │
│  ▶️ Start  ⏹️ Stop   │  Detections: 3             │
│  📥 Download Report   │                            │
│                       │  [Live Video Feed]         │
│                       │                            │
├─────────────────────────────────────────────────────┤
│  🚨 THEFT DETECTIONS                                │
│  ─────────────────────────────────────────────────  │
│  # │Time │Frame│Type      │Person│Object│Conf│Img │
│  1 │01:23│2463 │pickpocket│Pers 1│laptop│78% │[📷]│
│  2 │02:15│4050 │theft     │Pers 2│phone │85% │[📷]│
│  3 │03:42│6660 │pickpocket│Pers 1│wallet│92% │[📷]│
└─────────────────────────────────────────────────────┘
```

---

## 🎯 Key Features

### 1. **Dual Video Sources**

**Webcam Mode:**
- Live feed from your camera
- Real-time detection
- Immediate alerts

**Upload Mode:**
- Process pre-recorded videos
- MP4, AVI, MOV, MKV supported
- Up to 500MB file size

### 2. **Real-Time Display**

- Live video feed with bounding boxes
- Green boxes = normal tracking
- Red boxes = theft/pickpocket detected
- Confidence % shown next to suspects

### 3. **Detailed Detection Output**

For each theft event:
```
⏰ Time: 01:23 (minutes:seconds)
🎞️ Frame: 2463
👤 Person: ID 1
📦 Object: laptop
📊 Confidence: 78%
🖼️ Image: Cropped suspect photo
```

### 4. **Interactive Features**

- **Click cropped images** to enlarge
- **Color-coded confidence**:
  - 🔴 Red (70-100%) = High confidence
  - 🟡 Yellow (40-69%) = Medium
  - 🟢 Green (0-39%) = Low
- **Live status updates** every second
- **Download JSON report** with all data

---

## 💻 How It Works

### Architecture:

```
Browser (localhost:5000)
    ↓
Flask Web Server (app.py)
    ↓
Detection Worker (detection_worker.py)
    ↓
Detection System (gluecode.py + scene_graph.py)
    ↓
Results sent back to browser
```

### Data Flow:

```
1. User uploads video OR selects webcam
2. Flask receives request
3. Detection worker starts processing
4. Each frame:
   - YOLO detects objects
   - Pruning filters noise
   - Scene graph analyzes
   - Prolog reasons about theft
5. Detections sent to browser
6. Table updates in real-time
7. Cropped images captured
8. Timestamps calculated
```

---

## 📊 Output Format

### JSON Report Structure:

```json
{
  "total_detections": 3,
  "detections": [
    {
      "id": 1,
      "timestamp": "01:23",
      "frame": 2463,
      "type": "pickpocket",
      "person_id": 1,
      "object_class": "laptop",
      "confidence": 78,
      "crop_image": "base64_encoded_image_data",
      "detected_at": "14:30:15"
    }
  ],
  "generated_at": "2026-04-02T14:30:45"
}
```

### Timestamp Calculation:

```python
# Frame 2463 at 30 FPS video:
timestamp_seconds = 2463 / 30 = 82.1 seconds
minutes = 82 // 60 = 1
seconds = 82 % 60 = 22
result = "01:22"
```

---

## 🎮 Usage Examples

### Example 1: Process Uploaded Video

1. Open http://localhost:5000
2. Select "Upload Video File"
3. Choose "store_footage.mp4"
4. Wait for upload (shows progress)
5. Click "▶️ Start Detection"
6. Watch detections populate
7. Click "📥 Download Report"

**Result:**
- Video processed frame-by-frame
- All thefts logged with timestamps
- Cropped images of suspects
- JSON report downloaded

### Example 2: Live Webcam Monitoring

1. Select "Webcam (Live Feed)"
2. Click "▶️ Start Detection"
3. Grant camera permission
4. System monitors in real-time
5. Alerts appear instantly
6. Click "⏹️ Stop" when done

**Result:**
- Live monitoring active
- Immediate theft detection
- Real-time alerts
- Continuous logging

---

## 🔧 Customization

### Change Port:

```python
# In app.py, line ~38
app.run(port=8080)  # Use port 8080 instead of 5000
```

### Adjust Upload Limit:

```python
# In app.py, line ~14
app.config['MAX_CONTENT_LENGTH'] = 1000 * 1024 * 1024  # 1GB
```

### Modify Detection Threshold:

```python
# In scene_graph.py, line ~230
if confidence > 0.2:  # Lower = more sensitive
    pickpocket_events.append(...)
```

### Change UI Colors:

Edit `templates/index.html`:
```css
.header {
    background: linear-gradient(135deg, #FF6B6B 0%, #4ECDC4 100%);
}
```

---

## 🐛 Common Issues & Solutions

### Issue: "Cannot find module 'flask'"

**Solution:**
```bash
pip install Flask
```

### Issue: "Port 5000 already in use"

**Solution:**
```bash
# Change port in app.py
app.run(port=5001)
```

### Issue: "Video feed not showing"

**Solution:**
- Refresh browser page
- Check terminal for errors
- Ensure detection is started
- Try different browser

### Issue: "Upload fails"

**Solution:**
- Check file size < 500MB
- Verify file format (MP4 recommended)
- Ensure stable connection
- Check disk space

### Issue: "No detections appearing"

**Solution:**
- Verify video has people and objects
- Check confidence threshold
- Ensure surveillance_rules.pl exists
- Review terminal logs

---

## 📱 Access from Other Devices

### Same Network Access:

1. Find your computer's IP:
```bash
# Linux/Mac
ifconfig | grep "inet "

# Windows
ipconfig
```

2. Edit app.py:
```python
app.run(host='0.0.0.0', port=5000)
```

3. Access from phone/tablet:
```
http://192.168.1.100:5000
(Replace with your IP)
```

---

## 🔒 Security Considerations

**⚠️ Important for Production:**

1. **Add authentication** (username/password)
2. **Use HTTPS** (SSL certificates)
3. **Limit file uploads** (whitelist formats)
4. **Add rate limiting** (prevent abuse)
5. **Sanitize inputs** (prevent injection)

**For local/testing use:** Current setup is fine!

---

## 📈 Performance Tips

### For Faster Processing:
- Use smaller video resolution
- Process every 2nd frame
- Use YOLO11n (nano) model
- Reduce upload size limit

### For Better Accuracy:
- Use higher resolution videos
- Process every frame
- Use YOLO11m (medium) model
- Fine-tune confidence thresholds

---

## 🎯 What Each File Does

**app.py**
- Flask web server
- Handles HTTP requests
- Routes (/, /upload, /start, etc.)
- Serves HTML interface

**detection_worker.py**
- Runs detection in background thread
- Processes video frames
- Captures cropped images
- Calculates timestamps
- Generates reports

**templates/index.html**
- Web user interface
- Video source selection
- Live video feed display
- Detection results table
- Control buttons

**gluecode.py**
- YOLO object detection
- Bounding box drawing
- Alert rendering

**scene_graph.py**
- Symbolic reasoning
- Pickpocket detection
- Confidence calculation

**surveillance_rules.pl**
- Prolog logic rules
- Theft definitions
- Reasoning predicates

---

## 📋 Checklist Before First Run

- [ ] All files in same folder
- [ ] templates/ folder exists
- [ ] index.html inside templates/
- [ ] Flask installed (`pip install Flask`)
- [ ] OpenCV installed (`pip install opencv-python`)
- [ ] Ultralytics installed (`pip install ultralytics`)
- [ ] surveillance_rules.pl present
- [ ] Port 5000 available

**All checked?** → Run `python app.py` → Open browser!

---

## 🎓 Summary

**What you got:** Complete web app for theft detection
**How to use:** `python app.py` → http://localhost:5000
**Features:** Webcam + upload, timestamps, cropped images, reports
**Output:** Real-time table + downloadable JSON

**Ready to deploy!** 🚀

See **WEBAPP_README.md** for complete feature documentation.
See **INSTALLATION.md** for detailed setup steps.

**Questions?** Check the troubleshooting sections in the docs!

---

**Built for you!** Enjoy your web-based theft detection system! 🛡️
