# 🌐 Theft Detection Web Application

Web interface for the Neuro-Symbolic Home Theft Detection System with video upload, live webcam support, and detailed reporting.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_webapp.txt
```

### 2. Start the Web Server

```bash
python app.py
```

### 3. Open in Browser

Navigate to: **http://localhost:5000**

---

## 📁 Project Structure

```
webapp/
├── app.py                    # Flask web server
├── detection_worker.py       # Detection engine worker
├── gluecode.py              # YOLO detection module
├── pruning.py               # Spatio-temporal filtering
├── scene_graph.py           # Symbolic reasoning
├── surveillance_rules.pl    # Prolog rules
├── templates/
│   └── index.html           # Web interface
├── uploads/                 # Uploaded videos (auto-created)
└── outputs/                 # Detection reports (auto-created)
```

---

## 🎯 Features

### 1. **Dual Input Modes**
- **Webcam**: Live feed from your camera
- **Video Upload**: Process pre-recorded videos (MP4, AVI, MOV, MKV)

### 2. **Real-Time Detection**
- Live video feed with bounding boxes
- Red alerts for theft/pickpocket events
- Confidence percentages displayed

### 3. **Detailed Output**
For each detection, the system shows:
- ⏰ **Timestamp** (MM:SS format)
- 🎞️ **Frame Number**
- 👤 **Person ID**
- 📦 **Stolen Object**
- 📊 **Confidence %**
- 🖼️ **Cropped Image** of the suspect

### 4. **Export & Download**
- JSON report with all detections
- Downloadable via "Download Report" button

---

## 🖥️ How to Use

### Step 1: Select Video Source

**Option A: Webcam**
1. Select "Webcam (Live Feed)" from dropdown
2. Click "▶️ Start Detection"
3. Grant camera permissions when prompted

**Option B: Upload Video**
1. Select "Upload Video File" from dropdown
2. Click "Choose File" and select your video
3. Wait for upload confirmation
4. Click "▶️ Start Detection"

### Step 2: Monitor Detection

The interface shows:
- **Live video feed** with detections highlighted
- **Real-time status**: Frame count, FPS, detection count
- **Detection table** populated as events occur

### Step 3: View Results

Each detection shows:
```
┌─────────────────────────────────────────────────┐
│ #  │ Time  │ Frame │ Type      │ Person │ Conf │
├─────────────────────────────────────────────────┤
│ 1  │ 01:23 │ 2463  │ pickpocket│ Pers 1 │ 78% │
│ 2  │ 02:15 │ 4050  │ theft     │ Pers 2 │ 85% │
└─────────────────────────────────────────────────┘
```

**Click on cropped images to enlarge!**

### Step 4: Download Report

Click "📥 Download Report" to get JSON file:

```json
{
  "total_detections": 2,
  "detections": [
    {
      "id": 1,
      "timestamp": "01:23",
      "frame": 2463,
      "type": "pickpocket",
      "person_id": 1,
      "object_class": "laptop",
      "confidence": 78,
      "detected_at": "14:30:15"
    }
  ],
  "generated_at": "2026-03-31T14:30:45"
}
```

---

## 📊 Understanding the Output

### Timestamp Format
```
MM:SS
├─ Minutes
└─ Seconds

Example: "01:23" = 1 minute 23 seconds into video
```

### Frame Number
```
Exact frame where theft was detected
FPS × Timestamp = Frame Number

Example: 30 FPS × 83 seconds = Frame 2490
```

### Confidence Levels

| Range | Color | Meaning |
|-------|-------|---------|
| **70-100%** | 🔴 Red | High confidence - likely theft |
| **40-69%** | 🟡 Yellow | Medium - investigate |
| **0-39%** | 🟢 Green | Low - possible false positive |

### Detection Types

**Theft**: Person near object that starts moving
**Pickpocket**: Object disappears while person nearby

---

## 🔧 Configuration

### Adjust Detection Sensitivity

Edit `scene_graph.py`:

```python
# Line ~230 - Pickpocket confidence threshold
if confidence > 0.3:  # Lower = more sensitive
    pickpocket_events.append(...)
```

### Change Video Processing Speed

Edit `detection_worker.py`:

```python
# Line ~85 - Frame skip for faster processing
if self.frame_count % 2 == 0:  # Process every 2nd frame
    continue
```

### Modify Upload Size Limit

Edit `app.py`:

```python
# Line 14 - Max video size (500MB default)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
```

---

## 🎨 UI Features

### Status Indicators

**Running** 🟢 - Detection active
**Stopped** ⚫ - Detection inactive

### Live Stats
- **Frame**: Current frame being processed
- **FPS**: Processing speed (frames per second)
- **Detections**: Total theft events found

### Interactive Table
- **Sortable columns** (click headers)
- **Hover to enlarge** cropped images
- **Color-coded** confidence levels

---

## 🐛 Troubleshooting

### Issue: "Failed to open video"

**Solutions:**
- Check video file is not corrupted
- Ensure video codec is supported (H.264 recommended)
- Try converting to MP4: `ffmpeg -i input.avi output.mp4`

### Issue: Webcam not working

**Solutions:**
- Grant browser camera permissions
- Close other apps using webcam
- Try different browser (Chrome recommended)

### Issue: Low FPS / Slow processing

**Solutions:**
- Reduce video resolution
- Enable frame skipping (process every 2nd frame)
- Use smaller YOLO model (yolo11n instead of yolo11m)

### Issue: Upload fails

**Solutions:**
- Check file size < 500MB
- Ensure stable internet connection
- Try uploading from same machine as server

### Issue: No detections showing

**Solutions:**
- Verify objects are in YOLO target classes
- Check ROI settings (should be None for full frame)
- Lower confidence threshold in config
- Ensure Prolog rules file exists

---

## 📈 Performance Tips

### For Faster Processing:
1. Use smaller video resolution (720p vs 1080p)
2. Enable frame skipping (process every 2nd frame)
3. Use YOLO11n (nano) instead of YOLO11m (medium)

### For Better Accuracy:
1. Use higher resolution videos
2. Process every frame (no skipping)
3. Use YOLO11m or YOLO11l (large)
4. Fine-tune on your specific environment

---

## 🔒 Security Notes

**For Production Deployment:**

1. **Add Authentication**
```python
from flask_httpauth import HTTPBasicAuth
auth = HTTPBasicAuth()

@auth.verify_password
def verify_password(username, password):
    # Add your auth logic
    pass
```

2. **Use HTTPS**
```bash
flask run --cert=cert.pem --key=key.pem
```

3. **Limit File Types**
```python
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov'}
```

4. **Add Rate Limiting**
```python
from flask_limiter import Limiter
limiter = Limiter(app, key_func=get_remote_address)
```

---

## 📡 API Endpoints

For integration with other systems:

### Start Detection
```bash
curl -X POST http://localhost:5000/start_detection \
  -H "Content-Type: application/json" \
  -d '{"source_type": "webcam", "video_path": "0"}'
```

### Stop Detection
```bash
curl -X POST http://localhost:5000/stop_detection
```

### Get Status
```bash
curl http://localhost:5000/get_status
```

### Get Detections
```bash
curl http://localhost:5000/get_detections
```

---

## 🚀 Advanced Usage

### Remote Access

Allow access from other devices on network:

```python
# In app.py, change:
app.run(host='0.0.0.0', port=5000)
```

Then access from: `http://<your-ip>:5000`

### Multiple Cameras

Run multiple instances on different ports:

```bash
# Terminal 1
python app.py  # Port 5000

# Terminal 2 (edit app.py to use port 5001)
python app.py  # Port 5001
```

### Docker Deployment

```dockerfile
FROM python:3.9
WORKDIR /app
COPY . .
RUN pip install -r requirements_webapp.txt
CMD ["python", "app.py"]
```

---

## 📋 System Requirements

**Minimum:**
- Python 3.8+
- 4GB RAM
- 2GB disk space
- Webcam (for live feed)

**Recommended:**
- Python 3.9+
- 8GB RAM
- GPU (NVIDIA with CUDA support)
- 5GB disk space

---

## 🆘 Support

**Common Questions:**

**Q: Can I process multiple videos simultaneously?**
A: Not in current version. Stop current detection before starting new one.

**Q: Where are uploaded videos stored?**
A: In `uploads/` folder (can be deleted after processing).

**Q: Can I export cropped images separately?**
A: Yes, they're base64 encoded in JSON report. Decode to get images.

**Q: Does it work on mobile browsers?**
A: Yes, but performance may vary. Desktop browsers recommended.

**Q: Can I use IP cameras?**
A: Yes, use RTSP URL as video_path: `rtsp://camera-ip:554/stream`

---

## 📝 Changelog

**v1.0** - Initial web interface release
- Webcam and video upload support
- Real-time detection display
- Timestamp and frame extraction
- Cropped image capture
- JSON report export

---

## 🎯 Next Steps

Try it out:
1. Start server: `python app.py`
2. Open browser: `http://localhost:5000`
3. Upload test video or use webcam
4. Click Start Detection
5. Watch results populate!

**Happy detecting!** 🛡️
