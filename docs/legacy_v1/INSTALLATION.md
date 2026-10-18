# 🚀 Quick Installation Guide - Web Application

## 📦 What You Need

All these files in the same folder:
```
your-project-folder/
├── app.py
├── detection_worker.py
├── gluecode.py
├── pruning.py
├── scene_graph.py
├── surveillance_rules.pl
├── templates/
│   └── index.html
├── requirements_webapp.txt
└── start_webapp.sh (or start_webapp.bat for Windows)
```

---

## ⚡ Installation (5 minutes)

### Step 1: Install Python Packages

**Option A: All packages**
```bash
pip install -r requirements_webapp.txt
```

**Option B: Minimal (if issues)**
```bash
pip install Flask==2.3.3
pip install opencv-python
pip install ultralytics
```

### Step 2: Make Startup Script Executable (Linux/Mac)

```bash
chmod +x start_webapp.sh
```

### Step 3: Start the Server

**Linux/Mac:**
```bash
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

## ✅ Verification Checklist

After starting, check:

1. ✓ Terminal shows: `Running on http://127.0.0.1:5000`
2. ✓ Browser loads the blue/purple interface
3. ✓ You see "Theft Detection System" header
4. ✓ Dropdown shows "Webcam" and "Upload Video"

If all ✓ → **You're ready!**

---

## 🎮 First Test Run

### Test 1: Webcam (Quick)

1. Select "Webcam (Live Feed)"
2. Click "▶️ Start Detection"
3. Allow camera access
4. Video feed appears
5. Wave your hand - see green boxes

### Test 2: Video Upload

1. Select "Upload Video File"
2. Click "Choose File"
3. Select a video (MP4, AVI, MOV)
4. Wait for "✓ Uploaded"
5. Click "▶️ Start Detection"
6. Watch video process

---

## 🐛 Common Issues & Fixes

### Issue 1: "ModuleNotFoundError: No module named 'flask'"

**Fix:**
```bash
pip install Flask
```

### Issue 2: "Address already in use"

**Fix:**
```bash
# Kill existing server
# Linux/Mac:
lsof -ti:5000 | xargs kill -9

# Windows:
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Or change port in app.py:
app.run(port=5001)  # Use port 5001 instead
```

### Issue 3: "No module named 'ultralytics'"

**Fix:**
```bash
pip install ultralytics
```

### Issue 4: Webcam not working

**Fix:**
- Close Zoom/Skype/other camera apps
- Try different browser (Chrome recommended)
- Check camera permissions in browser settings

### Issue 5: "Template not found"

**Fix:**
```bash
# Ensure templates folder exists
mkdir templates
# Copy index.html to templates/
```

---

## 🔥 Quick Troubleshooting Commands

```bash
# Check Python version (need 3.8+)
python --version

# Check if Flask installed
python -c "import flask; print(flask.__version__)"

# Check if all modules available
python -c "import cv2, torch; print('OK')"

# Test server without browser
curl http://localhost:5000

# View server logs
# Just watch the terminal where you ran app.py
```

---

## 📁 File Organization

### Required Files (Must have):
- ✅ `app.py` - Web server
- ✅ `detection_worker.py` - Detection engine
- ✅ `gluecode.py` - YOLO detector
- ✅ `pruning.py` - Filtering
- ✅ `scene_graph.py` - Reasoning
- ✅ `surveillance_rules.pl` - Logic rules
- ✅ `templates/index.html` - Web interface

### Auto-Created (Don't need to create):
- 📁 `uploads/` - Stores uploaded videos
- 📁 `outputs/` - Stores reports
- 📁 `static/` - Static files (optional)

---

## 🎯 Next Steps After Installation

1. **Test with sample video**
   - Download test video online
   - Upload and process
   - Verify detections appear

2. **Customize detection**
   - Edit `scene_graph.py` for sensitivity
   - Modify confidence thresholds
   - Adjust ROI if needed

3. **Production setup**
   - Enable HTTPS
   - Add authentication
   - Configure firewall

---

## 💡 Tips & Tricks

### Speed Up Processing
```python
# In detection_worker.py, add frame skip
if self.frame_count % 2 == 0:  # Process every 2nd frame
    continue
```

### Better Video Quality
```python
# In app.py, increase upload limit
app.config['MAX_CONTENT_LENGTH'] = 1000 * 1024 * 1024  # 1GB
```

### Debug Mode
```python
# In app.py
app.run(debug=True)  # Shows detailed errors
```

### Access from Phone/Tablet
```python
# In app.py
app.run(host='0.0.0.0', port=5000)
# Then go to: http://<your-computer-ip>:5000
```

---

## 📞 Getting Help

**If stuck:**
1. Check terminal for error messages
2. Verify all files are in correct folders
3. Ensure Python 3.8+ is installed
4. Try manual installation: `pip install <package>`
5. Check WEBAPP_README.md for detailed docs

**Working?**
- Browser shows interface ✓
- Can upload videos ✓
- Start/Stop buttons work ✓
- Video feed displays ✓

**You're all set!** 🎉

---

## 🚀 Full Installation Example

Complete step-by-step for absolute beginners:

```bash
# 1. Create project folder
mkdir theft-detection-webapp
cd theft-detection-webapp

# 2. Copy all files here (app.py, detection_worker.py, etc.)

# 3. Install packages
pip install Flask opencv-python ultralytics torch

# 4. Create templates folder
mkdir templates

# 5. Copy index.html to templates/
# (Make sure index.html is inside templates/)

# 6. Start server
python app.py

# 7. Open browser
# Go to: http://localhost:5000
```

**Done!** 🎊

---

## ⚠️ Important Notes

1. **Keep all Python files in same folder**
2. **index.html must be in templates/ subfolder**
3. **Run `python app.py` from project folder**
4. **Don't move files after installation**
5. **First run downloads YOLO model (~50MB)**

---

## 🎓 Summary

**Install:** `pip install Flask opencv-python ultralytics`
**Run:** `python app.py`
**Access:** `http://localhost:5000`

**That's it!** Simple as 1-2-3! 🚀
