#!/usr/bin/env python3
from flask import Flask, render_template, request, jsonify, send_file, Response
from werkzeug.utils import secure_filename
import os
import threading
import time
import json
from datetime import datetime
from pathlib import Path
import cv2
import base64
from detection_worker import DetectionWorker

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

worker = DetectionWorker()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_detection', methods=['POST'])
def start_detection():
    data = request.json
    source_type = data.get('source_type')
    video_path = data.get('video_path', 'webcam')

    if source_type == 'upload' and not video_path:
        return jsonify({'status': 'error', 'message': 'No video uploaded'})
    
    worker.start(video_path)
    return jsonify({'status': 'success', 'message': 'Detection started'})

@app.route('/stop_detection', methods=['POST'])
def stop_detection():
    worker.stop()
    return jsonify({'status': 'success', 'message': 'Detection stopped'})

@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'status': 'error', 'message': 'No video file'})
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No selected file'})
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    return jsonify({'status': 'success', 'filepath': filepath})

@app.route('/get_status')
def get_status():
    return jsonify(worker.get_status())

@app.route('/get_detections')
def get_detections():
    return jsonify(worker.get_detections())

@app.route('/video_feed')
def video_feed():
    return Response(worker.get_frame_stream(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/download_report')
def download_report():
    report_path = worker.generate_report()
    if report_path and os.path.exists(report_path):
        return send_file(report_path, as_attachment=True)
    return jsonify({'status': 'error', 'message': 'No report available'})

if __name__ == '__main__':
    # Port 5000 is taken by AirPlay Receiver on recent macOS, so the default is 8080.
    # Override with:  PORT=5001 python app.py
    port = int(os.environ.get('PORT', 8080))
    # debug=False and 127.0.0.1 by default: the Werkzeug debugger allows remote code
    # execution if exposed. Set HOST=0.0.0.0 to reach the app from other devices.
    host = os.environ.get('HOST', '127.0.0.1')
    print(f"Open http://localhost:{port}")
    app.run(debug=False, host=host, port=port, threaded=True)
