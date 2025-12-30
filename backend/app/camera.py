from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Dict, List

import httpx
from fastapi import APIRouter
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse

logger = logging.getLogger(__name__)

VIDEO_SERVER_URL = "http://ec2-tailscale-bridge:8082/stream"

DRONE_RANGE_START = 15
DRONE_RANGE_END = 99

STREAM_ALIVE_THRESHOLD = 10.0

router = APIRouter()

camera_streams: Dict[str, "CameraStream"] = {}

MAX_CONCURRENT_STREAMS = 12
IDLE_STREAM_TIMEOUT = 60.0
STUCK_STREAM_TIMEOUT = 30.0
_cleanup_thread_started = False

_active_mjpeg_count = 0

try:
    import cv2
    import numpy as np
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    cv2 = None
    np = None


class CameraStream:
    
    def __init__(self, drone_id: str):
        self.drone_id = drone_id
        self.url = f"{VIDEO_SERVER_URL}/{drone_id}?timeout=5000000"
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.last_frame_time = 0
        self.last_access_time = time.time()
        self.error = None
        self.reconnects = 0
        self.thread = None
        
    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
            
    def _capture_loop(self):
        if not OPENCV_AVAILABLE:
            self.error = "OpenCV not available"
            return
            
        reconnect_delay = 1.0
        
        while self.running:
            try:
                if self.last_frame_time and (time.time() - self.last_frame_time) > STALE_RECONNECT_SECS:
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    self.reconnects += 1
                    self.error = "Stale stream - reconnecting"
                    logger.warning(f"Camera {self.drone_id}: stale ({time.time() - self.last_frame_time:.1f}s), reconnect #{self.reconnects}")
                    self.last_frame_time = 0
                    self.frame = None
                    time.sleep(0.2)
                    continue

                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    
                    if not self.cap.isOpened():
                        self.error = "Failed to connect"
                        time.sleep(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 1.5, 10.0)
                        continue
                    else:
                        self.error = None
                        reconnect_delay = 1.0
                        logger.info(f"Camera {self.drone_id}: connected")
                
                try:
                    ret, frame = self.cap.read()
                except Exception:
                    ret, frame = False, None
                
                if ret and frame is not None:
                    with self.lock:
                        self.frame = frame
                        self.last_frame_time = time.time()
                        self.error = None
                else:
                    if self.cap:
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                        self.cap = None
                    self.reconnects += 1
                    self.frame = None
                    self.error = "Stream disconnected"
                    logger.warning(f"Camera {self.drone_id}: frame read failed, reconnect #{self.reconnects}")
                    time.sleep(0.5)
                    
            except Exception as e:
                self.error = str(e)
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.reconnects += 1
                logger.error(f"Camera {self.drone_id}: exception {e}, reconnect #{self.reconnects}")
                time.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 1.5, 10.0)
    
    def get_frame(self):
        with self.lock:
            if self.frame is not None:
                self.last_access_time = time.time()
                return self.frame.copy()
            return None


STUCK_STREAM_TIMEOUT = 30.0


def cleanup_idle_streams():
    global _cleanup_thread_started
    while True:
        time.sleep(15)
        now = time.time()
        to_remove = []
        
        for drone_id, stream in list(camera_streams.items()):
            idle_time = now - stream.last_access_time
            
            if stream.last_frame_time > 0:
                frame_age = now - stream.last_frame_time
                if frame_age > STUCK_STREAM_TIMEOUT and stream.running:
                    logger.warning(f"Camera {drone_id}: STUCK for {frame_age:.0f}s, force-killing capture")
                    if stream.cap:
                        try:
                            stream.cap.release()
                        except Exception:
                            pass
                        stream.cap = None
                    stream.reconnects += 1
            
            if idle_time > IDLE_STREAM_TIMEOUT:
                logger.info(f"Camera {drone_id}: idle for {idle_time:.0f}s, stopping stream")
                stream.stop()
                to_remove.append(drone_id)
        
        for drone_id in to_remove:
            del camera_streams[drone_id]
        if to_remove:
            logger.info(f"Cleaned up {len(to_remove)} idle streams, {len(camera_streams)} active")


def _start_cleanup_thread():
    global _cleanup_thread_started
    if not _cleanup_thread_started:
        _cleanup_thread_started = True
        t = threading.Thread(target=cleanup_idle_streams, daemon=True)
        t.start()
        logger.info("Started idle stream cleanup thread")


def get_camera_stream(drone_id: str) -> CameraStream:
    _start_cleanup_thread()
    
    if drone_id in camera_streams:
        camera_streams[drone_id].last_access_time = time.time()
        return camera_streams[drone_id]
    
    active_count = len([s for s in camera_streams.values() if s.running])
    if active_count >= MAX_CONCURRENT_STREAMS:
        oldest = min(camera_streams.values(), key=lambda s: s.last_access_time)
        logger.warning(f"At max streams ({MAX_CONCURRENT_STREAMS}), stopping oldest: {oldest.drone_id}")
        oldest.stop()
        del camera_streams[oldest.drone_id]
    
    camera_streams[drone_id] = CameraStream(drone_id)
    camera_streams[drone_id].start()
    logger.info(f"Camera {drone_id}: started stream ({len(camera_streams)} active)")
    return camera_streams[drone_id]


def get_live_streams() -> List[Dict]:
    now = time.time()
    live = []
    
    for drone_id, stream in camera_streams.items():
        if stream.last_frame_time > 0:
            age = now - stream.last_frame_time
            if age < STREAM_ALIVE_THRESHOLD:
                live.append({
                    "drone_id": drone_id,
                    "last_frame_age": round(age, 1),
                    "has_frame": stream.frame is not None
                })
    
    return live


TARGET_FPS = 15
MIN_FRAME_INTERVAL = 1.0 / TARGET_FPS
WEB_RESOLUTION = (640, 360)
JPEG_QUALITY = 60

STALE_RECONNECT_SECS = 8.0


def generate_mjpeg(drone_id: str):
    global _active_mjpeg_count
    _active_mjpeg_count += 1
    logger.info(f"MJPEG {drone_id}: started (active: {_active_mjpeg_count})")
    try:
        if not OPENCV_AVAILABLE:
            yield (b'--frame\r\n'
                   b'Content-Type: text/plain\r\n\r\n'
                   b'OpenCV not installed. Run camera setup.\r\n')
            return
            
        stream = get_camera_stream(drone_id)
        last_frame_time = 0
        last_good_frame_time = time.time()
        MJPEG_DEAD_TIMEOUT = 60.0
        
        while True:
            now = time.time()
            elapsed = now - last_frame_time
            if elapsed < MIN_FRAME_INTERVAL:
                time.sleep(MIN_FRAME_INTERVAL - elapsed)
            
            frame = stream.get_frame()
            
            if frame is not None:
                last_good_frame_time = time.time()
                frame = cv2.resize(frame, WEB_RESOLUTION)
                
                ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ret:
                    last_frame_time = time.time()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            else:
                if time.time() - last_good_frame_time > MJPEG_DEAD_TIMEOUT:
                    logger.info(f"MJPEG {drone_id}: no frames for {MJPEG_DEAD_TIMEOUT}s, closing connection")
                    return
                time.sleep(0.1)
    finally:
        _active_mjpeg_count -= 1
        logger.info(f"MJPEG {drone_id}: closed (active: {_active_mjpeg_count})")


CAMERAS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CAMERA FEEDS</title>
    <link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0c0c10;
            --primary-accent: #f0b43c;
            --secondary-text: #a0a8b0;
            --highlight-text: #d0d8e0;
            --line-color: #353a40;
            --warning-red: #e04040;
            --green-active: #60b060;
            --panel-bg: #131318;
            --font-main: 'Share Tech Mono', monospace;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: var(--font-main);
            font-size: 12px;
            letter-spacing: 0.5px;
            background: var(--bg-color);
            color: var(--secondary-text);
            min-height: 100vh;
            display: grid;
            grid-template-rows: 50px 1fr 35px;
        }
        
        body { scrollbar-width: thin; scrollbar-color: var(--primary-accent) transparent; }
        *::-webkit-scrollbar { width: 3px; height: 3px; }
        *::-webkit-scrollbar-track { background: transparent; }
        *::-webkit-scrollbar-thumb { background-color: var(--primary-accent); }
        
        header {
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 8px 20px;
            border-bottom: 1px solid var(--line-color);
            height: 50px;
            gap: 30px;
        }
        
        .header-left { display: flex; align-items: center; gap: 8px; }
        
        .trace-logo {
            border: 1px solid var(--primary-accent);
            padding: 2px 5px;
            color: var(--primary-accent);
            font-weight: bold;
            font-size: 11px;
        }
        
        .header-title {
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 1px;
            color: var(--highlight-text);
        }
        
        .header-subtitle {
            color: var(--secondary-text);
            font-size: 9px;
            margin-left: 8px;
        }
        
        .header-nav { display: flex; gap: 8px; }
        
        .header-nav a {
            color: var(--secondary-text);
            text-decoration: none;
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
            padding: 6px 12px;
            border: 1px solid var(--line-color);
            transition: all 0.2s ease;
        }
        
        .header-nav a:hover { color: var(--primary-accent); border-color: var(--primary-accent); }
        .header-nav a.active { color: var(--primary-accent); border-color: var(--primary-accent); background: rgba(240, 180, 60, 0.1); }
        
        .header-right { font-size: 9px; color: var(--primary-accent); }
        
        main {
            display: flex;
            flex-direction: column;
            padding: 10px;
            overflow: hidden;
            gap: 8px;
        }
        
        .controls-bar {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 12px;
            background: var(--panel-bg);
            border: 1px solid var(--line-color);
            flex-wrap: wrap;
            flex-shrink: 0;
        }
        
        .control-group { display: flex; align-items: center; gap: 8px; }
        
        label {
            color: var(--highlight-text);
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        input[type="text"] {
            width: 80px;
            padding: 6px 10px;
            background: var(--bg-color);
            border: 1px solid var(--line-color);
            color: var(--primary-accent);
            font-family: var(--font-main);
            font-size: 12px;
            letter-spacing: 2px;
            text-align: center;
            transition: border-color 0.2s ease;
        }
        
        input[type="text"]:focus { outline: none; border-color: var(--primary-accent); }
        input[type="text"]::placeholder { color: #4a4e54; letter-spacing: 0.5px; font-size: 10px; }
        
        button {
            background-color: transparent;
            border: 1px solid var(--line-color);
            color: var(--secondary-text);
            padding: 6px 12px;
            font-size: 9px;
            text-transform: uppercase;
            letter-spacing: 1px;
            transition: all 0.2s ease;
            cursor: pointer;
            font-family: var(--font-main);
        }
        
        button:hover:not(:disabled) { border-color: var(--primary-accent); color: var(--primary-accent); }
        button:disabled { opacity: 0.4; cursor: not-allowed; }
        
        .btn-primary { border-color: var(--primary-accent); color: var(--primary-accent); }
        .btn-primary:hover:not(:disabled) { background: var(--primary-accent); color: var(--bg-color); }
        .btn-danger { border-color: var(--warning-red); color: var(--warning-red); }
        .btn-danger:hover:not(:disabled) { background: var(--warning-red); color: var(--bg-color); }
        
        .filter-btn {
            background-color: transparent;
            border: 1px solid var(--line-color);
            color: var(--secondary-text);
            padding: 5px 10px;
            font-size: 9px;
            text-transform: uppercase;
            letter-spacing: 1px;
            transition: all 0.2s ease;
            cursor: pointer;
            font-family: var(--font-main);
        }
        .filter-btn:hover { border-color: var(--primary-accent); color: var(--primary-accent); }
        .filter-btn.active { background: var(--primary-accent); border-color: var(--primary-accent); color: var(--bg-color); }
        
        .drone-count { color: var(--primary-accent); font-size: 11px; }
        
        .program-tag {
            position: absolute;
            top: 0; right: 0;
            font-size: 8px;
            padding: 2px 5px;
            text-transform: uppercase;
            z-index: 15;
        }
        .program-tag.bear_river { background: #2563eb; color: white; }
        .program-tag.pendleton { background: #7c3aed; color: white; }
        .program-tag.jordan { background: #dc2626; color: white; }
        .program-tag.unknown { background: var(--line-color); color: var(--secondary-text); }
        
        .camera-grid {
            display: grid;
            gap: 6px;
            flex: 1;
            min-height: 0;
        }
        
        .camera-grid.grid-1 { grid-template-columns: 1fr; grid-template-rows: 1fr; }
        .camera-grid.grid-2 { grid-template-columns: repeat(2, 1fr); grid-template-rows: 1fr; }
        .camera-grid.grid-3 { grid-template-columns: repeat(3, 1fr); grid-template-rows: 1fr; }
        .camera-grid.grid-4 { grid-template-columns: repeat(2, 1fr); grid-template-rows: repeat(2, 1fr); }
        .camera-grid.grid-5, 
        .camera-grid.grid-6 { grid-template-columns: repeat(3, 1fr); grid-template-rows: repeat(2, 1fr); }
        .camera-grid.grid-7,
        .camera-grid.grid-8,
        .camera-grid.grid-9 { grid-template-columns: repeat(3, 1fr); grid-template-rows: repeat(3, 1fr); }
        .camera-grid.grid-10,
        .camera-grid.grid-11,
        .camera-grid.grid-12 { grid-template-columns: repeat(4, 1fr); grid-template-rows: repeat(3, 1fr); }
        .camera-grid.grid-13,
        .camera-grid.grid-14,
        .camera-grid.grid-15,
        .camera-grid.grid-16 { grid-template-columns: repeat(4, 1fr); grid-template-rows: repeat(4, 1fr); }
        .camera-grid.grid-many { grid-template-columns: repeat(5, 1fr); grid-template-rows: repeat(4, 1fr); }
        
        .camera-tile {
            background: var(--panel-bg);
            border: 1px solid var(--line-color);
            position: relative;
            overflow: hidden;
            min-height: 0;
        }
        
        .camera-tile.error { border-color: var(--warning-red); }
        .camera-tile.connecting { border-color: var(--primary-accent); }
        .camera-tile.live { border-color: var(--green-active); }
        
        .camera-header {
            position: absolute;
            top: 0; left: 0; right: 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 10px;
            background: linear-gradient(to bottom, rgba(0,0,0,0.8), transparent);
            z-index: 10;
        }
        
        .camera-id { display: flex; align-items: center; gap: 8px; }
        
        .status-dot {
            width: 8px; height: 8px;
            border-radius: 50%;
            background: var(--secondary-text);
        }
        
        .status-dot.live { background: var(--green-active); animation: pulse 1.5s infinite; }
        .status-dot.connecting { background: var(--primary-accent); animation: pulse 0.5s infinite; }
        .status-dot.error { background: var(--warning-red); }
        .status-dot.telemetry { background: #60a0c0; animation: pulse 2s infinite; }
        
        .camera-tile.telemetry-only { border-color: #60a0c0; }
        
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        
        .drone-label { color: var(--highlight-text); font-size: 12px; letter-spacing: 1px; }
        
        .camera-controls { display: flex; gap: 5px; }
        .camera-controls button { padding: 3px 8px; font-size: 8px; background: rgba(0,0,0,0.5); }
        
        .telemetry-overlay {
            position: absolute;
            top: 40px; right: 8px;
            z-index: 12;
            background: rgba(0,0,0,0.7);
            padding: 6px 10px;
            border-left: 2px solid var(--primary-accent);
            font-size: 11px;
            min-width: 80px;
        }
        
        .telem-row {
            display: flex;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 2px;
        }
        
        .telem-row:last-child { margin-bottom: 0; }
        
        .telem-label {
            color: var(--secondary-text);
            font-size: 9px;
        }
        
        .telem-value {
            color: var(--highlight-text);
            font-weight: bold;
            text-align: right;
        }
        
        .telem-value.stale { color: var(--warning-red); opacity: 0.6; }
        
        .camera-stats {
            position: absolute;
            bottom: 0; left: 0; right: 0;
            display: flex;
            justify-content: space-between;
            padding: 8px 10px;
            background: linear-gradient(to top, rgba(0,0,0,0.8), transparent);
            z-index: 10;
            font-size: 10px;
        }
        
        .fps-counter { color: var(--green-active); }
        .status-text { color: var(--secondary-text); }
        
        .camera-content {
            width: 100%; height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        .camera-content img {
            width: 100%; height: 100%;
            object-fit: contain;
            background: #000;
        }
        
        .camera-placeholder {
            color: var(--secondary-text);
            text-align: center;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 100%;
        }
        
        .camera-placeholder .icon { font-size: 48px; margin-bottom: 10px; opacity: 0.3; }
        
        .empty-state {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            color: var(--secondary-text);
            gap: 15px;
            min-height: 200px;
        }
        
        .empty-state .icon { font-size: 64px; opacity: 0.2; }
        .empty-state .message { font-size: 11px; text-transform: uppercase; letter-spacing: 1px; }
        
        footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 15px;
            border-top: 1px solid var(--line-color);
            height: 35px;
            font-size: 9px;
        }
        
        .status-indicator { display: flex; align-items: center; gap: 15px; }
        .footer-dot { display: inline-block; width: 6px; height: 6px; background: var(--green-active); margin-right: 5px; }
        .footer-label { color: var(--primary-accent); }
        
        .update-banner {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            background: #f0b43c;
            color: #0c0c10;
            text-align: center;
            padding: 12px 20px;
            font-size: 12px;
            font-weight: bold;
            text-transform: uppercase;
            letter-spacing: 1px;
            z-index: 9999;
            display: none;
            box-shadow: 0 2px 10px rgba(0,0,0,0.3);
        }
        .update-banner.visible { display: block; }
        .update-banner .countdown { font-weight: normal; margin-left: 8px; }
    </style>
</head>
<body>
    <div id="update-banner" class="update-banner">
        New Version Update — refreshing automatically
    </div>
    <header>
        <div class="header-left">
            <span class="trace-logo">C</span>
            <h1 class="header-title">CAMERA FEEDS</h1>
            <span class="header-subtitle">LIVE VIDEO MONITOR</span>
        </div>
        <nav class="header-nav">
            <a href="/" class="active">CAMERAS</a>
        </nav>
    </header>
    
    <main>
        <div class="controls-bar">
            <div class="control-group">
                <label>PROGRAM:</label>
                <button class="filter-btn active" data-program="all" onclick="setProgram('all')">ALL</button>
                <button class="filter-btn" data-program="bear_river" onclick="setProgram('bear_river')">BEAR RIVER</button>
                <button class="filter-btn" data-program="pendleton" onclick="setProgram('pendleton')">PENDLETON</button>
                <button class="filter-btn" data-program="jordan" onclick="setProgram('jordan')">JORDAN</button>
            </div>
            <div class="control-group" style="border-left: 1px solid var(--line-color); padding-left: 15px;">
                <button class="btn-primary" onclick="scanNow()">SCAN NOW</button>
            </div>
            <div class="control-group" style="border-left: 1px solid var(--line-color); padding-left: 15px;">
                <label>MANUAL:</label>
                <input type="text" id="droneInput" placeholder="0XX" maxlength="3" autocomplete="off">
                <button onclick="addDrone()">ADD</button>
            </div>
            <div class="control-group">
                <button onclick="refreshAll()">REFRESH ALL</button>
                <button onclick="reloadAllStreams()">RELOAD ALL</button>
                <button class="btn-danger" onclick="removeAll()">CLEAR</button>
            </div>
            <div class="drone-count">LIVE: <span id="droneCount">0/0</span></div>
        </div>
        
        <div class="camera-grid" id="cameraGrid"></div>
        
        <div class="empty-state" id="emptyState">
            <div class="icon">[--]</div>
            <div class="message">WAITING FOR LIVE STREAMS...</div>
            <div style="font-size: 10px;">Drones will appear automatically when they come online</div>
            <div style="font-size: 9px; margin-top: 10px; color: var(--line-color);">Fleet: EL-015 through EL-099 | Filter by program above</div>
        </div>
    </main>
    
    <footer>
        <div class="status-indicator">
            <span><span class="footer-dot"></span>AUTO-DISCOVERY ACTIVE</span>
            <span style="color: var(--primary-accent);">|</span>
            <span id="statusText">INITIALIZING...</span>
        </div>
        <div>
            <span class="footer-label">SOURCE:</span>
            <span>TAILSCALE BRIDGE</span>
            <span style="color: var(--line-color); margin-left: 10px;">RANGE: 015-099</span>
            <span style="color: var(--line-color); margin-left: 10px;">REFRESH: 5s</span>
            <span style="color: var(--primary-accent); margin-left: 15px; cursor: pointer;" onclick="showPerfTip()" title="Click for performance tip">PERF TIP</span>
        </div>
    </footer>
    
    <div id="perfTipModal" style="display: none; position: fixed; top: 0; left: 0; right: 0; bottom: 0; background: rgba(0,0,0,0.8); z-index: 1000; align-items: center; justify-content: center;">
        <div style="background: var(--panel-bg); border: 1px solid var(--primary-accent); padding: 20px; max-width: 500px; margin: 20px;">
            <h3 style="color: var(--primary-accent); margin-bottom: 15px; font-size: 14px;">PERFORMANCE TIP</h3>
            <p style="margin-bottom: 15px; line-height: 1.6;">For best video performance, access this page directly via Tailscale instead of the public Funnel URL:</p>
            <div style="background: var(--bg-color); padding: 10px; margin-bottom: 15px; font-family: monospace; color: var(--green-active); word-break: break-all;">
                http://opsdisplay:5056/
            </div>
            <p style="margin-bottom: 15px; font-size: 10px; color: var(--secondary-text);">This bypasses internet routing and connects directly through Tailscale, reducing latency significantly.</p>
            <button onclick="closePerfTip()" style="width: 100%;">GOT IT</button>
        </div>
    </div>

    <script>
        const DISCOVERY_INTERVAL_MS = 15000;
        const HEALTHY_THRESHOLD_MS = 10000;
        const HEALTH_CHECK_INTERVAL_MS = 10000;
        const BACKEND_STALE_SEC = 12;
        const DEAD_REMOVE_SEC = BACKEND_STALE_SEC * 3;
        const TELEMETRY_STALE_MS = 15000;
        
        const cameraGrid = document.getElementById('cameraGrid');
        const emptyState = document.getElementById('emptyState');
        const droneInput = document.getElementById('droneInput');
        const droneCountEl = document.getElementById('droneCount');
        const statusText = document.getElementById('statusText');
        
        const activeDrones = new Map();
        let discoveryRunning = false;
        let currentProgram = 'all';
        let droneLocations = {};
        
        droneInput.addEventListener('keypress', (e) => { if (e.key === 'Enter') addDrone(); });
        
        function getDroneProgram(droneId) {
            const loc = droneLocations[droneId];
            return loc ? loc.program : null;
        }
        
        function setProgram(program) {
            currentProgram = program;
            
            document.querySelectorAll('.filter-btn').forEach(btn => {
                btn.classList.toggle('active', btn.dataset.program === program);
            });
            
            if (program !== 'all') {
                for (const [droneKey, drone] of activeDrones.entries()) {
                    const droneId = droneKey.replace('el-', '');
                    const droneProgram = getDroneProgram(droneId);
                    if (droneProgram !== program) {
                        drone.element.style.display = 'none';
                    } else {
                        drone.element.style.display = '';
                    }
                }
            } else {
                for (const drone of activeDrones.values()) {
                    drone.element.style.display = '';
                }
            }
            
            updateUI();
            updateGridLayout();
            statusText.textContent = `FILTER: ${program === 'all' ? 'ALL PROGRAMS' : program.toUpperCase().replace('_', ' ')}`;
            
            scanNow();
        }
        
        async function fetchDroneLocations() {
            try {
                const response = await fetch('/api/drone_locations');
                const data = await response.json();
                if (data.success) {
                    droneLocations = data.locations;
                    const status = data.status;
                    console.log(`Loaded ${status.total_drones} drone locations from cache`);
                    return true;
                }
            } catch (e) {
                console.error('Failed to fetch drone locations:', e);
            }
            return false;
        }
        
        function updateUI() {
            const count = activeDrones.size;
            const liveCount = Array.from(activeDrones.values()).filter(d => d.status === 'live').length;
            droneCountEl.textContent = `${liveCount}/${count}`;
            emptyState.style.display = count === 0 ? 'flex' : 'none';
            cameraGrid.style.display = count === 0 ? 'none' : 'grid';
            
            updateGridLayout();
        }
        
        function updateGridLayout() {
            let visibleCount = 0;
            for (const drone of activeDrones.values()) {
                if (drone.element.style.display !== 'none') {
                    visibleCount++;
                }
            }
            
            cameraGrid.className = 'camera-grid';
            
            if (visibleCount === 0) return;
            if (visibleCount <= 16) {
                cameraGrid.classList.add(`grid-${visibleCount}`);
            } else {
                cameraGrid.classList.add('grid-many');
            }
        }
        
        async function discoverDrones() {
            if (discoveryRunning) return;
            discoveryRunning = true;
            
            statusText.textContent = 'CHECKING LIVE STREAMS...';
            
            try {
                const response = await fetch('/api/live_streams');
                const data = await response.json();
                
                if (!data.success) {
                    statusText.textContent = 'DISCOVERY ERROR';
                    discoveryRunning = false;
                    return;
                }
                
                const liveStreams = data.live_streams || [];
                const liveSet = new Set(liveStreams.map(s => s.drone_id));
                
                let newFound = 0;
                let telemOnlyCount = 0;
                
                for (const stream of liveStreams) {
                    const droneKey = stream.drone_id;
                    const droneId = droneKey.replace('el-', '');
                    const hasVideo = stream.has_video !== false;
                    const hasTelemetry = stream.has_telemetry === true;
                    
                    if (currentProgram !== 'all') {
                        const droneProgram = getDroneProgram(droneId);
                        if (droneProgram && droneProgram !== currentProgram) {
                            continue;
                        }
                    }
                    
                    if (!activeDrones.has(droneKey)) {
                        addDroneInternal(droneId, true, hasVideo, hasTelemetry);
                        newFound++;
                        if (!hasVideo && hasTelemetry) telemOnlyCount++;
                    }
                }
                
                const liveCount = liveStreams.length;
                const videoCount = data.video_count || liveStreams.filter(s => s.has_video !== false).length;
                if (newFound > 0) {
                    if (telemOnlyCount > 0) {
                        statusText.textContent = `FOUND ${newFound} DRONE${newFound > 1 ? 'S' : ''} (${telemOnlyCount} TELEM ONLY)`;
                    } else {
                        statusText.textContent = `FOUND ${newFound} NEW STREAM${newFound > 1 ? 'S' : ''}`;
                    }
                } else {
                    statusText.textContent = `${liveCount} ONLINE (${videoCount} VIDEO)`;
                }
                
            } catch (e) {
                console.error('Discovery error:', e);
                statusText.textContent = 'DISCOVERY ERROR';
            }
            
            updateUI();
            discoveryRunning = false;
        }
        
        function addDrone() {
            const input = droneInput.value.trim();
            if (!input) { statusText.textContent = 'ERROR: ENTER DRONE NUMBER'; return; }
            addDroneInternal(input, false);
            droneInput.value = '';
        }
        
        function addDroneInternal(input, isAuto, hasVideo = true, hasTelemetry = false) {
            const droneId = input.padStart(3, '0');
            const droneKey = `el-${droneId}`;
            
            if (activeDrones.has(droneKey)) {
                const existing = activeDrones.get(droneKey);
                const wasTelemOnly = !existing.hasVideo && existing.status === 'telemetry';
                existing.hasVideo = existing.hasVideo || hasVideo;
                existing.hasTelemetry = existing.hasTelemetry || hasTelemetry;
                
                if (wasTelemOnly && hasVideo) {
                    existing.status = 'connecting';
                    existing.element.className = 'camera-tile connecting';
                    existing.statusDot.className = 'status-dot connecting';
                    existing.statusEl.textContent = 'CONNECTING';
                    existing.placeholder.innerHTML = '<div class="icon">[ ]</div><div>CONNECTING...</div>';
                    startStream(droneKey);
                }
                
                if (!isAuto) statusText.textContent = `DRONE EL-${droneId} ALREADY ADDED`;
                return;
            }
            
            const program = getDroneProgram(droneId) || 'unknown';
            const programLabel = program === 'bear_river' ? 'BEAR' : 
                                 program === 'pendleton' ? 'PEND' : 
                                 program === 'jordan' ? 'JRDN' : '?';
            
            const telemetryOnly = !hasVideo && hasTelemetry;
            const initialClass = telemetryOnly ? 'camera-tile telemetry-only' : 'camera-tile connecting';
            const initialIcon = telemetryOnly ? '[T]' : '[ ]';
            const initialStatus = telemetryOnly ? 'TELEMETRY ONLY' : 'CONNECTING';
            
            const tile = document.createElement('div');
            tile.className = initialClass;
            tile.id = `camera-${droneKey}`;
            tile.dataset.program = program;
            tile.innerHTML = `
                <div class="program-tag ${program}">${programLabel}</div>
                <div class="camera-header">
                    <div class="camera-id">
                        <span class="status-dot ${telemetryOnly ? 'telemetry' : 'connecting'}"></span>
                        <span class="drone-label">EL-${droneId}</span>
                    </div>
                    <div class="camera-controls">
                        <button onclick="refreshDrone('${droneKey}')" title="Reload stream">R</button>
                        <button onclick="removeDrone('${droneKey}')" title="Remove">X</button>
                    </div>
                </div>
                <div class="telemetry-overlay" id="telem-${droneKey}">
                    <div class="telem-row"><span class="telem-label">ALT</span><span class="telem-value" id="telem-alt-${droneKey}">--</span></div>
                    <div class="telem-row"><span class="telem-label">TEMP</span><span class="telem-value" id="telem-temp-${droneKey}">--</span></div>
                    <div class="telem-row"><span class="telem-label">RH</span><span class="telem-value" id="telem-rh-${droneKey}">--</span></div>
                    <div class="telem-row" id="telem-lidar-row-${droneKey}" style="display:none;"><span class="telem-label">LIDAR</span><span class="telem-value" id="telem-lidar-${droneKey}">--</span></div>
                </div>
                <div class="camera-content">
                    <img id="img-${droneKey}" src="" alt="Camera Feed" style="display: none;">
                    <div class="camera-placeholder" id="placeholder-${droneKey}">
                        <div class="icon">${initialIcon}</div>
                        <div>${telemetryOnly ? 'NO VIDEO FEED' : 'CONNECTING...'}</div>
                    </div>
                </div>
                <div class="camera-stats">
                    <span class="fps-counter" id="fps-${droneKey}">${telemetryOnly ? 'TELEM' : '-- FPS'}</span>
                    <span class="status-text" id="status-${droneKey}">${initialStatus}</span>
                </div>
            `;
            
            if (currentProgram !== 'all' && program !== currentProgram) {
                tile.style.display = 'none';
            }
            
            cameraGrid.appendChild(tile);
            
            const img = document.getElementById(`img-${droneKey}`);
            const placeholder = document.getElementById(`placeholder-${droneKey}`);
            const statusDot = tile.querySelector('.status-dot');
            const fpsEl = document.getElementById(`fps-${droneKey}`);
            const statusEl = document.getElementById(`status-${droneKey}`);
            
            activeDrones.set(droneKey, {
                element: tile, img, placeholder, statusDot, fpsEl, statusEl,
                status: telemetryOnly ? 'telemetry' : 'connecting', 
                frameCount: 0, lastFpsUpdate: Date.now(), 
                fps: 0, lastFrameTime: 0, lastReloadAt: 0,
                hasVideo: hasVideo, hasTelemetry: hasTelemetry
            });
            
            if (hasVideo) {
                startStream(droneKey);
            }
            if (!isAuto) statusText.textContent = `ADDED EL-${droneId}`;
            updateUI();
        }
        
        function startStream(droneKey) {
            const drone = activeDrones.get(droneKey);
            if (!drone) return;
            
            const streamUrl = `/camera_stream/${droneKey}?t=${Date.now()}`;
            
            drone.img.onload = () => {
                drone.lastFrameTime = Date.now();
                
                if (drone.status !== 'live') {
                    drone.status = 'live';
                    drone.element.className = 'camera-tile live';
                    drone.statusDot.className = 'status-dot live';
                    drone.statusEl.textContent = 'LIVE';
                    drone.img.style.display = 'block';
                    drone.placeholder.style.display = 'none';
                }
                
                drone.frameCount++;
                const now = Date.now();
                const elapsed = (now - drone.lastFpsUpdate) / 1000;
                if (elapsed >= 1) {
                    drone.fps = drone.frameCount / elapsed;
                    drone.fpsEl.textContent = `${drone.fps.toFixed(1)} FPS`;
                    drone.frameCount = 0;
                    drone.lastFpsUpdate = now;
                }
            };
            
            drone.img.onerror = () => {
                if (drone.status !== 'error') {
                    drone.status = 'error';
                    drone.element.className = 'camera-tile error';
                    drone.statusDot.className = 'status-dot error';
                    drone.statusEl.textContent = 'DISCONNECTED';
                    drone.img.style.display = 'none';
                    drone.placeholder.style.display = 'flex';
                    drone.placeholder.innerHTML = '<div class="icon">[X]</div><div>CONNECTION LOST</div>';
                    drone.fpsEl.textContent = '-- FPS';
                }
                setTimeout(() => { 
                    if (activeDrones.has(droneKey)) startStream(droneKey); 
                }, 3000);
            };
            
            drone.img.src = streamUrl;
        }
        
        function refreshDrone(droneKey) {
            const drone = activeDrones.get(droneKey);
            if (!drone) return;
            
            drone.status = 'connecting';
            drone.element.className = 'camera-tile connecting';
            drone.statusDot.className = 'status-dot connecting';
            drone.statusEl.textContent = 'RELOADING';
            drone.placeholder.innerHTML = '<div class="icon">[ ]</div><div>RELOADING...</div>';
            drone.placeholder.style.display = 'flex';
            drone.img.style.display = 'none';
            drone.lastReloadAt = Date.now();

            drone.img.src = `/camera_stream/${droneKey}?t=${Date.now()}`;
            statusText.textContent = `RELOADING ${droneKey.toUpperCase()}`;
        }
        
        function removeDrone(droneKey) {
            const drone = activeDrones.get(droneKey);
            if (!drone) return;
            
            drone.img.src = '';
            drone.element.remove();
            activeDrones.delete(droneKey);
            
            statusText.textContent = `REMOVED ${droneKey.toUpperCase()}`;
            updateUI();
        }
        
        function refreshAll() {
            for (const droneKey of activeDrones.keys()) refreshDrone(droneKey);
            statusText.textContent = 'REFRESHING ALL FEEDS';
        }

        function reloadAllStreams() {
            for (const droneKey of activeDrones.keys()) {
                refreshDrone(droneKey);
            }
            statusText.textContent = 'RELOADING ALL FEEDS';
        }
        
        function removeAll() {
            for (const droneKey of activeDrones.keys()) {
                const drone = activeDrones.get(droneKey);
                if (drone) { drone.img.src = ''; drone.element.remove(); }
            }
            activeDrones.clear();
            statusText.textContent = 'CLEARED ALL FEEDS';
            updateUI();
        }
        
        function scanNow() {
            discoverDrones();
        }
        
        const TELEMETRY_POLL_INTERVAL = 2000;
        
        async function fetchTelemetry() {
            if (activeDrones.size === 0) return;
            
            try {
                const response = await fetch('/api/telemetry');
                const data = await response.json();
                
                if (data.success && data.telemetry) {
                    updateTelemetryOverlays(data.telemetry);
                }
            } catch (e) {
                console.warn('Failed to fetch telemetry:', e);
            }
        }
        
        function updateTelemetryOverlays(telemetryData) {
            for (const [droneKey, drone] of activeDrones.entries()) {
                const systemId = droneKey.replace('el-', '').replace(/^0+/, '') || '0';
                const telem = telemetryData[systemId];
                
                const altEl = document.getElementById(`telem-alt-${droneKey}`);
                const tempEl = document.getElementById(`telem-temp-${droneKey}`);
                const rhEl = document.getElementById(`telem-rh-${droneKey}`);
                const lidarEl = document.getElementById(`telem-lidar-${droneKey}`);
                const lidarRowEl = document.getElementById(`telem-lidar-row-${droneKey}`);
                
                if (!altEl || !tempEl || !rhEl) continue;
                
                if (telem && !telem.stale) {
                    drone.lastTelemetryTime = Date.now();
                    drone.telemetryStale = false;
                    if (telem.altitude_ft !== null) {
                        altEl.textContent = `${Math.round(telem.altitude_ft)} ft`;
                        altEl.classList.remove('stale');
                    } else {
                        altEl.textContent = '--';
                    }
                    
                    if (telem.temperature_c !== null) {
                        altEl.classList.remove('stale');
                        tempEl.textContent = `${telem.temperature_c.toFixed(1)}°C`;
                        tempEl.classList.remove('stale');
                    } else {
                        tempEl.textContent = '--';
                    }
                    
                    if (telem.humidity_pct !== null) {
                        rhEl.textContent = `${Math.round(telem.humidity_pct)}%`;
                        rhEl.classList.remove('stale');
                    } else {
                        rhEl.textContent = '--';
                    }
                    
                    if (lidarEl && lidarRowEl) {
                        if (telem.lidar_distance_m !== null && telem.lidar_distance_m !== undefined) {
                            lidarEl.textContent = `${telem.lidar_distance_m.toFixed(1)} m`;
                            lidarEl.classList.remove('stale');
                            lidarRowEl.style.display = '';
                        } else {
                            lidarRowEl.style.display = 'none';
                        }
                    }
                } else {
                    drone.telemetryStale = true;
                    altEl.textContent = '--';
                    tempEl.textContent = '--';
                    rhEl.textContent = '--';
                    if (telem && telem.stale) {
                        altEl.classList.add('stale');
                        tempEl.classList.add('stale');
                        rhEl.classList.add('stale');
                        if (lidarEl) lidarEl.classList.add('stale');
                    }
                    if (lidarRowEl) lidarRowEl.style.display = 'none';
                }
            }
        }
        
        updateUI();
        
        statusText.textContent = 'LOADING DRONE LOCATIONS...';
        
        async function initialize() {
            await fetchDroneLocations();
            
            statusText.textContent = 'STARTING AUTO-DISCOVERY...';
            
            await discoverDrones();
            
            setInterval(discoverDrones, DISCOVERY_INTERVAL_MS);
            
            setInterval(fetchTelemetry, TELEMETRY_POLL_INTERVAL);
            fetchTelemetry();

            setInterval(async () => {
                const nowMs = Date.now();

                for (const [droneKey, drone] of activeDrones.entries()) {
                    const age = nowMs - (drone.lastFrameTime || 0);
                    if (age < HEALTHY_THRESHOLD_MS) {
                        if (drone.status !== 'live') {
                            drone.status = 'live';
                            drone.element.className = 'camera-tile live';
                            drone.statusDot.className = 'status-dot live';
                            drone.statusEl.textContent = 'LIVE';
                            drone.placeholder.style.display = 'none';
                            drone.img.style.display = 'block';
                        }
                    }
                }

                try {
                    const resp = await fetch('/camera_status');
                    const data = await resp.json();
                    const streams = data.streams || {};
                    const nowSec = Date.now() / 1000;
                    const nowMs = Date.now();

                    for (const [droneKey, drone] of activeDrones.entries()) {
                        const st = streams[droneKey];
                        const telemetryFresh = (drone.lastTelemetryTime && (nowMs - drone.lastTelemetryTime) < TELEMETRY_STALE_MS && drone.telemetryStale === false);
                        
                        if (!st && !drone.hasVideo) {
                            if (telemetryFresh) {
                                if (drone.status !== 'telemetry') {
                                    drone.status = 'telemetry';
                                    drone.element.className = 'camera-tile telemetry-only';
                                    drone.statusDot.className = 'status-dot telemetry';
                                    drone.statusEl.textContent = 'TELEMETRY ONLY';
                                }
                            } else {
                                const telemAge = drone.lastTelemetryTime ? (nowMs - drone.lastTelemetryTime) : Infinity;
                                if (telemAge > TELEMETRY_STALE_MS * 3) {
                                    if (drone.img) drone.img.src = '';
                                    if (drone.element && drone.element.parentNode) {
                                        drone.element.parentNode.removeChild(drone.element);
                                    }
                                    activeDrones.delete(droneKey);
                                } else if (telemAge > TELEMETRY_STALE_MS) {
                                    drone.status = 'offline';
                                    drone.element.className = 'camera-tile error';
                                    drone.statusDot.className = 'status-dot error';
                                    drone.statusEl.textContent = 'OFFLINE';
                                }
                            }
                            continue;
                        }
                        
                        if (!st) continue;
                        
                        const ageSec = nowSec - (st.last_frame_time || 0);
                        const backendStale = ageSec > BACKEND_STALE_SEC;
                        const backendDead = ageSec > (BACKEND_STALE_SEC * 2);
                        const backendRemove = ageSec > DEAD_REMOVE_SEC;

                        if (!backendStale) {
                            if (drone.status !== 'live') {
                                drone.status = 'live';
                                drone.element.className = 'camera-tile live';
                                drone.statusDot.className = 'status-dot live';
                                drone.statusEl.textContent = 'LIVE';
                                drone.placeholder.style.display = 'none';
                                drone.img.style.display = 'block';
                            }
                        } else {
                            if (!drone.lastReloadAt || (nowMs - drone.lastReloadAt) > HEALTH_CHECK_INTERVAL_MS * 2) {
                                drone.lastReloadAt = nowMs;
                                drone.img.src = `/camera_stream/${droneKey}?t=${nowMs}`;
                                drone.status = 'connecting';
                                drone.element.className = 'camera-tile connecting';
                                drone.statusDot.className = 'status-dot connecting';
                                drone.statusEl.textContent = 'RELOADING';
                            }
                            if (backendDead) {
                                if (telemetryFresh) {
                                    drone.status = 'offline';
                                    drone.element.className = 'camera-tile warning';
                                    drone.statusDot.className = 'status-dot connecting';
                                    drone.statusEl.textContent = 'VIDEO LOST / TELEM OK';
                                } else {
                                    drone.status = 'offline';
                                    drone.element.className = 'camera-tile error';
                                    drone.statusDot.className = 'status-dot error';
                                    drone.statusEl.textContent = 'OFFLINE';
                                }
                            }
                            if (backendRemove && !telemetryFresh) {
                                if (drone.img) drone.img.src = '';
                                if (drone.element && drone.element.parentNode) {
                                    drone.element.parentNode.removeChild(drone.element);
                                }
                                activeDrones.delete(droneKey);
                            }
                        }
                    }
                } catch (e) {
                }
            }, HEALTH_CHECK_INTERVAL_MS);
        }
        
        setTimeout(initialize, 500);
        
        function showPerfTip() {
            document.getElementById('perfTipModal').style.display = 'flex';
        }
        
        function closePerfTip() {
            document.getElementById('perfTipModal').style.display = 'none';
        }
        
        document.getElementById('perfTipModal').addEventListener('click', function(e) {
            if (e.target === this) closePerfTip();
        });
        
        (function() {
            const banner = document.getElementById('update-banner');
            let updateNotified = false;
            let serverWasDown = false;
            let refreshing = false;
            
            banner.classList.remove('visible');
            
            async function checkForUpdate() {
                if (refreshing) return;
                
                try {
                    const controller = new AbortController();
                    const timeoutId = setTimeout(() => controller.abort(), 3000);
                    
                    const resp = await fetch('/api/update_status', { signal: controller.signal });
                    clearTimeout(timeoutId);
                    
                    if (resp.ok) {
                        const data = await resp.json();
                        
                        if (!data.update_pending) {
                            banner.classList.remove('visible');
                            updateNotified = false;
                            serverWasDown = false;
                            return;
                        }
                        
                        if (serverWasDown && updateNotified) {
                            refreshing = true;
                            banner.textContent = 'New Version Ready — refreshing in 3...';
                            let countdown = 3;
                            const countdownInterval = setInterval(() => {
                                countdown--;
                                if (countdown <= 0) {
                                    clearInterval(countdownInterval);
                                    window.location.reload();
                                } else {
                                    banner.textContent = 'New Version Ready — refreshing in ' + countdown + '...';
                                }
                            }, 1000);
                            return;
                        }
                        
                        serverWasDown = false;
                        
                        if (data.update_pending && !updateNotified) {
                            updateNotified = true;
                            banner.textContent = 'New Version Update — refreshing automatically';
                            banner.classList.add('visible');
                        }
                    }
                } catch (e) {
                    if (updateNotified) {
                        serverWasDown = true;
                        banner.textContent = 'New Version Update — waiting for server...';
                    }
                }
            }
            
            setInterval(checkForUpdate, 2000);
            checkForUpdate();
        })();
    </script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse)
def cameras_page():
    return HTMLResponse(content=CAMERAS_HTML)


@router.get("/cameras", response_class=HTMLResponse)
def cameras_page_alt():
    return HTMLResponse(content=CAMERAS_HTML)


@router.get("/camera_stream/{drone_id}")
def camera_stream(drone_id: str):
    return StreamingResponse(
        generate_mjpeg(drone_id),
        media_type='multipart/x-mixed-replace; boundary=frame'
    )


@router.get("/camera_status")
def camera_status():
    status = {}
    now = time.time()
    for drone_id, stream in camera_streams.items():
        frame_age = now - stream.last_frame_time if stream.last_frame_time else None
        idle_time = now - stream.last_access_time
        status[drone_id] = {
            "running": stream.running,
            "error": stream.error,
            "last_frame_time": stream.last_frame_time,
            "age_seconds": frame_age,
            "idle_seconds": round(idle_time, 1),
            "has_frame": stream.frame is not None,
            "reconnects": stream.reconnects
        }
    return {
        "opencv_available": OPENCV_AVAILABLE,
        "streams": status,
        "active_count": len(camera_streams),
        "max_streams": MAX_CONCURRENT_STREAMS
    }


@router.get("/api/stream_stats")
def stream_stats():
    now = time.time()
    return {
        "active_streams": len(camera_streams),
        "active_mjpeg": _active_mjpeg_count,
        "streams": {
            k: {
                "reconnects": v.reconnects,
                "idle_seconds": round(now - v.last_access_time, 1),
                "age_seconds": round(now - v.last_frame_time, 1) if v.last_frame_time else None,
                "running": v.running,
                "error": v.error,
            }
            for k, v in camera_streams.items()
        }
    }


@router.get("/api/drone_locations")
def get_drone_locations():
    try:
        from .services.drone_location_cache import get_drone_location_cache
        cache = get_drone_location_cache()
        return {
            "success": True,
            "locations": cache.get_locations(),
            "status": cache.get_cache_status()
        }
    except Exception as e:
        return {"success": False, "error": str(e), "locations": {}}


@router.post("/api/set_drone_location")
def set_drone_location(drone_num: str, location: str, program: str):
    try:
        from .services.drone_location_cache import get_drone_location_cache
        cache = get_drone_location_cache()
        cache.set_drone_location(drone_num, location, program)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}


_live_streams_cache: List[str] = []
_live_streams_cache_time: float = 0
LIVE_STREAMS_CACHE_TTL = 30.0
_live_streams_lock = threading.Lock()


@router.get("/api/live_streams")
async def live_streams_probe():
    global _live_streams_cache, _live_streams_cache_time
    
    now = time.time()
    
    telemetry_drones = set()
    try:
        from .services.drone_telemetry import get_telemetry_service
        service = get_telemetry_service()
        all_telem = service.get_all_telemetry()
        for system_id, telem in all_telem.items():
            if not telem.is_stale():
                drone_num = system_id.zfill(3)
                telemetry_drones.add(f"el-{drone_num}")
    except Exception as e:
        logger.warning(f"Failed to get telemetry drones: {e}")
    
    with _live_streams_lock:
        cache_age = now - _live_streams_cache_time
        if cache_age < LIVE_STREAMS_CACHE_TTL and _live_streams_cache_time > 0:
            video_set = set(_live_streams_cache)
            all_drones = video_set | telemetry_drones
            live = []
            for drone_id in sorted(all_drones):
                live.append({
                    "drone_id": drone_id,
                    "has_video": drone_id in video_set,
                    "has_telemetry": drone_id in telemetry_drones
                })
            return JSONResponse({
                "success": True,
                "live_streams": live,
                "live_count": len(live),
                "video_count": len(video_set),
                "telemetry_only_count": len(telemetry_drones - video_set),
                "total_streams": DRONE_RANGE_END - DRONE_RANGE_START + 1,
                "cached": True,
                "cache_age": round(cache_age, 1)
            })
    
    drone_ids = [f"{i:03d}" for i in range(DRONE_RANGE_START, DRONE_RANGE_END + 1)]
    available: List[str] = []
    semaphore = asyncio.Semaphore(8)

    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            async def check(drone_id: str):
                stream_key = f"el-{drone_id}"
                stream_url = f"{VIDEO_SERVER_URL}/{stream_key}"
                try:
                    async with semaphore:
                        async with client.stream("GET", stream_url) as response:
                            if response.status_code != 200:
                                return None
                            async for chunk in response.aiter_bytes():
                                if chunk:
                                    return stream_key
                                break
                            return None
                except Exception:
                    return None

            results = await asyncio.gather(*[check(d) for d in drone_ids])
            available = [r for r in results if r]
    except Exception as e:
        logger.error(f"Live streams probe failed: {e}")
        with _live_streams_lock:
            video_set = set(_live_streams_cache)
            all_drones = video_set | telemetry_drones
            live = []
            for drone_id in sorted(all_drones):
                live.append({
                    "drone_id": drone_id,
                    "has_video": drone_id in video_set,
                    "has_telemetry": drone_id in telemetry_drones
                })
            return JSONResponse({
                "success": True,
                "live_streams": live,
                "live_count": len(live),
                "total_streams": len(drone_ids),
                "cached": True,
                "error": str(e)
            })

    with _live_streams_lock:
        _live_streams_cache = available
        _live_streams_cache_time = time.time()

    video_set = set(available)
    all_drones = video_set | telemetry_drones
    live = []
    for drone_id in sorted(all_drones):
        live.append({
            "drone_id": drone_id,
            "has_video": drone_id in video_set,
            "has_telemetry": drone_id in telemetry_drones
        })
    
    return JSONResponse({
        "success": True,
        "live_streams": live,
        "live_count": len(live),
        "video_count": len(video_set),
        "telemetry_only_count": len(telemetry_drones - video_set),
        "total_streams": len(drone_ids),
        "cached": False
    })


@router.get("/api/telemetry/{drone_id}")
def get_drone_telemetry(drone_id: str):
    try:
        from .services.drone_telemetry import get_telemetry_service
        service = get_telemetry_service()
        telemetry = service.get_telemetry(drone_id)
        
        if telemetry:
            return {"success": True, "telemetry": telemetry.to_dict()}
        else:
            return {"success": False, "error": "No telemetry available", "drone_id": drone_id}
    except Exception as e:
        return {"success": False, "error": str(e)}


@router.get("/api/telemetry")
def get_all_telemetry():
    try:
        from .services.drone_telemetry import get_telemetry_service
        service = get_telemetry_service()
        all_telemetry = service.get_all_telemetry()
        
        return {
            "success": True,
            "telemetry": {k: v.to_dict() for k, v in all_telemetry.items()},
            "status": service.get_status()
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@router.get("/api/telemetry_status")
def get_telemetry_status():
    try:
        from .services.drone_telemetry import get_telemetry_service
        service = get_telemetry_service()
        return {"success": True, "status": service.get_status()}
    except Exception as e:
        return {"success": False, "error": str(e)}

