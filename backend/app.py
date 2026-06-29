import asyncio
import json
import os
import queue
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import yaml
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
import aiomysql
from ultralytics import YOLO

from src.postprocess import assign_ppe_to_persons, CATEGORIES
from src.video_stream import VideoStream
from src.utils import FPSCounter, compute_iou

# ── Config ───────────────────────────────────────────────────────────────
BASE         = Path(__file__).parent
SNAPSHOT_DIR = BASE / "snapshots"
SNAPSHOT_DIR.mkdir(exist_ok=True)


def _load_cfg(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


cfg = _load_cfg(BASE / "config.yaml")


def _cfg(dotted: str, default=None):
    cur = cfg
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# ── FastAPI ──────────────────────────────────────────────────────────────
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── MySQL ────────────────────────────────────────────────────────────────
# Connection settings come from config.yaml (database.*) and can be overridden
# by environment variables (MYSQL_HOST / MYSQL_PORT / MYSQL_USER /
# MYSQL_PASSWORD / MYSQL_DB).
_db_cfg     = _cfg("database", {}) or {}
DB_HOST     = os.getenv("MYSQL_HOST",     str(_db_cfg.get("host", "localhost")))
DB_PORT     = int(os.getenv("MYSQL_PORT", str(_db_cfg.get("port", 3306))))
DB_USER     = os.getenv("MYSQL_USER",     str(_db_cfg.get("user", "root")))
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", str(_db_cfg.get("password", "")))
DB_NAME     = os.getenv("MYSQL_DB",       str(_db_cfg.get("name", "ppe_detection")))

# Async connection pool, created on startup.
db_pool = None


async def _init_db():
    """Create the database/table if missing and open a connection pool."""
    global db_pool
    # Connect without selecting a DB so we can create it if it does not exist.
    conn = await aiomysql.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD,
        autocommit=True,
    )
    try:
        async with conn.cursor() as cur:
            await cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
    finally:
        conn.close()

    db_pool = await aiomysql.create_pool(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD,
        db=DB_NAME, autocommit=True, minsize=1, maxsize=5,
    )
    async with db_pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id               INT AUTO_INCREMENT PRIMARY KEY,
                    eventId          VARCHAR(64) UNIQUE,
                    timestamp        VARCHAR(40),
                    type             VARCHAR(32),
                    cameraId         VARCHAR(64),
                    zoneId           VARCHAR(128),
                    zoneRisk         VARCHAR(32),
                    trackId          VARCHAR(32),
                    violations       TEXT,
                    snapshotUrl      TEXT,
                    complianceStatus VARCHAR(32),
                    INDEX idx_timestamp (timestamp),
                    INDEX idx_type (type)
                ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
                """
            )
    print(f"[app] MySQL ready at {DB_HOST}:{DB_PORT}/{DB_NAME}")


_EVENT_COLS = (
    "eventId", "timestamp", "type", "cameraId", "zoneId", "zoneRisk",
    "trackId", "violations", "snapshotUrl", "complianceStatus",
)


async def _insert_event(event: dict):
    """Persist a single event. `violations` (a list) is stored as JSON text."""
    if db_pool is None:
        return
    values = (
        event.get("eventId"), event.get("timestamp"), event.get("type"),
        event.get("cameraId"), event.get("zoneId"), event.get("zoneRisk"),
        event.get("trackId"), json.dumps(event.get("violations", [])),
        event.get("snapshotUrl"), event.get("complianceStatus"),
    )
    async with db_pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT IGNORE INTO events "
                "(eventId, timestamp, type, cameraId, zoneId, zoneRisk, "
                " trackId, violations, snapshotUrl, complianceStatus) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                values,
            )


def _row_to_event(row: dict) -> dict:
    """Convert a DB row back into the event dict shape the API returns."""
    e = dict(row)
    raw = e.get("violations")
    try:
        e["violations"] = json.loads(raw) if raw else []
    except Exception:
        e["violations"] = []
    return e


async def _fetch_events(where: str = "", limit: int = 50) -> list:
    """Read events newest-first, optionally filtered, as a list of dicts."""
    if db_pool is None:
        return []
    sql = "SELECT " + ", ".join(_EVENT_COLS) + " FROM events"
    if where:
        sql += " WHERE " + where
    sql += " ORDER BY timestamp DESC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    async with db_pool.acquire() as conn:
        async with conn.cursor(aiomysql.DictCursor) as cur:
            await cur.execute(sql)
            rows = await cur.fetchall()
    return [_row_to_event(r) for r in rows]

# ── Models ───────────────────────────────────────────────────────────────
person_path = BASE / _cfg("models.person_detector", "yolov8n.pt")
ppe_path    = BASE / _cfg("models.ppe_detector_local", "models/pretrained/best.pt")

print(f"[app] loading person detector: {person_path}")
person_model = YOLO(str(person_path))

if ppe_path.exists():
    print(f"[app] loading PPE detector: {ppe_path}")
    ppe_model     = YOLO(str(ppe_path))
    HAS_PPE_MODEL = True
    try:
        names = ppe_model.names
        print(f"[app] PPE classes ({len(names)}): {[names[k] for k in sorted(names)]}")
    except Exception:
        pass
else:
    print(f"[app] PPE model not found at {ppe_path} — person-only mode")
    ppe_model     = None
    HAS_PPE_MODEL = False

# ── Detection settings ────────────────────────────────────────────────────
conf_thr        = float(_cfg("detection.confidence_threshold", 0.40))
iou_thr         = float(_cfg("detection.iou_threshold",        0.45))
ppe_interval    = float(_cfg("ppe_inference_interval",         1.0))
infer_missing   = bool(_cfg("ppe_matching.infer_missing_when_absent", False))
min_containment = float(_cfg("ppe_matching.containment_ratio", 0.5))

# Temporal smoothing: how many consecutive PPE ticks to vote over.
# A category shows "worn" only when ≥ PPE_WORN_VOTES ticks out of the last
# PPE_SMOOTH_WINDOW ticks detected it as worn — avoids single-frame flip-flops.
PPE_SMOOTH_WINDOW = 3   # rolling window size (ticks)
PPE_WORN_VOTES    = 2   # votes needed to show "worn"

# ── Secondary / supplementary models ─────────────────────────────────────
# These run at a much lower threshold to catch PPE that the primary model
# misses (e.g. yellow helmets & gloves on an RTSP camera).
# Only *positive* (worn) detections are kept — negative classes are ignored
# so the primary model's explicit "not_worn" detections are never overridden.
SECONDARY_CONF   = 0.05
HELMET_MODEL     = None

_helmet_path = (BASE / "../models/pretrained/helmet_yolov8.pt").resolve()

if _helmet_path.exists():
    print(f"[app] loading secondary helmet model: {_helmet_path.name}")
    HELMET_MODEL = YOLO(str(_helmet_path))

# ── WebSocket clients & asyncio loop ─────────────────────────────────────
connected_clients: list = []
event_queue: queue.Queue = queue.Queue()
_event_loop = None  # set on startup


# ── Per-camera state ──────────────────────────────────────────────────────
class _CamState:
    """Holds all mutable state for one camera: frame buffer, stats, events."""
    def __init__(self, cam_id: str, zone: str, risk: str):
        self.cam_id = cam_id
        self.zone   = zone
        self.risk   = risk

        self.latest_jpeg: bytes    = b""
        self.jpeg_lock             = threading.Lock()

        self.stats: dict           = {
            "total": 0, "violations": 0,
            "no_helmet": 0, "no_vest": 0, "no_gloves": 0,
            "active_persons": 0,
            # current real-time counts (reset each frame)
            "cur_no_helmet": 0, "cur_no_vest": 0, "cur_no_gloves": 0,
            "cur_violations": 0,
        }
        self.stats_lock            = threading.Lock()

        self.live_events: list     = []
        self.events_lock           = threading.Lock()

        self.track_ppe_state: dict = {}  # track_id → frozenset(missing)

        # Temporal smoothing: last N raw PPE statuses per track per category
        # Final state = majority vote over the window (min 2 of 3 agree)
        self.ppe_history:      dict = {}  # track_id → {cat: deque(maxlen=PPE_SMOOTH_WINDOW)}
        self.ppe_smooth_state: dict = {}  # track_id → smoothed {cat: {status, confidence}}


# Registry: cam_id → _CamState (populated at startup)
_cam_registry: dict = {}


# ── Simple IoU-based person tracker ──────────────────────────────────────
class SimpleTracker:
    def __init__(self, iou_threshold: float = 0.25, max_missing: int = 15):
        self._tracks: dict = {}
        self._next_id: int = 1
        self._iou_thr      = iou_threshold
        self._max_missing  = max_missing

    def update(self, detections: list) -> list:
        matched = set()
        result  = []
        for det in detections:
            best_iou, best_tid = self._iou_thr, None
            for tid, tr in self._tracks.items():
                if tid in matched:
                    continue
                iou = compute_iou(det["bbox"], tr["bbox"])
                if iou > best_iou:
                    best_iou, best_tid = iou, tid
            if best_tid is not None:
                matched.add(best_tid)
                self._tracks[best_tid].update(bbox=det["bbox"], missing=0)
                result.append({**det, "track_id": best_tid, "is_new": False})
            else:
                tid = self._next_id; self._next_id += 1
                self._tracks[tid] = {"bbox": det["bbox"], "missing": 0}
                result.append({**det, "track_id": tid, "is_new": True})
        for tid in list(self._tracks):
            if tid not in matched:
                self._tracks[tid]["missing"] += 1
                if self._tracks[tid]["missing"] > self._max_missing:
                    del self._tracks[tid]
        return result


# ── Rendering colours ─────────────────────────────────────────────────────
_C_GREEN  = (60,  200,  60)
_C_ORANGE = (40,  165, 255)
_C_RED    = (60,   60, 220)
_C_NA     = (180, 180, 180)
_C_PANEL  = (30,   30,  30)
_C_TEXT   = (240, 240, 240)


def _compliance(ppe_state: dict) -> int:
    total = len(CATEGORIES)
    worn  = sum(1 for cat in CATEGORIES
                if ppe_state.get(cat, {}).get("status") == "worn")
    return round(worn / total * 100) if total else 100


def _compliance_color(pct: int):
    if pct == 100:  return _C_GREEN   # all 3 worn
    if pct >= 67:   return _C_ORANGE  # 2/3 worn
    return _C_RED                      # 0 or 1 worn


def _draw_label(frame, x, y, text, bg_color, scale=0.5, thickness=1, pad=4):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(frame, (x, y - th - pad * 2), (x + tw + pad * 2, y), bg_color, -1)
    cv2.putText(frame, text, (x + pad, y - pad),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _render(frame, persons: list, fps: float, time_to_next: float):
    overlay = frame.copy()
    h, w    = frame.shape[:2]
    violations = 0

    # Scale relative to 960px reference — so at 960px all values are 1:1
    # with the original design. Wider/narrower frames scale proportionally.
    r = w / 960.0
    def d(v): return max(1, int(v * r))   # pixel distance
    def f(v): return max(0.25, v * r)     # font scale

    for i, p in enumerate(persons):
        x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
        ppe_state = p.get("ppe", {})
        tid = p.get("track_id", i + 1)

        if HAS_PPE_MODEL and ppe_state:
            pct   = _compliance(ppe_state)
            color = _compliance_color(pct)
            label = f"RF{tid} | {pct}%"
        else:
            pct   = 0
            color = _C_RED
            label = f"RF{tid} | 0%"

        if pct < 100:
            violations += 1

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2 if pct < 100 else 1)
        _draw_label(overlay, x1, y1, label, color, scale=f(0.45), pad=d(4))

        if HAS_PPE_MODEL and ppe_state:
            panel_lines = []
            for cat in CATEGORIES:
                entry  = ppe_state.get(cat, {"status": "unknown"})
                status = entry.get("status", "unknown")
                tag    = {"worn": "WORN", "not_worn": "MISSING", "unknown": "N/A"}.get(status, "N/A")
                clr    = {"worn": _C_GREEN, "not_worn": _C_RED, "unknown": _C_NA}.get(status, _C_NA)
                panel_lines.append((cat.upper(), tag, clr))

            line_h  = d(20)
            panel_w = d(140)
            panel_h = line_h * len(panel_lines) + d(8)
            px2 = min(x2 + d(4), w - panel_w - d(4))
            py2 = max(y1, d(4))
            cv2.rectangle(overlay, (px2, py2), (px2 + panel_w, py2 + panel_h), _C_PANEL, -1)
            col2 = px2 + d(72)   # fixed second column offset — no overlap
            for j, (cat, tag, c) in enumerate(panel_lines):
                yy = py2 + d(16) + j * line_h
                cv2.putText(overlay, cat, (px2 + d(6), yy), cv2.FONT_HERSHEY_SIMPLEX, f(0.38), _C_TEXT, 1, cv2.LINE_AA)
                cv2.putText(overlay, tag, (col2,       yy), cv2.FONT_HERSHEY_SIMPLEX, f(0.40), c,       1, cv2.LINE_AA)

    # Top-left HUD
    cv2.rectangle(overlay, (d(6), d(6)), (d(6) + d(190), d(6) + d(80)), _C_PANEL, -1)
    cv2.putText(overlay, f"Workers:    {len(persons)}", (d(14), d(26)),
                cv2.FONT_HERSHEY_SIMPLEX, f(0.42), _C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(overlay, f"Violations: {violations}", (d(14), d(46)),
                cv2.FONT_HERSHEY_SIMPLEX, f(0.42),
                _C_RED if violations else _C_GREEN, 1, cv2.LINE_AA)
    cv2.putText(overlay, f"FPS: {fps:.1f}", (d(14), d(62)),
                cv2.FONT_HERSHEY_SIMPLEX, f(0.34), _C_TEXT, 1, cv2.LINE_AA)
    next_label = "Analyzing..." if time_to_next <= 0.05 else f"Next PPE: {time_to_next:.1f}s"
    cv2.putText(overlay, next_label, (d(14), d(76)),
                cv2.FONT_HERSHEY_SIMPLEX, f(0.34),
                _C_ORANGE if time_to_next <= 0.05 else _C_TEXT, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, dst=frame)
    return frame, violations


# ── Inference helpers ─────────────────────────────────────────────────────
def _run_person_det(frame) -> list:
    res = person_model(frame, conf=conf_thr, iou=iou_thr, classes=[0], verbose=False)
    out = []
    if not res:
        return out
    for box in res[0].boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        out.append({"bbox": (x1, y1, x2, y2), "confidence": float(box.conf[0].item())})
    return out


def _run_ppe_det(frame, is_rtsp: bool = False) -> list:
    if not HAS_PPE_MODEL:
        return []
    res = ppe_model(frame, conf=conf_thr, iou=iou_thr, verbose=False)
    out = []
    if res:
        names = res[0].names
        for box in res[0].boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            cls_id = int(box.cls[0].item())
            out.append({
                "bbox":       (x1, y1, x2, y2),
                "confidence": float(box.conf[0].item()),
                "class_name": names.get(cls_id, f"class_{cls_id}"),
            })

    # Secondary models only run on RTSP cameras — the primary model at conf=0.40
    # is accurate enough for webcams and the low secondary threshold causes false
    # positives on locally-connected cameras.
    if not is_rtsp:
        return out

    # Secondary helmet model — positive detections only, catches yellow helmets.
    if HELMET_MODEL is not None:
        h_res = HELMET_MODEL(frame, conf=SECONDARY_CONF, iou=iou_thr, verbose=False)
        if h_res:
            h_names = h_res[0].names
            for box in h_res[0].boxes:
                cls_name = h_names.get(int(box.cls[0].item()), "")
                if cls_name == "Hardhat":
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    out.append({
                        "bbox":       (x1, y1, x2, y2),
                        "confidence": float(box.conf[0].item()),
                        "class_name": cls_name,
                    })

    return out


# ── Threaded camera capture ───────────────────────────────────────────────
class _ThreadedCap:
    """
    Background reader thread that drains the camera buffer continuously.
    source: int  → webcam index
    source: str  → RTSP URL or file path (auto-reconnects on drop)
    """
    def __init__(self, source):
        self._source = source
        self._is_rtsp = isinstance(source, str)
        self._cap          = self._open()
        self._frame        = None
        self._disconnected = False
        self._lock  = threading.Lock()
        self._stop  = threading.Event()
        self._t     = threading.Thread(target=self._reader, daemon=True)
        self._t.start()

    def _open(self):
        if not self._is_rtsp:
            cap = cv2.VideoCapture(self._source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            import os
            # Force TCP transport — more reliable than UDP over WiFi
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            cap = cv2.VideoCapture(self._source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,          3)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,   10000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC,   10000)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {self._source}")
        return cap

    def _port_open(self, host, port, timeout=3):
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(timeout)
            s.connect((host, port))
            s.close()
            return True
        except Exception:
            return False

    def _reader(self):
        import re
        consecutive_failures = 0
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if ret:
                consecutive_failures = 0
                with self._lock:
                    self._frame = frame
                    self._disconnected = False
            else:
                consecutive_failures += 1
                if self._is_rtsp and consecutive_failures >= 10:
                    print(f"[cap] RTSP stream lost — waiting 30s before reconnect")
                    self._cap.release()
                    with self._lock:
                        self._frame = None          # clear stale frame
                        self._disconnected = True   # signal to serve placeholder
                    time.sleep(30)
                    host_match = re.search(r'@([^:/]+):?(\d*)', self._source)
                    if host_match:
                        host = host_match.group(1)
                        port = int(host_match.group(2) or 554)
                        for _ in range(20):
                            if self._port_open(host, port):
                                break
                            print(f"[cap] waiting for {host}:{port} to reopen…")
                            time.sleep(10)
                    try:
                        self._cap = self._open()
                        consecutive_failures = 0
                        print(f"[cap] RTSP reconnected: {self._source}")
                    except Exception as e:
                        print(f"[cap] Reconnect failed: {e}")
                        consecutive_failures = 0
                        time.sleep(30)
                else:
                    time.sleep(0.05)

    def read(self):
        with self._lock:
            return (self._frame is not None), (
                self._frame.copy() if self._frame is not None else None
            ), self._disconnected

    def release(self):
        self._stop.set()
        self._t.join(timeout=2)
        self._cap.release()


def _get_source(cam_cfg: dict):
    """Returns int (webcam index) or str (RTSP/file URL) from camera config."""
    ctype = cam_cfg.get("type", "webcam")
    if ctype == "webcam":
        return int(cam_cfg.get("webcam_index", 0))
    if ctype == "rtsp":
        return str(cam_cfg.get("rtsp_url", ""))
    if ctype == "file":
        return str(cam_cfg.get("video_path", ""))
    return 0


# ── Per-camera capture loop ───────────────────────────────────────────────
def _capture_loop(cam_cfg: dict, state: _CamState):
    import numpy as np

    cam_id = state.cam_id
    source = _get_source(cam_cfg)

    try:
        cap = _ThreadedCap(source)
        print(f"[{cam_id}] capture started — source: {source}")
    except RuntimeError as e:
        print(f"[{cam_id}] source error: {e} — serving placeholder")
        blank = np.zeros((480, 640, 3), dtype="uint8")
        cv2.putText(blank, f"{cam_id} UNAVAILABLE", (80, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, _C_RED, 2, cv2.LINE_AA)
        cv2.putText(blank, "Check camera / RTSP URL", (110, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, _C_NA, 1, cv2.LINE_AA)
        _, buf = cv2.imencode(".jpg", blank)
        with state.jpeg_lock:
            state.latest_jpeg = buf.tobytes()
        return

    fps_counter  = FPSCounter(window=30)
    last_ppe_t   = 0.0
    cached_ppe   = []
    tracker      = SimpleTracker()
    is_rtsp      = isinstance(source, str)

    try:
        while True:
            try:
                ret, frame, disconnected = cap.read()
                if not ret or frame is None:
                    if disconnected:
                        # Camera is offline — serve a reconnecting placeholder
                        blank = np.zeros((720, 1280, 3), dtype="uint8")
                        cv2.putText(blank, "RECONNECTING...", (430, 340),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, _C_ORANGE, 2, cv2.LINE_AA)
                        cv2.putText(blank, cam_id, (580, 400),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, _C_NA, 1, cv2.LINE_AA)
                        _, buf = cv2.imencode(".jpg", blank)
                        with state.jpeg_lock:
                            state.latest_jpeg = buf.tobytes()
                        with state.stats_lock:
                            state.stats["active_persons"] = 0
                            state.stats["cur_no_helmet"]  = 0
                            state.stats["cur_no_vest"]    = 0
                            state.stats["cur_no_gloves"]  = 0
                            state.stats["cur_violations"] = 0
                    time.sleep(0.1)
                    continue
                fps_counter.tick()
                now = time.time()
            except Exception as frame_err:
                print(f"[{cam_id}] frame read error: {frame_err}")
                time.sleep(0.05)
                continue

            # Two-resolution strategy:
            #   work  = 960px wide — used for rendering (crisp overlay text)
            #   infer = 640px wide — used for YOLO inference (fast)
            # Bounding boxes from infer are scaled up to work coordinates.
            h_orig, w_orig = frame.shape[:2]
            if w_orig > 960:
                work = cv2.resize(frame, (960, int(h_orig * 960 / w_orig)))
            else:
                work = frame.copy()

            wh, ww = work.shape[:2]
            if ww > 640:
                infer = cv2.resize(work, (640, int(wh * 640 / ww)))
                bbox_scale = ww / 640
            else:
                infer = work
                bbox_scale = 1.0

            # Person detection on infer frame, scale bboxes to work coords
            raw_small   = _run_person_det(infer)
            raw_persons = [
                {**p, "bbox": tuple(int(v * bbox_scale) for v in p["bbox"])}
                for p in raw_small
            ] if bbox_scale != 1.0 else raw_small
            tracked     = tracker.update(raw_persons)

            # Entry event for new tracks
            ts_now = datetime.now(timezone.utc).isoformat()
            for p in tracked:
                if p["is_new"]:
                    entry_evt = {
                        "timestamp": ts_now,
                        "type":      "entry",
                        "trackId":   f"RF{p['track_id']}",
                        "camera":    cam_id,
                        "zone":      state.zone,
                    }
                    with state.events_lock:
                        state.live_events.insert(0, entry_evt)
                        del state.live_events[100:]

            persons      = tracked
            time_since   = now - last_ppe_t
            time_to_next = max(0.0, ppe_interval - time_since)
            ppe_this_tick = time_since >= ppe_interval

            if ppe_this_tick:
                ppe_small = _run_ppe_det(infer, is_rtsp=is_rtsp)
                cached_ppe = [
                    {**d, "bbox": tuple(int(v * bbox_scale) for v in d["bbox"])}
                    for d in ppe_small
                ] if bbox_scale != 1.0 else ppe_small
                last_ppe_t   = now
                time_to_next = ppe_interval
                if cached_ppe:
                    det_summary = ", ".join(
                        f"{d['class_name']}({d['confidence']:.2f})" for d in cached_ppe
                    )
                    print(f"[{cam_id}] PPE: {det_summary}")
                else:
                    print(f"[{cam_id}] PPE: no detections")

            if HAS_PPE_MODEL:
                persons = assign_ppe_to_persons(
                    {"persons": persons, "ppe": cached_ppe},
                    min_containment=min_containment,
                    infer_missing_when_absent=infer_missing,
                )

            # ── Temporal smoothing ────────────────────────────────────────
            # On each PPE tick, record the raw status for every (track, cat)
            # into a rolling window, then compute majority-vote state.
            # Between ticks, apply the last smoothed state so the overlay
            # never flickers on individual bad frames.
            if HAS_PPE_MODEL:
                active_tids = {p.get("track_id") for p in persons}
                # Drop history for tracks that have left the scene
                for gone in list(state.ppe_history.keys()):
                    if gone not in active_tids:
                        state.ppe_history.pop(gone, None)
                        state.ppe_smooth_state.pop(gone, None)

                if ppe_this_tick:
                    for p in persons:
                        tid = p.get("track_id", 0)
                        raw_ppe = p.get("ppe", {})
                        if tid not in state.ppe_history:
                            state.ppe_history[tid] = {
                                cat: deque(maxlen=PPE_SMOOTH_WINDOW)
                                for cat in CATEGORIES
                            }
                        smoothed = {}
                        for cat in CATEGORIES:
                            entry  = raw_ppe.get(cat, {"status": "not_worn", "confidence": 0.0})
                            status = entry.get("status", "not_worn")
                            conf   = entry.get("confidence", 0.0)
                            state.ppe_history[tid][cat].append(status)
                            worn_votes = list(state.ppe_history[tid][cat]).count("worn")
                            final = "worn" if worn_votes >= PPE_WORN_VOTES else "not_worn"
                            smoothed[cat] = {"status": final, "confidence": conf}
                        state.ppe_smooth_state[tid] = smoothed

                # Apply smoothed state to persons for rendering
                for p in persons:
                    tid = p.get("track_id", 0)
                    if tid in state.ppe_smooth_state:
                        p["ppe"] = state.ppe_smooth_state[tid]

            work, violation_count = _render(work, persons, fps_counter.fps(), time_to_next)
            # infer is no longer needed after this point

            # Recompute current-state violation counts every frame so they
            # reflect whoever is actually in front of the camera right now.
            cur_no_helmet  = 0
            cur_no_vest    = 0
            cur_no_gloves  = 0
            cur_violations = 0
            if HAS_PPE_MODEL:
                for p in persons:
                    ppe = p.get("ppe", {})
                    h = ppe.get("helmet", {}).get("status") == "not_worn"
                    v = ppe.get("vest",   {}).get("status") == "not_worn"
                    g = ppe.get("gloves", {}).get("status") == "not_worn"
                    cur_no_helmet  += int(h)
                    cur_no_vest    += int(v)
                    cur_no_gloves  += int(g)
                    cur_violations += int(h or v or g)

            with state.stats_lock:
                state.stats["active_persons"] = len(persons)
                state.stats["cur_no_helmet"]  = cur_no_helmet
                state.stats["cur_no_vest"]    = cur_no_vest
                state.stats["cur_no_gloves"]  = cur_no_gloves
                state.stats["cur_violations"] = cur_violations

            if ppe_this_tick and HAS_PPE_MODEL:
                with state.stats_lock:
                    state.stats["total"]      += max(len(persons), 1)
                    state.stats["violations"] += min(violation_count, len(persons))

            # Violation events — fire only on status change per track
            if ppe_this_tick and HAS_PPE_MODEL:
                active_tids = {p.get("track_id") for p in persons}
                for gone in set(state.track_ppe_state.keys()) - active_tids:
                    del state.track_ppe_state[gone]

                for p in persons:
                    tid     = p.get("track_id", 0)
                    missing = frozenset(
                        cat for cat in CATEGORIES
                        if p.get("ppe", {}).get(cat, {}).get("status") == "not_worn"
                    )
                    last_missing = state.track_ppe_state.get(tid, frozenset())

                    if not missing:
                        state.track_ppe_state.pop(tid, None)
                        continue
                    if missing == last_missing:
                        continue

                    state.track_ppe_state[tid] = missing

                    event_id  = str(uuid.uuid4())
                    snap_name = f"{event_id}.jpg"
                    with state.jpeg_lock:
                        snap_bytes = state.latest_jpeg
                    if snap_bytes:
                        (SNAPSHOT_DIR / snap_name).write_bytes(snap_bytes)
                    snap_url     = f"http://localhost:8000/snapshots/{snap_name}"
                    missing_list = list(missing)

                    event = {
                        "eventId":          event_id,
                        "timestamp":        datetime.now(timezone.utc).isoformat(),
                        "type":             "violation",
                        "cameraId":         cam_id,
                        "zoneId":           state.zone,
                        "zoneRisk":         state.risk,
                        "trackId":          f"RF{tid}",
                        "violations":       missing_list,
                        "snapshotUrl":      snap_url,
                        "complianceStatus": "non-compliant",
                    }
                    event_queue.put(dict(event))
                    with state.events_lock:
                        state.live_events.insert(0, dict(event))
                        del state.live_events[100:]
                    if _event_loop:
                        asyncio.run_coroutine_threadsafe(
                            _broadcast_ws(json.dumps(event)), _event_loop
                        )
                    with state.stats_lock:
                        state.stats["no_helmet"] += missing_list.count("helmet")
                        state.stats["no_vest"]   += missing_list.count("vest")
                        state.stats["no_gloves"] += missing_list.count("gloves")

            try:
                _, buf = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, 85])
                with state.jpeg_lock:
                    state.latest_jpeg = buf.tobytes()
            except Exception as enc_err:
                print(f"[{cam_id}] encode error: {enc_err}")

    finally:
        cap.release()


def _capture_loop_watchdog(cam_cfg: dict, state: _CamState):
    """Restarts the capture loop; for RTSP cameras waits for the port first."""
    import re, socket

    def port_open(host, port, timeout=3):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(timeout)
            s.connect((host, port))
            s.close()
            return True
        except Exception:
            return False

    while True:
        # For RTSP: check port is reachable before attempting to open stream.
        # This prevents rapid hammering that causes the EZVIZ to block port 554.
        if cam_cfg.get("type") == "rtsp":
            rtsp_url = cam_cfg.get("rtsp_url", "")
            m = re.search(r'@([^:/]+):?(\d*)', rtsp_url)
            if m:
                host = m.group(1)
                port = int(m.group(2) or 554)
                while not port_open(host, port):
                    print(f"[{state.cam_id}] waiting for {host}:{port}…")
                    time.sleep(15)
                time.sleep(2)  # brief pause after port opens before connecting

        try:
            _capture_loop(cam_cfg, state)
        except Exception as e:
            print(f"[{state.cam_id}] capture loop crashed: {e} — restarting in 5s")
        time.sleep(5)


# ── MJPEG stream generator ────────────────────────────────────────────────
def _generate_frames(cam_id: str):
    state = _cam_registry.get(cam_id)
    if not state:
        return
    while True:
        with state.jpeg_lock:
            data = state.latest_jpeg
        if data:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + data + b"\r\n"
            )
        time.sleep(0.033)


# ── WebSocket helpers ─────────────────────────────────────────────────────
async def _broadcast_ws(msg: str):
    for ws in connected_clients[:]:
        try:
            await ws.send_text(msg)
        except Exception:
            if ws in connected_clients:
                connected_clients.remove(ws)


# ── Background: drain event queue → MySQL ─────────────────────────────────
async def _process_events():
    while True:
        try:
            event = event_queue.get_nowait()
            try:
                await _insert_event(event)
            except Exception:
                pass
            msg = json.dumps({k: v for k, v in event.items() if k != "_id"})
            for ws in connected_clients[:]:
                try:
                    await ws.send_text(msg)
                except Exception:
                    connected_clients.remove(ws)
        except queue.Empty:
            await asyncio.sleep(0.05)


# ── Startup: launch one capture thread per enabled camera ─────────────────
@app.on_event("startup")
async def startup():
    global _event_loop
    _event_loop = asyncio.get_event_loop()
    try:
        await _init_db()
    except Exception as e:
        print(f"[app] WARNING: MySQL init failed ({e}); events will not be persisted")
    asyncio.create_task(_process_events())

    cameras_cfg = _cfg("cameras", [])

    for cam in cameras_cfg:
        if not cam.get("enabled", True):
            print(f"[app] {cam['id']} disabled — skipping")
            continue
        cam_id = cam["id"]
        state  = _CamState(
            cam_id=cam_id,
            zone=cam.get("name", cam_id),
            risk=cam.get("risk", "medium"),
        )
        _cam_registry[cam_id] = state
        t = threading.Thread(
            target=_capture_loop_watchdog,
            args=(cam, state),
            daemon=True,
        )
        t.start()
        print(f"[app] started {cam_id} ({cam.get('name','')} · {cam.get('type','webcam')})")


@app.on_event("shutdown")
async def shutdown():
    global db_pool
    if db_pool is not None:
        db_pool.close()
        await db_pool.wait_closed()
        db_pool = None


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "status":    "PPE Detection API running",
        "ppe_model": HAS_PPE_MODEL,
        "cameras":   list(_cam_registry.keys()),
    }


@app.get("/cameras")
def get_cameras():
    """List of all configured cameras — used by dashboard to build the dropdown."""
    cameras_cfg = _cfg("cameras", [])
    return [
        {
            "id":      c["id"],
            "name":    c.get("name", c["id"]),
            "risk":    c.get("risk", "medium"),
            "type":    c.get("type", "webcam"),
            "enabled": c.get("enabled", True),
            "live":    c["id"] in _cam_registry,   # True = capture thread running
        }
        for c in cameras_cfg
    ]


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except Exception:
        if websocket in connected_clients:
            connected_clients.remove(websocket)


# ── Frame endpoints ────────────────────────────────────────────────────────

@app.get("/frame/{cam_id}")
def frame_by_cam(cam_id: str):
    """Single JPEG for a specific camera — polled by dashboard every 200 ms."""
    state = _cam_registry.get(cam_id)
    if not state:
        return Response(status_code=404)
    with state.jpeg_lock:
        data = state.latest_jpeg
    if not data:
        return Response(status_code=503)
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/frame")
def single_frame():
    """Backward-compat alias → CAM-01."""
    return frame_by_cam("CAM-01")


@app.get("/video/{cam_id}")
def video_feed(cam_id: str):
    return StreamingResponse(
        _generate_frames(cam_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/video")
def video_feed_default():
    return video_feed("CAM-01")


# ── Stats endpoints ────────────────────────────────────────────────────────

@app.get("/stats")
def get_stats():
    """Aggregate stats across all live cameras."""
    agg = {
        "total": 0, "violations": 0, "active_persons": 0,
        "cur_no_helmet": 0, "cur_no_vest": 0, "cur_no_gloves": 0, "cur_violations": 0,
    }
    for state in _cam_registry.values():
        with state.stats_lock:
            for k in agg:
                agg[k] += state.stats.get(k, 0)
    n_events   = sum(len(s.live_events) for s in _cam_registry.values())
    active     = agg["active_persons"]
    compliant  = max(0, active - agg["cur_violations"])
    compliance = round(compliant / active * 100) if active > 0 else 100
    return {
        "compliance_rate":  compliance,
        "total_violations": agg["cur_violations"],
        "no_helmet":        agg["cur_no_helmet"],
        "no_vest":          agg["cur_no_vest"],
        "no_gloves":        agg["cur_no_gloves"],
        "active_persons":   active,
        "live_events":      n_events,
    }


@app.get("/stats/{cam_id}")
def get_stats_by_cam(cam_id: str):
    """Per-camera stats — used when a specific camera is selected."""
    state = _cam_registry.get(cam_id)
    if not state:
        return Response(status_code=404)
    with state.stats_lock:
        s = dict(state.stats)
    n_events   = len(state.live_events)
    active     = s["active_persons"]
    compliant  = max(0, active - s.get("cur_violations", 0))
    compliance = round(compliant / active * 100) if active > 0 else 100
    return {
        "cam_id":           cam_id,
        "compliance_rate":  compliance,
        "total_violations": s.get("cur_violations", 0),
        "no_helmet":        s.get("cur_no_helmet",  0),
        "no_vest":          s.get("cur_no_vest",    0),
        "no_gloves":        s.get("cur_no_gloves",  0),
        "active_persons":   s["active_persons"],
        "live_events":      n_events,
    }


# ── Snapshot + events + CSV ────────────────────────────────────────────────

@app.get("/snapshots/{filename}")
def get_snapshot(filename: str):
    path = SNAPSHOT_DIR / filename
    if not path.exists() or path.suffix != ".jpg":
        return Response(status_code=404)
    return Response(
        content=path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/events/live")
def get_live_events():
    """All events from all cameras combined, newest first."""
    all_events = []
    for state in _cam_registry.values():
        with state.events_lock:
            all_events.extend(
                [{k: v for k, v in e.items() if k != "_id"} for e in state.live_events]
            )
    all_events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    return all_events[:200]


@app.get("/events/live/{cam_id}")
def get_live_events_by_cam(cam_id: str):
    """Events for a single camera."""
    state = _cam_registry.get(cam_id)
    if not state:
        return []
    with state.events_lock:
        return [{k: v for k, v in e.items() if k != "_id"} for e in state.live_events]


@app.get("/export/csv")
async def export_csv():
    all_events: list = []
    try:
        db_events = await _fetch_events(where="type <> 'entry'", limit=5000)
        all_events.extend(db_events)
    except Exception:
        pass

    seen_ids = {e.get("eventId") for e in all_events if e.get("eventId")}
    for state in _cam_registry.values():
        with state.events_lock:
            mem = [{k: v for k, v in e.items() if k != "_id"} for e in state.live_events]
        for e in mem:
            if e.get("type") == "entry":
                continue
            eid = e.get("eventId")
            if eid and eid not in seen_ids:
                all_events.append(e)
                seen_ids.add(eid)

    all_events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    lines = ["eventId,timestamp,cameraId,zoneId,zoneRisk,trackId,violationTypes,snapshotUrl,complianceStatus"]
    for e in all_events:
        viol = ",".join(e.get("violations", []))
        snap = e.get("snapshotUrl", "")
        lines.append(
            f'{e.get("eventId","")},{e.get("timestamp","")},{e.get("cameraId","CAM-01")},'
            f'{e.get("zoneId","CRUSHER-A")},{e.get("zoneRisk","high")},'
            f'{e.get("trackId","")},"{viol}",{snap},'
            f'{e.get("complianceStatus","non-compliant")}'
        )
    return Response(
        content="\n".join(lines),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ppe_violations.csv"},
    )


@app.post("/cameras/add")
async def add_camera(body: dict):
    """
    Dynamically add a new camera without restarting the backend.
    Body: { id, name, rtsp_url, risk }
    """
    cam_id   = body.get("id", "").strip().upper()
    name     = body.get("name", cam_id).strip()
    rtsp_url = body.get("rtsp_url", "").strip()
    risk     = body.get("risk", "medium")

    if not cam_id:
        return {"ok": False, "error": "id is required"}
    if not rtsp_url:
        return {"ok": False, "error": "rtsp_url is required"}
    if cam_id in _cam_registry:
        return {"ok": False, "error": f"{cam_id} already running"}

    cam_cfg = {
        "id":       cam_id,
        "name":     name,
        "type":     "rtsp",
        "rtsp_url": rtsp_url,
        "risk":     risk,
        "enabled":  True,
    }

    state = _CamState(cam_id=cam_id, zone=name, risk=risk)
    _cam_registry[cam_id] = state

    t = threading.Thread(
        target=_capture_loop_watchdog,
        args=(cam_cfg, state),
        daemon=True,
    )
    t.start()
    print(f"[app] dynamically added {cam_id} → {rtsp_url}")

    # Persist to config.yaml so it survives restart
    try:
        cameras_cfg = _cfg("cameras", [])
        if not any(c["id"] == cam_id for c in cameras_cfg):
            cameras_cfg.append(cam_cfg)
            cfg["cameras"] = cameras_cfg
            with open(BASE / "config.yaml", "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    except Exception as e:
        print(f"[app] could not persist camera to config: {e}")

    return {"ok": True, "cam_id": cam_id, "name": name}


@app.get("/events")
async def get_events():
    try:
        return await _fetch_events(limit=50)
    except Exception:
        return []
