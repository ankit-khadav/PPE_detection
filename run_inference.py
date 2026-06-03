import sys
import time
from pathlib import Path
 
import cv2
import yaml
from ultralytics import YOLO
 
# Allow `from src.postprocess import ...` even if you keep postprocess.py at root
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
 
try:
    from src.postprocess import assign_ppe_to_persons, CATEGORIES
except ImportError:
    from postprocess import assign_ppe_to_persons, CATEGORIES
 
 
# -------------------------- config helpers --------------------------
 
def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}
 
 
def cfg_get(d: dict, dotted: str, default=None):
    """cfg_get(cfg, 'models.ppe_detector_local', 'fallback')"""
    cur = d
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur
 
 
# -------------------------- rendering --------------------------
 
COLOR_OK     = (60, 200, 60)
COLOR_WARN   = (40, 165, 255)
COLOR_BAD    = (60, 60, 220)
COLOR_NA     = (180, 180, 180)
COLOR_PANEL  = (30, 30, 30)
COLOR_TEXT   = (240, 240, 240)
 
 
def _status_color(status: str):
    if status == "worn":
        return COLOR_OK
    if status == "not_worn":
        return COLOR_BAD
    return COLOR_NA
 
 
def _person_color(per_person):
    statuses = [v.get("status", "unknown") for v in per_person.values()]
    if any(s == "not_worn" for s in statuses):
        return COLOR_BAD
    if any(s == "unknown" for s in statuses):
        return COLOR_WARN
    return COLOR_OK
 
 
def _draw_label(frame, x, y, text, color, scale=0.5, thickness=1, pad=4):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(frame, (x, y - th - pad * 2), (x + tw + pad * 2, y), color, -1)
    cv2.putText(frame, text, (x + pad, y - pad),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
 
 
def render(frame, persons, ppe_detections, fps, ppe_interval, time_to_next_ppe):
    overlay = frame.copy()
    h, w = frame.shape[:2]
 
    # faint raw PPE boxes
    for d in ppe_detections:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (200, 200, 200), 1)
 
    violations = 0
    for i, p in enumerate(persons):
        x1, y1, x2, y2 = p["bbox"]
        per_person = p.get("ppe", {})
        color = _person_color(per_person)
        if color == COLOR_BAD:
            violations += 1
 
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        _draw_label(overlay, x1, y1, f"Worker {i + 1}", color, scale=0.55)
 
        # status panel: helmet / vest / mask
        panel_lines = []
        for cat in CATEGORIES:
            entry = per_person.get(cat, {"status": "unknown"})
            status = entry.get("status", "unknown")
            tag = {"worn": "WORN", "not_worn": "MISSING", "unknown": "N/A"}.get(status, "N/A")
            panel_lines.append((cat.upper(), tag, _status_color(status)))
 
        line_h  = 22
        panel_w = 150
        panel_h = line_h * len(panel_lines) + 8
        px = min(x2 + 6, w - panel_w - 6)
        py = max(y1, 6)
        cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), COLOR_PANEL, -1)
        for j, (cat, tag, c) in enumerate(panel_lines):
            yy = py + 18 + j * line_h
            cv2.putText(overlay, cat, (px + 8, yy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)
            cv2.putText(overlay, tag, (px + 80, yy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
 
    # global summary panel — top left
    summary_h = 90
    summary_w = 280
    cv2.rectangle(overlay, (10, 10), (10 + summary_w, 10 + summary_h), COLOR_PANEL, -1)
    cv2.putText(overlay, f"Workers:    {len(persons)}", (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1, cv2.LINE_AA)
    cv2.putText(overlay, f"Violations: {violations}", (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                COLOR_BAD if violations else COLOR_OK, 1, cv2.LINE_AA)
    cv2.putText(overlay, f"FPS: {fps:.1f}",
                (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)
    # countdown to next analysis tick
    next_label = (
        "Analyzing..." if time_to_next_ppe <= 0.05
        else f"Next analysis in {time_to_next_ppe:0.1f}s"
    )
    cv2.putText(overlay, next_label, (20, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                COLOR_WARN if time_to_next_ppe <= 0.05 else COLOR_TEXT,
                1, cv2.LINE_AA)
 
    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, dst=frame)
    return frame
 
 
# -------------------------- main --------------------------
 
def _state_summary(persons):
    if not persons:
        return "no_workers"
    parts = []
    for i, p in enumerate(persons):
        per = p.get("ppe", {})
        # h=w/v=w/m=u  (worn/not_worn/unknown → w/n/u)
        s = "/".join(
            f"{cat[0]}={per.get(cat, {}).get('status', 'unknown')[0]}"
            for cat in CATEGORIES
        )
        parts.append(f"W{i + 1}({s})")
    return ", ".join(parts)
 
 
def _run_ppe_inference(model, frame, conf, iou):
    """Run PPE model on full frame. Returns list of detection dicts."""
    res = model(frame, conf=conf, iou=iou, verbose=False)
    out = []
    if not res:
        return out
    names = res[0].names  # dict[int -> str]
    for box in res[0].boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0].item())
        out.append({
            "bbox": (x1, y1, x2, y2),
            "confidence": float(box.conf[0].item()),
            "class_name": names.get(cls_id, f"class_{cls_id}"),
        })
    return out
 
 
def _run_person_inference(model, frame, conf, iou):
    """Run person model. Filters to person class (id 0 in COCO)."""
    res = model(frame, conf=conf, iou=iou, classes=[0], verbose=False)
    out = []
    if not res:
        return out
    for box in res[0].boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        out.append({
            "bbox": (x1, y1, x2, y2),
            "confidence": float(box.conf[0].item()),
        })
    return out
 
 
def main():
    cfg = load_config("config.yaml")
 
    # ----- model paths -----
    person_path = cfg_get(cfg, "models.person_detector",
                          "models/pretrained/yolov8n.pt")
    ppe_path    = cfg_get(cfg, "models.ppe_detector_local",
                          cfg_get(cfg, "models.ppe_detector",
                                  "models/pretrained/ppe_full.pt"))
 
    # ----- inference settings -----
    conf_thr = float(cfg.get("confidence_threshold", 0.30))
    iou_thr  = float(cfg.get("iou_threshold", 0.45))
    infer_missing = bool(cfg.get("infer_missing_when_absent", False))
 
    # ----- throttling settings (NEW) -----
    ppe_interval     = float(cfg.get("ppe_inference_interval", 1.0))   # seconds between PPE runs
    log_min_interval = float(cfg.get("log_min_interval", 2.0))         # min seconds between console logs
 
    # ----- camera -----
    cam_cfg   = cfg.get("camera", {}) or {}
    cam_index = int(cam_cfg.get("index", 0))
    cap_w     = int(cam_cfg.get("width", 1280))
    cap_h     = int(cam_cfg.get("height", 720))
 
    print(f"[run] loading person detector: {person_path}")
    person_model = YOLO(person_path)
 
    print(f"[run] loading PPE detector:    {ppe_path}")
    ppe_model = YOLO(ppe_path)
 
    # Print PPE class list once so the user can sanity-check labels
    try:
        names = ppe_model.model.names if hasattr(ppe_model, "model") else ppe_model.names
        print(f"[run] PPE classes ({len(names)}): "
              f"{[names[k] for k in sorted(names)]}")
    except Exception:
        pass
 
    print(f"[run] PPE inference every {ppe_interval:.2f}s, "
          f"console logs every >={log_min_interval:.2f}s on state change")
 
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cap_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
    if not cap.isOpened():
        print(f"ERROR: could not open camera index {cam_index}")
        sys.exit(1)
 
    print("[run] press ESC or 'q' to quit")
 
    # state for throttling
    last_ppe_run_t   = 0.0
    last_log_t       = 0.0
    last_logged_state = None
    cached_ppe       = []   # last raw PPE detections (reused between inferences)
 
    t_prev = time.time()
    fps = 0.0
 
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[run] camera read failed; exiting")
            break
 
        now = time.time()
 
        # 1) person detection — every frame (cheap, keeps boxes responsive)
        persons = _run_person_inference(person_model, frame, conf_thr, iou_thr)
 
        # 2) PPE detection — throttled
        time_since_ppe = now - last_ppe_run_t
        time_to_next   = max(0.0, ppe_interval - time_since_ppe)
        if time_since_ppe >= ppe_interval:
            cached_ppe     = _run_ppe_inference(ppe_model, frame, conf_thr, iou_thr)
            last_ppe_run_t = now
            time_to_next   = ppe_interval
 
        # 3) match PPE → persons (uses the most recent cached PPE detections)
        persons = assign_ppe_to_persons(
            {"persons": persons, "ppe": cached_ppe},
            infer_missing_when_absent=infer_missing,
        )
 
        # 4) FPS smoothing
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
 
        # 5) throttled console state log
        state = _state_summary(persons)
        if state != last_logged_state and (now - last_log_t) >= log_min_interval:
            print(f"[run] {state}")
            last_logged_state = state
            last_log_t = now
 
        # 6) render and show
        render(frame, persons, cached_ppe, fps, ppe_interval, time_to_next)
        cv2.imshow("PPE Detection (helmet / vest / mask)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord('q'):
            break
 
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    main()