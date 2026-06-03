"""Detector wrapper. Local person detection + pluggable PPE backend (local or Roboflow)."""

from typing import Dict, List
from ultralytics import YOLO


class PPEDetector:
    def __init__(self,
                 person_model_path: str,
                 ppe_backend,                       # YOLO instance OR RoboflowPPEDetector instance
                 confidence_threshold: float = 0.4,
                 iou_threshold: float = 0.45,
                 ppe_is_remote: bool = False):
        self.person_model = YOLO(person_model_path)
        self.ppe_backend = ppe_backend
        self.conf = confidence_threshold
        self.iou = iou_threshold
        self.ppe_is_remote = ppe_is_remote

        self.person_classes: Dict[int, str] = self.person_model.names
        if ppe_is_remote:
            self.ppe_classes = ppe_backend.ppe_classes
        else:
            self.ppe_classes = ppe_backend.names

    def predict(self, frame) -> Dict[str, List[dict]]:
        persons, ppe_items = [], []

        # ---- Person detection (always local) ----
        p_res = self.person_model.predict(
            frame, conf=self.conf, iou=self.iou, verbose=False
        )[0]
        for box in p_res.boxes:
            cls_id = int(box.cls[0])
            name = self.person_classes.get(cls_id, str(cls_id))
            if name.lower() == "person":
                persons.append({
                    "bbox": tuple(box.xyxy[0].tolist()),
                    "conf": float(box.conf[0]),
                    "class": name,
                })

        # ---- PPE detection (local or remote) ----
        if self.ppe_is_remote:
            ppe_items = self.ppe_backend.predict(frame)
        else:
            ppe_res = self.ppe_backend.predict(
                frame, conf=self.conf, iou=self.iou, verbose=False
            )[0]
            for box in ppe_res.boxes:
                cls_id = int(box.cls[0])
                name = self.ppe_classes.get(cls_id, str(cls_id))
                ppe_items.append({
                    "bbox": tuple(box.xyxy[0].tolist()),
                    "conf": float(box.conf[0]),
                    "class": name,
                })

        return {"persons": persons, "ppe": ppe_items}