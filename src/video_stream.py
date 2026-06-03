"""OpenCV video capture wrapper. Supports webcam / RTSP / file."""

import cv2


class VideoStream:
    def __init__(self, source_cfg: dict):
        src_type = source_cfg.get("type", "webcam")
        if src_type == "webcam":
            src = source_cfg.get("webcam_index", 0)
        elif src_type == "rtsp":
            src = source_cfg.get("rtsp_url", "")
            if not src:
                raise ValueError("rtsp_url is empty in config")
        elif src_type == "file":
            src = source_cfg.get("video_path", "")
            if not src:
                raise ValueError("video_path is empty in config")
        else:
            raise ValueError(f"Unknown source type: {src_type}")

        self.source = src
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {src}")

    def frames(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame

    def release(self):
        self.cap.release()