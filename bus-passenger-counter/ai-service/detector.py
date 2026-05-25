"""
Person detection using Ultralytics YOLOv8.

Only the COCO "person" class (id 0) is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

# COCO dataset class index for "person"
PERSON_CLASS_ID = 0


@dataclass
class Detection:
    """A single person bounding box from one frame."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


class PersonDetector:
    """Wraps YOLOv8 for person-only detection on BGR frames."""

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        """
        Load the YOLO model. The weights file is downloaded on first run if missing.

        Args:
            model_path: Path or name of the YOLO weights (default: yolov8n.pt).
            conf_threshold: Minimum confidence for a detection.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run detection on one frame and return person boxes only.

        Args:
            frame: BGR image (numpy array).

        Returns:
            List of Detection objects. Empty list if no people are found.
        """
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )

        detections: list[Detection] = []

        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            detections.append(
                Detection(
                    x1=int(xyxy[0]),
                    y1=int(xyxy[1]),
                    x2=int(xyxy[2]),
                    y2=int(xyxy[3]),
                    confidence=conf,
                )
            )

        return detections
