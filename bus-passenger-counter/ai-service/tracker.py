"""
Multi-object tracking with ByteTrack via Ultralytics YOLO.

Assigns a temporary tracking ID to each detected person.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from detector import PERSON_CLASS_ID


@dataclass
class TrackedPerson:
    """One person with a stable tracking ID for the current frame."""

    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def bottom_x(self) -> float:
        """Bottom-center x coordinate, useful for line counting."""
        return self.center_x

    @property
    def bottom_y(self) -> float:
        """Bottom-center y coordinate, roughly where the person touches the floor."""
        return float(self.y2)


class PersonTracker:
    """
    Runs YOLO detect + ByteTrack on each frame.

    Uses persist=True so IDs stay consistent across frames.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.3,
        imgsz: int = 416,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

    def update(self, frame: np.ndarray) -> list[TrackedPerson]:
        """
        Detect and track people in one frame.

        Args:
            frame: BGR image.

        Returns:
            List of TrackedPerson. May be empty if nobody is visible or
            no track ID has been assigned yet.
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            classes=[PERSON_CLASS_ID],
            imgsz=self.imgsz,
            verbose=False,
        )

        tracked: list[TrackedPerson] = []

        if not results:
            return tracked

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return tracked

        for box in boxes:
            # ByteTrack may not assign an ID on the first frame for a detection
            if box.id is None:
                continue

            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            track_id = int(box.id[0].cpu().numpy())

            tracked.append(
                TrackedPerson(
                    track_id=track_id,
                    x1=int(xyxy[0]),
                    y1=int(xyxy[1]),
                    x2=int(xyxy[2]),
                    y2=int(xyxy[3]),
                    confidence=conf,
                )
            )

        return tracked
