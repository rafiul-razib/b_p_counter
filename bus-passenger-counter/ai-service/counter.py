"""
Virtual line crossing counter for tracked passengers.

Supports a rotated counting line. IN = cross from outside → inside.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class CrossingEvent(Enum):
    """Direction of a line crossing."""

    IN = "IN"
    OUT = "OUT"


@dataclass
class CountingLine:
    """Line segment for entry/exit detection."""

    x1: int
    y1: int
    x2: int
    y2: int

    def side(self, x: float, y: float) -> int:
        """+1 or -1 = side of line; 0 = on the line."""
        cross = (x - self.x1) * (self.y2 - self.y1) - (y - self.y1) * (self.x2 - self.x1)
        if cross > 0:
            return 1
        if cross < 0:
            return -1
        return 0

    def normal_vector(self) -> tuple[float, float]:
        """Unit normal pointing toward the 'inside' (-1 side)."""
        dx = float(self.x2 - self.x1)
        dy = float(self.y2 - self.y1)
        length = math.hypot(dx, dy) or 1.0
        return -dy / length, dx / length


def counting_line_from_angle(
    frame_width: int,
    frame_height: int,
    angle_deg: float,
    *,
    center_x: int | None = None,
    center_y: int | None = None,
    length: int | None = None,
) -> CountingLine:
    """Build a counting line through the frame center at the given angle."""
    cx = center_x if center_x is not None else frame_width // 2
    cy = center_y if center_y is not None else frame_height // 2
    span = length if length is not None else int(math.hypot(frame_width, frame_height))

    rad = math.radians(angle_deg)
    half = span / 2.0
    x1 = int(cx - half * math.cos(rad))
    y1 = int(cy - half * math.sin(rad))
    x2 = int(cx + half * math.cos(rad))
    y2 = int(cy + half * math.sin(rad))
    return CountingLine(x1, y1, x2, y2)


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    def orient(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p1, p2, p3)
    o2 = orient(p1, p2, p4)
    o3 = orient(p3, p4, p1)
    o4 = orient(p3, p4, p2)

    if o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0:
        return False

    return (o1 * o2 < 0) and (o3 * o4 < 0)


class LineCounter:
    """
    Detects when a track crosses a line segment.

    Uses side-change detection (reliable) plus path/line intersection (fast moves).
    """

    def __init__(self, line: CountingLine, *, in_positive_to_negative: bool = True):
        self.line = line
        self.in_positive_to_negative = in_positive_to_negative
        self._prev_centers: dict[int, tuple[float, float]] = {}
        self._last_side: dict[int, int] = {}
        self._missing_frames: dict[int, int] = {}

    def set_line(self, line: CountingLine) -> None:
        self.line = line

    def swap_direction(self) -> None:
        """Flip which crossing direction counts as IN vs OUT."""
        self.in_positive_to_negative = not self.in_positive_to_negative

    def _event_for_sides(self, from_side: int, to_side: int) -> CrossingEvent | None:
        if from_side == 1 and to_side == -1:
            return (
                CrossingEvent.IN
                if self.in_positive_to_negative
                else CrossingEvent.OUT
            )
        if from_side == -1 and to_side == 1:
            return (
                CrossingEvent.OUT
                if self.in_positive_to_negative
                else CrossingEvent.IN
            )
        return None

    def update(self, track_id: int, center_x: float, center_y: float) -> CrossingEvent | None:
        prev = self._prev_centers.get(track_id)
        curr_side = self.line.side(center_x, center_y)

        if prev is None:
            self._prev_centers[track_id] = (center_x, center_y)
            if curr_side != 0:
                self._last_side[track_id] = curr_side
            self._missing_frames[track_id] = 0
            return None

        prev_x, prev_y = prev
        prev_side = self._last_side.get(track_id, self.line.side(prev_x, prev_y))

        line_p1 = (float(self.line.x1), float(self.line.y1))
        line_p2 = (float(self.line.x2), float(self.line.y2))
        path_crosses = _segments_intersect(
            (prev_x, prev_y),
            (center_x, center_y),
            line_p1,
            line_p2,
        )

        event: CrossingEvent | None = None

        # Reliable: person moved from one side of the line to the other
        if prev_side != 0 and curr_side != 0 and prev_side != curr_side:
            event = self._event_for_sides(prev_side, curr_side)

        # Fast motion: path crosses line but side flicker may have been missed
        elif path_crosses:
            start_side = self.line.side(prev_x, prev_y)
            end_side = curr_side
            if start_side == 0:
                start_side = prev_side
            if end_side == 0:
                end_side = self._last_side.get(track_id, 0)
            if start_side != 0 and end_side != 0 and start_side != end_side:
                event = self._event_for_sides(start_side, end_side)
            else:
                # Infer direction from motion vs line normal
                nx, ny = self.line.normal_vector()
                motion = (center_x - prev_x, center_y - prev_y)
                dot = motion[0] * nx + motion[1] * ny
                if dot < 0:
                    event = (
                        CrossingEvent.IN
                        if self.in_positive_to_negative
                        else CrossingEvent.OUT
                    )
                elif dot > 0:
                    event = (
                        CrossingEvent.OUT
                        if self.in_positive_to_negative
                        else CrossingEvent.IN
                    )

        self._prev_centers[track_id] = (center_x, center_y)
        if curr_side != 0:
            self._last_side[track_id] = curr_side
        self._missing_frames[track_id] = 0

        return event

    def remove_stale_ids(self, active_ids: set[int], *, max_missing_frames: int = 45) -> None:
        """
        Keep track state for a short time after ByteTrack misses an ID.

        Immediate removal makes counting unreliable when a person is briefly
        occluded or the stream drops frames near the counting line.
        """
        missing = set(self._prev_centers.keys()) - active_ids
        for track_id in missing:
            self._missing_frames[track_id] = self._missing_frames.get(track_id, 0) + 1

        stale = {
            track_id
            for track_id, missing_count in self._missing_frames.items()
            if missing_count > max_missing_frames
        }
        for track_id in stale:
            self._prev_centers.pop(track_id, None)
            self._last_side.pop(track_id, None)
            self._missing_frames.pop(track_id, None)


class PassengerCounter:
    """Aggregates IN/OUT events into live passenger count and totals."""

    def __init__(
        self,
        line: CountingLine,
        *,
        in_positive_to_negative: bool = True,
        point_mode: str = "bottom",
    ):
        self.line_counter = LineCounter(line, in_positive_to_negative=in_positive_to_negative)
        self.current_count = 0
        self.total_entries = 0
        self.total_exits = 0
        self.point_mode = point_mode

    def set_line(self, line: CountingLine) -> None:
        self.line_counter.set_line(line)

    def swap_direction(self) -> None:
        self.line_counter.swap_direction()

    def _counting_point(self, person) -> tuple[float, float]:
        """
        Use bottom-center by default because it matches a real door/floor line
        better than the bounding-box center.
        """
        if self.point_mode == "center":
            return person.center_x, person.center_y
        return person.bottom_x, person.bottom_y

    def process_tracks(
        self, tracks: list, active_ids: set[int] | None = None
    ) -> list[tuple[int, CrossingEvent]]:
        if active_ids is None:
            active_ids = {t.track_id for t in tracks}

        self.line_counter.remove_stale_ids(active_ids)

        crossings: list[tuple[int, CrossingEvent]] = []

        for person in tracks:
            point_x, point_y = self._counting_point(person)
            event = self.line_counter.update(person.track_id, point_x, point_y)
            if event is None:
                continue

            crossings.append((person.track_id, event))

            if event == CrossingEvent.IN:
                self.current_count += 1
                self.total_entries += 1
            elif event == CrossingEvent.OUT:
                self.current_count = max(0, self.current_count - 1)
                self.total_exits += 1

        return crossings
