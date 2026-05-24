from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class Projection:
    distance: float
    closest_point: Point
    segment_index: int
    segment_t: float
    progress: float
    total_length: float


def as_point(raw: Sequence[float]) -> Point:
    if len(raw) != 2:
        raise ValueError("Each point must contain exactly two coordinates.")
    x = float(raw[0])
    y = float(raw[1])
    if not (isfinite(x) and isfinite(y)):
        raise ValueError("Point coordinates must be finite numbers.")
    return x, y


def normalize_polyline(points: Sequence[Sequence[float]]) -> list[Point]:
    if len(points) < 2:
        raise ValueError("A road polyline needs at least two points.")
    normalized = [as_point(point) for point in points]
    if polyline_length(normalized) <= 0:
        raise ValueError("A road polyline must contain at least one non-zero segment.")
    return normalized


def polyline_length(points: Sequence[Sequence[float]]) -> float:
    total = 0.0
    normalized = [as_point(point) for point in points]
    for start, end in zip(normalized, normalized[1:]):
        total += hypot(end[0] - start[0], end[1] - start[1])
    return total


def project_point_to_segment(
    point: Sequence[float], start: Sequence[float], end: Sequence[float]
) -> tuple[float, Point, float]:
    px, py = as_point(point)
    ax, ay = as_point(start)
    bx, by = as_point(end)
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return hypot(px - ax, py - ay), (ax, ay), 0.0

    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    closest = (ax + t * dx, ay + t * dy)
    distance = hypot(px - closest[0], py - closest[1])
    return distance, closest, t


def project_point_to_polyline(
    point: Sequence[float], points: Sequence[Sequence[float]]
) -> Projection:
    normalized = normalize_polyline(points)
    best: Projection | None = None
    progress_before = 0.0
    total_length = polyline_length(normalized)

    for index, (start, end) in enumerate(zip(normalized, normalized[1:])):
        segment_length = hypot(end[0] - start[0], end[1] - start[1])
        if segment_length == 0:
            continue
        distance, closest, t = project_point_to_segment(point, start, end)
        progress = progress_before + t * segment_length
        candidate = Projection(
            distance=distance,
            closest_point=closest,
            segment_index=index,
            segment_t=t,
            progress=progress,
            total_length=total_length,
        )
        if best is None or candidate.distance < best.distance:
            best = candidate
        progress_before += segment_length

    if best is None:
        raise ValueError("A road polyline must contain at least one non-zero segment.")
    return best


def point_to_polyline_distance(
    point: Sequence[float], points: Sequence[Sequence[float]]
) -> float:
    return project_point_to_polyline(point, points).distance


def is_inside_road(
    point: Sequence[float], points: Sequence[Sequence[float]], road_width: float
) -> bool:
    if road_width <= 0:
        raise ValueError("road_width must be positive.")
    return point_to_polyline_distance(point, points) <= road_width / 2.0 + 1e-9
