import pytest

from app.env.geometry import is_inside_road, point_to_polyline_distance, project_point_to_polyline


def test_point_to_polyline_distance_and_progress() -> None:
    projection = project_point_to_polyline([5, 3], [[0, 0], [10, 0]])

    assert projection.distance == pytest.approx(3.0)
    assert projection.closest_point == pytest.approx((5.0, 0.0))
    assert projection.progress == pytest.approx(5.0)
    assert projection.total_length == pytest.approx(10.0)
    assert point_to_polyline_distance([5, 3], [[0, 0], [10, 0]]) == pytest.approx(3.0)


def test_inside_and_outside_road() -> None:
    points = [[0, 0], [10, 0]]

    assert is_inside_road([4, 0.9], points, road_width=2.0)
    assert is_inside_road([4, 1.0], points, road_width=2.0)
    assert not is_inside_road([4, 1.1], points, road_width=2.0)
