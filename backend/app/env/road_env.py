from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from app.env.geometry import (
    is_inside_road,
    normalize_polyline,
    project_point_to_polyline,
)
from app.env.rewards import RewardConfig


@dataclass
class RoadConfig:
    points: list[list[float]] = field(
        default_factory=lambda: [
            [20.0, 120.0],
            [150.0, 95.0],
            [280.0, 165.0],
            [420.0, 155.0],
            [560.0, 250.0],
        ]
    )
    road_width: float = 42.0
    max_steps: int = 300
    goal_radius: float = 12.0
    dt: float = 0.15
    acceleration_scale: float = 16.0
    max_speed: float = 34.0
    start_noise: float = 0.0

    def __post_init__(self) -> None:
        self.points = [[float(x), float(y)] for x, y in normalize_polyline(self.points)]
        self.road_width = float(self.road_width)
        if self.road_width <= 0:
            raise ValueError("road_width must be positive.")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if self.goal_radius <= 0:
            raise ValueError("goal_radius must be positive.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def with_updates(
        self,
        *,
        points: Sequence[Sequence[float]] | None = None,
        road_width: float | None = None,
    ) -> "RoadConfig":
        data = self.to_dict()
        if points is not None:
            data["points"] = [[float(x), float(y)] for x, y in normalize_polyline(points)]
        if road_width is not None:
            data["road_width"] = float(road_width)
        return RoadConfig(**data)


class RoadEnv:
    observation_dim = 10
    action_dim = 2

    def __init__(
        self,
        road_config: RoadConfig | None = None,
        reward_config: RewardConfig | None = None,
        seed: int | None = None,
        start_noise_override: float | None = None,
        initial_velocity_noise: float = 0.0,
    ) -> None:
        self.road_config = road_config or RoadConfig()
        self.reward_config = reward_config or RewardConfig()
        self.rng = np.random.default_rng(seed)
        self.start_noise_override = start_noise_override
        self.initial_velocity_noise = float(initial_velocity_noise)
        self.position = np.zeros(2, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.latest_reward = 0.0
        self.latest_done = False
        self.latest_info: dict[str, object] = {}
        self.trail: list[list[float]] = []
        self.reset()

    @property
    def road_points(self) -> list[list[float]]:
        return self.road_config.points

    @property
    def half_width(self) -> float:
        return self.road_config.road_width / 2.0

    def reset(self) -> np.ndarray:
        start = np.array(self.road_config.points[0], dtype=np.float32)
        start_noise = (
            self.start_noise_override
            if self.start_noise_override is not None
            else self.road_config.start_noise
        )
        if start_noise > 0:
            start = self._sample_start(start, start_noise)
        self.position = start
        self.velocity = np.zeros(2, dtype=np.float32)
        if self.initial_velocity_noise > 0:
            self.velocity = self.rng.normal(
                0.0, self.initial_velocity_noise, size=2
            ).astype(np.float32)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.latest_reward = 0.0
        self.latest_done = False
        self.latest_info = {"termination": None}
        self.trail = [self.position.astype(float).tolist()]
        return self.observation()

    def _sample_start(self, start: np.ndarray, start_noise: float) -> np.ndarray:
        for _ in range(20):
            candidate = start + self.rng.normal(0.0, start_noise, size=2).astype(
                np.float32
            )
            if is_inside_road(
                candidate, self.road_config.points, self.road_config.road_width
            ):
                return candidate
        return start

    def _projection(self):
        return project_point_to_polyline(self.position, self.road_config.points)

    def _finish_line_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = [
            np.array(point, dtype=np.float32) for point in self.road_config.points
        ]
        goal = points[-1]
        for previous in reversed(points[:-1]):
            direction = goal - previous
            length = float(np.linalg.norm(direction))
            if length > 0:
                tangent = direction / length
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
                return goal, tangent, normal
        raise ValueError("A road polyline must contain at least one non-zero segment.")

    def _finish_line_measure(self, point: np.ndarray) -> tuple[float, float]:
        goal, tangent, normal = self._finish_line_basis()
        relative = point.astype(np.float32) - goal
        forward = float(np.dot(relative, tangent))
        lateral = abs(float(np.dot(relative, normal)))
        return forward, lateral

    def _crossed_finish_line(
        self, previous_position: np.ndarray, current_position: np.ndarray
    ) -> tuple[bool, float, float]:
        previous_forward, _ = self._finish_line_measure(previous_position)
        current_forward, current_lateral = self._finish_line_measure(current_position)
        if current_forward < 0.0:
            return False, current_forward, current_lateral

        forward_delta = current_forward - previous_forward
        if abs(forward_delta) < 1e-9:
            return False, current_forward, current_lateral

        crossing_t = -previous_forward / forward_delta
        if crossing_t < -1e-9 or crossing_t > 1.0 + 1e-9:
            return False, current_forward, current_lateral

        crossing_t = float(np.clip(crossing_t, 0.0, 1.0))
        crossing_point = previous_position + (
            current_position - previous_position
        ) * crossing_t
        _, crossing_lateral = self._finish_line_measure(crossing_point)
        return (
            crossing_lateral <= self.half_width + 1e-9,
            current_forward,
            current_lateral,
        )

    def observation(self) -> np.ndarray:
        projection = self._projection()
        start = np.array(self.road_config.points[0], dtype=np.float32)
        goal = np.array(self.road_config.points[-1], dtype=np.float32)
        goal_delta = goal - self.position
        margin_to_edge = self.half_width - projection.distance
        remaining_progress = max(projection.total_length - projection.progress, 0.0)
        path_scale = max(projection.total_length, 1.0)
        edge_scale = max(self.half_width, 1.0)
        speed_scale = max(self.road_config.max_speed, 1.0)
        relative_position = self.position - start
        return np.array(
            [
                relative_position[0] / path_scale,
                relative_position[1] / path_scale,
                self.velocity[0] / speed_scale,
                self.velocity[1] / speed_scale,
                goal_delta[0] / path_scale,
                goal_delta[1] / path_scale,
                projection.distance / edge_scale,
                margin_to_edge / edge_scale,
                projection.progress / path_scale,
                remaining_progress / path_scale,
            ],
            dtype=np.float32,
        )

    def state_dict(self) -> dict[str, object]:
        projection = self._projection()
        goal = np.array(self.road_config.points[-1], dtype=np.float32)
        return {
            "x": float(self.position[0]),
            "y": float(self.position[1]),
            "vx": float(self.velocity[0]),
            "vy": float(self.velocity[1]),
            "goal_dx": float(goal[0] - self.position[0]),
            "goal_dy": float(goal[1] - self.position[1]),
            "distance_to_centerline": float(projection.distance),
            "margin_to_edge": float(self.half_width - projection.distance),
            "progress_along_path": float(projection.progress),
            "remaining_progress": float(
                max(projection.total_length - projection.progress, 0.0)
            ),
            "inside_road": bool(
                is_inside_road(
                    self.position, self.road_config.points, self.road_config.road_width
                )
            ),
            "steps": self.steps,
        }

    def step(self, action: Sequence[float]) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (2,):
            raise ValueError("Action must be a two-element [ax, ay] vector.")
        clipped_action = np.clip(action_array, -1.0, 1.0)

        previous_position = self.position.copy()
        previous_projection = self._projection()
        previous_action = self.prev_action.copy()

        self.velocity += clipped_action * self.road_config.acceleration_scale * self.road_config.dt
        speed = float(np.linalg.norm(self.velocity))
        if speed > self.road_config.max_speed:
            self.velocity *= self.road_config.max_speed / speed
            speed = self.road_config.max_speed

        self.position += self.velocity * self.road_config.dt
        self.steps += 1

        projection = self._projection()
        progress_delta = projection.progress - previous_projection.progress
        distance_to_goal = float(
            np.linalg.norm(
                np.array(self.road_config.points[-1], dtype=np.float32) - self.position
            )
        )
        success, finish_line_distance, finish_line_lateral = self._crossed_finish_line(
            previous_position, self.position
        )
        inside = projection.distance <= self.half_width + 1e-9
        crash = (not success) and (not inside)
        timeout = (
            self.steps >= self.road_config.max_steps and not success and not crash
        )

        smoothness = float(np.linalg.norm(clipped_action - previous_action))
        reward_config = self.reward_config
        reward = (
            reward_config.step_penalty
            + reward_config.progress_reward_weight * progress_delta
            + reward_config.centerline_penalty_weight * projection.distance
            + reward_config.speed_penalty_weight * speed
            + reward_config.smoothness_penalty_weight * smoothness
        )
        if success:
            reward += reward_config.goal_reward
        if crash:
            reward += reward_config.crash_penalty

        done = success or crash or timeout
        termination = "success" if success else "crash" if crash else "timeout" if timeout else None

        self.prev_action = clipped_action
        self.latest_reward = float(reward)
        self.latest_done = bool(done)
        self.latest_info = {
            "termination": termination,
            "success": success,
            "crash": crash,
            "timeout": timeout,
            "inside_road": inside,
            "clipped_action": clipped_action.astype(float).tolist(),
            "progress_delta": float(progress_delta),
            "distance_to_goal": distance_to_goal,
            "finish_line_distance": finish_line_distance,
            "finish_line_lateral": finish_line_lateral,
            "crossed_finish_line": success,
            "distance_to_centerline": float(projection.distance),
            "margin_to_edge": float(self.half_width - projection.distance),
            "speed": speed,
            "smoothness": smoothness,
            "episode_length": self.steps,
        }
        self.trail.append(self.position.astype(float).tolist())
        self.trail = self.trail[-500:]

        return self.observation(), self.latest_reward, self.latest_done, self.latest_info
