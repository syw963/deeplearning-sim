from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class RewardConfig:
    goal_reward: float = 100.0
    crash_penalty: float = -100.0
    progress_reward_weight: float = 5.0
    centerline_penalty_weight: float = -1.0
    step_penalty: float = -0.01
    speed_penalty_weight: float = -0.05
    smoothness_penalty_weight: float = -0.02

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def update(self, values: dict[str, float | None]) -> "RewardConfig":
        data = self.to_dict()
        for key, value in values.items():
            if value is not None and key in data:
                data[key] = float(value)
        return RewardConfig(**data)
