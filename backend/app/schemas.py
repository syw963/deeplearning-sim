from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class RoadPayload(BaseModel):
    points: list[list[float]] = Field(min_length=2)
    road_width: float = Field(gt=0)

    @field_validator("points")
    @classmethod
    def validate_points(cls, points: list[list[float]]) -> list[list[float]]:
        for point in points:
            if len(point) != 2:
                raise ValueError("Each road point must be [x, y].")
        return points


class RewardPayload(BaseModel):
    goal_reward: float | None = None
    crash_penalty: float | None = None
    progress_reward_weight: float | None = None
    centerline_penalty_weight: float | None = None
    step_penalty: float | None = None
    speed_penalty_weight: float | None = None
    smoothness_penalty_weight: float | None = None


class ModelPathPayload(BaseModel):
    path: str = "models/ppo_agent.pt"


class TrainingStepPayload(BaseModel):
    rollout_steps: int | None = Field(default=None, gt=0, le=4096)


class EvaluatePayload(BaseModel):
    max_steps: int | None = Field(default=None, gt=0, le=5000)


class AgentCountPayload(BaseModel):
    count: int = Field(ge=1, le=32)
