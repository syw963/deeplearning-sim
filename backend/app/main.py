from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.env import RewardConfig, RoadConfig, RoadEnv
from app.rl import PPOAgent, PPOConfig
from app.schemas import (
    AgentCountPayload,
    EvaluatePayload,
    ModelPathPayload,
    RewardPayload,
    RoadPayload,
    TrainingStepPayload,
)


MAX_VISUAL_AGENTS = 32


class DemoController:
    def __init__(self) -> None:
        self.road_config = RoadConfig()
        self.reward_config = RewardConfig()
        self.ppo_config = PPOConfig()
        self.env = RoadEnv(self.road_config, self.reward_config)
        self.agent = PPOAgent(self.env.observation_dim, self.env.action_dim, self.ppo_config)
        self.agent_count = 1
        self.visual_envs: list[RoadEnv] = []
        self.status = "idle"
        self.training_updates = 0
        self.total_episodes = 0
        self.successes = 0
        self.crashes = 0
        self.episode_lengths: list[int] = []
        self.latest_reward = 0.0
        self.latest_training_metrics: dict[str, Any] = {}
        self.evaluation_trajectory: list[list[float]] = []
        self.reset_visual_envs()

    def config(self) -> dict[str, object]:
        return {
            "road": self.road_config.to_dict(),
            "reward": self.reward_config.to_dict(),
            "ppo": self.ppo_config.__dict__,
            "simulation": {
                "agent_count": self.agent_count,
                "max_agent_count": MAX_VISUAL_AGENTS,
            },
        }

    def reset_visual_envs(self) -> None:
        start_noise = min(self.road_config.road_width * 0.18, 6.0)
        initial_velocity_noise = min(self.road_config.max_speed * 0.06, 2.0)
        self.visual_envs = [
            RoadEnv(
                self.road_config,
                self.reward_config,
                seed=10_000 + index,
                start_noise_override=start_noise,
                initial_velocity_noise=initial_velocity_noise,
            )
            for index in range(self.agent_count)
        ]

    def _display_env(self) -> RoadEnv:
        if not self.visual_envs:
            self.reset_visual_envs()
        return self.visual_envs[0]

    def _visual_agent(self, index: int, env: RoadEnv) -> dict[str, object]:
        return {
            "id": index,
            "position": [float(env.position[0]), float(env.position[1])],
            "velocity": [float(env.velocity[0]), float(env.velocity[1])],
            "latest_reward": env.latest_reward,
            "latest_done": env.latest_done,
            "latest_info": env.latest_info,
        }

    def step_visual_envs(self) -> None:
        if not self.visual_envs:
            self.reset_visual_envs()
        for env in self.visual_envs:
            if env.latest_done:
                env.reset()
            observation = env.observation()
            action = self.agent.valid_action(observation, deterministic=False)
            env.step(action)

    def metrics(self) -> dict[str, object]:
        success_rate = self.successes / self.total_episodes if self.total_episodes else 0.0
        crash_rate = self.crashes / self.total_episodes if self.total_episodes else 0.0
        avg_length = mean(self.episode_lengths[-100:]) if self.episode_lengths else 0.0
        return {
            "status": self.status,
            "episode": self.total_episodes,
            "attempts": self.total_episodes,
            "success_count": self.successes,
            "crash_count": self.crashes,
            "latest_reward": self.latest_reward,
            "success_rate": success_rate,
            "crash_rate": crash_rate,
            "average_episode_length": avg_length,
            "training_updates": self.training_updates,
            "latest_training_metrics": self.latest_training_metrics,
        }

    def clear_records(self) -> None:
        self.training_updates = 0
        self.total_episodes = 0
        self.successes = 0
        self.crashes = 0
        self.episode_lengths = []
        self.latest_reward = 0.0
        self.latest_training_metrics = {}
        self.evaluation_trajectory = []
        self.reset_visual_envs()

    def rebuild(self, reset_agent: bool = False) -> None:
        self.env = RoadEnv(self.road_config, self.reward_config)
        if reset_agent:
            self.agent = PPOAgent(
                self.env.observation_dim, self.env.action_dim, self.ppo_config
            )
            self.clear_records()
        else:
            self.latest_reward = 0.0
            self.latest_training_metrics = {}
            self.evaluation_trajectory = []
            self.reset_visual_envs()

    def update_road(self, payload: RoadPayload) -> dict[str, object]:
        self.road_config = self.road_config.with_updates(
            points=payload.points, road_width=payload.road_width
        )
        self.rebuild(reset_agent=True)
        self.status = "idle"
        return self.config()

    def update_reward(self, payload: RewardPayload) -> dict[str, object]:
        self.reward_config = self.reward_config.update(payload.model_dump())
        self.env.reward_config = self.reward_config
        for env in self.visual_envs:
            env.reward_config = self.reward_config
        return self.config()

    def update_agent_count(self, payload: AgentCountPayload) -> dict[str, object]:
        self.agent_count = payload.count
        self.evaluation_trajectory = []
        self.reset_visual_envs()
        return self.config()

    def start(self) -> dict[str, object]:
        self.status = "running"
        return self.metrics()

    def pause(self) -> dict[str, object]:
        self.status = "paused"
        return self.metrics()

    def reset_training(self) -> dict[str, object]:
        self.rebuild(reset_agent=True)
        self.status = "idle"
        return self.metrics()

    def reset_records(self) -> dict[str, object]:
        self.clear_records()
        self.status = "paused"
        return self.metrics()

    def train_step(self, rollout_steps: int | None = None) -> dict[str, object]:
        metrics = self.agent.train_update(self.env, rollout_steps=rollout_steps)
        self.training_updates += 1
        self.latest_reward = float(metrics.get("latest_reward", 0.0))
        self.latest_training_metrics = {
            key: value for key, value in metrics.items() if key != "episode_infos"
        }
        for info in metrics.get("episode_infos", []):
            self.total_episodes += 1
            if info.get("success"):
                self.successes += 1
            if info.get("crash"):
                self.crashes += 1
            self.episode_lengths.append(int(info.get("episode_length", 0)))
        self.step_visual_envs()
        return self.metrics()

    def simulation_state(self) -> dict[str, object]:
        display_env = self._display_env()
        agents = [
            self._visual_agent(index, env) for index, env in enumerate(self.visual_envs)
        ]
        return {
            "state": display_env.state_dict(),
            "road": self.road_config.to_dict(),
            "reward": self.reward_config.to_dict(),
            "agent": {
                "position": [
                    float(display_env.position[0]),
                    float(display_env.position[1]),
                ],
                "velocity": [
                    float(display_env.velocity[0]),
                    float(display_env.velocity[1]),
                ],
            },
            "agents": agents,
            "trajectory": display_env.trail,
            "trajectories": [env.trail for env in self.visual_envs],
            "evaluation_trajectory": self.evaluation_trajectory,
            "latest_reward": self.latest_reward,
            "latest_done": display_env.latest_done,
            "latest_info": display_env.latest_info,
        }

    def evaluate(self, max_steps: int | None = None) -> dict[str, object]:
        eval_env = RoadEnv(self.road_config, self.reward_config)
        observation = eval_env.reset()
        total_reward = 0.0
        done = False
        info: dict[str, Any] = {}
        limit = max_steps or self.road_config.max_steps

        for _ in range(limit):
            action = self.agent.valid_action(observation, deterministic=True)
            observation, reward, done, info = eval_env.step(action)
            total_reward += reward
            if done:
                break

        self.evaluation_trajectory = eval_env.trail
        return {
            "trajectory": eval_env.trail,
            "total_reward": total_reward,
            "steps": eval_env.steps,
            "done": done,
            "info": info,
        }

    def save_model(self, path: str) -> dict[str, str]:
        saved_path = self.agent.save(Path(path))
        return {"path": saved_path}

    def load_model(self, path: str) -> dict[str, str]:
        target = Path(path)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Model not found: {path}")
        self.agent.load(target)
        return {"path": str(target)}


controller = DemoController()
app = FastAPI(title="Continuous Road PPO Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):517[0-9]",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/config")
def get_config() -> dict[str, object]:
    return controller.config()


@app.post("/config/reward")
def update_reward(payload: RewardPayload) -> dict[str, object]:
    return controller.update_reward(payload)


@app.post("/config/road")
def update_road(payload: RoadPayload) -> dict[str, object]:
    return controller.update_road(payload)


@app.post("/config/agents")
def update_agent_count(payload: AgentCountPayload) -> dict[str, object]:
    return controller.update_agent_count(payload)


@app.post("/training/start")
def training_start() -> dict[str, object]:
    return controller.start()


@app.post("/training/pause")
def training_pause() -> dict[str, object]:
    return controller.pause()


@app.post("/training/reset")
def training_reset() -> dict[str, object]:
    return controller.reset_training()


@app.post("/training/reset-records")
def training_reset_records() -> dict[str, object]:
    return controller.reset_records()


@app.post("/training/step")
def training_step(payload: TrainingStepPayload | None = None) -> dict[str, object]:
    return controller.train_step(rollout_steps=payload.rollout_steps if payload else None)


@app.get("/training/status")
def training_status() -> dict[str, object]:
    return controller.metrics()


@app.post("/policy/evaluate")
def policy_evaluate(payload: EvaluatePayload | None = None) -> dict[str, object]:
    return controller.evaluate(max_steps=payload.max_steps if payload else None)


@app.get("/simulation/state")
def simulation_state() -> dict[str, object]:
    return controller.simulation_state()


@app.post("/model/save")
def model_save(payload: ModelPathPayload | None = None) -> dict[str, str]:
    return controller.save_model((payload or ModelPathPayload()).path)


@app.post("/model/load")
def model_load(payload: ModelPathPayload | None = None) -> dict[str, str]:
    return controller.load_model((payload or ModelPathPayload()).path)
