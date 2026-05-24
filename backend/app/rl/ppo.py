from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


@dataclass
class PPOConfig:
    rollout_steps: int = 96
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 3e-4
    ppo_epochs: int = 3
    minibatch_size: int = 64
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    hidden_size: int = 64
    device: str = "cpu"


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def distribution(self, states: torch.Tensor) -> Normal:
        mean = torch.tanh(self.actor(states))
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)

    def value(self, states: torch.Tensor) -> torch.Tensor:
        return self.critic(states).squeeze(-1)


class SimpleAdam:
    """Small Adam optimizer to avoid importing torch.optim's Dynamo stack for this demo."""

    def __init__(
        self,
        parameters,
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.parameters = list(parameters)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_count = 0
        self.moments = [torch.zeros_like(parameter) for parameter in self.parameters]
        self.velocities = [torch.zeros_like(parameter) for parameter in self.parameters]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        self.step_count += 1
        beta1_correction = 1.0 - self.beta1**self.step_count
        beta2_correction = 1.0 - self.beta2**self.step_count
        with torch.no_grad():
            for parameter, moment, velocity in zip(
                self.parameters, self.moments, self.velocities, strict=True
            ):
                if parameter.grad is None:
                    continue
                grad = parameter.grad.detach()
                moment.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                velocity.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
                corrected_moment = moment / beta1_correction
                corrected_velocity = velocity / beta2_correction
                parameter.addcdiv_(
                    corrected_moment,
                    corrected_velocity.sqrt().add_(self.eps),
                    value=-self.lr,
                )

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "moments": [moment.detach().clone() for moment in self.moments],
            "velocities": [velocity.detach().clone() for velocity in self.velocities],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "moments" not in state or "velocities" not in state:
            return
        self.step_count = int(state.get("step_count", 0))
        for target, source in zip(self.moments, state["moments"], strict=False):
            target.copy_(source.to(target.device))
        for target, source in zip(self.velocities, state["velocities"], strict=False):
            target.copy_(source.to(target.device))


class PPOAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: PPOConfig | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or PPOConfig()
        self.device = torch.device(self.config.device)
        self.model = ActorCritic(state_dim, action_dim, self.config.hidden_size).to(
            self.device
        )
        self.optimizer = SimpleAdam(self.model.parameters(), lr=self.config.learning_rate)

    def _tensor(self, values: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def act(
        self, observation: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, float, float]:
        state = self._tensor(observation).unsqueeze(0)
        with torch.no_grad():
            distribution = self.model.distribution(state)
            raw_action = distribution.mean if deterministic else distribution.sample()
            log_prob = distribution.log_prob(raw_action).sum(dim=-1)
            value = self.model.value(state)
        clipped_action = torch.clamp(raw_action, -1.0, 1.0)
        return (
            clipped_action.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    def valid_action(self, observation: np.ndarray, deterministic: bool = True) -> np.ndarray:
        action, _, _ = self.act(observation, deterministic=deterministic)
        return np.clip(action, -1.0, 1.0)

    def log_prob_and_value(
        self, observation: np.ndarray, action: np.ndarray
    ) -> tuple[float, float]:
        state = self._tensor(observation).unsqueeze(0)
        action_tensor = self._tensor(action).unsqueeze(0)
        with torch.no_grad():
            distribution = self.model.distribution(state)
            log_prob = distribution.log_prob(action_tensor).sum(dim=-1)
            value = self.model.value(state)
        return float(log_prob.item()), float(value.item())

    def evaluate_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.model.distribution(states)
        log_probs = distribution.log_prob(actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        values = self.model.value(states)
        return log_probs, entropy, values

    def collect_rollout(self, env, rollout_steps: int | None = None) -> dict[str, Any]:
        steps = rollout_steps or self.config.rollout_steps
        observation = env.observation()
        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        log_probs: list[float] = []
        values: list[float] = []
        rewards: list[float] = []
        dones: list[float] = []
        episode_infos: list[dict[str, Any]] = []

        for _ in range(steps):
            action, log_prob, value = self.act(observation)
            next_observation, reward, done, info = env.step(action)
            states.append(observation.copy())
            actions.append(action.copy())
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(float(reward))
            dones.append(float(done))
            if done:
                episode_infos.append(dict(info))
                next_observation = env.reset()
            observation = next_observation

        with torch.no_grad():
            last_value = float(
                self.model.value(self._tensor(observation).unsqueeze(0)).item()
            )

        advantages, returns = self.compute_returns_and_advantages(
            rewards, values, dones, last_value
        )
        return {
            "states": self._tensor(np.asarray(states, dtype=np.float32)),
            "actions": self._tensor(np.asarray(actions, dtype=np.float32)),
            "old_log_probs": self._tensor(np.asarray(log_probs, dtype=np.float32)),
            "returns": self._tensor(returns),
            "advantages": self._tensor(advantages),
            "rewards": rewards,
            "episode_infos": episode_infos,
        }

    def compute_returns_and_advantages(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[float],
        last_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros(len(rewards), dtype=np.float32)
        values_with_bootstrap = np.asarray([*values, last_value], dtype=np.float32)
        last_advantage = 0.0

        for step in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[step]
            delta = (
                rewards[step]
                + self.config.gamma * values_with_bootstrap[step + 1] * nonterminal
                - values_with_bootstrap[step]
            )
            last_advantage = (
                delta
                + self.config.gamma
                * self.config.gae_lambda
                * nonterminal
                * last_advantage
            )
            advantages[step] = last_advantage

        returns = advantages + np.asarray(values, dtype=np.float32)
        return advantages, returns.astype(np.float32)

    def train_update(self, env, rollout_steps: int | None = None) -> dict[str, Any]:
        rollout = self.collect_rollout(env, rollout_steps)
        states = rollout["states"]
        actions = rollout["actions"]
        old_log_probs = rollout["old_log_probs"]
        returns = rollout["returns"]
        advantages = rollout["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        batch_size = states.shape[0]
        minibatch_size = min(self.config.minibatch_size, batch_size)
        last_metrics: dict[str, float] = {}

        for _ in range(self.config.ppo_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, minibatch_size):
                batch_indices = indices[start : start + minibatch_size]
                log_probs, entropy, values = self.evaluate_actions(
                    states[batch_indices], actions[batch_indices]
                )
                ratio = torch.exp(log_probs - old_log_probs[batch_indices])
                unclipped = ratio * advantages[batch_indices]
                clipped = (
                    torch.clamp(
                        ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio
                    )
                    * advantages[batch_indices]
                )
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = 0.5 * (returns[batch_indices] - values).pow(2).mean()
                entropy_bonus = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_bonus
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                last_metrics = {
                    "loss": float(loss.item()),
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy_bonus.item()),
                }

        rewards = rollout["rewards"]
        return {
            **last_metrics,
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "latest_reward": float(rewards[-1]) if rewards else 0.0,
            "episodes_finished": len(rollout["episode_infos"]),
            "episode_infos": rollout["episode_infos"],
        }

    def save(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "config": asdict(self.config),
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
            },
            target,
        )
        return str(target)

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(Path(path), map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
