import numpy as np

from app.env import RoadConfig, RoadEnv
from app.rl import PPOAgent, PPOConfig


def test_ppo_smoke_training_and_valid_action(tmp_path) -> None:
    env = RoadEnv(
        RoadConfig(
            points=[[0, 0], [30, 0], [60, 20]],
            road_width=12,
            max_steps=80,
            goal_radius=4,
        )
    )
    agent = PPOAgent(
        env.observation_dim,
        env.action_dim,
        PPOConfig(rollout_steps=16, ppo_epochs=1, minibatch_size=8),
    )

    for _ in range(3):
        metrics = agent.train_update(env)
        assert "loss" in metrics

    action = agent.valid_action(env.observation())
    assert action.shape == (2,)
    assert np.all(action >= -1.0)
    assert np.all(action <= 1.0)

    model_path = tmp_path / "ppo.pt"
    agent.save(model_path)
    loaded = PPOAgent(env.observation_dim, env.action_dim)
    loaded.load(model_path)
    loaded_action = loaded.valid_action(env.observation())
    assert loaded_action.shape == (2,)
