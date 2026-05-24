import pytest

from app.env import RewardConfig, RoadConfig, RoadEnv


def make_env(**reward_overrides) -> RoadEnv:
    reward = RewardConfig(**reward_overrides)
    road = RoadConfig(
        points=[[0, 0], [10, 0]],
        road_width=2.0,
        max_steps=20,
        goal_radius=0.5,
        acceleration_scale=1.0,
        max_speed=10.0,
    )
    return RoadEnv(road, reward)


def test_crash_reward() -> None:
    env = make_env(crash_penalty=-123.0)
    env.position[1] = 1.2

    _, reward, done, info = env.step([0, 0])

    assert done
    assert info["crash"] is True
    assert info["termination"] == "crash"
    assert reward <= -123.0


def test_goal_reward() -> None:
    env = make_env(goal_reward=77.0)
    env.position[:] = [9.8, 0.0]
    env.velocity[:] = [2.0, 0.0]

    _, reward, done, info = env.step([0, 0])

    assert done
    assert info["success"] is True
    assert info["termination"] == "success"
    assert info["crossed_finish_line"] is True
    assert reward >= 70.0


def test_goal_requires_crossing_finish_line_not_near_goal_point() -> None:
    env = make_env(goal_reward=77.0)
    env.position[:] = [9.8, 0.0]

    _, _, done, info = env.step([0, 0])

    assert done is False
    assert info["success"] is False
    assert info["crossed_finish_line"] is False


def test_finish_line_accepts_crossing_inside_road_width() -> None:
    env = RoadEnv(
        RoadConfig(
            points=[[0, 0], [10, 0]],
            road_width=2.0,
            goal_radius=0.05,
            acceleration_scale=1.0,
            max_speed=10.0,
        ),
        RewardConfig(goal_reward=77.0),
    )
    env.position[:] = [9.8, 0.9]
    env.velocity[:] = [2.0, 0.0]

    _, reward, done, info = env.step([0, 0])

    assert done
    assert info["success"] is True
    assert info["termination"] == "success"
    assert info["crossed_finish_line"] is True
    assert info["finish_line_lateral"] == pytest.approx(0.9)
    assert reward >= 70.0


def test_environment_step_clamps_action_and_returns_state() -> None:
    env = make_env()

    observation, reward, done, info = env.step([2.0, -3.0])

    assert observation.shape == (10,)
    assert isinstance(reward, float)
    assert done is False
    assert info["clipped_action"] == pytest.approx([1.0, -1.0])
    assert env.state_dict()["progress_along_path"] >= 0.0


def test_observation_is_normalized_but_state_dict_stays_raw() -> None:
    env = RoadEnv(
        RoadConfig(
            points=[[100, 50], [300, 50], [500, 150]],
            road_width=40,
            max_speed=20,
        )
    )

    observation = env.observation()
    raw_state = env.state_dict()

    assert observation.shape == (10,)
    assert observation[0] == pytest.approx(0.0)
    assert observation[1] == pytest.approx(0.0)
    assert 0.0 <= observation[8] <= 1.0
    assert 0.0 <= observation[9] <= 1.0
    assert raw_state["x"] == pytest.approx(100.0)
    assert raw_state["goal_dx"] == pytest.approx(400.0)


def test_visual_start_noise_keeps_agent_inside_road() -> None:
    road = RoadConfig(points=[[0, 0], [100, 0]], road_width=20)
    env = RoadEnv(
        road,
        start_noise_override=4.0,
        initial_velocity_noise=1.5,
        seed=123,
    )

    state = env.state_dict()

    assert state["inside_road"] is True
    assert abs(float(env.velocity[0])) + abs(float(env.velocity[1])) > 0.0
