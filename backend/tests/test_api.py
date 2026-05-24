from fastapi.testclient import TestClient

from app.main import app


def test_health_and_training_step() -> None:
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    config = client.get("/config").json()
    assert "road" in config
    assert "reward" in config

    reward_response = client.post(
        "/config/reward",
        json={"progress_reward_weight": 3.5, "step_penalty": -0.02},
    )
    assert reward_response.status_code == 200
    assert reward_response.json()["reward"]["progress_reward_weight"] == 3.5

    step_response = client.post("/training/step", json={"rollout_steps": 8})
    assert step_response.status_code == 200
    step_json = step_response.json()
    assert step_json["training_updates"] >= 1
    assert "attempts" in step_json
    assert "success_count" in step_json
    assert "crash_count" in step_json

    agents_response = client.post("/config/agents", json={"count": 3})
    assert agents_response.status_code == 200
    assert agents_response.json()["simulation"]["agent_count"] == 3

    simulation = client.get("/simulation/state").json()
    assert len(simulation["agents"]) == 3
    assert len(simulation["trajectories"]) == 3

    client.post("/training/step", json={"rollout_steps": 4})
    stepped_simulation = client.get("/simulation/state").json()
    assert len(stepped_simulation["agents"]) == 3

    reset_records = client.post("/training/reset-records")
    assert reset_records.status_code == 200
    reset_json = reset_records.json()
    assert reset_json["attempts"] == 0
    assert reset_json["success_count"] == 0
    assert reset_json["crash_count"] == 0
    assert reset_json["training_updates"] == 0
    assert reset_json["status"] == "paused"
    reset_simulation = client.get("/simulation/state").json()
    assert len(reset_simulation["agents"]) == 3
    assert len(reset_simulation["trajectory"]) == 1

    evaluation = client.post("/policy/evaluate", json={"max_steps": 10})
    assert evaluation.status_code == 200
    assert len(evaluation.json()["trajectory"]) >= 1


def test_evaluation_uses_policy_without_safety_override() -> None:
    client = TestClient(app)
    client.post(
        "/config/road",
        json={
            "points": [[0, 100], [130, 100], [230, 150], [360, 150]],
            "road_width": 60,
        },
    )

    evaluation = client.post("/policy/evaluate", json={"max_steps": 20}).json()

    assert len(evaluation["trajectory"]) >= 1
    assert evaluation["steps"] <= 20
    assert "crash" in evaluation["info"] or evaluation["info"] == {}
