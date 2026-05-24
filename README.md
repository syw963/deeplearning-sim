# Continuous Road PPO Demo

This project is a small end-to-end demo for training a dot agent on a continuous 2D road with PPO. The road is a polyline plus a configurable width, the agent has continuous position and velocity, and the frontend lets you edit the road, tune reward weights, train, pause, reset, and evaluate policy rollouts. Success is triggered by crossing the finish line at the end of the road, not by touching an exact goal point.

The goal of this first milestone is a working baseline, not a polished research trainer.

## Project Structure

```text
backend/   FastAPI, road environment, PPO trainer, tests
frontend/  React + Vite + TypeScript canvas UI
README.md  Setup, usage, and limitations
```

## Install

Backend:

```bash
cd backend
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Frontend:

```bash
cd frontend
npm install
```

## Run

Backend API:

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend app:

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. The frontend expects the backend at `http://127.0.0.1:8000` unless `VITE_API_URL` is set.

If Vite reports that 5173 is already in use, open the next URL it prints, such as `http://127.0.0.1:5175`.

## Test And Build

Backend tests:

```bash
cd backend
source .venv/bin/activate
pytest
```

Frontend typecheck and production build:

```bash
cd frontend
npm run build
```

Optional frontend typecheck only:

```bash
cd frontend
npm run typecheck
```

## Editing The Road

Use the Road Editor panel. The polyline is JSON in this format:

```json
[
  [20, 120],
  [150, 95],
  [280, 165],
  [420, 155],
  [560, 250]
]
```

`road_width` controls the drivable corridor around the centerline. A point is inside the road when its shortest distance to the polyline is less than or equal to `road_width / 2`.

## Reward Weights

- `goal_reward`: added when the agent crosses the finish line at the last road point.
- `crash_penalty`: added when the agent leaves the road boundary.
- `progress_reward_weight`: scales forward movement along the polyline.
- `centerline_penalty_weight`: penalizes distance from the road centerline.
- `step_penalty`: small per-step cost.
- `speed_penalty_weight`: discourages high speed.
- `smoothness_penalty_weight`: discourages abrupt action changes.

The frontend posts reward updates to `/config/reward`; the backend applies them to the environment used by subsequent training steps.

## Animation

The canvas uses `requestAnimationFrame` and interpolates agent motion between backend updates, so rendering stays smooth even though PPO updates are still REST-polled. The Training Controls panel has a `Speed` slider for playback/training polling speed and an `Agents` slider for the number of simultaneous visual agents launched from the start.

The simultaneous agents are separate display environments driven by the current policy. They make it easier to inspect policy behavior variety, but PPO training itself still uses the simple single-environment rollout path. Display agents get small start-position and initial-velocity noise so they do not all begin from exactly the same observation.

`Reset records` clears attempts, successes, crashes, averages, latest metrics, evaluation trails, and visible agent trails without replacing the learned PPO model. It pauses training so the cleared counters do not immediately start increasing again.

## PPO Limitations

This PPO implementation is intentionally simple. It includes a Gaussian actor, critic, normalized observations, rollout collection, GAE-style advantages, clipped policy objective, value loss, entropy bonus, optimizer steps, and model save/load. It uses the learned policy directly without a hand-coded centerline controller or safety override. Early policies may crash or fail to reach the goal; that is expected in this demo and should improve only if training and reward shaping are effective. It does not guarantee convergence, robust hyperparameter tuning, vectorized environments, checkpoint management, or research-grade diagnostics.

## Next Improvement Ideas

- Add better road editing with click-to-add and drag-to-move points.
- Add reward scaling for more stable training across very large or very small roads.
- Add vectorized rollout collection for faster PPO updates.
- Persist road and reward presets.
- Plot reward and episode outcomes over time.
- Add model checkpoint selection in the UI.
