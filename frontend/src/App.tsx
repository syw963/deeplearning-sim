import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { CanvasSimulator } from "./components/CanvasSimulator";
import { MetricsPanel } from "./components/MetricsPanel";
import { RewardControls } from "./components/RewardControls";
import { RoadEditor } from "./components/RoadEditor";
import { TrainingControls } from "./components/TrainingControls";
import type {
  AppConfig,
  EvaluationResult,
  Point,
  RewardConfig,
  SimulationState,
  TrainingStatus
} from "./types";
import "./styles.css";

const TRAINING_ROLLOUT_STEPS = 8;
const BASE_TRAINING_POLL_MS = 160;

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [simulation, setSimulation] = useState<SimulationState | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const userStartedTrainingRef = useRef(false);
  const trainingTickMs = Math.max(
    18,
    Math.round(BASE_TRAINING_POLL_MS / playbackSpeed)
  );

  const refresh = useCallback(async () => {
    const [nextConfig, nextStatus, nextSimulation] = await Promise.all([
      api.getConfig(),
      api.getTrainingStatus(),
      api.getSimulationState()
    ]);
    setConfig(nextConfig);
    setStatus(nextStatus);
    setSimulation(nextSimulation);
  }, []);

  useEffect(() => {
    refresh()
      .then(async () => {
        const currentStatus = await api.getTrainingStatus();
        if (currentStatus.status === "running" && !userStartedTrainingRef.current) {
          setStatus(await api.pauseTraining());
        }
      })
      .catch((reason) => {
        setError(reason instanceof Error ? reason.message : "Could not load backend.");
      });
  }, [refresh]);

  const run = useCallback(
    async (task: () => Promise<void>) => {
      setBusy(true);
      setError(null);
      try {
        await task();
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "Request failed.");
      } finally {
        setBusy(false);
      }
    },
    []
  );

  const stepTraining = useCallback(async () => {
    setEvaluation(null);
    await api.stepTraining(TRAINING_ROLLOUT_STEPS);
    const [nextStatus, nextSimulation] = await Promise.all([
      api.getTrainingStatus(),
      api.getSimulationState()
    ]);
    setStatus(nextStatus);
    setSimulation(nextSimulation);
  }, []);

  useEffect(() => {
    if (status?.status !== "running" || !userStartedTrainingRef.current) return;
    let inFlight = false;
    const interval = window.setInterval(() => {
      if (inFlight) return;
      inFlight = true;
      stepTraining().catch((reason) => {
        setError(reason instanceof Error ? reason.message : "Training step failed.");
      }).finally(() => {
        inFlight = false;
      });
    }, trainingTickMs);
    return () => window.clearInterval(interval);
  }, [status?.status, stepTraining, trainingTickMs]);

  async function saveReward(reward: RewardConfig) {
    await run(async () => {
      const nextConfig = await api.updateReward(reward);
      setConfig(nextConfig);
      setSimulation(await api.getSimulationState());
    });
  }

  async function saveRoad(points: Point[], roadWidth: number) {
    await run(async () => {
      const nextConfig = await api.updateRoad({ points, road_width: roadWidth });
      setConfig(nextConfig);
      setStatus(await api.getTrainingStatus());
      setSimulation(await api.getSimulationState());
      setEvaluation(null);
    });
  }

  async function saveAgentCount(agentCount: number) {
    await run(async () => {
      const nextConfig = await api.updateAgentCount(agentCount);
      setConfig(nextConfig);
      setSimulation(await api.getSimulationState());
      setEvaluation(null);
    });
  }

  return (
    <main className="app-shell">
      <header className="app-header">
        <div>
          <h1>Continuous Road PPO Demo</h1>
          <p>
            Edit a polyline road, tune rewards, train a continuous-action dot agent,
            then evaluate its trajectory.
          </p>
        </div>
      </header>

      {error ? <div className="error banner">{error}</div> : null}

      <div className="workspace">
        <div className="left-column">
          <CanvasSimulator
            simulation={simulation}
            evaluationTrajectory={evaluation?.trajectory ?? []}
            playbackSpeed={playbackSpeed}
          />
          <TrainingControls
            status={status}
            busy={busy}
            playbackSpeed={playbackSpeed}
            onPlaybackSpeedChange={setPlaybackSpeed}
            agentCount={config?.simulation?.agent_count ?? 1}
            maxAgentCount={config?.simulation?.max_agent_count ?? 32}
            onAgentCountChange={saveAgentCount}
            onStart={() =>
              run(async () => {
                userStartedTrainingRef.current = true;
                setEvaluation(null);
                setStatus(await api.startTraining());
                await stepTraining();
              })
            }
            onPause={() =>
              run(async () => {
                userStartedTrainingRef.current = false;
                setStatus(await api.pauseTraining());
              })
            }
            onStep={() => run(stepTraining)}
            onReset={() =>
              run(async () => {
                userStartedTrainingRef.current = false;
                setStatus(await api.resetTraining());
                setSimulation(await api.getSimulationState());
                setEvaluation(null);
              })
            }
            onResetRecords={() =>
              run(async () => {
                userStartedTrainingRef.current = false;
                setStatus(await api.resetRecords());
                setSimulation(await api.getSimulationState());
                setEvaluation(null);
              })
            }
            onEvaluate={() =>
              run(async () => {
                const result = await api.evaluatePolicy();
                setEvaluation(result);
                setSimulation(await api.getSimulationState());
              })
            }
          />
          <MetricsPanel status={status} simulation={simulation} />
        </div>

        <aside className="right-column">
          <RoadEditor config={config} onSave={saveRoad} />
          <RewardControls config={config} onSave={saveReward} />
        </aside>
      </div>
    </main>
  );
}
