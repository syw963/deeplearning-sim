import type {
  AppConfig,
  EvaluationResult,
  RewardConfig,
  RoadConfig,
  SimulationState,
  TrainingStatus
} from "./types";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers ?? {})
    },
    ...options
  });
  if (!response.ok) {
    const message = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${message}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  getConfig: () => request<AppConfig>("/config"),
  updateReward: (reward: RewardConfig) =>
    request<AppConfig>("/config/reward", {
      method: "POST",
      body: JSON.stringify(reward)
    }),
  updateRoad: (road: Pick<RoadConfig, "points" | "road_width">) =>
    request<AppConfig>("/config/road", {
      method: "POST",
      body: JSON.stringify(road)
    }),
  updateAgentCount: (count: number) =>
    request<AppConfig>("/config/agents", {
      method: "POST",
      body: JSON.stringify({ count })
    }),
  startTraining: () => request<TrainingStatus>("/training/start", { method: "POST" }),
  pauseTraining: () => request<TrainingStatus>("/training/pause", { method: "POST" }),
  resetTraining: () => request<TrainingStatus>("/training/reset", { method: "POST" }),
  resetRecords: () =>
    request<TrainingStatus>("/training/reset-records", { method: "POST" }),
  stepTraining: (rolloutSteps = 32) =>
    request<TrainingStatus>("/training/step", {
      method: "POST",
      body: JSON.stringify({ rollout_steps: rolloutSteps })
    }),
  getTrainingStatus: () => request<TrainingStatus>("/training/status"),
  evaluatePolicy: () =>
    request<EvaluationResult>("/policy/evaluate", {
      method: "POST",
      body: JSON.stringify({})
    }),
  getSimulationState: () => request<SimulationState>("/simulation/state")
};
