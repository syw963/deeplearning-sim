export type Point = [number, number];

export type RoadConfig = {
  points: Point[];
  road_width: number;
  max_steps: number;
  goal_radius: number;
  dt: number;
  acceleration_scale: number;
  max_speed: number;
  start_noise: number;
};

export type RewardConfig = {
  goal_reward: number;
  crash_penalty: number;
  progress_reward_weight: number;
  centerline_penalty_weight: number;
  step_penalty: number;
  speed_penalty_weight: number;
  smoothness_penalty_weight: number;
};

export type AppConfig = {
  road: RoadConfig;
  reward: RewardConfig;
  ppo: Record<string, number | string>;
  simulation?: {
    agent_count: number;
    max_agent_count: number;
  };
};

export type TrainingStatus = {
  status: "idle" | "running" | "paused" | string;
  episode: number;
  attempts: number;
  success_count: number;
  crash_count: number;
  latest_reward: number;
  success_rate: number;
  crash_rate: number;
  average_episode_length: number;
  training_updates: number;
  latest_training_metrics: Record<string, number | string | boolean>;
};

export type SimulationState = {
  state: {
    x: number;
    y: number;
    vx: number;
    vy: number;
    goal_dx: number;
    goal_dy: number;
    distance_to_centerline: number;
    margin_to_edge: number;
    progress_along_path: number;
    remaining_progress: number;
    inside_road: boolean;
    steps: number;
  };
  road: RoadConfig;
  reward: RewardConfig;
  agent: {
    position: Point;
    velocity: Point;
  };
  agents?: {
    id: number;
    position: Point;
    velocity: Point;
    latest_reward: number;
    latest_done: boolean;
    latest_info: Record<string, number | string | boolean | null | Point>;
  }[];
  trajectory: Point[];
  trajectories?: Point[][];
  evaluation_trajectory: Point[];
  latest_reward: number;
  latest_done: boolean;
  latest_info: Record<string, number | string | boolean | null | Point>;
};

export type EvaluationResult = {
  trajectory: Point[];
  total_reward: number;
  steps: number;
  done: boolean;
  info: Record<string, number | string | boolean | null | Point>;
};
