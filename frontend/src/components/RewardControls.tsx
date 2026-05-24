import { useEffect, useState } from "react";
import type { AppConfig, RewardConfig } from "../types";

type RewardControlsProps = {
  config: AppConfig | null;
  onSave: (reward: RewardConfig) => Promise<void>;
};

const rewardFields: Array<[keyof RewardConfig, string]> = [
  ["goal_reward", "Goal reward"],
  ["crash_penalty", "Crash penalty"],
  ["progress_reward_weight", "Progress reward"],
  ["centerline_penalty_weight", "Centerline penalty"],
  ["step_penalty", "Step penalty"],
  ["speed_penalty_weight", "Speed penalty"],
  ["smoothness_penalty_weight", "Smoothness penalty"]
];

export function RewardControls({ config, onSave }: RewardControlsProps) {
  const [reward, setReward] = useState<RewardConfig | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    if (config) setReward(config.reward);
  }, [config]);

  async function save() {
    if (!reward) return;
    setIsSaving(true);
    try {
      await onSave(reward);
    } finally {
      setIsSaving(false);
    }
  }

  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Reward Weights</h2>
        <button onClick={save} disabled={!reward || isSaving}>
          {isSaving ? "Saving..." : "Apply rewards"}
        </button>
      </div>
      <div className="reward-grid">
        {rewardFields.map(([key, label]) => (
          <label className="field compact" key={key}>
            <span>{label}</span>
            <input
              type="number"
              step="0.01"
              value={reward?.[key] ?? 0}
              onChange={(event) =>
                setReward((current) =>
                  current
                    ? { ...current, [key]: Number(event.target.value) }
                    : current
                )
              }
            />
          </label>
        ))}
      </div>
    </section>
  );
}
