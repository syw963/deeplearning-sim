import type { TrainingStatus } from "../types";

const MAX_PLAYBACK_SPEED = 12;

type TrainingControlsProps = {
  status: TrainingStatus | null;
  onStart: () => Promise<void>;
  onPause: () => Promise<void>;
  onStep: () => Promise<void>;
  onReset: () => Promise<void>;
  onResetRecords: () => Promise<void>;
  onEvaluate: () => Promise<void>;
  busy: boolean;
  playbackSpeed: number;
  onPlaybackSpeedChange: (value: number) => void;
  agentCount: number;
  maxAgentCount: number;
  onAgentCountChange: (value: number) => Promise<void>;
};

export function TrainingControls({
  status,
  onStart,
  onPause,
  onStep,
  onReset,
  onResetRecords,
  onEvaluate,
  busy,
  playbackSpeed,
  onPlaybackSpeedChange,
  agentCount,
  maxAgentCount,
  onAgentCountChange
}: TrainingControlsProps) {
  const agentSliderMax = Math.max(1, maxAgentCount);

  return (
    <section className="panel controls-panel">
      <div>
        <h2>Training Controls</h2>
        <p className="subtle">Status: {status?.status ?? "loading"}</p>
      </div>
      <div className="control-stack">
        <label className="speed-control">
          <span>Speed {playbackSpeed.toFixed(2)}x / {MAX_PLAYBACK_SPEED}x</span>
          <input
            type="range"
            min={0.25}
            max={MAX_PLAYBACK_SPEED}
            step={0.25}
            value={playbackSpeed}
            onChange={(event) => onPlaybackSpeedChange(Number(event.target.value))}
          />
        </label>
        <label className="speed-control">
          <span>Agents {agentCount} / {agentSliderMax}</span>
          <input
            type="range"
            min={1}
            max={agentSliderMax}
            step={1}
            value={agentCount}
            disabled={busy}
            onChange={(event) => {
              void onAgentCountChange(Number(event.target.value));
            }}
          />
        </label>
      </div>
      <div className="button-row">
        <button onClick={onStart} disabled={busy}>
          Start
        </button>
        <button onClick={onPause} disabled={busy}>
          Pause
        </button>
        <button onClick={onStep} disabled={busy}>
          Step
        </button>
        <button onClick={onReset} disabled={busy}>
          Reset
        </button>
        <button onClick={onResetRecords} disabled={busy}>
          Reset records
        </button>
        <button onClick={onEvaluate} disabled={busy}>
          Evaluate
        </button>
      </div>
    </section>
  );
}
