import type { SimulationState, TrainingStatus } from "../types";

type MetricsPanelProps = {
  status: TrainingStatus | null;
  simulation: SimulationState | null;
};

function formatNumber(value: number | undefined, digits = 3) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "-";
}

export function MetricsPanel({ status, simulation }: MetricsPanelProps) {
  return (
    <section className="panel">
      <h2>Metrics</h2>
      <dl className="metrics-grid">
        <div>
          <dt>Attempts</dt>
          <dd>{status?.attempts ?? status?.episode ?? 0}</dd>
        </div>
        <div>
          <dt>Successes</dt>
          <dd>{status?.success_count ?? 0}</dd>
        </div>
        <div>
          <dt>Crashes</dt>
          <dd>{status?.crash_count ?? 0}</dd>
        </div>
        <div>
          <dt>Latest reward</dt>
          <dd>{formatNumber(status?.latest_reward, 2)}</dd>
        </div>
        <div>
          <dt>Success rate</dt>
          <dd>{formatNumber((status?.success_rate ?? 0) * 100, 1)}%</dd>
        </div>
        <div>
          <dt>Crash rate</dt>
          <dd>{formatNumber((status?.crash_rate ?? 0) * 100, 1)}%</dd>
        </div>
        <div>
          <dt>Avg length</dt>
          <dd>{formatNumber(status?.average_episode_length, 1)}</dd>
        </div>
        <div>
          <dt>Status</dt>
          <dd>{status?.status ?? "loading"}</dd>
        </div>
        <div>
          <dt>Center distance</dt>
          <dd>{formatNumber(simulation?.state.distance_to_centerline, 2)}</dd>
        </div>
        <div>
          <dt>Edge margin</dt>
          <dd>{formatNumber(simulation?.state.margin_to_edge, 2)}</dd>
        </div>
      </dl>
    </section>
  );
}
