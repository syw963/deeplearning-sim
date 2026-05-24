import { useEffect, useState } from "react";
import type { AppConfig, Point } from "../types";

type RoadEditorProps = {
  config: AppConfig | null;
  onSave: (points: Point[], roadWidth: number) => Promise<void>;
};

export function RoadEditor({ config, onSave }: RoadEditorProps) {
  const [roadJson, setRoadJson] = useState("");
  const [roadWidth, setRoadWidth] = useState(40);
  const [error, setError] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    if (!config) return;
    setRoadJson(JSON.stringify(config.road.points, null, 2));
    setRoadWidth(config.road.road_width);
  }, [config]);

  async function save() {
    setError(null);
    try {
      const parsed = JSON.parse(roadJson) as unknown;
      if (
        !Array.isArray(parsed) ||
        parsed.length < 2 ||
        !parsed.every(
          (point) =>
            Array.isArray(point) &&
            point.length === 2 &&
            point.every((value) => typeof value === "number" && Number.isFinite(value))
        )
      ) {
        throw new Error("Road points must be JSON like [[0, 0], [100, 40]].");
      }
      setIsSaving(true);
      await onSave(parsed as Point[], roadWidth);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not save road.");
    } finally {
      setIsSaving(false);
    }
  }

  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Road Editor</h2>
        <button onClick={save} disabled={!config || isSaving}>
          {isSaving ? "Saving..." : "Apply road"}
        </button>
      </div>
      <label className="field">
        <span>Polyline points</span>
        <textarea
          value={roadJson}
          onChange={(event) => setRoadJson(event.target.value)}
          spellCheck={false}
          rows={8}
        />
      </label>
      <label className="field">
        <span>Road width: {roadWidth.toFixed(1)}</span>
        <input
          type="range"
          min={8}
          max={120}
          step={1}
          value={roadWidth}
          onChange={(event) => setRoadWidth(Number(event.target.value))}
        />
      </label>
      <label className="field compact">
        <span>Exact width</span>
        <input
          type="number"
          min={1}
          value={roadWidth}
          onChange={(event) => setRoadWidth(Number(event.target.value))}
        />
      </label>
      {error ? <p className="error">{error}</p> : null}
    </section>
  );
}
