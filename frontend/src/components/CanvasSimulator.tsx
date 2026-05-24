import { useEffect, useRef } from "react";
import type { Point, SimulationState } from "../types";

type CanvasSimulatorProps = {
  simulation: SimulationState | null;
  evaluationTrajectory: Point[];
  playbackSpeed: number;
};

type Bounds = {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
};

type AgentAnimation = {
  from: Point;
  to: Point;
  startedAt: number;
  durationMs: number;
};

type RenderAgent = {
  id: number;
  position: Point;
  latestDone: boolean;
  termination: string | null;
};

const AGENT_COLORS = [
  "#1d4ed8",
  "#7c3aed",
  "#0891b2",
  "#be123c",
  "#047857",
  "#b45309",
  "#4338ca",
  "#0f766e"
];

function extendBounds(bounds: Bounds, point: Point) {
  bounds.minX = Math.min(bounds.minX, point[0]);
  bounds.minY = Math.min(bounds.minY, point[1]);
  bounds.maxX = Math.max(bounds.maxX, point[0]);
  bounds.maxY = Math.max(bounds.maxY, point[1]);
}

function drawPath(
  ctx: CanvasRenderingContext2D,
  points: Point[],
  transform: (point: Point) => Point
) {
  if (points.length === 0) return;
  const [startX, startY] = transform(points[0]);
  ctx.beginPath();
  ctx.moveTo(startX, startY);
  for (const point of points.slice(1)) {
    const [x, y] = transform(point);
    ctx.lineTo(x, y);
  }
}

function finishLine(points: Point[], roadWidth: number): [Point, Point] | null {
  if (points.length < 2) return null;
  const goal = points[points.length - 1];
  for (let index = points.length - 2; index >= 0; index -= 1) {
    const previous = points[index];
    const dx = goal[0] - previous[0];
    const dy = goal[1] - previous[1];
    const length = Math.hypot(dx, dy);
    if (length <= 0) continue;
    const normal: Point = [-dy / length, dx / length];
    const halfWidth = roadWidth / 2;
    return [
      [goal[0] + normal[0] * halfWidth, goal[1] + normal[1] * halfWidth],
      [goal[0] - normal[0] * halfWidth, goal[1] - normal[1] * halfWidth]
    ];
  }
  return null;
}

function lerpPoint(from: Point, to: Point, t: number): Point {
  return [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
}

function easeOutCubic(t: number) {
  return 1 - Math.pow(1 - t, 3);
}

function simulationAgents(simulation: SimulationState) {
  if (simulation.agents?.length) return simulation.agents;
  return [
    {
      id: 0,
      position: simulation.agent.position,
      velocity: simulation.agent.velocity,
      latest_reward: simulation.latest_reward,
      latest_done: simulation.latest_done,
      latest_info: simulation.latest_info
    }
  ];
}

function simulationTrajectories(simulation: SimulationState) {
  return simulation.trajectories?.length
    ? simulation.trajectories
    : [simulation.trajectory];
}

function terminationFromInfo(info: Record<string, unknown>) {
  return typeof info.termination === "string" ? info.termination : null;
}

export function CanvasSimulator({
  simulation,
  evaluationTrajectory,
  playbackSpeed
}: CanvasSimulatorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const simulationRef = useRef<SimulationState | null>(simulation);
  const evaluationTrajectoryRef = useRef<Point[]>(evaluationTrajectory);
  const agentAnimationsRef = useRef<Map<number, AgentAnimation>>(new Map());
  const displayedAgentsRef = useRef<Map<number, Point>>(new Map());
  const evaluationStartedAtRef = useRef<number>(performance.now());
  const speedRef = useRef(playbackSpeed);

  useEffect(() => {
    speedRef.current = playbackSpeed;
  }, [playbackSpeed]);

  useEffect(() => {
    const previousSimulation = simulationRef.current;
    simulationRef.current = simulation;
    if (simulation) {
      const previousAgents = previousSimulation ? simulationAgents(previousSimulation) : [];
      const previousById = new Map(
        previousAgents.map((agent) => [agent.id, agent.position] as const)
      );
      const nextIds = new Set<number>();
      const nextAnimations = new Map<number, AgentAnimation>();
      const startedAt = performance.now();
      for (const agent of simulationAgents(simulation)) {
        nextIds.add(agent.id);
        nextAnimations.set(agent.id, {
          from:
            displayedAgentsRef.current.get(agent.id) ??
            previousById.get(agent.id) ??
            agent.position,
          to: agent.position,
          startedAt,
          durationMs: Math.max(12, 150 / speedRef.current)
        });
      }
      for (const id of displayedAgentsRef.current.keys()) {
        if (!nextIds.has(id)) displayedAgentsRef.current.delete(id);
      }
      agentAnimationsRef.current = nextAnimations;
    }
  }, [simulation]);

  useEffect(() => {
    evaluationTrajectoryRef.current = evaluationTrajectory;
    evaluationStartedAtRef.current = performance.now();
  }, [evaluationTrajectory]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const canvasElement = canvas;
    const context = ctx;

    let frameId = 0;

    function draw(now: number) {
      const width = canvasElement.width;
      const height = canvasElement.height;
      const currentSimulation = simulationRef.current;
      const currentEvaluation = evaluationTrajectoryRef.current;

      context.clearRect(0, 0, width, height);
      context.fillStyle = "#f8faf8";
      context.fillRect(0, 0, width, height);

      if (!currentSimulation) {
        context.fillStyle = "#667085";
        context.font = "16px system-ui, sans-serif";
        context.fillText("Backend state will appear here after the API loads.", 28, 42);
        frameId = window.requestAnimationFrame(draw);
        return;
      }

      const roadPoints = currentSimulation.road.points;
      const sourceAgents = simulationAgents(currentSimulation);
      let renderAgents: RenderAgent[] = sourceAgents.map((agent) => ({
        id: agent.id,
        position: agent.position,
        latestDone: agent.latest_done,
        termination: terminationFromInfo(agent.latest_info)
      }));
      let trainingTrails = simulationTrajectories(currentSimulation).map((trail) =>
        trail.slice(-180)
      );
      let animatedEvaluationTrail: Point[] = [];

      if (currentEvaluation.length > 1) {
        const segmentMs = Math.max(5, 55 / speedRef.current);
        const elapsed = now - evaluationStartedAtRef.current;
        const indexFloat = Math.min(elapsed / segmentMs, currentEvaluation.length - 1);
        const index = Math.floor(indexFloat);
        const progress = indexFloat - index;
        const from = currentEvaluation[index];
        const to = currentEvaluation[Math.min(index + 1, currentEvaluation.length - 1)];
        const agentPosition = lerpPoint(from, to, easeOutCubic(progress));
        displayedAgentsRef.current.set(0, agentPosition);
        renderAgents = [
          {
            id: 0,
            position: agentPosition,
            latestDone: false,
            termination: null
          }
        ];
        animatedEvaluationTrail = [
          ...currentEvaluation.slice(0, Math.max(index + 1, 1)),
          agentPosition
        ];
      } else {
        renderAgents = sourceAgents.map((agent) => {
          const animation = agentAnimationsRef.current.get(agent.id);
          let position = agent.position;
          if (animation) {
            const progress = Math.min(
              (now - animation.startedAt) / animation.durationMs,
              1
            );
            position = lerpPoint(animation.from, animation.to, easeOutCubic(progress));
          }
          displayedAgentsRef.current.set(agent.id, position);
          return {
            id: agent.id,
            position,
            latestDone: agent.latest_done,
            termination: terminationFromInfo(agent.latest_info)
          };
        });
        trainingTrails = trainingTrails.map((trail, index) => {
          const agent = renderAgents[index];
          return agent ? [...trail, agent.position] : trail;
        });
      }

      const allPoints = [
        ...roadPoints,
        ...trainingTrails.flat(),
        ...currentEvaluation,
        ...renderAgents.map((agent) => agent.position)
      ];
      const bounds: Bounds = {
        minX: Infinity,
        minY: Infinity,
        maxX: -Infinity,
        maxY: -Infinity
      };
      for (const point of allPoints) extendBounds(bounds, point);
      const worldMargin = Math.max(currentSimulation.road.road_width, 40);
      bounds.minX -= worldMargin;
      bounds.minY -= worldMargin;
      bounds.maxX += worldMargin;
      bounds.maxY += worldMargin;

      const worldWidth = Math.max(bounds.maxX - bounds.minX, 1);
      const worldHeight = Math.max(bounds.maxY - bounds.minY, 1);
      const padding = 34;
      const scale = Math.min(
        (width - padding * 2) / worldWidth,
        (height - padding * 2) / worldHeight
      );
      const offsetX = padding + (width - padding * 2 - worldWidth * scale) / 2;
      const offsetY = padding + (height - padding * 2 - worldHeight * scale) / 2;
      const transform = (point: Point): Point => [
        offsetX + (point[0] - bounds.minX) * scale,
        offsetY + (point[1] - bounds.minY) * scale
      ];

      context.lineCap = "round";
      context.lineJoin = "round";

      drawPath(context, roadPoints, transform);
      context.strokeStyle = "#d5e4db";
      context.lineWidth = Math.max(currentSimulation.road.road_width * scale, 8);
      context.stroke();

      drawPath(context, roadPoints, transform);
      context.strokeStyle = "#2f6f5e";
      context.lineWidth = 2;
      context.setLineDash([8, 8]);
      context.stroke();
      context.setLineDash([]);

      trainingTrails.forEach((trail, index) => {
        if (trail.length < 2) return;
        drawPath(context, trail, transform);
        context.strokeStyle = AGENT_COLORS[index % AGENT_COLORS.length];
        context.lineWidth = index === 0 ? 3 : 2.4;
        context.globalAlpha = index === 0 ? 0.82 : 0.58;
        context.stroke();
      });
      context.globalAlpha = 1;

      if (animatedEvaluationTrail.length > 1) {
        drawPath(context, animatedEvaluationTrail, transform);
        context.strokeStyle = "#c47f18";
        context.lineWidth = 3;
        context.stroke();
      }

      const start = transform(roadPoints[0]);
      const goal = transform(roadPoints[roadPoints.length - 1]);
      const finish = finishLine(roadPoints, currentSimulation.road.road_width);
      context.fillStyle = "#1b4332";
      context.beginPath();
      context.arc(start[0], start[1], 7, 0, Math.PI * 2);
      context.fill();
      if (finish) {
        const finishStart = transform(finish[0]);
        const finishEnd = transform(finish[1]);
        context.strokeStyle = "#f59f00";
        context.lineWidth = 5;
        context.beginPath();
        context.moveTo(finishStart[0], finishStart[1]);
        context.lineTo(finishEnd[0], finishEnd[1]);
        context.stroke();
        context.strokeStyle = "#7a4d00";
        context.lineWidth = 1.5;
        context.beginPath();
        context.moveTo(finishStart[0], finishStart[1]);
        context.lineTo(finishEnd[0], finishEnd[1]);
        context.stroke();
      }

      renderAgents.forEach((renderAgent, index) => {
        const agent = transform(renderAgent.position);
        const crashed = renderAgent.termination === "crash";
        context.fillStyle = crashed
          ? "#dc2626"
          : AGENT_COLORS[index % AGENT_COLORS.length];
        context.beginPath();
        context.arc(agent[0], agent[1], renderAgent.latestDone ? 7.5 : 6.5, 0, Math.PI * 2);
        context.fill();
        context.strokeStyle = "#ffffff";
        context.lineWidth = 2;
        context.stroke();
      });

      context.fillStyle = "#344054";
      context.font = "13px system-ui, sans-serif";
      context.fillText("Start", start[0] + 10, start[1] - 10);
      context.fillText("Finish", goal[0] + 12, goal[1] - 12);
      context.fillStyle = "#667085";
      context.font = "12px system-ui, sans-serif";
      context.fillText(
        `Agents ${renderAgents.length} | requestAnimationFrame | speed ${speedRef.current.toFixed(2)}x`,
        18,
        height - 18
      );

      frameId = window.requestAnimationFrame(draw);
    }

    frameId = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(frameId);
  }, []);

  return (
    <section className="canvas-panel" aria-label="Road simulation">
      <canvas ref={canvasRef} width={900} height={520} />
      <div className="legend">
        <span><i className="swatch road" />Road</span>
        <span><i className="swatch trail" />Training trail</span>
        <span><i className="swatch eval" />Evaluation</span>
        <span><i className="swatch agent" />Agents</span>
      </div>
    </section>
  );
}
