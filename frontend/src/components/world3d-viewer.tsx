"use client";

import * as React from "react";
import { Box, Eye, EyeOff, Info, Play, RotateCcw, Sparkles } from "lucide-react";
import type { World3D } from "@/lib/types";
import { apiUrl } from "@/lib/api";

const STATUS_LABEL: Record<string, string> = {
  reconstructed: "3D reconstructed",
  depth_estimated: "3D depth scene",
  depth_scene_only: "3D depth scene",
  sparse_scene_only: "Sparse scene only",
  static_camera_bearing_only: "Static camera · bearing-only",
  unavailable: "3D unavailable",
  failed: "3D failed",
  disabled: "3D disabled",
};

function statusTone(status: string): string {
  if (status === "reconstructed" || status === "depth_estimated" || status === "depth_scene_only") {
    return "border-emerald-400/25 bg-emerald-400/10 text-emerald-200";
  }
  if (status === "static_camera_bearing_only" || status === "sparse_scene_only") {
    return "border-amber-400/25 bg-amber-400/10 text-amber-200";
  }
  return "border-white/10 bg-white/[0.04] text-white/55";
}

function providerLabel(provider: string): string {
  if (provider === "midas_depth_cpu") return "MiDaS depth prior · CPU";
  if (provider === "opencv_sfm") return "OpenCV SfM · CPU";
  if (provider === "lingbot-map") return "LingBot-Map";
  return provider;
}

type Vec3 = [number, number, number];

interface Projected {
  sx: number;
  sy: number;
  /** View-space depth: larger is farther from the camera. */
  depth: number;
}

interface SurfaceQuad {
  indices: [number, number, number, number];
  color: Vec3;
  center: Vec3;
  normal: Vec3;
}

interface SceneModel {
  hasGeometry: boolean;
  hasSurface: boolean;
  hasPoints: boolean;
  hasCameraPath: boolean;
  hasObjectPath: boolean;
  surfacePoints: Vec3[];
  surfaceQuads: SurfaceQuad[];
  cloudPoints: Vec3[];
  cloudColors: Vec3[];
  cameraTrajectory: Vec3[];
  cameraFrustums: Array<{ position: Vec3; right: Vec3; up: Vec3; forward: Vec3 }>;
  objectPath: Vec3[];
}

function finiteVec(value: unknown): value is number[] {
  return Array.isArray(value) && value.length >= 3 && value.slice(0, 3).every((item) => Number.isFinite(Number(item)));
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function normalizeColor(color: unknown, fallback: Vec3 = [150, 165, 190]): Vec3 {
  if (!Array.isArray(color) || color.length < 3) return fallback;
  return [
    clamp(Math.round(Number(color[0]) || fallback[0]), 0, 255),
    clamp(Math.round(Number(color[1]) || fallback[1]), 0, 255),
    clamp(Math.round(Number(color[2]) || fallback[2]), 0, 255),
  ];
}

/** Rotate world-space (normalized) point around the scene centre. */
function rotatePoint(point: Vec3, yaw: number, pitch: number): Vec3 {
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const x1 = point[0] * cosY + point[2] * sinY;
  const z1 = -point[0] * sinY + point[2] * cosY;
  const cosX = Math.cos(pitch);
  const sinX = Math.sin(pitch);
  const y1 = point[1] * cosX - z1 * sinX;
  const z2 = point[1] * sinX + z1 * cosX;
  return [x1, y1, z2];
}

function buildModel(payload: World3D): SceneModel {
  const rawSurface = payload.surface;
  const surfaceValid = Boolean(
    rawSurface &&
      Array.isArray(rawSurface.points) &&
      rawSurface.points.length > 0 &&
      rawSurface.rows > 1 &&
      rawSurface.cols > 1,
  );
  const rawCloud = (payload.point_cloud?.points ?? []).filter(finiteVec);
  const rawTraj = (payload.object_trajectory ?? []).filter(
    (item) => finiteVec(item.position),
  );
  const camPoses = (payload.camera?.poses ?? []).filter((pose) => finiteVec(pose.position));
  const rawCameraTraj = (payload.camera?.trajectory ?? []).filter(finiteVec);
  const fallbackTraj: number[][] = camPoses.map((pose) => pose.position as number[]);
  const cameraList = rawCameraTraj.length > 0 ? rawCameraTraj : fallbackTraj;
  const objectList: number[][] = rawTraj.map((item) => (item.position as number[]).slice(0, 3));

  const all: number[][] = [];
  if (surfaceValid && rawSurface) {
    for (const point of rawSurface.points) if (finiteVec(point)) all.push(point);
  } else {
    for (const point of rawCloud) all.push(point);
  }
  for (const point of cameraList) all.push(point);
  for (const point of objectList) all.push(point);

  if (all.length === 0) {
    return {
      hasGeometry: false,
      hasSurface: false,
      hasPoints: false,
      hasCameraPath: false,
      hasObjectPath: false,
      surfacePoints: [],
      surfaceQuads: [],
      cloudPoints: [],
      cloudColors: [],
      cameraTrajectory: [],
      cameraFrustums: [],
      objectPath: [],
    };
  }

  // Robust bounds: ignore extreme stray points when a cloud is dense enough.
  const bounds = [0, 1, 2].map((axis) => {
    const values = all.map((point) => Number(point[axis])).filter((value) => Number.isFinite(value));
    values.sort((a, b) => a - b);
    const lo = values.length > 24 ? values[Math.floor(values.length * 0.01)] : values[0] ?? 0;
    const hi = values.length > 24 ? values[Math.min(values.length - 1, Math.ceil(values.length * 0.99) - 1)] : values[values.length - 1] ?? 0;
    return [lo, hi] as const;
  });
  const center: Vec3 = [
    (bounds[0][0] + bounds[0][1]) / 2,
    (bounds[1][0] + bounds[1][1]) / 2,
    (bounds[2][0] + bounds[2][1]) / 2,
  ];
  const halfExtents = [0, 1, 2].map((axis) => (bounds[axis][1] - bounds[axis][0]) / 2);
  const radius = Math.max(1e-6, Math.hypot(halfExtents[0], halfExtents[1], halfExtents[2]));
  // Display convention: OpenCV camera frames use +y down and +z forward, so
  // the scene is rotated 180 degrees about x (a proper rotation) to present a
  // natural y-up world viewed from behind/above the capture camera.
  const normalize = (point: number[]): Vec3 => [
    (Number(point[0]) - center[0]) / radius,
    -(Number(point[1]) - center[1]) / radius,
    -(Number(point[2]) - center[2]) / radius,
  ];

  const surfacePoints: Vec3[] = [];
  const surfaceQuads: SurfaceQuad[] = [];
  if (surfaceValid && rawSurface) {
    const rows = rawSurface.rows;
    const cols = rawSurface.cols;
    const gridPoints = rawSurface.points;
    const gridColors = rawSurface.colors ?? [];
    for (let index = 0; index < Math.min(rows * cols, gridPoints.length); index += 1) {
      surfacePoints.push(finiteVec(gridPoints[index]) ? normalize(gridPoints[index]) : [0, 0, 0]);
    }
    for (let row = 0; row < rows - 1; row += 1) {
      for (let col = 0; col < cols - 1; col += 1) {
        const i0 = row * cols + col;
        const i1 = i0 + 1;
        const i2 = i0 + cols + 1;
        const i3 = i0 + cols;
        if (i2 >= surfacePoints.length || i3 >= surfacePoints.length) continue;
        const p0 = surfacePoints[i0];
        const p1 = surfacePoints[i1];
        const p2 = surfacePoints[i2];
        const p3 = surfacePoints[i3];
        if (![p0, p1, p2, p3].every((point) => point && point.every((v) => Number.isFinite(v)))) continue;
        const ux = p1[0] - p0[0];
        const uy = p1[1] - p0[1];
        const uz = p1[2] - p0[2];
        const vx = p3[0] - p0[0];
        const vy = p3[1] - p0[1];
        const vz = p3[2] - p0[2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        const length = Math.hypot(nx, ny, nz);
        if (!Number.isFinite(length) || length < 1e-9) {
          nx = 0;
          ny = 1;
          nz = 0;
        } else {
          nx /= length;
          ny /= length;
          nz /= length;
        }
        const c0 = normalizeColor(gridColors[i0]);
        const c1 = normalizeColor(gridColors[i1]);
        const c2 = normalizeColor(gridColors[i2]);
        const c3 = normalizeColor(gridColors[i3]);
        surfaceQuads.push({
          indices: [i0, i1, i2, i3],
          color: [
            Math.round((c0[0] + c1[0] + c2[0] + c3[0]) / 4),
            Math.round((c0[1] + c1[1] + c2[1] + c3[1]) / 4),
            Math.round((c0[2] + c1[2] + c2[2] + c3[2]) / 4),
          ],
          center: [
            (p0[0] + p1[0] + p2[0] + p3[0]) / 4,
            (p0[1] + p1[1] + p2[1] + p3[1]) / 4,
            (p0[2] + p1[2] + p2[2] + p3[2]) / 4,
          ],
          normal: [nx, ny, nz],
        });
      }
    }
  }

  const cloudPoints = rawCloud.map(normalize);
  const cloudColors = rawCloud.map((_, index) =>
    normalizeColor(payload.point_cloud?.colors?.[index]),
  );

  const cameraTrajectory = cameraList.map(normalize);
  const cameraFrustums = camPoses.slice(0, 48).map((pose) => {
    const position = normalize(pose.position as number[]);
    const matrix = pose.rotation_w2c;
    const rows: Vec3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    if (Array.isArray(matrix) && matrix.length >= 3) {
      for (let r = 0; r < 3; r += 1) {
        const row = matrix[r];
        if (Array.isArray(row) && row.length >= 3 && row.every((v) => Number.isFinite(Number(v)))) {
          rows[r] = [Number(row[0]), Number(row[1]), Number(row[2])];
        }
      }
    }
    // OpenCV camera convention: x right, y down, z forward. World axis = R^T * camera axis = row of R.
    const flip = (vector: Vec3): Vec3 => [vector[0], -vector[1], -vector[2]];
    return {
      position,
      right: flip(rows[0]),
      up: flip(rows[1]),
      forward: flip(rows[2]),
    };
  });

  const objectPath = objectList.map(normalize);

  return {
    hasGeometry: surfacePoints.length > 0 || cloudPoints.length > 0 || cameraTrajectory.length > 0 || objectPath.length > 0,
    hasSurface: surfacePoints.length > 0 && surfaceQuads.length > 0,
    hasPoints: cloudPoints.length > 0,
    hasCameraPath: cameraFrustums.length > 0 || cameraTrajectory.length > 1,
    hasObjectPath: objectPath.length > 0,
    surfacePoints,
    surfaceQuads,
    cloudPoints,
    cloudColors,
    cameraTrajectory,
    cameraFrustums,
    objectPath,
  };
}

function timeColor(fraction: number): string {
  // Cyan -> indigo -> rose, readable on dark.
  const r = Math.round(103 + 141 * fraction);
  const g = Math.round(232 - 116 * fraction);
  const b = Math.round(249 - 17 * fraction);
  return `rgb(${r}, ${g}, ${b})`;
}

export function World3DViewer({
  payload,
  height = 400,
  analysisId,
}: {
  payload: World3D;
  height?: number;
  /** Enables the splat download + standalone gaussian-splat viewer links. */
  analysisId?: string;
}) {
  const canvasRef = React.useRef<HTMLCanvasElement>(null);
  const [yaw, setYaw] = React.useState(0.62);
  const [pitch, setPitch] = React.useState(0.32);
  const [zoom, setZoom] = React.useState(1);
  const [autoRotate, setAutoRotate] = React.useState(false);
  const [userPoints, setUserPoints] = React.useState<boolean | null>(null);
  const dragRef = React.useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);

  const model = React.useMemo(() => buildModel(payload), [payload]);
  const showPoints = userPoints ?? false;
  const status = payload.status || "unavailable";
  const frame = payload.world_frame ?? {};
  const depthNote = frame.note;
  const objectCount = model.objectPath.length;
  const poseCount = payload.camera?.poses?.length ?? 0;

  const draw = React.useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !model.hasGeometry) return;
    const rect = canvas.getBoundingClientRect();
    const cssWidth = Math.max(260, Math.round(rect.width || 640));
    const cssHeight = Math.max(220, height);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pixelWidth = Math.round(cssWidth * dpr);
    const pixelHeight = Math.round(cssHeight * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    // Studio backdrop.
    const bg = ctx.createRadialGradient(
      cssWidth * 0.5,
      cssHeight * 0.42,
      10,
      cssWidth * 0.5,
      cssHeight * 0.5,
      Math.max(cssWidth, cssHeight) * 0.78,
    );
    bg.addColorStop(0, "#15171d");
    bg.addColorStop(0.5, "#0d0f13");
    bg.addColorStop(1, "#07080a");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    const distanceBase = 3.35;
    const focal = Math.min(cssWidth, cssHeight) * 1.55 * zoom;
    const centerX = cssWidth / 2;
    const centerY = cssHeight / 2 + cssHeight * 0.015;

    const project = (point: Vec3): Projected => {
      const rotated = rotatePoint(point, yaw, pitch);
      const distance = Math.max(0.4, distanceBase - rotated[2] * 1.15);
      return {
        sx: centerX + (rotated[0] * focal) / distance,
        sy: centerY - (rotated[1] * focal) / distance,
        depth: distance,
      };
    };

    // Reference floor: a softly fading ground grid under the scene.
    const floorY = -1.08;
    const gridExtent = 1.9;
    const gridDivisions = 8;
    ctx.lineWidth = 0.75;
    for (let index = -gridDivisions; index <= gridDivisions; index += 1) {
      const t = (index / gridDivisions) * gridExtent;
      const isMajor = index === 0;
      ctx.strokeStyle = isMajor ? "rgba(255,255,255,0.1)" : "rgba(255,255,255,0.045)";
      const lineA = [t, floorY, -gridExtent] as Vec3;
      const lineB = [t, floorY, gridExtent] as Vec3;
      ctx.beginPath();
      const a = project(lineA);
      const b = project(lineB);
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
      const lineC = [-gridExtent, floorY, t] as Vec3;
      const lineD = [gridExtent, floorY, t] as Vec3;
      const c = project(lineC);
      const d = project(lineD);
      ctx.beginPath();
      ctx.moveTo(c.sx, c.sy);
      ctx.lineTo(d.sx, d.sy);
      ctx.stroke();
    }
    // Vignette the grid edges so it never reads as a hard cage.
    const gridFade = ctx.createRadialGradient(
      centerX,
      centerY + cssHeight * 0.08,
      Math.min(cssWidth, cssHeight) * 0.14,
      centerX,
      centerY + cssHeight * 0.08,
      Math.max(cssWidth, cssHeight) * 0.62,
    );
    gridFade.addColorStop(0, "rgba(9,10,13,0)");
    gridFade.addColorStop(0.62, "rgba(9,10,13,0.55)");
    gridFade.addColorStop(1, "rgba(9,10,13,1)");
    ctx.fillStyle = gridFade;
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    // Textured surface mesh.
    if (model.hasSurface) {
      const projectedSurface = model.surfacePoints.map((point) => project(point));
      const light: Vec3 = [0.32, -0.62, 0.72];
      const lightLength = Math.hypot(light[0], light[1], light[2]);
      light[0] /= lightLength;
      light[1] /= lightLength;
      light[2] /= lightLength;

      const rendered = model.surfaceQuads
        .map((quad) => {
          const [i0, i1, i2, i3] = quad.indices;
          const p0 = projectedSurface[i0];
          const p1 = projectedSurface[i1];
          const p2 = projectedSurface[i2];
          const p3 = projectedSurface[i3];
          if (!p0 || !p1 || !p2 || !p3) return null;
          const rotatedNormal = rotatePoint(quad.normal, yaw, pitch);
          const diffuse = Math.abs(
            rotatedNormal[0] * light[0] + rotatedNormal[1] * light[1] + rotatedNormal[2] * light[2],
          );
          const depthCenter = project(quad.center).depth;
          const fog = clamp(1.12 - depthCenter * 0.14, 0.6, 1);
          const shade = (0.42 + 0.72 * diffuse) * fog;
          const r = clamp(Math.round(quad.color[0] * shade), 0, 255);
          const g = clamp(Math.round(quad.color[1] * shade), 0, 255);
          const b = clamp(Math.round(quad.color[2] * shade), 0, 255);
          return {
            p0,
            p1,
            p2,
            p3,
            depth: depthCenter,
            fill: `rgb(${r}, ${g}, ${b})`,
          };
        })
        .filter((item): item is NonNullable<typeof item> => item !== null)
        .sort((a, b) => b.depth - a.depth);

      for (const item of rendered) {
        ctx.beginPath();
        ctx.moveTo(item.p0.sx, item.p0.sy);
        ctx.lineTo(item.p1.sx, item.p1.sy);
        ctx.lineTo(item.p2.sx, item.p2.sy);
        ctx.lineTo(item.p3.sx, item.p3.sy);
        ctx.closePath();
        ctx.fillStyle = item.fill;
        ctx.fill();
        ctx.strokeStyle = item.fill;
        ctx.lineWidth = 0.6;
        ctx.stroke();
      }
      // Subtle mesh edges for a scanned-model feel.
      ctx.strokeStyle = "rgba(255,255,255,0.055)";
      ctx.lineWidth = 0.5;
      for (const item of rendered) {
        ctx.beginPath();
        ctx.moveTo(item.p0.sx, item.p0.sy);
        ctx.lineTo(item.p1.sx, item.p1.sy);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(item.p0.sx, item.p0.sy);
        ctx.lineTo(item.p3.sx, item.p3.sy);
        ctx.stroke();
      }
    }

    // Point cloud (only cloud, or the optional overlay on top of the surface).
    if (model.hasPoints && (showPoints || !model.hasSurface)) {
      const projected = model.cloudPoints.map((point) => project(point));
      const order = projected
        .map((point, index) => ({ index, depth: point.depth }))
        .sort((a, b) => b.depth - a.depth);
      const baseSize = clamp((cssHeight / 420) * 3.4 * Math.sqrt(zoom), 1.8, 5);
      ctx.globalCompositeOperation = "lighter";
      for (const entry of order) {
        const point = projected[entry.index];
        const color = model.cloudColors[entry.index] ?? [160, 180, 210];
        const size = clamp(baseSize * (distanceBase / point.depth), 1.4, 6);
        ctx.fillStyle = `rgba(${color[0]}, ${color[1]}, ${color[2]}, 0.14)`;
        ctx.beginPath();
        ctx.arc(point.sx, point.sy, size * 2.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = `rgba(${color[0]}, ${color[1]}, ${color[2]}, 0.95)`;
        ctx.beginPath();
        ctx.arc(point.sx, point.sy, size * 0.6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalCompositeOperation = "source-over";
    }

    // Camera path + frustum glyphs.
    if (model.hasCameraPath) {
      const projectedCamera = model.cameraTrajectory.map((point) => project(point));
      if (projectedCamera.length >= 2) {
        // Glow underlay.
        ctx.strokeStyle = "rgba(251, 191, 36, 0.16)";
        ctx.lineWidth = 6;
        ctx.lineJoin = "round";
        ctx.beginPath();
        projectedCamera.forEach((point, index) => {
          if (index === 0) ctx.moveTo(point.sx, point.sy);
          else ctx.lineTo(point.sx, point.sy);
        });
        ctx.stroke();
        ctx.strokeStyle = "rgba(251, 191, 36, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        projectedCamera.forEach((point, index) => {
          if (index === 0) ctx.moveTo(point.sx, point.sy);
          else ctx.lineTo(point.sx, point.sy);
        });
        ctx.stroke();
      }

      const depthSpan = 0.17;
      const halfWidth = 0.09;
      for (const frustum of model.cameraFrustums) {
        const apex = frustum.position;
        const corners: Vec3[] = [
          [-1, -1],
          [1, -1],
          [1, 1],
          [-1, 1],
        ].map(([sx, sy]) => [
          apex[0] + frustum.forward[0] * depthSpan + frustum.right[0] * halfWidth * sx + frustum.up[0] * halfWidth * sy,
          apex[1] + frustum.forward[1] * depthSpan + frustum.right[1] * halfWidth * sx + frustum.up[1] * halfWidth * sy,
          apex[2] + frustum.forward[2] * depthSpan + frustum.right[2] * halfWidth * sx + frustum.up[2] * halfWidth * sy,
        ]) as Vec3[];
        const projectedApex = project(apex);
        const projectedCorners = corners.map((corner) => project(corner));
        ctx.strokeStyle = "rgba(251, 191, 36, 0.42)";
        ctx.lineWidth = 0.9;
        for (const corner of projectedCorners) {
          ctx.beginPath();
          ctx.moveTo(projectedApex.sx, projectedApex.sy);
          ctx.lineTo(corner.sx, corner.sy);
          ctx.stroke();
        }
        ctx.strokeStyle = "rgba(251, 191, 36, 0.6)";
        ctx.beginPath();
        projectedCorners.forEach((corner, index) => {
          if (index === 0) ctx.moveTo(corner.sx, corner.sy);
          else ctx.lineTo(corner.sx, corner.sy);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.fillStyle = "rgba(251, 191, 36, 0.95)";
        ctx.beginPath();
        ctx.arc(projectedApex.sx, projectedApex.sy, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Tracked object trajectory with a time gradient and soft glow.
    if (model.objectPath.length > 0) {
      const projectedObject = model.objectPath.map((point) => project(point));
      const count = projectedObject.length;
      if (count >= 2) {
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        // Glow pass.
        for (let index = 0; index < count - 1; index += 1) {
          const fraction = index / Math.max(1, count - 1);
          const color = timeColor(fraction);
          ctx.strokeStyle = color;
          ctx.globalAlpha = 0.16;
          ctx.lineWidth = 7;
          ctx.beginPath();
          ctx.moveTo(projectedObject[index].sx, projectedObject[index].sy);
          ctx.lineTo(projectedObject[index + 1].sx, projectedObject[index + 1].sy);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
        // Core path.
        for (let index = 0; index < count - 1; index += 1) {
          const fraction = index / Math.max(1, count - 1);
          ctx.strokeStyle = timeColor(fraction);
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.moveTo(projectedObject[index].sx, projectedObject[index].sy);
          ctx.lineTo(projectedObject[index + 1].sx, projectedObject[index + 1].sy);
          ctx.stroke();
        }
      }
      // Start marker.
      if (count >= 2) {
        const start = projectedObject[0];
        ctx.fillStyle = "#67e8f9";
        ctx.beginPath();
        ctx.arc(start.sx, start.sy, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "rgba(103, 232, 249, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(start.sx, start.sy, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
      // End marker with halo.
      const end = projectedObject[count - 1];
      const halo = ctx.createRadialGradient(end.sx, end.sy, 0, end.sx, end.sy, 14);
      halo.addColorStop(0, "rgba(255,255,255,0.55)");
      halo.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(end.sx, end.sy, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(end.sx, end.sy, 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.6)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(end.sx, end.sy, 6.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Axis triad.
    const origin = { x: 38, y: cssHeight - 32 };
    const triad: Array<{ label: string; color: string; vector: Vec3 }> = [
      { label: "X", color: "#fb7185", vector: [1, 0, 0] },
      { label: "Y", color: "#34d399", vector: [0, 1, 0] },
      { label: "Z", color: "#60a5fa", vector: [0, 0, 1] },
    ];
    ctx.fillStyle = "rgba(8, 9, 12, 0.55)";
    ctx.beginPath();
    ctx.arc(origin.x, origin.y, 26, 0, Math.PI * 2);
    ctx.fill();
    for (const axis of triad) {
      const rotated = rotatePoint(axis.vector, yaw, pitch);
      const nx = origin.x + rotated[0] * 21;
      const ny = origin.y - rotated[1] * 21;
      ctx.strokeStyle = axis.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(origin.x, origin.y);
      ctx.lineTo(nx, ny);
      ctx.stroke();
      ctx.fillStyle = axis.color;
      ctx.font = "600 9px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(axis.label, nx + (rotated[0] >= 0 ? 3 : -9), ny + (rotated[1] >= 0 ? -3 : 9));
    }
  }, [height, model, pitch, showPoints, yaw, zoom]);

  React.useEffect(() => {
    draw();
  }, [draw]);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const observer = new ResizeObserver(() => draw());
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [draw]);

  React.useEffect(() => {
    if (!autoRotate) return;
    const timer = window.setInterval(() => setYaw((value) => value + 0.016), 50);
    return () => window.clearInterval(timer);
  }, [autoRotate]);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !model.hasGeometry) return;
    const handleWheel = (event: WheelEvent) => {
      event.preventDefault();
      setZoom((value) => clamp(value * (event.deltaY < 0 ? 1.09 : 0.92), 0.45, 3.4));
    };
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, [model.hasGeometry]);

  const resetView = () => {
    setYaw(0.62);
    setPitch(0.32);
    setZoom(1);
    setAutoRotate(false);
  };

  return (
    <div className="rounded-2xl border border-white/[0.07] bg-[#111114]/80 p-3.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex size-7 items-center justify-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-white/70">
              <Box className="size-3.5" />
            </div>
            <h3 className="text-sm font-semibold tracking-tight text-white/90">3D world</h3>
            <span className={`rounded-full border px-2 py-0.5 text-[10px] ${statusTone(status)}`}>
              {STATUS_LABEL[status] ?? status.replace(/_/g, " ")}
            </span>
            {payload.fallback_used ? (
              <span className="rounded-full border border-amber-400/20 bg-amber-400/10 px-2 py-0.5 text-[9px] text-amber-200">
                fallback used
              </span>
            ) : null}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-white/40">
            <span>{providerLabel(payload.provider)}</span>
            {payload.timing_s !== undefined && payload.timing_s !== null ? <span>{payload.timing_s.toFixed(2)} s</span> : null}
            <span>
              {model.hasSurface ? `textured surface ${payload.surface?.rows}×${payload.surface?.cols}` : `${payload.point_cloud?.count ?? 0} points`}
            </span>
            {poseCount > 0 ? <span>{poseCount} camera pose{poseCount === 1 ? "" : "s"}</span> : null}
            {objectCount > 0 ? <span>{objectCount} trajectory samples</span> : null}
            <span>{frame.scale_calibrated ? "metric scale" : "scale-arbitrary"}</span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {model.hasPoints ? (
            <button
              type="button"
              onClick={() => setUserPoints((value) => !(value ?? false))}
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[10px] transition-colors ${
                showPoints
                  ? "border-white/30 bg-white/10 text-white/85"
                  : "border-white/[0.08] bg-white/[0.03] text-white/50 hover:text-white"
              }`}
            >
              {showPoints ? <Eye className="size-3" /> : <EyeOff className="size-3" />}
              Points
            </button>
          ) : null}
          <button
            type="button"
            onClick={() => setAutoRotate((value) => !value)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[10px] transition-colors ${
              autoRotate
                ? "border-white/30 bg-white/10 text-white/85"
                : "border-white/[0.08] bg-white/[0.03] text-white/50 hover:text-white"
            }`}
          >
            <Play className="size-3" /> {autoRotate ? "Stop" : "Orbit"}
          </button>
          <button
            type="button"
            onClick={resetView}
            className="inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[10px] text-white/50 transition-colors hover:text-white"
          >
            <RotateCcw className="size-3" /> Reset
          </button>
        </div>
      </div>

      {model.hasGeometry ? (
        <div className="relative mt-3 overflow-hidden rounded-xl border border-white/[0.06] bg-[#08090c]">
          <canvas
            ref={canvasRef}
            style={{ height, touchAction: "none" }}
            className="block w-full cursor-grab active:cursor-grabbing"
            onPointerDown={(event) => {
              event.currentTarget.setPointerCapture(event.pointerId);
              dragRef.current = { x: event.clientX, y: event.clientY, yaw, pitch };
            }}
            onPointerMove={(event) => {
              const drag = dragRef.current;
              if (!drag) return;
              const dx = event.clientX - drag.x;
              const dy = event.clientY - drag.y;
              setYaw(drag.yaw - dx * 0.008);
              setPitch(clamp(drag.pitch + dy * 0.008, -1.35, 1.35));
            }}
            onPointerUp={(event) => {
              dragRef.current = null;
              try {
                event.currentTarget.releasePointerCapture(event.pointerId);
              } catch {
                // pointer capture may already be released
              }
            }}
            onPointerCancel={() => {
              dragRef.current = null;
            }}
          />
          <div className="pointer-events-none absolute left-2.5 top-2.5 flex flex-wrap items-center gap-1.5 text-[9.5px] text-white/55">
            {model.hasSurface || model.hasPoints ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.07] bg-black/45 px-2 py-0.5 backdrop-blur">
                <span className="size-1.5 rounded-full bg-white/75" /> {model.hasSurface ? "depth surface" : "scene points"}
              </span>
            ) : null}
            {model.hasObjectPath ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.07] bg-black/45 px-2 py-0.5 backdrop-blur">
                <span className="size-1.5 rounded-full bg-gradient-to-r from-cyan-300 to-rose-300" /> object track
              </span>
            ) : null}
            {model.hasCameraPath ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.07] bg-black/45 px-2 py-0.5 backdrop-blur">
                <span className="size-1.5 rounded-full bg-amber-400" /> camera
              </span>
            ) : null}
          </div>
          <div className="pointer-events-none absolute bottom-2.5 right-3 rounded-full border border-white/[0.07] bg-black/40 px-2 py-0.5 text-[9px] text-white/40 backdrop-blur">
            drag to orbit · scroll to zoom
          </div>
        </div>
      ) : (
        <div className="mt-3 flex min-h-[140px] flex-col items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-[#0c0d10] px-4 text-center">
          <Sparkles className="size-5 text-white/20" />
          <p className="mt-2 text-xs text-white/45">
            {payload.warnings?.[0] || "No 3D geometry is available for this clip."}
          </p>
        </div>
      )}

      {depthNote ? (
        <div className="mt-2.5 flex items-start gap-1.5 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[10px] leading-relaxed text-white/45">
          <Info className="mt-[1px] size-3 shrink-0 text-amber-300/70" />
          <span>{depthNote}</span>
        </div>
      ) : null}

      {analysisId ? (
        <div className="mt-2.5 flex flex-wrap items-center gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[10px] text-white/45">
          <span className="text-[9px] uppercase tracking-wide text-white/30">Gaussian splats</span>
          <span>depth-conditioned, built on CPU · no GPU or training</span>
          <span className="ml-auto flex gap-2">
            <a
              className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 transition-colors hover:bg-white/10"
              href={apiUrl(`/v1/lab/analyses/${analysisId}/splats.ply`)}
              download
            >
              ⤓ splats.ply
            </a>
            <a
              className="rounded-md border border-sky-400/30 bg-sky-400/10 px-2 py-1 text-sky-200/90 transition-colors hover:bg-sky-400/20"
              href={apiUrl("/v1/world3d/viewer", { analysis: analysisId })}
              target="_blank"
              rel="noreferrer"
            >
              ⤢ open splat viewer
            </a>
          </span>
        </div>
      ) : null}

      {(payload.warnings?.length ?? 0) > 0 || (payload.limitations?.length ?? 0) > 0 || payload.provider_error ? (
        <details className="mt-2 text-[10px] text-white/40">
          <summary className="cursor-pointer select-none text-white/45 hover:text-white/70">
            Accuracy, warnings &amp; limitations
          </summary>
          <div className="mt-2 space-y-1.5 rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
            {payload.provider_error ? (
              <div className="text-amber-200/80">Configured backend issue: {payload.provider_error}</div>
            ) : null}
            {payload.warnings?.map((warning) => (
              <div key={warning} className="text-amber-200/80">• {warning}</div>
            ))}
            {payload.limitations?.map((item) => (
              <div key={item}>• {item}</div>
            ))}
            {payload.accuracy && Object.keys(payload.accuracy).length > 0 ? (
              <div className="pt-1 font-mono text-[9px] text-white/30">
                accuracy: {JSON.stringify(payload.accuracy)}
              </div>
            ) : null}
          </div>
        </details>
      ) : null}
    </div>
  );
}
