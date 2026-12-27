"use client";

import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  useCallback,
  memo,
} from "react";
import {
  IconSun,
  IconMoon,
  IconWind,
  IconCloudRain,
  IconVolume,
  IconVolumeOff,
  IconClock,
  IconDice5,
  IconArrowUpRight,
  IconBrandGithub,
} from "@tabler/icons-react";
import {
  subscribeToTheme,
  getIsDarkTheme,
  toggleTheme,
} from "@/lib/theme";
import { ambientAudio, type WeatherMode } from "@/lib/ambientAudio";

function formatTime12h(hour: number): string {
  const totalMins = Math.round(hour * 60) % (24 * 60);
  const h24 = Math.floor(totalMins / 60);
  const mins = totalMins % 60;
  const period = h24 >= 12 ? "PM" : "AM";
  const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
  return `${h12}:${String(mins).padStart(2, "0")} ${period}`;
}

// ── Shared 3D Math Helpers ──────────────────────────────────────────────────

function createPerspectiveMatrix(
  fovRad: number,
  aspect: number,
  near: number,
  far: number,
): Float32Array {
  const f = 1.0 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function createLookAtMatrix(
  eye: [number, number, number],
  center: [number, number, number],
  up: [number, number, number],
): Float32Array {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mulMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function invertMat4(m: Float32Array): Float32Array {
  const inv = new Float32Array(16);
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

  let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (Math.abs(det) < 1e-8) return new Float32Array(16);
  det = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

function unprojectPoint(ndcX: number, ndcY: number, ndcZ: number, invPV: Float32Array): [number, number, number] {
  const x = invPV[0] * ndcX + invPV[4] * ndcY + invPV[8] * ndcZ + invPV[12];
  const y = invPV[1] * ndcX + invPV[5] * ndcY + invPV[9] * ndcZ + invPV[13];
  const z = invPV[2] * ndcX + invPV[6] * ndcY + invPV[10] * ndcZ + invPV[14];
  const w = invPV[3] * ndcX + invPV[7] * ndcY + invPV[11] * ndcZ + invPV[15] || 1;
  return [x / w, y / w, z / w];
}

const LAKE_Y = 2.2;

// Expansive, farther rolling hill with smaller secondary knolls (including bottom-right elevation)
// For z > 12 (180° rotated view), continues seamlessly as a 3D grassy hill at the same scale,
// rising gently and sloping ~10m down into the lake water body.
function meadowHillOnly(x: number, z: number): number {
  const dx = (x - 4.0) / 76.0;
  const dz = (z + 128.0) / 70.0;
  const bigHill = Math.exp(-(dx * dx + dz * dz)) * 14.0;
  const rx = (x - 26.0) / 22.0;
  const rz = (z + 68.0) / 18.0;
  const rightKnoll = Math.exp(-(rx * rx + rz * rz)) * 4.8;
  const lx = (x + 28.0) / 24.0;
  const lz = (z + 82.0) / 20.0;
  const leftKnoll = Math.exp(-(lx * lx + lz * lz)) * 3.4;
  const wavy =
    Math.sin(x * 0.045 + 0.35) * 0.75 +
    Math.cos(x * 0.095 - 0.85) * 0.45 +
    Math.sin(x * 0.19 + z * 0.035) * 0.25 +
    Math.cos(x * 0.024 + 1.15) * 0.55;
  const zRoll = Math.cos(z * 0.055 - 0.3) * 0.25;
  // Distinct, narrower staggered hills in the 2nd & 3rd quadrants (/\/\/\ from the base of bigHill, not /---\)
  const lHill1Dx = (x + 112.0) / 42.0;
  const lHill1Dz = (z + 28.0) / 40.0;
  const leftSideHill1 = Math.exp(-(lHill1Dx * lHill1Dx + lHill1Dz * lHill1Dz)) * 8.4;
  const lHill2Dx = (x + 146.0) / 46.0;
  const lHill2Dz = (z - 18.0) / 42.0;
  const leftSideHill2 = Math.exp(-(lHill2Dx * lHill2Dx + lHill2Dz * lHill2Dz)) * 9.2;

  const rHill1Dx = (x - 114.0) / 42.0;
  const rHill1Dz = (z + 24.0) / 40.0;
  const rightSideHill1 = Math.exp(-(rHill1Dx * rHill1Dx + rHill1Dz * rHill1Dz)) * 8.6;
  const rHill2Dx = (x - 148.0) / 46.0;
  const rHill2Dz = (z - 20.0) / 42.0;
  const rightSideHill2 = Math.exp(-(rHill2Dx * rHill2Dx + rHill2Dz * rHill2Dz)) * 9.4;

  const lSideDx = (x + 74.0) / 26.0;
  const lSideDz = (z - 8.0) / 24.0;
  const leftFlankKnoll = Math.exp(-(lSideDx * lSideDx + lSideDz * lSideDz)) * 3.4;
  const rSideDx = (x - 76.0) / 26.0;
  const rSideDz = (z - 12.0) / 24.0;
  const rightFlankKnoll = Math.exp(-(rSideDx * rSideDx + rSideDz * rSideDz)) * 3.6;
  return (
    bigHill +
    rightKnoll +
    leftKnoll +
    leftSideHill1 +
    leftSideHill2 +
    rightSideHill1 +
    rightSideHill2 +
    leftFlankKnoll +
    rightFlankKnoll +
    wavy +
    zRoll +
    0.4
  );
}

function hillHeight(x: number, z: number): number {
  if (z > 12.0) {
    const riseT = Math.max(0, Math.min(1, (z - 12.0) / 42.0));
    const bayZ = 54.0 + Math.min(36.0, x * x * 0.0022);
    const dropT = Math.max(0, Math.min(1, (z - bayZ) / 34.0));
    const crest = 2.0 + riseT * riseT * (3 - 2 * riseT) * 7.6;
    const bankSlope = crest - dropT * dropT * 10.2;
    const bankWavy =
      Math.sin(x * 0.045 + 0.4) * 0.45 +
      Math.cos(x * 0.095 - 0.7) * 0.28 +
      Math.sin(x * 0.025 + z * 0.035) * 0.35;
    const sideBank = Math.min(1, (Math.abs(x) / 110.0) * (Math.abs(x) / 110.0)) * 4.5 * (1.0 - dropT);
    const lakeY = bankSlope + bankWavy * (1.0 - dropT * 0.5) + sideBank;
    if (z < 54.0) {
      const m = (z - 12.0) / 42.0;
      const sm = m * m * (3 - 2 * m);
      return meadowHillOnly(x, z) * (1 - sm) + lakeY * sm;
    }
    return lakeY;
  }
  return meadowHillOnly(x, z);
}

const GLSL_HILL_FN = `
float meadowHillOnly(float x, float z) {
  float dx = (x - 4.0) / 76.0;
  float dz = (z + 128.0) / 70.0;
  float bigHill = exp(-(dx * dx + dz * dz)) * 14.0;
  float rx = (x - 26.0) / 22.0;
  float rz = (z + 68.0) / 18.0;
  float rightKnoll = exp(-(rx * rx + rz * rz)) * 4.8;
  float lx = (x + 28.0) / 24.0;
  float lz = (z + 82.0) / 20.0;
  float leftKnoll = exp(-(lx * lx + lz * lz)) * 3.4;
  float wavy =
    sin(x * 0.045 + 0.35) * 0.75 +
    cos(x * 0.095 - 0.85) * 0.45 +
    sin(x * 0.19 + z * 0.035) * 0.25 +
    cos(x * 0.024 + 1.15) * 0.55;
  float zRoll = cos(z * 0.055 - 0.3) * 0.25;
  float lHill1Dx = (x + 112.0) / 42.0;
  float lHill1Dz = (z + 28.0) / 40.0;
  float leftSideHill1 = exp(-(lHill1Dx * lHill1Dx + lHill1Dz * lHill1Dz)) * 8.4;
  float lHill2Dx = (x + 146.0) / 46.0;
  float lHill2Dz = (z - 18.0) / 42.0;
  float leftSideHill2 = exp(-(lHill2Dx * lHill2Dx + lHill2Dz * lHill2Dz)) * 9.2;

  float rHill1Dx = (x - 114.0) / 42.0;
  float rHill1Dz = (z + 24.0) / 40.0;
  float rightSideHill1 = exp(-(rHill1Dx * rHill1Dx + rHill1Dz * rHill1Dz)) * 8.6;
  float rHill2Dx = (x - 148.0) / 46.0;
  float rHill2Dz = (z - 20.0) / 42.0;
  float rightSideHill2 = exp(-(rHill2Dx * rHill2Dx + rHill2Dz * rHill2Dz)) * 9.4;

  float lSideDx = (x + 74.0) / 26.0;
  float lSideDz = (z - 8.0) / 24.0;
  float leftFlankKnoll = exp(-(lSideDx * lSideDx + lSideDz * lSideDz)) * 3.4;
  float rSideDx = (x - 76.0) / 26.0;
  float rSideDz = (z - 12.0) / 24.0;
  float rightFlankKnoll = exp(-(rSideDx * rSideDx + rSideDz * rSideDz)) * 3.6;
  return (
    bigHill +
    rightKnoll +
    leftKnoll +
    leftSideHill1 +
    leftSideHill2 +
    rightSideHill1 +
    rightSideHill2 +
    leftFlankKnoll +
    rightFlankKnoll +
    wavy +
    zRoll +
    0.4
  );
}

float hillHeight(float x, float z) {
  if (z > 12.0) {
    float riseT = clamp((z - 12.0) / 42.0, 0.0, 1.0);
    float bayZ = 54.0 + min(36.0, x * x * 0.0022);
    float dropT = clamp((z - bayZ) / 34.0, 0.0, 1.0);
    float crest = 2.0 + riseT * riseT * (3.0 - 2.0 * riseT) * 7.6;
    float bankSlope = crest - dropT * dropT * 10.2;
    float bankWavy =
      sin(x * 0.045 + 0.4) * 0.45 +
      cos(x * 0.095 - 0.7) * 0.28 +
      sin(x * 0.025 + z * 0.035) * 0.35;
    float sideBank = min(1.0, (abs(x) / 110.0) * (abs(x) / 110.0)) * 4.5 * (1.0 - dropT);
    float lakeY = bankSlope + bankWavy * (1.0 - dropT * 0.5) + sideBank;
    if (z < 54.0) {
      float m = (z - 12.0) / 42.0;
      float sm = m * m * (3.0 - 2.0 * m);
      return mix(meadowHillOnly(x, z), lakeY, sm);
    }
    return lakeY;
  }
  return meadowHillOnly(x, z);
}
`;

// ── WebGL2 Shaders ──────────────────────────────────────────────────────────

const QUAD_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.999, 1.0);
}`;

const LIGHTNING_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
layout(location = 1) in float a_alpha;
out float v_alpha;
void main() {
  v_alpha = a_alpha;
  gl_Position = vec4(a_pos, 0.999, 1.0);
}`;

const LIGHTNING_FRAG = `#version 300 es
precision highp float;
in float v_alpha;
out vec4 outColor;
uniform vec3 u_color;
uniform float u_intensity;
void main() {
  float a = clamp(v_alpha * u_intensity, 0.0, 1.0);
  outColor = vec4(u_color * a, a);
}`;

const SKY_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;

uniform vec2 u_cloudOffset;
uniform float u_time;
uniform float u_dark;
uniform float u_rain;
uniform float u_evening;
uniform float u_lightning;
uniform float u_scrollZoom;
uniform float u_curtain;
uniform vec2 u_camDir;
uniform float u_starAngle;
uniform vec3 u_sunDir;
uniform vec3 u_moonDir;
uniform mat4 u_invProjView;
uniform vec2 u_res;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}
float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 3; i++) {
    v += a * noise(p);
    p = rot * p * 2.04 + vec2(17.3, 9.2);
    a *= 0.5;
  }
  return v;
}

float cloudDensity(vec2 cp, float rain) {
  float base = fbm(cp);
  float detail = fbm(cp * 2.6 + vec2(5.1, -3.4));
  float wispy = noise(cp * 6.2 + vec2(1.7, 8.3));
  float n = base * 0.58 + detail * 0.28 + wispy * 0.14;
  return smoothstep(0.42 - rain * 0.20, 0.64 - rain * 0.15, n);
}

void main() {
  vec2 ndc = v_uv * 2.0 - 1.0;
  vec4 farP = u_invProjView * vec4(ndc, 1.0, 1.0);
  vec4 nearP = u_invProjView * vec4(ndc, -1.0, 1.0);
  vec3 rayDir = normalize(farP.xyz / farP.w - nearP.xyz / nearP.w);

  vec3 sDir = normalize(u_sunDir);
  float sunSide = smoothstep(-0.28, 0.28, rayDir.x * sDir.x);
  float skyEvening = u_evening * (1.0 - smoothstep(0.35, 0.80, u_dark));
  float isSunrise = smoothstep(0.10, -0.22, sDir.x) * skyEvening;

  vec3 dayTop = mix(vec3(0.11, 0.41, 0.77), vec3(0.28, 0.48, 0.78), skyEvening);
  vec3 dayMid = mix(
    vec3(0.60, 0.80, 0.94),
    mix(vec3(0.74, 0.34, 0.28), vec3(0.96, 0.22, 0.12), sunSide),
    skyEvening
  );
  vec3 dayHor = mix(
    vec3(0.78, 0.86, 0.93),
    mix(vec3(0.84, 0.28, 0.18), vec3(1.0, 0.16, 0.08), sunSide),
    skyEvening
  );
  dayTop = mix(dayTop, vec3(0.40, 0.65, 0.92), isSunrise * 0.58);
  dayMid = mix(dayMid, vec3(0.74, 0.76, 0.88), isSunrise * 0.45);
  dayHor = mix(dayHor, vec3(0.95, 0.52, 0.42), isSunrise * 0.42);

  dayTop = mix(dayTop, vec3(0.24, 0.32, 0.40), u_rain * 0.85);
  dayMid = mix(dayMid, vec3(0.55, 0.62, 0.68), u_rain * 0.85);
  dayHor = mix(dayHor, vec3(0.68, 0.72, 0.75), u_rain * 0.85);

  vec3 nightTop = mix(vec3(0.025, 0.042, 0.085), vec3(0.04, 0.055, 0.09), u_rain * 0.7);
  vec3 nightMid = mix(vec3(0.055, 0.09, 0.16), vec3(0.07, 0.095, 0.14), u_rain * 0.7);
  vec3 nightHor = mix(vec3(0.11, 0.18, 0.27), vec3(0.10, 0.13, 0.18), u_rain * 0.7);

  vec3 topCol = mix(dayTop, nightTop, u_dark);
  vec3 midCol = mix(dayMid, nightMid, u_dark);
  vec3 horCol = mix(dayHor, nightHor, u_dark);

  float skyT = clamp((v_uv.y - 0.20) / 0.80, 0.0, 1.0);
  vec3 col = mix(horCol, midCol, smoothstep(0.0, 0.52, skyT));
  col = mix(col, topCol, smoothstep(0.45, 1.0, skyT));

  // Sun & Moon: never fade out near horizon; sun sharpens to 0 blur as it touches the horizon
  float rainHide = smoothstep(0.65, 0.0, u_rain);
  vec3 nightSkyBase = col;
  float skyAlpha = mix(1.0, 0.0, smoothstep(0.65, 0.98, u_dark) * rainHide);
  col *= skyAlpha;

  // Stars rotate on the exact same 90° overhead great-circle path as the sun and moon
  float starVis = smoothstep(0.45, 0.90, u_dark) * rainHide;
  if (starVis > 0.01 && rayDir.y > -0.05) {
    vec3 k = vec3(0.887, 0.0, -0.461);
    float ca = cos(-u_starAngle);
    float sa = sin(-u_starAngle);
    vec3 sRay = normalize(
      rayDir * ca +
      cross(k, rayDir) * sa +
      k * dot(k, rayDir) * (1.0 - ca)
    );
    vec2 starGrid = vec2(atan(sRay.x, -sRay.z), asin(clamp(sRay.y, -1.0, 1.0))) * 46.0;
    vec2 cell = floor(starGrid);
    vec2 local = fract(starGrid) - 0.5;
    float h1 = hash(cell);
    if (h1 > 0.84) {
      vec2 offset = vec2(hash(cell + 13.7), hash(cell + 29.3)) - 0.5;
      float d = length(local - offset * 0.55);
      float size = 0.045 + 0.0225 * hash(cell + 7.1);
      float starDot = smoothstep(size, size * 0.15, d);
      float twinkle = 0.25 + 0.75 * (0.5 + 0.5 * sin(u_time * (1.2 + h1 * 2.4) + h1 * 40.0));
      float horizonFade = smoothstep(-0.02, 0.16, rayDir.y);
      float starMask = starDot * starVis * horizonFade;
      vec3 starCol = mix(vec3(0.88, 0.95, 1.0), vec3(1.0, 0.97, 0.85), hash(cell + 51.2));
      // Twinkle smoothly between bright starCol and the night sky background color (never dark)
      col += mix(nightSkyBase, starCol, twinkle) * starMask;
      skyAlpha = max(skyAlpha, starMask);
    }
  }

  float sunAlt = clamp((sDir.y + 0.04) / 0.46, 0.0, 1.0);
  float sunHorizVis = smoothstep(-0.11, -0.02, sDir.y);
  float sunLow = 1.0 - smoothstep(-0.04, 0.50, sDir.y);
  float sunCos = max(dot(rayDir, sDir), 0.0);
  float sunEdge = mix(0.99972, 0.99930, sunAlt);
  float sunDisc = smoothstep(sunEdge, 0.99977, sunCos);
  float sunZenithBoost = 1.0 + smoothstep(0.10, 1.0, max(sDir.y, 0.0)) * 1.4;
  float sunWideHalo = pow(sunCos, 5.0) * 0.14 * sunAlt;
  float sunTightGlow = (pow(sunCos, 22.0) * 0.28 + pow(sunCos, 110.0) * 0.58) * sunHorizVis;
  float sunHalo = (sunWideHalo + sunTightGlow) * sunZenithBoost;
  vec3 sunColor = mix(vec3(1.0, 0.95, 0.84), vec3(1.0, 0.20, 0.05), sunLow);
  vec3 sunDiscColor = mix(vec3(1.0, 0.99, 0.94), vec3(1.0, 0.24, 0.07), sunLow * 0.96);
  float sunContrib = (sunHalo + sunDisc * 1.25 * sunZenithBoost) * rainHide;
  col += (sunColor * sunHalo + sunDiscColor * sunDisc * 1.25 * sunZenithBoost) * rainHide;
  skyAlpha = max(skyAlpha, clamp(sunContrib, 0.0, 1.0));

  vec3 mDir = normalize(u_moonDir);
  float moonCos = max(dot(rayDir, mDir), 0.0);
  vec3 mUpRef = abs(mDir.y) > 0.99 ? vec3(0.0, 0.0, -1.0) : vec3(0.0, 1.0, 0.0);
  vec3 mRight = normalize(cross(mUpRef, mDir));
  vec3 mUp = cross(mDir, mRight);
  float moonR = 0.022;
  vec2 mLocal = vec2(dot(rayDir, mRight), dot(rayDir, mUp)) / moonR;
  float mDist = length(mLocal);
  float moonLow = 1.0 - smoothstep(-0.04, 0.50, mDir.y);
  float moonHorizVis = smoothstep(-0.11, -0.02, mDir.y);
  float moonHalo = (pow(moonCos, 28.0) * (0.07 + moonLow * 0.12) + pow(moonCos, 160.0) * (0.10 + moonLow * 0.18)) * moonHorizVis;
  vec3 moonGlow = mix(vec3(0.62, 0.78, 0.98), vec3(1.0, 0.26, 0.10), moonLow * 0.95) * moonHalo;
  if (mDist < 1.0 && dot(rayDir, mDir) > 0.0) {
    float moonEdge = smoothstep(1.0, 0.94, mDist);
    float mz = sqrt(max(0.0, 1.0 - mDist * mDist));
    vec2 sp = mLocal / (0.68 + 0.32 * mz);

    // Multi-scale domain warp to break up basins into organic lunar coastlines
    vec2 warp1 = vec2(fbm(sp * 3.8 + vec2(1.7, 4.3)) - 0.5, fbm(sp * 3.8 + vec2(6.9, 2.1)) - 0.5) * 0.24;
    vec2 warp2 = vec2(fbm(sp * 11.0 + vec2(2.3, 8.1)) - 0.5, fbm(sp * 11.0 + vec2(5.4, 3.7)) - 0.5) * 0.08;
    vec2 mp = sp + warp1 + warp2;

    // Distinct, separated near-side lunar maria (soft falloffs so highlands bridge between them)
    float imbrium  = exp(-dot(mp - vec2(-0.24,  0.30), mp - vec2(-0.24,  0.30)) * 18.0);
    float procell  = exp(-dot((mp - vec2(-0.48,  0.02)) * vec2(1.4, 0.85), (mp - vec2(-0.48,  0.02)) * vec2(1.4, 0.85)) * 11.0);
    float seren    = exp(-dot(mp - vec2( 0.18,  0.28), mp - vec2( 0.18,  0.28)) * 24.0);
    float tranqu   = exp(-dot(mp - vec2( 0.34,  0.02), mp - vec2( 0.34,  0.02)) * 22.0);
    float crisium  = exp(-dot((mp - vec2( 0.64,  0.24)) * vec2(1.5, 1.2), (mp - vec2( 0.64,  0.24)) * vec2(1.5, 1.2)) * 42.0);
    float foecund  = exp(-dot(mp - vec2( 0.52, -0.18), mp - vec2( 0.52, -0.18)) * 26.0);
    float nectaris = exp(-dot(mp - vec2( 0.30, -0.28), mp - vec2( 0.30, -0.28)) * 34.0);
    float nubium   = exp(-dot(mp - vec2(-0.22, -0.32), mp - vec2(-0.22, -0.32)) * 20.0);

    float basin = clamp(
      imbrium * 0.85 + procell * 0.80 + seren * 0.85 + tranqu * 0.82 +
      crisium * 0.90 + foecund * 0.72 + nectaris * 0.70 + nubium * 0.68,
      0.0, 1.0
    );

    // Fine mottled albedo & cratered highland grain (prevents flat/cartoonish patches)
    float detail1 = fbm(sp * 6.5 + vec2(3.1, -2.4));
    float detail2 = fbm(sp * 16.0 - vec2(1.9, 5.2));
    float craters = noise(sp * 28.0 + vec2(4.2, -1.8)) * 0.55 + noise(sp * 58.0 - vec2(1.7, 6.3)) * 0.45;

    // Soft, gradual mare shading modulated by fine lunar geology
    float mareShade = clamp(basin * (0.55 + 0.75 * detail1) + (detail2 - 0.5) * 0.22, 0.0, 1.0);
    mareShade = smoothstep(0.18, 0.88, mareShade);

    // Bright ray craters: Tycho (south) & Copernicus (west-central)
    vec2 tychoD = sp - vec2(-0.14, -0.58);
    float tychoAng = atan(tychoD.y, tychoD.x);
    float tychoRays = pow(max(0.0, sin(tychoAng * 8.0 + 0.7) * 0.5 + 0.5), 3.5) * exp(-length(tychoD) * 2.8);
    float tychoCore = exp(-dot(tychoD, tychoD) * 240.0);
    float copernicus = exp(-dot(sp - vec2(-0.28, 0.08), sp - vec2(-0.28, 0.08)) * 160.0);

    float fullMoonLimb = mix(0.82, 1.0, smoothstep(0.0, 0.42, mz));
    vec3 mareCol = vec3(0.56, 0.58, 0.61);
    vec3 highlandCol = vec3(0.90, 0.90, 0.87);
    vec3 moonTex = mix(highlandCol, mareCol, mareShade * 0.85);
    moonTex += vec3(0.10, 0.10, 0.09) * clamp(tychoCore * 0.8 + tychoRays * 0.35 + copernicus * 0.5, 0.0, 0.5);
    moonTex *= 0.90 + 0.16 * craters;
    moonTex *= fullMoonLimb;
    // Atmospheric Rayleigh scattering tints the moon reddish-amber when rising or setting near the horizon
    moonTex *= mix(vec3(1.0), vec3(1.16, 0.34, 0.16), moonLow * 0.96);

    float moonA = moonEdge * rainHide;
    col = col * (1.0 - moonA) + moonTex * 0.96 * moonA;
    skyAlpha = max(skyAlpha, moonA);
  }
  float moonGlowA = clamp(moonHalo * u_dark * rainHide, 0.0, 1.0);
  col += moonGlow * u_dark * rainHide;
  skyAlpha = max(skyAlpha, moonGlowA);

  // Textured 360° cumulus clouds projected onto a continuous overhead dome so there is zero seam at any yaw
  float cloudElev = rayDir.y;
  float cloudMask = smoothstep(0.015, 0.14, cloudElev) * (1.0 - smoothstep(0.55, 0.88, cloudElev));
  if (cloudMask > 0.01) {
    float denom = max(0.14, cloudElev + 0.12);
    vec2 cp = (rayDir.xz / denom) * 1.10 - u_cloudOffset;
    float d = cloudDensity(cp, u_rain) * cloudMask;
    if (d > 0.005) {
      vec2 sunStep = vec2(clamp(sDir.x, -0.6, 0.6) * 0.08, clamp(sDir.z, -0.6, 0.6) * 0.08 + 0.06);
      float dLit = cloudDensity(cp + sunStep, u_rain);
      float rawShadow = clamp(0.62 + (d - dLit) * 1.15, 0.22, 0.96);
      float selfShadow = mix(0.58, rawShadow, smoothstep(0.15, 0.65, d));
      float cloudEvening = u_evening * (1.0 - smoothstep(0.0, 0.30, u_dark));
      vec3 dayHighlight = mix(vec3(1.0, 0.995, 0.985), vec3(1.0, 0.62, 0.46), cloudEvening * 0.72);
      vec3 dayShade = mix(vec3(0.64, 0.73, 0.84), vec3(0.48, 0.38, 0.46), cloudEvening * 0.60);
      vec3 dayCloud = mix(dayShade, dayHighlight, selfShadow);
      vec3 dayStormCloud = mix(vec3(0.18, 0.22, 0.27), vec3(0.36, 0.41, 0.47), selfShadow);
      dayCloud = mix(dayCloud, dayStormCloud, u_rain * 0.95);
      vec3 nightCloud = mix(vec3(0.025, 0.045, 0.085), vec3(0.14, 0.20, 0.32), selfShadow);
      nightCloud = mix(nightCloud, vec3(0.02, 0.03, 0.055), u_rain * 0.88);
      vec3 cloudCol = mix(dayCloud, nightCloud, u_dark);
      cloudCol += vec3(0.55, 0.65, 0.88) * u_lightning * (0.45 + selfShadow * 0.55);
      float cloudOpacity = mix(0.90, 0.96, u_rain) * d;
      col = col * (1.0 - cloudOpacity) + cloudCol * cloudOpacity;
      skyAlpha = max(skyAlpha, cloudOpacity);
    }
  }
  col += vec3(0.24, 0.30, 0.44) * u_lightning * u_rain;

  // 360° world-locked mountain silhouettes using periodic azimuth (az = 0 at 0° meadow, ±π at 180° lake)
  float az = atan(rayDir.x, -rayDir.z);
  float elev = rayDir.y;
  float lakeSideBlend = 0.5 - 0.5 * cos(az);
  // Farther mountain silhouettes — organic mix of gentle curves & subtle peaks
  float az01 = az * 0.15915494309 + 0.5;
  float rawTri1 = 1.0 - abs(fract(az01 * 11.0 + 0.15) * 2.0 - 1.0);
  float rawTri2 = 1.0 - abs(fract(az01 * 23.0 - 0.35) * 2.0 - 1.0);
  float smoothTri1 = rawTri1 * rawTri1 * (3.0 - 2.0 * rawTri1);
  float smoothTri2 = rawTri2 * rawTri2 * (3.0 - 2.0 * rawTri2);
  // Random-looking regional curve factor (seamless around 360°)
  float roundMask = smoothstep(0.28, 0.76, noise(vec2(cos(az) * 3.4 + 1.7, sin(az) * 3.4 - 0.9)));
  float organicNoise = (fbm(vec2(cos(az) * 2.8 + 4.3, sin(az) * 2.8 + 2.1)) - 0.5) * 0.026;
  float triFar1 = mix(rawTri1, smoothTri1, 0.45 + 0.55 * roundMask);
  float triFar2 = mix(rawTri2, smoothTri2, 0.55 + 0.45 * roundMask);
  float lakePeaksFar =
    triFar1 * 0.030 +
    triFar2 * 0.014 +
    organicNoise +
    0.018;
  float rightRiseFar = smoothstep(0.15, 0.75, sin(az)) * (0.014 + 0.006 * triFar2);
  float leftRiseFar = smoothstep(0.05, 0.85, -sin(az)) * (0.032 + 0.010 * triFar1);
  float meadowMtnFar = -0.112 + triFar1 * 0.014 + triFar2 * 0.006 + organicNoise * 0.65 + rightRiseFar + leftRiseFar;
  float mtnFar = mix(meadowMtnFar, -0.062 + lakePeaksFar, lakeSideBlend);
  if (elev < mtnFar) {
    vec3 mtnFarDay = mix(vec3(0.68, 0.73, 0.68), vec3(0.16, 0.12, 0.15), u_evening * 0.90);
    vec3 lakeMtnFarDay = mix(vec3(0.48, 0.57, 0.66), vec3(0.28, 0.20, 0.28), u_evening * 0.85);
    mtnFarDay = mix(mtnFarDay, lakeMtnFarDay, lakeSideBlend);
    mtnFarDay = mix(mtnFarDay, vec3(0.28, 0.33, 0.38), u_rain * 0.90);
    vec3 mtnFarNight = vec3(0.018, 0.026, 0.042);
    float hazeAmt = 0.54 * (1.0 - max(u_rain, u_dark) * 0.45) * (1.0 - u_evening * 0.50);
    vec3 mtnHazeCol = mix(horCol, vec3(0.055, 0.082, 0.125), u_dark * 0.72);
    vec3 mtnCol = mix(mix(mtnFarDay, mtnFarNight, u_dark), mtnHazeCol, hazeAmt);
    float mtnMask = smoothstep(mtnFar, mtnFar - 0.0014, elev);
    col = mix(col, mtnCol, mtnMask);
    skyAlpha = max(skyAlpha, mtnMask);
  }

  float rightRiseMid = smoothstep(0.25, 0.85, sin(az)) * 0.026;
  float leftRiseMid = smoothstep(0.10, 0.90, -sin(az)) * (0.054 + 0.012 * sin(az * 5.0 - 0.3));
  float meadowMtnMid = -0.072 + cos(az * 3.0 - 0.6) * 0.016 + sin(az * 6.0 + 0.9) * 0.007 + organicNoise * 0.5 + rightRiseMid + leftRiseMid;
  float mtnMid = mix(meadowMtnMid, -0.25, smoothstep(0.25, 0.68, lakeSideBlend));
  if (elev < mtnMid) {
    vec3 mtnMidDay = mix(vec3(0.72, 0.76, 0.64), vec3(0.18, 0.13, 0.16), u_evening * 0.90);
    vec3 lakeMtnMidDay = mix(vec3(0.28, 0.39, 0.44), vec3(0.18, 0.12, 0.18), u_evening * 0.88);
    mtnMidDay = mix(mtnMidDay, lakeMtnMidDay, lakeSideBlend);
    mtnMidDay = mix(mtnMidDay, vec3(0.32, 0.37, 0.42), u_rain * 0.88);
    vec3 mtnMidNight = vec3(0.018, 0.028, 0.042);
    float hazeAmt = 0.40 * (1.0 - max(u_rain, u_dark) * 0.55) * (1.0 - u_evening * 0.60);
    vec3 mtnHazeCol = mix(horCol, vec3(0.055, 0.082, 0.125), u_dark * 0.72);
    vec3 mtnCol = mix(mix(mtnMidDay, mtnMidNight, u_dark), mtnHazeCol, hazeAmt);
    float mtnMask = smoothstep(mtnMid, mtnMid - 0.0014, elev);
    col = mix(col, mtnCol, mtnMask);
    skyAlpha = max(skyAlpha, mtnMask);
  }

  // Slower, 2x denser distant rain layer behind the hill, matching the down-left slant of foreground rain
  if (u_rain > 0.01) {
    vec2 rUv = vec2(az * 0.55, elev);
    float slant = 0.14;
    vec2 g1 = vec2(rUv.x - rUv.y * slant, rUv.y) * vec2(320.0, 24.0);
    float col1 = floor(g1.x);
    float h1 = hash(vec2(col1, 13.7));
    float speed1 = (0.45 + h1 * 0.25) * 5.0;
    float yCell = floor(g1.y + u_time * speed1 + h1 * 17.0);
    float y1 = fract(g1.y + u_time * speed1 + h1 * 17.0);
    float x1 = abs(fract(g1.x) - 0.5);
    float dropMask = step(0.74, hash(vec2(col1, yCell)));
    float streak1 = smoothstep(0.055, 0.01, x1) * smoothstep(0.15, 0.45, y1) * smoothstep(0.95, 0.60, y1);
    float dRain = streak1 * dropMask;

    vec3 dRainCol = mix(vec3(0.84, 0.90, 0.96), vec3(0.58, 0.70, 0.86), u_dark);
    float dRainAlpha = clamp(dRain * 0.22 * u_rain, 0.0, 0.28);
    col = mix(col, dRainCol, dRainAlpha);
    skyAlpha = max(skyAlpha, dRainAlpha);
  }

  float bgKeep = 1.0 - u_curtain;
  outColor = vec4(col * bgKeep, skyAlpha * bgKeep);
}`;

const TERRAIN_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
uniform mat4 u_projView;
out float v_x;
out float v_z;
void main() {
  v_x = a_pos.x;
  v_z = a_pos.z;
  gl_Position = u_projView * vec4(a_pos, 1.0);
}`;

const TERRAIN_FRAG = `#version 300 es
precision highp float;
in float v_x;
in float v_z;
uniform float u_dark;
uniform float u_rain;
uniform float u_evening;
uniform float u_curtain;
out vec4 outColor;

void main() {
  // Deep shaded grass-root turf so zero bare dirt shows through
  vec3 dayGround = mix(vec3(0.09, 0.20, 0.04), vec3(0.11, 0.15, 0.04), u_evening * 0.6);
  dayGround = mix(dayGround, vec3(0.08, 0.16, 0.05), u_rain * 0.6);
  vec3 nightGround = vec3(0.015, 0.038, 0.022);
  vec3 col = mix(dayGround, nightGround, u_dark);

  float distFromCam = length(vec2(v_x, v_z - 17.0));
  // Clip dry terrain just inside the grass rim so fuzzy grass blades always form the hilltop skyline
  if (distFromCam > 226.0 && v_z < 65.0) discard;
  float fogT = smoothstep(65.0, 152.0, distFromCam);
  vec3 dayFog = mix(vec3(0.68, 0.74, 0.52), vec3(0.84, 0.50, 0.34), u_evening * 0.8);
  dayFog = mix(dayFog, vec3(0.48, 0.54, 0.52), u_rain * 0.8);
  vec3 nightFog = vec3(0.07, 0.13, 0.18);
  col = mix(col, mix(dayFog, nightFog, u_dark), fogT * 0.65);

  float bgKeep = 1.0 - u_curtain;
  outColor = vec4(col * bgKeep, bgKeep);
}`;

const PROP_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 3) in float a_isWheel;

uniform mat4 u_projView;
uniform float u_wheelAngle;
uniform vec3 u_wheelPivot;

out vec3 v_normal;
out vec3 v_color;
out float v_z;

void main() {
  vec3 p = a_pos;
  vec3 n = a_normal;

  if (a_isWheel > 0.5) {
    vec3 rel = p - u_wheelPivot;
    float c = cos(u_wheelAngle);
    float s = sin(u_wheelAngle);
    p = u_wheelPivot + vec3(rel.x * c - rel.y * s, rel.x * s + rel.y * c, rel.z);
    n = vec3(n.x * c - n.y * s, n.x * s + n.y * c, n.z);
  }

  v_normal = normalize(n);
  v_color = a_color;
  v_z = p.z;
  gl_Position = u_projView * vec4(p, 1.0);
}`;

const PROP_FRAG = `#version 300 es
precision highp float;
in vec3 v_normal;
in vec3 v_color;
in float v_z;

uniform float u_dark;
uniform float u_rain;
uniform float u_evening;
uniform vec3 u_sunDir;
uniform vec3 u_moonDir;

out vec4 outColor;

void main() {
  vec3 lightDir = normalize(mix(u_sunDir, u_moonDir, u_dark));
  float diff = max(dot(v_normal, lightDir), 0.0);
  float light = 0.44 + diff * 0.56;

  vec3 dayTint = mix(vec3(1.0, 0.98, 0.94), vec3(1.0, 0.68, 0.50), u_evening * 0.75);
  vec3 dayCol = v_color * light * dayTint;
  vec3 nightCol = v_color * (0.20 + diff * 0.24) * vec3(0.65, 0.78, 1.0);
  vec3 col = mix(dayCol, nightCol, u_dark);

  float fogT = smoothstep(-40.0, -95.0, v_z);
  vec3 dayFog = mix(vec3(0.84, 0.85, 0.76), vec3(0.90, 0.54, 0.38), u_evening * 0.8);
  dayFog = mix(dayFog, vec3(0.58, 0.63, 0.66), u_rain * 0.8);
  vec3 nightFog = vec3(0.09, 0.15, 0.22);
  col = mix(col, mix(dayFog, nightFog, u_dark), fogT * 0.48);

  outColor = vec4(col, 1.0);
}`;

const TREE_BARK_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec3 a_color;
layout(location = 3) in float a_flex;

uniform mat4 u_projView;
uniform float u_grassPhase;
uniform float u_windAmp;
uniform vec2 u_windDir;
uniform vec3 u_pullVec;
uniform vec3 u_pullOrigin;
uniform vec3 u_treeBase;

out vec3 v_norm;
out vec3 v_color;
out float v_z;

vec3 rotAxis(vec3 v, vec3 k, float ang) {
  float c = cos(ang);
  float s = sin(ang);
  return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

vec3 applyTreeDeform(vec3 wp, float flex, inout vec3 nrm) {
  float dSq = dot(wp - u_pullOrigin, wp - u_pullOrigin);
  float localProx = exp(-dSq * 0.008);
  float effFlex = flex * (0.82 + 0.34 * localProx);
  float windSway = sin(u_grassPhase * 0.85 + wp.x * 0.25) * u_windAmp * 0.32 * flex;
  vec3 totalPull = u_pullVec * effFlex + vec3(u_windDir.x, 0.0, u_windDir.y) * windSway;
  float hLen = length(totalPull.xz);
  vec3 rel = wp - u_treeBase;
  if (hLen > 0.001) {
    vec3 axis = normalize(vec3(totalPull.z, 0.0, -totalPull.x));
    float ang = min(0.68, hLen * 0.044);
    rel = rotAxis(rel, axis, ang);
    nrm = normalize(rotAxis(nrm, axis, ang));
  }
  vec3 displaced = u_treeBase + rel + vec3(totalPull.x * 0.22, totalPull.y * 0.72, totalPull.z * 0.22);
  return displaced;
}

void main() {
  vec3 nrm = normalize(a_norm);
  vec3 wp = applyTreeDeform(a_pos, a_flex, nrm);
  vec4 clip = u_projView * vec4(wp, 1.0);
  v_norm = nrm;
  v_color = a_color;
  v_z = clip.w * -1.0;
  gl_Position = clip;
}`;

const TREE_BARK_FRAG = `#version 300 es
precision highp float;
in vec3 v_norm;
in vec3 v_color;
in float v_z;

uniform float u_dark;
uniform float u_rain;
uniform float u_evening;
uniform vec3 u_sunDir;
uniform vec3 u_moonDir;

out vec4 outColor;

void main() {
  vec3 lightDir = normalize(mix(u_sunDir, u_moonDir, u_dark));
  float diff = max(dot(v_norm, lightDir), 0.0);
  float hemi = 0.5 + 0.5 * v_norm.y;
  float light = 0.36 + diff * 0.54 + hemi * 0.14;

  vec3 dayTint = mix(vec3(1.0, 0.98, 0.93), vec3(1.0, 0.68, 0.50), u_evening * 0.72);
  vec3 dayCol = v_color * light * dayTint * (1.0 - u_rain * 0.22);
  vec3 nightCol = v_color * (0.16 + diff * 0.22 + hemi * 0.06) * vec3(0.64, 0.76, 1.0);
  vec3 col = mix(dayCol, nightCol, u_dark);

  float fogT = smoothstep(-70.0, -175.0, v_z);
  vec3 dayFog = mix(vec3(0.84, 0.85, 0.76), vec3(0.90, 0.54, 0.38), u_evening * 0.8);
  dayFog = mix(dayFog, vec3(0.58, 0.63, 0.66), u_rain * 0.8);
  vec3 nightFog = vec3(0.09, 0.15, 0.22);
  col = mix(col, mix(dayFog, nightFog, u_dark), fogT * 0.30);
  outColor = vec4(col, 1.0);
}`;

const TREE_LEAF_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_quad; // [-0.5..0.5, 0..1]
layout(location = 1) in vec4 a_instPos; // xyz = world pos, w = flex
layout(location = 2) in vec4 a_instMeta; // x = yaw, y = pitch, z = size, w = shade/phase

uniform mat4 u_projView;
uniform float u_grassPhase;
uniform float u_windAmp;
uniform vec2 u_windDir;
uniform vec3 u_pullVec;
uniform vec3 u_pullOrigin;
uniform vec3 u_treeBase;
uniform vec3 u_canopyCenter;

out vec2 v_uv;
out vec3 v_norm;
out float v_shade;
out float v_sunHeight;
out float v_ao;
out float v_z;

vec3 rotLeafAxis(vec3 v, vec3 k, float ang) {
  float c = cos(ang);
  float s = sin(ang);
  return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

void main() {
  vec3 basePos = a_instPos.xyz;
  float flex = a_instPos.w;
  float yaw = a_instMeta.x;
  float pitch = a_instMeta.y;
  float size = a_instMeta.z;
  float meta = a_instMeta.w;

  float dSq = dot(basePos - u_pullOrigin, basePos - u_pullOrigin);
  float localProx = exp(-dSq * 0.008);
  float effFlex = flex * (0.82 + 0.34 * localProx);

  float flutter = sin(u_grassPhase * 2.5 + meta * 24.0) * (0.045 + u_windAmp * 0.38);
  float branchSway = sin(u_grassPhase * 0.9 + basePos.x * 0.3) * u_windAmp * 0.62 * flex;
  vec3 totalPull = u_pullVec * effFlex + vec3(u_windDir.x, 0.0, u_windDir.y) * branchSway;

  float cy = cos(yaw + flutter);
  float sy = sin(yaw + flutter);
  float cp = cos(pitch + flutter * 0.7);
  float sp = sin(pitch + flutter * 0.7);

  vec3 right = vec3(cy, 0.0, -sy);
  vec3 up = vec3(sy * sp, cp, cy * sp);

  vec3 rel = basePos - u_treeBase;
  float hLen = length(totalPull.xz);
  if (hLen > 0.001) {
    vec3 axis = normalize(vec3(totalPull.z, 0.0, -totalPull.x));
    float ang = min(0.68, hLen * 0.044);
    rel = rotLeafAxis(rel, axis, ang);
    right = rotLeafAxis(right, axis, ang);
    up = rotLeafAxis(up, axis, ang);
  }

  vec3 anchor = u_treeBase + rel + vec3(totalPull.x * 0.22, totalPull.y * 0.72, totalPull.z * 0.22);
  vec3 norm = normalize(cross(right, up));

  vec3 wp = anchor + right * (a_quad.x * size) + up * (a_quad.y * size * 1.32);
  vec4 clip = u_projView * vec4(wp, 1.0);
  v_uv = vec2(a_quad.x + 0.5, a_quad.y);
  v_norm = norm;
  v_shade = fract(meta * 7.13);
  v_sunHeight = clamp((basePos.y - 22.0) / 18.0, 0.0, 1.0);
  float radial = clamp(length(basePos - u_canopyCenter) / 12.0, 0.0, 1.0);
  v_ao = 0.38 + 0.62 * smoothstep(0.05, 0.98, radial);
  v_z = clip.w * -1.0;
  gl_Position = clip;
}`;

const TREE_LEAF_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_norm;
in float v_shade;
in float v_sunHeight;
in float v_ao;
in float v_z;

uniform float u_dark;
uniform float u_rain;
uniform float u_evening;
uniform vec3 u_sunDir;
uniform vec3 u_moonDir;

out vec4 outColor;

void main() {
  float u = v_uv.x - 0.5;
  float v = v_uv.y;
  float widthAtV = sin(pow(clamp(v, 0.0, 1.0), 0.65) * 3.14159265) * 0.46;
  widthAtV += sin(v * 26.0) * 0.016 * sin(v * 3.14159265);
  if (abs(u) > widthAtV || v < 0.03 || v > 0.99) discard;

  vec3 lightDir = normalize(mix(u_sunDir, u_moonDir, u_dark));
  float ndl = dot(v_norm, lightDir);
  float diff = max(ndl, 0.0) * 0.72 + max(-ndl, 0.0) * 0.32;
  float leafT = clamp(v_sunHeight * 0.58 + diff * 0.34 + v_shade * 0.15 - 0.06, 0.0, 1.0);

  vec3 dayRoot = mix(vec3(0.08, 0.18, 0.04), vec3(0.07, 0.15, 0.05), u_rain * 0.6);
  vec3 dayMid  = mix(vec3(0.24, 0.46, 0.11), vec3(0.18, 0.35, 0.11), u_rain * 0.6);
  vec3 dayTip  = mix(vec3(0.54, 0.72, 0.24), vec3(0.32, 0.48, 0.19), u_rain * 0.65);
  dayTip = mix(dayTip, vec3(0.66, 0.75, 0.30), v_shade * 0.45);
  dayTip = mix(dayTip, vec3(0.82, 0.50, 0.22), u_evening * 0.58);

  vec3 nightRoot = vec3(0.015, 0.04, 0.025);
  vec3 nightMid  = vec3(0.055, 0.14, 0.085);
  vec3 nightTip  = mix(vec3(0.11, 0.24, 0.15), vec3(0.15, 0.30, 0.19), v_shade * 0.4);

  vec3 rootCol = mix(dayRoot, nightRoot, u_dark);
  vec3 midCol  = mix(dayMid, nightMid, u_dark);
  vec3 tipCol  = mix(dayTip, nightTip, u_dark);

  vec3 col = mix(rootCol, midCol, smoothstep(0.0, 0.48, leafT));
  col = mix(col, tipCol, smoothstep(0.48, 1.0, leafT));
  col *= mix(1.0, v_ao, 1.0 - u_dark * 0.40);

  float midrib = smoothstep(0.035, 0.0, abs(u)) * 0.08;
  col += midrib * mix(vec3(0.95, 1.0, 0.65), vec3(0.3, 0.5, 0.4), u_dark);
  col += vec3(0.07, 0.09, 0.10) * u_rain * smoothstep(0.55, 1.0, leafT);

  float fogT = smoothstep(-70.0, -175.0, v_z);
  vec3 dayFog = mix(vec3(0.82, 0.84, 0.68), vec3(0.92, 0.52, 0.36), u_evening * 0.8);
  dayFog = mix(dayFog, vec3(0.56, 0.62, 0.63), u_rain * 0.8);
  vec3 nightFog = vec3(0.08, 0.14, 0.20);
  col = mix(col, mix(dayFog, nightFog, u_dark), fogT * 0.32);
  outColor = vec4(col, 1.0);
}`;

const GRASS_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_blade;    // x: -1..1 width, y: 0..1 height t
layout(location = 1) in vec4 a_instPos;  // x, z, height, yaw
layout(location = 2) in vec4 a_instMeta; // lean, phase, colorSeed, stiffness

uniform mat4 u_projView;
uniform float u_grassPhase;
uniform float u_windAmp;
uniform vec2 u_windDir;
uniform float u_scrollZoom;
uniform float u_curtain;
uniform vec2 u_camDir;
uniform vec4 u_hoverPos;   // x = wx, y = wz, z = velX, w = velZ
uniform float u_hoverStr;  // 0..1 persistent hover strength
uniform float u_trailActive;
uniform vec4 u_trail[16];  // xy = world (x, z), z = dirX, w = dirZ
uniform float u_trailStr[16]; // 0..1 slowly decaying trail strength

out float v_t;
out float v_x;
out float v_z;
out float v_colorSeed;
out float v_glow;
out float v_xSide;

${GLSL_HILL_FN}

vec2 computeDirectionalPush(vec2 posXZ, vec2 centerXZ, vec2 velXZ, float strength, float radius) {
  vec2 diff = posXZ - centerXZ;
  float d = length(diff);
  if (d >= radius) return vec2(0.0);
  float f = 1.0 - d / radius;
  float smoothF = f * f * (3.0 - 2.0 * f) * strength;

  vec2 radial = d > 0.001 ? diff / d : vec2(0.0, -1.0);
  // Pure radial air-blow in all directions except towards the camera (+Z)
  radial.y = min(radial.y, 0.0);
  return radial * 1.65 * smoothF;
}

void main() {
  float t = a_blade.y;
  v_t = t;
  v_xSide = a_blade.x;
  float wx = a_instPos.x;
  float wz = a_instPos.y;
  v_x = wx;
  v_z = wz;
  v_colorSeed = a_instMeta.z;

  float groundY = hillHeight(wx, wz) - 0.10;
  float distFromCam = length(vec2(wx, wz - 17.0));
  float nearBoost = 1.0 + smoothstep(92.0, 32.0, distFromCam);
  float farCrestBoost = 1.0 + smoothstep(130.0, 225.0, distFromCam) * 0.65;
  float bladeH = a_instPos.z * nearBoost * farCrestBoost;
  float yaw = a_instPos.w;

  // Slender proportional blade width, scaled 2x closer to camera and slightly wider on far slopes to prevent subpixel gaps
  float farWidthBoost = 1.0 + smoothstep(75.0, 195.0, distFromCam) * 1.15;
  float halfW = 0.090 * nearBoost * farWidthBoost * (1.0 - pow(t, 1.2) * 0.95);

  // Smooth accumulated wind phase along wind direction (constant spatial frequencies prevent phase jumps)
  float phase = a_instMeta.y;
  float breezeFactor = clamp((u_windAmp - 0.14) / 0.42, 0.0, 1.0);
  float windProj = dot(vec2(wx, wz), u_windDir);
  float wave1 = sin(u_grassPhase - windProj * 0.15 + phase * 0.14);
  float wave2 = sin(u_grassPhase * 1.85 - windProj * 0.32 + phase * 0.35);
  float gust = (wave1 * 0.76 + wave2 * 0.24) * u_windAmp * 2.15 + u_windAmp * (0.70 + 0.90 * breezeFactor);

  // Persistent cursor hover + slow-reforming 16-point directional trail
  vec2 posXZ = vec2(wx, wz);
  vec2 pushXZ = vec2(0.0);
  float glow = 0.0;

  if (u_hoverStr > 0.01) {
    vec2 p = computeDirectionalPush(posXZ, u_hoverPos.xy, u_hoverPos.zw, u_hoverStr, 6.8);
    pushXZ += p;
    float d = length(posXZ - u_hoverPos.xy);
    if (d < 6.8) glow = max(glow, (1.0 - d / 6.8) * u_hoverStr);
  }

  if (u_trailActive > 0.5) {
    for (int i = 0; i < 16; i++) {
      float s = u_trailStr[i];
      if (s > 0.01) {
        vec4 tp = u_trail[i];
        pushXZ += computeDirectionalPush(posXZ, tp.xy, tp.zw, s * 0.95, 5.8);
        float d = length(posXZ - tp.xy);
        if (d < 5.8) glow = max(glow, (1.0 - d / 5.8) * s);
      }
    }
  }
  // Intense, turbulent per-strand air-pressure variation so cursor feels like a wild wind gust
  float jitter1 = sin(u_grassPhase * 4.6 + phase * 3.7 + wx * 0.73 - wz * 0.51);
  float jitter2 = cos(u_grassPhase * 2.9 - phase * 5.3 + wx * 1.15 + wz * 0.89);
  float strandPressure = (0.25 + 1.45 * a_instMeta.z) * (1.40 - 0.50 * a_instMeta.w) * (0.62 + 0.56 * (jitter1 * 0.6 + jitter2 * 0.4));
  pushXZ *= strandPressure * 1.65;
  v_glow = glow;

  // Smoothly settle wind/hover motion and isolate 2 dense foreground curtain layers before bgFadeOut
  float zoomSettle = smoothstep(0.60, 0.95, u_scrollZoom);
  float curtainAnchor = smoothstep(0.45, 0.90, u_scrollZoom);
  float motionKeep = 1.0 - zoomSettle;
  vec2 relFromOrigin = vec2(wx, wz - 17.0);
  float fwdDist = dot(relFromOrigin, u_camDir);
  float sideDist = abs(relFromOrigin.x * u_camDir.y - relFromOrigin.y * u_camDir.x);
  bool layer1 = (fwdDist >= 13.5 && fwdDist <= 14.8 && sideDist <= 16.0);
  bool layer2 = (fwdDist >= 17.5 && fwdDist <= 19.0 && sideDist <= 18.0);
  bool isCurtainStrand = (layer1 || layer2) && a_instMeta.z >= 0.40;
  if (isCurtainStrand && curtainAnchor > 0.001) {
    halfW *= (1.0 + curtainAnchor * 1.32);
  }
  if (zoomSettle > 0.99 && !isCurtainStrand) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  if (!isCurtainStrand && zoomSettle > 0.001) {
    bladeH *= 1.0 - zoomSettle;
  }

  // Dominant cursor & wind bend capped strictly at <= 45° from vertical (90° standing straight)
  float windBend = t * t * motionKeep;
  float tipBend = pow(t, 1.65) * motionKeep;
  float lean = a_instMeta.x * 0.40 * motionKeep;
  float rawDx = (cos(yaw) * lean + gust * u_windDir.x) * windBend + pushXZ.x * tipBend;
  float rawDz = (sin(yaw) * lean + gust * u_windDir.y) * windBend + pushXZ.y * tipBend;
  float maxHoriz = bladeH * t * 0.7071;
  float horizLen = length(vec2(rawDx, rawDz));
  float clampScale = (horizLen > maxHoriz && horizLen > 0.0001) ? (maxHoriz / horizLen) : 1.0;
  float dx = rawDx * clampScale;
  float dz = rawDz * clampScale;
  float dy = sqrt(max(0.0, (bladeH * t) * (bladeH * t) - (dx * dx + dz * dz)));

  float sideX = cos(yaw) * a_blade.x * halfW;
  float sideZ = -sin(yaw) * a_blade.x * halfW;

  vec3 worldPos = vec3(
    wx + sideX + dx,
    groundY + dy,
    wz + sideZ + dz
  );

  vec4 clipPos = u_projView * vec4(worldPos, 1.0);
  // Anchor curtain strands full-height from below viewport well before bgFadeOut so bases never show
  if (curtainAnchor > 0.001 && isCurtainStrand) {
    float ndcY = mix(-1.15, 1.08, t);
    clipPos.y = mix(clipPos.y, ndcY * abs(clipPos.w), curtainAnchor);
  }
  if (u_curtain > 0.001) {
    vec4 rootClip = u_projView * vec4(wx, groundY, wz, 1.0);
    float rootNdcX = rootClip.x / max(0.1, abs(rootClip.w));
    float curtainSide = rootNdcX >= 0.0 ? 1.0 : -1.0;
    // \/ V-curtain: tips/top open wider than roots, pushing strands cleanly to left & right edges
    float vShape = 0.58 + 0.55 * t;
    float pushNdc = u_curtain * (1.42 + 0.35 * (1.0 - smoothstep(0.0, 0.9, abs(rootNdcX)))) * vShape;
    clipPos.x += curtainSide * pushNdc * abs(clipPos.w);
  }
  gl_Position = clipPos;
}`;

const GRASS_FRAG = `#version 300 es
precision highp float;
in float v_t;
in float v_x;
in float v_z;
in float v_colorSeed;
in float v_glow;
in float v_xSide;

uniform float u_dark;
uniform float u_rain;
uniform float u_evening;

out vec4 outColor;

void main() {
  vec3 dayRoot = mix(vec3(0.08, 0.18, 0.04), vec3(0.07, 0.15, 0.05), u_rain * 0.6);
  vec3 dayMid  = mix(vec3(0.24, 0.46, 0.11), vec3(0.18, 0.35, 0.11), u_rain * 0.6);
  vec3 dayTip  = mix(vec3(0.54, 0.72, 0.24), vec3(0.32, 0.48, 0.19), u_rain * 0.65);
  dayTip = mix(dayTip, vec3(0.66, 0.75, 0.30), v_colorSeed * 0.45);
  dayTip = mix(dayTip, vec3(0.82, 0.50, 0.22), u_evening * 0.58);

  vec3 nightRoot = vec3(0.015, 0.04, 0.025);
  vec3 nightMid  = vec3(0.055, 0.14, 0.085);
  vec3 nightTip  = mix(vec3(0.11, 0.24, 0.15), vec3(0.15, 0.30, 0.19), v_colorSeed * 0.4);

  vec3 rootCol = mix(dayRoot, nightRoot, u_dark);
  vec3 midCol  = mix(dayMid, nightMid, u_dark);
  vec3 tipCol  = mix(dayTip, nightTip, u_dark);

  vec3 col = mix(rootCol, midCol, smoothstep(0.0, 0.48, v_t));
  col = mix(col, tipCol, smoothstep(0.48, 1.0, v_t));

  // Organic non-repeating meadow shadow patches (no parallel stripes)
  float distFromCam = length(vec2(v_x, v_z - 17.0));
  vec2 wp = vec2(v_x, v_z);
  float warp = sin(wp.x * 0.067 + wp.y * 0.053) * 2.4 + cos(wp.x * 0.041 - wp.y * 0.079) * 2.1;
  float patch1 = sin(wp.x * 0.083 + warp * 0.7) * cos(wp.y * 0.097 - warp * 0.6);
  float patch2 = sin((wp.x + wp.y) * 0.051 + 1.4) * cos((wp.x - wp.y) * 0.063 - 0.9);
  float denseMask = smoothstep(-0.25, 0.65, patch1 * 0.6 + patch2 * 0.4);
  col = mix(col, col * vec3(0.48, 0.58, 0.46), denseMask * 0.56);

  float midrib = (1.0 - abs(v_xSide)) * 0.08 * smoothstep(0.2, 0.9, v_t);
  col += midrib * mix(vec3(0.95, 1.0, 0.65), vec3(0.3, 0.5, 0.4), u_dark);

  col += vec3(0.20, 0.34, 0.25) * v_glow * u_dark * smoothstep(0.2, 1.0, v_t);
  col += vec3(0.07, 0.09, 0.10) * u_rain * smoothstep(0.55, 1.0, v_t);

  // Soft golden sunlit crest mist matching farther hillside equally in all 360° directions
  float fogT = smoothstep(65.0, 152.0, distFromCam);
  vec3 dayFog = mix(vec3(0.82, 0.84, 0.68), vec3(0.92, 0.52, 0.36), u_evening * 0.8);
  dayFog = mix(dayFog, vec3(0.56, 0.62, 0.63), u_rain * 0.8);
  vec3 nightFog = vec3(0.08, 0.14, 0.20);
  col = mix(col, mix(dayFog, nightFog, u_dark), fogT * 0.58);

  outColor = vec4(col, 1.0);
}`;

const FLOWER_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_petal;
layout(location = 1) in vec4 a_instPos; // x, z, height, phase
layout(location = 2) in vec4 a_instCol; // r, g, b, size

uniform mat4 u_projView;
uniform float u_grassPhase;
uniform float u_windAmp;
uniform vec2 u_windDir;
uniform float u_scrollZoom;
uniform float u_curtain;
uniform vec2 u_camDir;
uniform vec4 u_hoverPos;
uniform float u_hoverStr;
uniform float u_trailActive;
uniform vec4 u_trail[16];
uniform float u_trailStr[16];

out vec2 v_uv;
out vec3 v_col;
out float v_z;
out float v_glow;

${GLSL_HILL_FN}

vec2 computeDirectionalPush(vec2 posXZ, vec2 centerXZ, vec2 velXZ, float strength, float radius) {
  vec2 diff = posXZ - centerXZ;
  float d = length(diff);
  if (d >= radius) return vec2(0.0);
  float f = 1.0 - d / radius;
  float smoothF = f * f * (3.0 - 2.0 * f) * strength;

  vec2 radial = d > 0.001 ? diff / d : vec2(0.0, -1.0);
  // Pure radial air-blow in all directions except towards the camera (+Z)
  radial.y = min(radial.y, 0.0);
  return radial * 1.65 * smoothF;
}

void main() {
  v_uv = a_petal;
  v_col = a_instCol.rgb;
  float wx = a_instPos.x;
  float wz = a_instPos.y;
  v_z = wz;

  float groundY = hillHeight(wx, wz) - 0.05;
  float h = a_instPos.z;
  float phase = a_instPos.w;
  float windProj = dot(vec2(wx, wz), u_windDir);

  float gust = sin(u_grassPhase - windProj * 0.17 + phase * 0.25) * u_windAmp * 2.1 + (u_windAmp * 0.7);

  vec2 posXZ = vec2(wx, wz);
  vec2 pushXZ = vec2(0.0);
  float glow = 0.0;

  if (u_hoverStr > 0.01) {
    pushXZ += computeDirectionalPush(posXZ, u_hoverPos.xy, u_hoverPos.zw, u_hoverStr, 6.8);
    float d = length(posXZ - u_hoverPos.xy);
    if (d < 6.8) glow = max(glow, (1.0 - d / 6.8) * u_hoverStr);
  }

  if (u_trailActive > 0.5) {
    for (int i = 0; i < 16; i++) {
      float s = u_trailStr[i];
      if (s > 0.01) {
        vec4 tp = u_trail[i];
        pushXZ += computeDirectionalPush(posXZ, tp.xy, tp.zw, s * 0.95, 5.8);
        float d = length(posXZ - tp.xy);
        if (d < 5.8) glow = max(glow, (1.0 - d / 5.8) * s);
      }
    }
  }
  float jitter1 = sin(u_grassPhase * 4.6 + phase * 3.7 + wx * 0.73 - wz * 0.51);
  float jitter2 = cos(u_grassPhase * 2.9 - phase * 5.3 + wx * 1.15 + wz * 0.89);
  float flowerPressure = 0.85 + 0.40 * (jitter1 * 0.6 + jitter2 * 0.4);
  pushXZ *= flowerPressure * 1.65;
  v_glow = glow;

  float rawDx = gust * u_windDir.x + pushXZ.x;
  float rawDz = gust * u_windDir.y + pushXZ.y;
  float maxHoriz = h * 0.7071;
  float horizLen = length(vec2(rawDx, rawDz));
  float clampScale = (horizLen > maxHoriz && horizLen > 0.0001) ? (maxHoriz / horizLen) : 1.0;
  float dx = rawDx * clampScale;
  float dz = rawDz * clampScale;
  float dy = sqrt(max(0.0, h * h - (dx * dx + dz * dz)));

  if (u_curtain > 0.001) {
    float sideDir = wx >= 0.0 ? 1.0 : -1.0;
    float centerFocus = 1.0 - smoothstep(0.0, 20.0, abs(wx));
    float partShift = u_curtain * (5.5 + 22.0 * centerFocus);
    wx += sideDir * partShift;
    dx += sideDir * partShift * 0.65;
  }

  vec3 center = vec3(
    wx + dx,
    groundY + dy,
    wz + dz
  );

  float sz = a_instCol.w;
  vec3 pos = center + vec3(a_petal.x * sz, a_petal.y * sz * 0.65, a_petal.y * sz * 0.55);
  vec4 clipPos = u_projView * vec4(pos, 1.0);
  if (u_curtain > 0.001) {
    vec4 rootClip = u_projView * vec4(wx, groundY, wz, 1.0);
    float rootNdcX = rootClip.x / max(0.1, abs(rootClip.w));
    float curtainSide = rootNdcX >= 0.0 ? 1.0 : -1.0;
    float pushNdc = u_curtain * (1.42 + 0.35 * (1.0 - smoothstep(0.0, 0.9, abs(rootNdcX)))) * 1.13;
    clipPos.x += curtainSide * pushNdc * abs(clipPos.w);
  }
  gl_Position = clipPos;
}`;

const FLOWER_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_col;
in float v_z;
in float v_glow;

uniform float u_dark;
uniform float u_rain;
uniform float u_evening;

out vec4 outColor;

void main() {
  float r = length(v_uv);
  float angle = atan(v_uv.y, v_uv.x);
  float petalEdge = 0.72 + 0.26 * cos(angle * 5.0);
  if (r > petalEdge) discard;

  vec3 col = r < 0.28 ? vec3(0.95, 0.76, 0.18) : v_col;
  col = mix(col, col * mix(vec3(1.0), vec3(1.0, 0.72, 0.55), u_evening * 0.65), 1.0 - u_dark);
  col = mix(col, col * 0.42, u_dark);
  col += v_col * v_glow * u_dark * 0.55;

  float fogT = smoothstep(-48.0, -135.0, v_z);
  vec3 dayFog = mix(vec3(0.82, 0.84, 0.68), vec3(0.92, 0.52, 0.36), u_evening * 0.8);
  dayFog = mix(dayFog, vec3(0.56, 0.62, 0.63), u_rain * 0.8);
  vec3 nightFog = vec3(0.08, 0.14, 0.20);
  col = mix(col, mix(dayFog, nightFog, u_dark), fogT * 0.58);

  outColor = vec4(col, 1.0);
}`;

const LAKE_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
uniform mat4 u_projView;
uniform float u_time;
uniform float u_windAmp;
uniform vec2 u_windDir;
out vec3 v_worldPos;
out float v_z;

void main() {
  vec3 p = a_pos;
  // Gentle physical vertex swell scaled by wind
  float waveAmp = 0.045 + u_windAmp * 0.16;
  float proj = dot(p.xz, u_windDir);
  p.y += sin(proj * 0.34 - u_time * 1.6) * waveAmp;
  p.y += cos(p.x * 0.22 + p.z * 0.29 - u_time * 1.15) * waveAmp * 0.6;
  v_worldPos = p;
  v_z = p.z;
  gl_Position = u_projView * vec4(p, 1.0);
}`;

const LAKE_FRAG = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in float v_z;

uniform float u_time;
uniform float u_dark;
uniform float u_rain;
uniform float u_evening;
uniform float u_lightning;
uniform float u_windAmp;
uniform vec2 u_windDir;
uniform vec2 u_cloudOffset;
uniform vec3 u_camPos;
uniform vec3 u_sunDir;
uniform vec3 u_moonDir;

out vec4 outColor;

${GLSL_HILL_FN}

float wHash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}
float wNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(wHash(i), wHash(i + vec2(1.0, 0.0)), f.x),
    mix(wHash(i + vec2(0.0, 1.0)), wHash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float wFbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * wNoise(p);
    p = rot * p * 2.02 + vec2(11.3, 7.1);
    a *= 0.5;
  }
  return v;
}

float waveHeight(vec2 xz) {
  vec2 w = u_windDir;
  float h = 0.0;
  h += wNoise(xz * 0.19 - w * u_time * 0.90) * 0.42;
  h += wNoise(xz * 0.43 + vec2(-w.y, w.x) * u_time * 0.65) * 0.28;
  h += wNoise(xz * 0.95 - w * u_time * 1.40) * 0.18;
  h += wNoise(xz * 2.10 + vec2(w.y, -w.x) * u_time * 1.80) * 0.09;
  return h * (0.28 + u_windAmp * 0.85 + u_rain * 0.35);
}

void main() {
  vec2 xz = v_worldPos.xz;
  float bedY = hillHeight(xz.x, xz.y);
  float depth = max(0.0, ${LAKE_Y.toFixed(1)} - bedY);

  // Finite-difference animated surface normal
  float eps = 0.38;
  float hL = waveHeight(xz - vec2(eps, 0.0));
  float hR = waveHeight(xz + vec2(eps, 0.0));
  float hD = waveHeight(xz - vec2(0.0, eps));
  float hU = waveHeight(xz + vec2(0.0, eps));
  vec2 rainGrad = vec2(0.0);
  if (u_rain > 0.02) {
    vec2 rp = fract(xz * 0.45) - 0.5;
    float d = length(rp);
    float ringSlope = cos(d * 34.0 - u_time * 12.0 + wHash(floor(xz * 0.45)) * 6.28) * exp(-d * 5.5);
    rainGrad = (rp / max(d, 0.04)) * ringSlope * 0.24 * u_rain;
  }
  vec3 N = normalize(vec3((hL - hR) * 0.85 + rainGrad.x, 1.0, (hD - hU) * 0.85 + rainGrad.y));

  vec3 viewDir = normalize(v_worldPos - u_camPos);
  vec3 R = reflect(viewDir, N);
  R.y = max(0.01, R.y);

  // Fresnel blend: shallow shoreline shows tinted bed, grazing angles mirror the sky & mountains
  float ndv = max(dot(N, -viewDir), 0.0);
  float fresnel = mix(0.18, 0.94, pow(1.0 - ndv, 3.4));

  // Sky reflection colors matching SKY_FRAG
  vec3 dayTop = mix(vec3(0.11, 0.41, 0.77), vec3(0.28, 0.48, 0.78), u_evening);
  vec3 dayMid = mix(vec3(0.60, 0.80, 0.94), vec3(0.86, 0.28, 0.20), u_evening);
  vec3 dayHor = mix(vec3(0.78, 0.86, 0.93), vec3(0.95, 0.22, 0.12), u_evening);
  dayTop = mix(dayTop, vec3(0.24, 0.32, 0.40), u_rain * 0.85);
  dayMid = mix(dayMid, vec3(0.55, 0.62, 0.68), u_rain * 0.85);
  dayHor = mix(dayHor, vec3(0.68, 0.72, 0.75), u_rain * 0.85);

  vec3 nightTop = mix(vec3(0.025, 0.042, 0.085), vec3(0.04, 0.055, 0.09), u_rain * 0.7);
  vec3 nightMid = mix(vec3(0.055, 0.09, 0.16), vec3(0.07, 0.095, 0.14), u_rain * 0.7);
  vec3 nightHor = mix(vec3(0.11, 0.18, 0.27), vec3(0.10, 0.13, 0.18), u_rain * 0.7);

  vec3 topCol = mix(dayTop, nightTop, u_dark);
  vec3 midCol = mix(dayMid, nightMid, u_dark);
  vec3 horCol = mix(dayHor, nightHor, u_dark);

  float rSkyT = clamp(R.y * 1.9, 0.0, 1.0);
  vec3 reflCol = mix(horCol, midCol, smoothstep(0.0, 0.5, rSkyT));
  reflCol = mix(reflCol, topCol, smoothstep(0.45, 1.0, rSkyT));

  // Reflected clouds distorted by wave normals
  vec2 cloudP = (R.xz / max(0.14, R.y + 0.12)) * 1.10 - u_cloudOffset;
  float cD = smoothstep(0.42 - u_rain * 0.22, 0.72 - u_rain * 0.16, wFbm(cloudP));
  vec3 cDay = mix(vec3(0.86, 0.90, 0.95), vec3(0.96, 0.54, 0.38), u_evening * 0.78);
  cDay = mix(cDay, vec3(0.32, 0.37, 0.43), u_rain * 0.9);
  vec3 cNight = mix(vec3(0.12, 0.17, 0.26), vec3(0.06, 0.08, 0.12), u_rain * 0.85);
  reflCol = mix(reflCol, mix(cDay, cNight, u_dark), cD * 0.55);

  // Reflected alpine mountain silhouette behind the lake
  float az = 0.5 - atan(R.x, max(0.001, R.z)) * 0.38;
  float rWave1 = 0.5 + 0.5 * sin(az * 7.8 + 0.9);
  float rWave2 = 0.5 + 0.5 * cos(az * 13.4 - 0.5);
  float rMtnH = 0.06 + rWave1 * 0.095 + rWave2 * 0.05;
  if (R.y < rMtnH) {
    vec3 rMtnDay = mix(vec3(0.24, 0.32, 0.40), vec3(0.18, 0.12, 0.18), u_evening * 0.85);
    vec3 rMtnNight = vec3(0.03, 0.055, 0.09);
    float mMask = smoothstep(rMtnH, rMtnH - 0.02, R.y);
    reflCol = mix(reflCol, mix(rMtnDay, rMtnNight, u_dark), mMask * 0.78);
  }

  // Deep vs shallow water body tint
  vec3 deepDay = mix(vec3(0.04, 0.16, 0.26), vec3(0.10, 0.14, 0.20), u_rain * 0.65);
  vec3 deepNight = vec3(0.012, 0.032, 0.062);
  vec3 shallowDay = mix(vec3(0.10, 0.30, 0.28), vec3(0.14, 0.22, 0.22), u_rain * 0.6);
  vec3 shallowNight = vec3(0.02, 0.06, 0.07);
  float deepT = smoothstep(0.0, 2.2, depth);
  vec3 waterBody = mix(mix(shallowDay, shallowNight, u_dark), mix(deepDay, deepNight, u_dark), deepT);

  vec3 col = mix(waterBody, reflCol, fresnel);

  // Reflected sun disc & warm sunset glow on the lake surface
  vec3 sDir = normalize(u_sunDir);
  float sunLow = 1.0 - smoothstep(-0.04, 0.50, sDir.y);
  float rSunCos = max(dot(R, sDir), 0.0);
  float sunDiscRefl = smoothstep(0.9975, 0.9993, rSunCos);
  float sunGlowRefl = pow(rSunCos, 6.0) * 0.12 + pow(rSunCos, 18.0) * 0.20 + pow(rSunCos, 90.0) * 0.32;
  vec3 sunReflTint = mix(vec3(1.0, 0.94, 0.78), vec3(1.0, 0.32, 0.12), sunLow);
  float sunZenithBoost = 1.0 + smoothstep(0.10, 1.0, max(sDir.y, 0.0)) * 1.2;
  reflCol += sunReflTint * (sunGlowRefl * 1.4 + sunDiscRefl * 1.20) * sunZenithBoost * (1.0 - u_dark * 0.75) * (1.0 - u_rain * 0.85);

  // Shimmering sun / moon specular reflection path across wave crests
  float rainHide = smoothstep(0.65, 0.0, u_rain);
  float sunSpec = (pow(rSunCos, 190.0) * 3.20 + pow(rSunCos, 24.0) * 0.65) * sunZenithBoost;
  vec3 sunGlint = mix(vec3(1.0, 0.94, 0.78), vec3(1.0, 0.32, 0.12), sunLow);
  col += sunGlint * sunSpec * (1.0 - u_dark * 0.78) * rainHide;

  vec3 mDir = normalize(u_moonDir);
  float moonLow = 1.0 - smoothstep(-0.04, 0.50, mDir.y);
  vec3 moonTint = mix(vec3(0.75, 0.86, 1.0), vec3(1.06, 0.38, 0.20), moonLow * 0.95);
  float rMoonCos = max(dot(R, mDir), 0.0);
  float moonDiscRefl = smoothstep(0.9975, 0.9993, rMoonCos);
  float moonSpec = pow(rMoonCos, 160.0) * 0.95 + pow(rMoonCos, 24.0) * 0.16;
  col += moonTint * (moonSpec + moonDiscRefl * 0.45) * u_dark * rainHide;

  // Lightning glint during storms
  col += vec3(0.32, 0.40, 0.58) * u_lightning * u_rain * (0.4 + fresnel * 0.6);

  // Subtle shoreline foam shimmer right where water meets the grass bank
  float foamNoise = wNoise(xz * 1.8 - u_windDir * u_time * 0.8);
  float foam = (1.0 - smoothstep(0.0, 0.45, depth)) * smoothstep(0.35, 0.85, foamNoise);
  vec3 foamCol = mix(vec3(0.86, 0.93, 0.96), vec3(0.28, 0.38, 0.48), u_dark);
  col = mix(col, foamCol, foam * 0.42);

  // Distance horizon mist blending lake seamlessly into far mountains
  float hazeT = smoothstep(75.0, 240.0, v_z);
  col = mix(col, horCol, hazeT * mix(0.62, 0.38, u_rain));

  float alpha = smoothstep(0.0, 0.18, depth);
  outColor = vec4(col, alpha);
}`;

// ── Post-Processing Bloom Shaders ───────────────────────────────────────────

const BLOOM_EXTRACT_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
  vec3 col = texture(u_tex, v_uv).rgb;
  float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
  float bright = smoothstep(0.62, 1.05, luma);
  outColor = vec4(col * bright, 1.0);
}`;

const BLOOM_BLUR_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir; // (1/w, 0) or (0, 1/h)
out vec4 outColor;
void main() {
  vec3 sum = texture(u_tex, v_uv).rgb * 0.227027;
  sum += texture(u_tex, v_uv + u_dir * 1.384615).rgb * 0.316216;
  sum += texture(u_tex, v_uv - u_dir * 1.384615).rgb * 0.316216;
  sum += texture(u_tex, v_uv + u_dir * 3.230769).rgb * 0.070270;
  sum += texture(u_tex, v_uv - u_dir * 3.230769).rgb * 0.070270;
  outColor = vec4(sum, 1.0);
}`;

const COMPOSITE_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloomStrength;
uniform vec2 u_texelSize;
uniform float u_scrollZoom;
uniform float u_curtain;
uniform vec2 u_camDir;
out vec4 outColor;
void main() {
  // Smooth, natural progressive DoF blur on near foreground grass (expands full-screen on scroll zoom)
  float dofT = smoothstep(0.32, 0.0, v_uv.y);
  float baseNearBlur = dofT * dofT * (3.0 - 2.0 * dofT);
  float nearBlur = clamp(baseNearBlur + u_scrollZoom * 0.96, 0.0, 1.0);
  vec4 sceneSample = texture(u_scene, v_uv);
  vec3 sceneCol = sceneSample.rgb;
  float sceneAlpha = sceneSample.a;
  if (nearBlur > 0.01) {
    float r1 = nearBlur * (3.0 + u_scrollZoom * 8.0);
    float r2 = nearBlur * (6.2 + u_scrollZoom * 16.5);
    vec4 blurRgba = sceneSample * 0.14;
    blurRgba += texture(u_scene, v_uv + vec2(r1, 0.0) * u_texelSize) * 0.08;
    blurRgba += texture(u_scene, v_uv + vec2(-r1, 0.0) * u_texelSize) * 0.08;
    blurRgba += texture(u_scene, v_uv + vec2(r1 * 0.5, r1 * 0.866) * u_texelSize) * 0.08;
    blurRgba += texture(u_scene, v_uv + vec2(-r1 * 0.5, r1 * 0.866) * u_texelSize) * 0.08;
    blurRgba += texture(u_scene, v_uv + vec2(r1 * 0.5, -r1 * 0.866) * u_texelSize) * 0.08;
    blurRgba += texture(u_scene, v_uv + vec2(-r1 * 0.5, -r1 * 0.866) * u_texelSize) * 0.08;
    blurRgba += texture(u_scene, v_uv + vec2(0.0, r2) * u_texelSize) * 0.063;
    blurRgba += texture(u_scene, v_uv + vec2(0.0, -r2) * u_texelSize) * 0.063;
    blurRgba += texture(u_scene, v_uv + vec2(r2 * 0.866, r2 * 0.5) * u_texelSize) * 0.063;
    blurRgba += texture(u_scene, v_uv + vec2(-r2 * 0.866, r2 * 0.5) * u_texelSize) * 0.063;
    blurRgba += texture(u_scene, v_uv + vec2(r2 * 0.866, -r2 * 0.5) * u_texelSize) * 0.063;
    blurRgba += texture(u_scene, v_uv + vec2(-r2 * 0.866, -r2 * 0.5) * u_texelSize) * 0.065;
    sceneCol = mix(sceneCol, blurRgba.rgb, nearBlur * 0.96);
    if (u_curtain > 0.001 || u_scrollZoom > 0.94) {
      sceneAlpha = mix(sceneAlpha, blurRgba.a, nearBlur * 0.96);
    }
  }

  vec3 bloomCol = texture(u_bloom, v_uv).rgb;
  vec3 finalCol = sceneCol + bloomCol * u_bloomStrength;
  // Soft filmic shoulder to keep highlights creamy instead of clipped
  finalCol = finalCol / (1.0 + max(vec3(0.0), finalCol - 0.85) * 0.38);
  float bloomAlpha = clamp(max(bloomCol.r, max(bloomCol.g, bloomCol.b)) * u_bloomStrength, 0.0, 1.0);
  float outA = clamp(sceneAlpha + bloomAlpha, 0.0, 1.0);
  float finalFade = 1.0 - smoothstep(0.88, 1.0, u_curtain);
  outColor = vec4(finalCol * finalFade, outA * finalFade);
}`;

// ── Geometry Builders for 3D Terrain & Ranch Structures ─────────────────────

function buildTerrainGeometry(): Float32Array {
  const verts: number[] = [];
  const appendGrid = (
    cols: number,
    rows: number,
    minX: number,
    maxX: number,
    minZ: number,
    maxZ: number,
  ) => {
    for (let r = 0; r < rows; r++) {
      const z0 = minZ + (r / rows) * (maxZ - minZ);
      const z1 = minZ + ((r + 1) / rows) * (maxZ - minZ);
      for (let c = 0; c < cols; c++) {
        const x0 = minX + (c / cols) * (maxX - minX);
        const x1 = minX + ((c + 1) / cols) * (maxX - minX);
        const y00 = hillHeight(x0, z0);
        const y10 = hillHeight(x1, z0);
        const y01 = hillHeight(x0, z1);
        const y11 = hillHeight(x1, z1);

        verts.push(
          x0, y00, z0, x0, y01, z1, x1, y10, z0,
          x1, y10, z0, x0, y01, z1, x1, y11, z1,
        );
      }
    }
  };
  // Single continuous 360° terrain mesh centered around camera (0, 17)
  appendGrid(140, 144, -260, 260, -205, 260);
  return new Float32Array(verts);
}

function buildLakeGeometry(): Float32Array {
  const cols = 64;
  const rows = 48;
  const minX = -300, maxX = 300;
  const minZ = 62, maxZ = 320;
  const verts: number[] = [];
  for (let r = 0; r < rows; r++) {
    const z0 = minZ + (r / rows) * (maxZ - minZ);
    const z1 = minZ + ((r + 1) / rows) * (maxZ - minZ);
    for (let c = 0; c < cols; c++) {
      const x0 = minX + (c / cols) * (maxX - minX);
      const x1 = minX + ((c + 1) / cols) * (maxX - minX);
      verts.push(
        x0, LAKE_Y, z0, x0, LAKE_Y, z1, x1, LAKE_Y, z0,
        x1, LAKE_Y, z0, x0, LAKE_Y, z1, x1, LAKE_Y, z1,
      );
    }
  }
  return new Float32Array(verts);
}

function pushQuad(
  arr: number[],
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  col: [number, number, number],
  isWheel: number,
) {
  const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
  const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
  let nx = uy * vz - uz * vy;
  let ny = uz * vx - ux * vz;
  let nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz) || 1;
  nx /= len; ny /= len; nz /= len;

  const pushV = (p: [number, number, number]) => {
    arr.push(p[0], p[1], p[2], nx, ny, nz, col[0], col[1], col[2], isWheel);
  };
  pushV(p0); pushV(p1); pushV(p2);
  pushV(p0); pushV(p2); pushV(p3);
}

function pushBox(
  arr: number[],
  cx: number, cy: number, cz: number,
  w: number, h: number, d: number,
  col: [number, number, number],
  isWheel = 0,
) {
  const hw = w / 2, hh = h / 2, hd = d / 2;
  const x0 = cx - hw, x1 = cx + hw;
  const y0 = cy - hh, y1 = cy + hh;
  const z0 = cz - hd, z1 = cz + hd;
  pushQuad(arr, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], col, isWheel);
  pushQuad(arr, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], col, isWheel);
  pushQuad(arr, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], col, isWheel);
  pushQuad(arr, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], col, isWheel);
  pushQuad(arr, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], col, isWheel);
}

// Straight continuous 3D beam between two 3D points (eliminates stair-step pixelation)
function pushBeam(
  arr: number[],
  a: [number, number, number],
  b: [number, number, number],
  r: number,
  col: [number, number, number],
  isWheel = 0,
) {
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
  const len = Math.hypot(dx, dy, dz) || 1;
  const ux = dx / len, uy = dy / len, uz = dz / len;
  const up: [number, number, number] = Math.abs(uy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let px = uy * up[2] - uz * up[1];
  let py = uz * up[0] - ux * up[2];
  let pz = ux * up[1] - uy * up[0];
  const plen = Math.hypot(px, py, pz) || 1;
  px = (px / plen) * r; py = (py / plen) * r; pz = (pz / plen) * r;

  const qx = uy * pz - uz * py;
  const qy = uz * px - ux * pz;
  const qz = ux * py - uy * px;
  const qlen = Math.hypot(qx, qy, qz) || 1;
  const rx = (qx / qlen) * r, ry = (qy / qlen) * r, rz = (qz / qlen) * r;

  const a0: [number, number, number] = [a[0] - px - rx, a[1] - py - ry, a[2] - pz - rz];
  const a1: [number, number, number] = [a[0] + px - rx, a[1] + py - ry, a[2] + pz - rz];
  const a2: [number, number, number] = [a[0] + px + rx, a[1] + py + ry, a[2] + pz + rz];
  const a3: [number, number, number] = [a[0] - px + rx, a[1] - py + ry, a[2] - pz + rz];

  const b0: [number, number, number] = [b[0] - px - rx, b[1] - py - ry, b[2] - pz - rz];
  const b1: [number, number, number] = [b[0] + px - rx, b[1] + py - ry, b[2] + pz - rz];
  const b2: [number, number, number] = [b[0] + px + rx, b[1] + py + ry, b[2] + pz + rz];
  const b3: [number, number, number] = [b[0] - px + rx, b[1] - py + ry, b[2] - pz + rz];

  pushQuad(arr, a0, a1, b1, b0, col, isWheel);
  pushQuad(arr, a1, a2, b2, b1, col, isWheel);
  pushQuad(arr, a2, a3, b3, b2, col, isWheel);
  pushQuad(arr, a3, a0, b0, b3, col, isWheel);
}

function buildRanchPropsGeometry(): {
  data: Float32Array;
  wheelPivot: [number, number, number];
} {
  const arr: number[] = [];

  // 1. 3D American Barn & Silo positioned BEHIND the hill crest (outside interactive grass)
  const bx = -62.0;
  const bz = -158.0;
  const by = hillHeight(bx, bz) + 0.6;
  const redBarn: [number, number, number] = [0.58, 0.20, 0.16];
  const roofDark: [number, number, number] = [0.24, 0.23, 0.22];
  const siloGray: [number, number, number] = [0.68, 0.66, 0.62];

  pushBox(arr, bx, by + 2.2, bz, 6.6, 4.4, 4.5, redBarn);
  pushBox(arr, bx, by + 4.9, bz, 4.2, 1.8, 4.2, redBarn);
  pushQuad(arr, [bx - 3.6, by + 4.0, bz + 2.4], [bx, by + 6.1, bz + 2.4], [bx, by + 6.1, bz - 2.4], [bx - 3.6, by + 4.0, bz - 2.4], roofDark, 0);
  pushQuad(arr, [bx, by + 6.1, bz + 2.4], [bx + 3.6, by + 4.0, bz + 2.4], [bx + 3.6, by + 4.0, bz - 2.4], [bx, by + 6.1, bz - 2.4], roofDark, 0);
  pushBox(arr, bx + 4.5, by + 3.3, bz - 0.3, 1.7, 6.6, 1.7, siloGray);
  pushBox(arr, bx + 4.5, by + 6.9, bz - 0.3, 1.35, 0.78, 1.35, [0.76, 0.74, 0.70]);

  // 2. 3D American Farm Windmill positioned ENTIRELY BEHIND the grassy hill crest
  const wx = 58.0;
  const wz = -152.0;
  const wy = hillHeight(wx, wz) + 1.0;
  const steel: [number, number, number] = [0.42, 0.40, 0.38];
  const vaneRed: [number, number, number] = [0.72, 0.25, 0.20];
  const bladeCol: [number, number, number] = [0.88, 0.90, 0.92];

  const towerH = 12.5;
  const legOffsets: [number, number][] = [[-1.3, 1.3], [1.3, 1.3], [1.3, -1.3], [-1.3, -1.3]];
  for (const [lx, lz] of legOffsets) {
    pushBeam(
      arr,
      [wx + lx, wy, wz + lz],
      [wx + lx * 0.22, wy + towerH, wz + lz * 0.22],
      0.09,
      steel,
    );
  }
  for (let s = 1; s < 5; s++) {
    const t0 = (s - 1) / 5;
    const t1 = s / 5;
    const span0 = 1.3 * (1 - t0 * 0.78);
    const span1 = 1.3 * (1 - t1 * 0.78);
    const y0 = wy + towerH * t0;
    const y1 = wy + towerH * t1;
    pushBeam(arr, [wx - span1, y1, wz + span1], [wx + span1, y1, wz + span1], 0.055, steel);
    pushBeam(arr, [wx - span1, y1, wz - span1], [wx + span1, y1, wz - span1], 0.055, steel);
    pushBeam(arr, [wx - span0, y0, wz + span0], [wx + span1, y1, wz + span1], 0.04, steel);
    pushBeam(arr, [wx + span0, y0, wz + span0], [wx - span1, y1, wz + span1], 0.04, steel);
  }
  const pivotY = wy + towerH;
  pushBox(arr, wx + 1.8, pivotY + 0.15, wz - 0.5, 2.4, 1.1, 0.12, vaneRed);

  const wheelPivot: [number, number, number] = [wx, pivotY, wz + 0.6];
  pushBox(arr, wheelPivot[0], wheelPivot[1], wheelPivot[2], 0.55, 0.55, 0.45, steel, 1);
  const numBlades = 14;
  for (let i = 0; i < numBlades; i++) {
    const a = (i / numBlades) * Math.PI * 2;
    const c = Math.cos(a);
    const s = Math.sin(a);
    const r0 = 0.70;
    const r1 = 2.95;
    const w0 = 0.14;
    const w1 = 0.38;
    const p0: [number, number, number] = [wheelPivot[0] + c * r0 - s * w0, wheelPivot[1] + s * r0 + c * w0, wheelPivot[2]];
    const p1: [number, number, number] = [wheelPivot[0] + c * r1 - s * w1, wheelPivot[1] + s * r1 + c * w1, wheelPivot[2] + 0.12];
    const p2: [number, number, number] = [wheelPivot[0] + c * r1 + s * w1, wheelPivot[1] + s * r1 - c * w1, wheelPivot[2] - 0.12];
    const p3: [number, number, number] = [wheelPivot[0] + c * r0 + s * w0, wheelPivot[1] + s * r0 - c * w0, wheelPivot[2]];
    pushQuad(arr, p0, p1, p2, p3, bladeCol, 1);
  }

  return { data: new Float32Array(arr), wheelPivot };
}

function buildTreeGeometry(isMobileTier: boolean): {
  barkData: Float32Array;
  leafInstPos: Float32Array;
  leafInstMeta: Float32Array;
  leafCount: number;
  treeBase: [number, number, number];
  canopyCenter: [number, number, number];
} {
  const rng = createRng(20260814);
  const treeX = 73.0;
  const treeZ = 68.0;
  const treeY = hillHeight(treeX, treeZ) - 0.55;
  const treeBase: [number, number, number] = [treeX, treeY, treeZ];
  const canopyCenter: [number, number, number] = [treeX, treeY + 17.5, treeZ];

  const barkVerts: number[] = [];
  const pushBarkTri = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    n0: [number, number, number],
    n1: [number, number, number],
    n2: [number, number, number],
    c0: [number, number, number],
    c1: [number, number, number],
    c2: [number, number, number],
    f0: number,
    f1: number,
    f2: number,
  ) => {
    barkVerts.push(
      p0[0], p0[1], p0[2], n0[0], n0[1], n0[2], c0[0], c0[1], c0[2], f0,
      p1[0], p1[1], p1[2], n1[0], n1[1], n1[2], c1[0], c1[1], c1[2], f1,
      p2[0], p2[1], p2[2], n2[0], n2[1], n2[2], c2[0], c2[1], c2[2], f2,
    );
  };

  const pushBranchTube = (
    pts: [number, number, number][],
    radii: number[],
    flexes: number[],
    sides: number,
  ) => {
    const rings: { p: [number, number, number]; n: [number, number, number]; c: [number, number, number]; f: number }[][] = [];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(pts.length - 1, i + 1)];
      let tx = next[0] - prev[0];
      let ty = next[1] - prev[1];
      let tz = next[2] - prev[2];
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen; ty /= tLen; tz /= tLen;

      const refX = Math.abs(ty) > 0.9 ? 1 : 0;
      const refY = Math.abs(ty) > 0.9 ? 0 : 1;
      let rx = ty * 0 - tz * refY;
      let ry = tz * refX - tx * 0;
      let rz = tx * refY - ty * refX;
      const rLen = Math.hypot(rx, ry, rz) || 1;
      rx /= rLen; ry /= rLen; rz /= rLen;
      const bx = ty * rz - tz * ry;
      const by = tz * rx - tx * rz;
      const bz = tx * ry - ty * rx;

      const ring: { p: [number, number, number]; n: [number, number, number]; c: [number, number, number]; f: number }[] = [];
      for (let s = 0; s < sides; s++) {
        const ang = (s / sides) * Math.PI * 2;
        const cs = Math.cos(ang);
        const sn = Math.sin(ang);
        const nx = rx * cs + bx * sn;
        const ny = ry * cs + by * sn;
        const nz = rz * cs + bz * sn;
        const rad = radii[i] * (i === 0 ? 1.0 + 0.14 * Math.sin(ang * 4.0) : 1.0);
        const shade = 0.84 + 0.22 * (0.5 + 0.5 * Math.sin(ang * 3.0 + i * 1.1));
        const gRaw = Math.max(0, Math.min(1, 1.0 - (radii[i] - 0.012) / 0.24));
        const gBlend = gRaw * gRaw * (3 - 2 * gRaw);
        const barkR = 0.34 * shade;
        const barkG = 0.23 * shade;
        const barkB = 0.15 * shade;
        const twigR = 0.18 * shade;
        const twigG = 0.38 * shade;
        const twigB = 0.10 * shade;
        ring.push({
          p: [p[0] + nx * rad, p[1] + ny * rad, p[2] + nz * rad],
          n: [nx, ny, nz],
          c: [
            barkR + (twigR - barkR) * gBlend,
            barkG + (twigG - barkG) * gBlend,
            barkB + (twigB - barkB) * gBlend,
          ],
          f: flexes[i],
        });
      }
      rings.push(ring);
    }

    for (let i = 0; i < rings.length - 1; i++) {
      const rA = rings[i];
      const rB = rings[i + 1];
      for (let s = 0; s < sides; s++) {
        const sNext = (s + 1) % sides;
        const a0 = rA[s];
        const a1 = rA[sNext];
        const b0 = rB[s];
        const b1 = rB[sNext];
        pushBarkTri(a0.p, a1.p, b1.p, a0.n, a1.n, b1.n, a0.c, a1.c, b1.c, a0.f, a1.f, b1.f);
        pushBarkTri(a0.p, b1.p, b0.p, a0.n, b1.n, b0.n, a0.c, b1.c, b0.c, a0.f, b1.f, b0.f);
      }
    }
  };

  const trunkPts: [number, number, number][] = [
    [treeX, treeY, treeZ],
    [treeX - 0.10, treeY + 3.2, treeZ + 0.14],
    [treeX - 0.24, treeY + 6.8, treeZ + 0.34],
    [treeX - 0.38, treeY + 10.2, treeZ + 0.54],
    [treeX - 0.52, treeY + 13.4, treeZ + 0.74],
  ];
  const trunkRadii = [2.10, 1.44, 1.12, 0.88, 0.64];
  const trunkFlexes = [0.0, 0.06, 0.18, 0.34, 0.48];
  pushBranchTube(trunkPts, trunkRadii, trunkFlexes, 8);

  const leafClusters: { x: number; y: number; z: number; flex: number; radius: number }[] = [];

  const growBranch = (
    start: [number, number, number],
    dir: [number, number, number],
    length: number,
    rad0: number,
    flex0: number,
    depth: number,
  ) => {
    const steps = depth === 0 ? 4 : depth === 1 ? 3 : 2;
    const pts: [number, number, number][] = [start];
    const radii: number[] = [rad0];
    const flexes: number[] = [flex0];

    let cx = start[0];
    let cy = start[1];
    let cz = start[2];
    let dx = dir[0];
    let dy = dir[1];
    let dz = dir[2];
    let curFlex = flex0;

    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const segLen = length / steps;
      dx += (rng() - 0.5) * 0.28;
      dy += (rng() - 0.38) * 0.22;
      dz += (rng() - 0.5) * 0.28;
      const dLen = Math.hypot(dx, dy, dz) || 1;
      dx /= dLen; dy /= dLen; dz /= dLen;
      cx += dx * segLen;
      cy += dy * segLen;
      cz += dz * segLen;
      curFlex = Math.min(1.08, flex0 + t * (depth === 0 ? 0.26 : depth === 1 ? 0.16 : 0.10));
      pts.push([cx, cy, cz]);
      const taperAmt = depth === 3 ? 0.96 : depth === 2 ? 0.84 : depth === 1 ? 0.72 : 0.62;
      radii.push(Math.max(0.008, rad0 * (1 - t * taperAmt)));
      flexes.push(curFlex);

      if ((depth === 0 && s >= 2) || depth >= 1) {
        leafClusters.push({
          x: cx,
          y: cy,
          z: cz,
          flex: curFlex,
          radius: depth === 0 ? 2.4 : depth === 1 ? 2.5 : depth === 2 ? 2.0 : 1.6,
        });
      }
    }

    pushBranchTube(pts, radii, flexes, depth === 0 ? 6 : depth === 1 ? 5 : 4);

    if (depth < 3) {
      const subCount = depth === 0 ? 4 : depth === 1 ? 3 : 2;
      for (let k = 0; k < subCount; k++) {
        const yaw = rng() * Math.PI * 2;
        const spread = depth === 0 ? 0.65 : depth === 1 ? 0.60 : 0.56;
        const sx = dx + Math.cos(yaw) * spread;
        const sy = Math.max(-0.16, dy + (rng() - 0.36) * 0.68);
        const sz = dz + Math.sin(yaw) * spread;
        const sLen = Math.hypot(sx, sy, sz) || 1;
        const spawnIdx = Math.max(1, Math.min(steps, Math.floor(1 + (k / Math.max(1, subCount - 1)) * (steps - 1))));
        growBranch(
          pts[spawnIdx],
          [sx / sLen, sy / sLen, sz / sLen],
          length * (depth === 0 ? 0.68 : depth === 1 ? 0.64 : 0.58),
          radii[spawnIdx] * 0.66,
          flexes[spawnIdx],
          depth + 1,
        );
      }
    }
  };

  for (let b = 0; b < 10; b++) {
    const az = (b / 10) * Math.PI * 2 + (rng() - 0.5) * 0.32;
    const startIdx = b < 4 ? 3 : 4;
    const pitchUp = b < 4 ? 0.22 + rng() * 0.24 : b < 8 ? 0.45 + rng() * 0.30 : 0.72 + rng() * 0.26;
    const bx = Math.cos(az) * 0.88;
    const by = pitchUp;
    const bz = Math.sin(az) * 0.88;
    const bLen = Math.hypot(bx, by, bz) || 1;
    growBranch(
      trunkPts[startIdx],
      [bx / bLen, by / bLen, bz / bLen],
      (b < 4 ? 10.0 : b < 8 ? 9.8 : 10.4) + rng() * 2.2,
      trunkRadii[startIdx] * 0.66,
      trunkFlexes[startIdx],
      0,
    );
  }
  // Extra limbs filling out the left portion of the tree as seen from the camera
  for (let lb = 0; lb < 4; lb++) {
    const az = -0.96 + (lb - 1.5) * 0.42 + (rng() - 0.5) * 0.18;
    const startIdx = lb < 2 ? 2 : 3;
    const pitchUp = lb < 2 ? 0.20 + rng() * 0.22 : 0.42 + rng() * 0.24;
    const bx = Math.cos(az) * 0.90;
    const by = pitchUp;
    const bz = Math.sin(az) * 0.90;
    const bLen = Math.hypot(bx, by, bz) || 1;
    growBranch(
      trunkPts[startIdx],
      [bx / bLen, by / bLen, bz / bLen],
      9.6 + rng() * 2.4,
      trunkRadii[startIdx] * 0.62,
      trunkFlexes[startIdx],
      0,
    );
  }
  // Extra depth limbs extending onto the far/other side (+forward) and near side (-forward) for full 3D depth
  for (let db = 0; db < 6; db++) {
    const isFarSide = db < 4;
    const baseAz = isFarSide ? 0.61 : 0.61 + Math.PI;
    const az = baseAz + (rng() - 0.5) * 1.15;
    const startIdx = db % 2 === 0 ? 2 : 3;
    const pitchUp = isFarSide ? 0.18 + rng() * 0.38 : 0.26 + rng() * 0.34;
    const bx = Math.cos(az) * 0.92;
    const by = pitchUp;
    const bz = Math.sin(az) * 0.92;
    const bLen = Math.hypot(bx, by, bz) || 1;
    growBranch(
      trunkPts[startIdx],
      [bx / bLen, by / bLen, bz / bLen],
      (isFarSide ? 10.5 : 9.4) + rng() * 2.4,
      trunkRadii[startIdx] * 0.62,
      trunkFlexes[startIdx],
      0,
    );
  }
  // Central branch extending directly toward the camera from the mid-trunk
  {
    const cx = -0.82;
    const cy = 0.28;
    const cz = -0.57;
    const cLen = Math.hypot(cx, cy, cz) || 1;
    growBranch(
      trunkPts[3],
      [cx / cLen, cy / cLen, cz / cLen],
      10.4,
      trunkRadii[3] * 0.68,
      trunkFlexes[3],
      0,
    );
  }
  growBranch(trunkPts[4], [-0.08, 0.96, 0.12], 10.8, 0.56, 0.48, 0);
  growBranch(trunkPts[4], [-0.14, 0.93, 0.20], 9.8, 0.48, 0.48, 0);

  const targetLeaves = isMobileTier ? 34000 : 62000;
  const leafInstPos = new Float32Array(targetLeaves * 4);
  const leafInstMeta = new Float32Array(targetLeaves * 4);

  for (let i = 0; i < targetLeaves; i++) {
    const cl = leafClusters[i % leafClusters.length];
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(2 * rng() - 1);
    const r = Math.pow(rng(), 0.62) * cl.radius;
    const lx = cl.x + Math.sin(phi) * Math.cos(theta) * r;
    const ly = cl.y + Math.cos(phi) * r * 0.78;
    const lz = cl.z + Math.sin(phi) * Math.sin(theta) * r;

    leafInstPos[i * 4 + 0] = lx;
    leafInstPos[i * 4 + 1] = ly;
    leafInstPos[i * 4 + 2] = lz;
    leafInstPos[i * 4 + 3] = Math.min(1.12, cl.flex + (r / Math.max(0.5, cl.radius)) * 0.12);

    leafInstMeta[i * 4 + 0] = rng() * Math.PI * 2;
    leafInstMeta[i * 4 + 1] = (rng() - 0.5) * 1.6;
    leafInstMeta[i * 4 + 2] = 0.24 + rng() * 0.17;
    leafInstMeta[i * 4 + 3] = rng();
  }

  return {
    barkData: new Float32Array(barkVerts),
    leafInstPos,
    leafInstMeta,
    leafCount: targetLeaves,
    treeBase,
    canopyCenter,
  };
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string) {
  const s = gl.createShader(type);
  if (!s) return null;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.error("CountrysideMeadow shader compile error:", gl.getShaderInfoLog(s));
    gl.deleteShader(s);
    return null;
  }
  return s;
}

function createProgram(gl: WebGL2RenderingContext, vSrc: string, fSrc: string) {
  const v = compileShader(gl, gl.VERTEX_SHADER, vSrc);
  const f = compileShader(gl, gl.FRAGMENT_SHADER, fSrc);
  if (!v || !f) return null;
  const p = gl.createProgram();
  if (!p) return null;
  gl.attachShader(p, v);
  gl.attachShader(p, f);
  gl.linkProgram(p);
  gl.deleteShader(v);
  gl.deleteShader(f);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    console.error("CountrysideMeadow program link error:", gl.getProgramInfoLog(p));
    gl.deleteProgram(p);
    return null;
  }
  return p;
}

function createRng(seed: number) {
  let a = seed;
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createFboTexture(gl: WebGL2RenderingContext, w: number, h: number, withDepth: boolean) {
  const fbo = gl.createFramebuffer();
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

  let depthRb: WebGLRenderbuffer | null = null;
  if (withDepth) {
    depthRb = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { fbo, tex, depthRb };
}

let hasPickedInitialWeather = false;

function LakesideMeadowComponent() {
  const containerRef = useRef<HTMLDivElement>(null);
  const glCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);

  const isDark = useSyncExternalStore(subscribeToTheme, getIsDarkTheme, () => true);
  const isDarkRef = useRef(isDark);

  const [weather, setWeather] = useState<WeatherMode>("clear");
  const weatherRef = useRef<WeatherMode>("clear");

  const [customHour, setCustomHour] = useState<number | null>(null);
  const [autoDisplayHour, setAutoDisplayHour] = useState<number>(() => (isDark ? 22.0 : 14.5));
  const customHourRef = useRef<number | null>(null);
  const sliderTargetRef = useRef<number | null>(null);
  const prevSliderHourRef = useRef<number | null>(null);
  const timeSliderRef = useRef<HTMLInputElement>(null);
  const timeOpenRef = useRef(false);
  const controlsRef = useRef<HTMLDivElement>(null);
  const windDirRef = useRef<[number, number]>([0.94, 0.34]);
  useEffect(() => {
    isDarkRef.current = isDark;
    weatherRef.current = weather;
    customHourRef.current = customHour;
    ambientAudio.setDark(isDark);
  }, [isDark, weather, customHour]);
  const [timeOpen, setTimeOpen] = useState(false);
  useEffect(() => {
    timeOpenRef.current = timeOpen;
  }, [timeOpen]);
  const targetYawRef = useRef(0);
  const autoRotateRef = useRef(true);

  useEffect(() => {
    if (!timeOpen) return;
    const handleOutsidePointerDown = (e: PointerEvent) => {
      if (controlsRef.current && !controlsRef.current.contains(e.target as Node)) {
        setTimeOpen(false);
      }
    };
    document.addEventListener("pointerdown", handleOutsidePointerDown, true);
    return () => {
      document.removeEventListener("pointerdown", handleOutsidePointerDown, true);
    };
  }, [timeOpen]);

  const [soundOn, setSoundOn] = useState(true);
  const [loadProgress, setLoadProgress] = useState(0);
  const [isSceneReady, setIsSceneReady] = useState(false);
  const [loaderMounted, setLoaderMounted] = useState(true);

  useEffect(() => {
    if (!isSceneReady) return;
    const t = window.setTimeout(() => setLoaderMounted(false), 750);
    return () => window.clearTimeout(t);
  }, [isSceneReady]);

  const handleWeatherChange = useCallback((next: WeatherMode) => {
    setWeather(next);
    ambientAudio.setWeather(next);
  }, []);

  useEffect(() => {
    if (!hasPickedInitialWeather) {
      hasPickedInitialWeather = true;
      const modes: WeatherMode[] = ["clear", "wind", "rain"];
      const initialWeather = modes[Math.floor(Math.random() * modes.length)];
      const t0 = window.setTimeout(() => handleWeatherChange(initialWeather), 0);
      return () => window.clearTimeout(t0);
    }
    const existing = ambientAudio.getWeather();
    const t0 = window.setTimeout(() => setWeather(existing), 0);
    return () => window.clearTimeout(t0);
  }, [handleWeatherChange]);

  const handleToggleSound = useCallback(async () => {
    const playing = await ambientAudio.toggle();
    setSoundOn(playing);
  }, []);

  const handleRandomize = useCallback(() => {
    const modes: WeatherMode[] = ["clear", "wind", "rain"];
    const nextWeather = modes[Math.floor(Math.random() * modes.length)];
    handleWeatherChange(nextWeather);
    targetYawRef.current = Math.random() * Math.PI * 2;

    const nextH = Math.floor(Math.random() * 96) * 0.25;
    const nextIsDay = nextH >= 6.25 && nextH < 17.75;

    if (prevSliderHourRef.current === null) {
      const base = sliderTargetRef.current ?? (isDarkRef.current ? 21.5 : 14.5);
      const baseMod = ((base % 24) + 24) % 24;
      let initDiff = nextH - baseMod;
      if (initDiff > 12) initDiff -= 24;
      if (initDiff < -12) initDiff += 24;
      sliderTargetRef.current = base + initDiff;
    } else {
      const delta = nextH - prevSliderHourRef.current;
      sliderTargetRef.current = (sliderTargetRef.current ?? nextH) + delta;
    }
    prevSliderHourRef.current = nextH;
    setCustomHour(nextH);

    const nextDark = !nextIsDay;
    if (nextDark !== isDarkRef.current) {
      toggleTheme();
    }
  }, [handleWeatherChange]);

  useEffect(() => {
    const container = containerRef.current;
    const glCanvas = glCanvasRef.current;
    const overlayCanvas = overlayCanvasRef.current;
    if (!container || !glCanvas || !overlayCanvas) return;

    const gl = glCanvas.getContext("webgl2", {
      alpha: true,
      antialias: true,
      depth: true,
    });
    const ctx2d = overlayCanvas.getContext("2d", { alpha: true });
    if (!ctx2d) return;

    const skyProg = gl ? createProgram(gl, QUAD_VERT, SKY_FRAG) : null;
    const lightningProg = gl ? createProgram(gl, LIGHTNING_VERT, LIGHTNING_FRAG) : null;
    const terrainProg = gl ? createProgram(gl, TERRAIN_VERT, TERRAIN_FRAG) : null;
    const propProg = gl ? createProgram(gl, PROP_VERT, PROP_FRAG) : null;
    const treeBarkProg = gl ? createProgram(gl, TREE_BARK_VERT, TREE_BARK_FRAG) : null;
    const treeLeafProg = gl ? createProgram(gl, TREE_LEAF_VERT, TREE_LEAF_FRAG) : null;
    const grassProg = gl ? createProgram(gl, GRASS_VERT, GRASS_FRAG) : null;
    const flowerProg = gl ? createProgram(gl, FLOWER_VERT, FLOWER_FRAG) : null;
    const lakeProg = gl ? createProgram(gl, LAKE_VERT, LAKE_FRAG) : null;
    const bloomExtractProg = gl ? createProgram(gl, QUAD_VERT, BLOOM_EXTRACT_FRAG) : null;
    const bloomBlurProg = gl ? createProgram(gl, QUAD_VERT, BLOOM_BLUR_FRAG) : null;
    const compositeProg = gl ? createProgram(gl, QUAD_VERT, COMPOSITE_FRAG) : null;

    const useWebGL = Boolean(
      gl && skyProg && terrainProg && propProg && grassProg && flowerProg && lakeProg &&
      bloomExtractProg && bloomBlurProg && compositeProg,
    );
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const isCoarsePointer = window.matchMedia("(pointer: coarse)").matches;
    const isSmallViewport = (container.clientWidth || window.innerWidth) < 768;
    const lowCpu = (navigator.hardwareConcurrency || 8) <= 4;
    const isMobileTier = isCoarsePointer || isSmallViewport || lowCpu;
    const enableBloom = !isMobileTier;

    // Mobile: +100% density in all quarters (90k -> 180k)
    // Desktop: Q1 +50% density, Q2/Q3/Q4 -20% density (364k * 0.975 = 354,900)
    const fgCurtainRingCount = isMobileTier ? 6000 : 7800;
    const mainMeadowCount = isMobileTier ? 104000 : 202800;
    const crestBladeCount = isMobileTier ? 70000 : 144300;
    const bladeCount = fgCurtainRingCount + mainMeadowCount + crestBladeCount;
    const flowerCount = isMobileTier ? 2000 : 2560;
    const rand = createRng(20261212);

    const getUniforms = (prog: WebGLProgram | null, names: string[]) => {
      const map: Record<string, WebGLUniformLocation | null> = {};
      if (!gl || !prog) return map;
      for (const name of names) {
        map[name] = gl.getUniformLocation(prog, name);
      }
      return map;
    };

    const skyU = getUniforms(skyProg, [
      "u_cloudOffset", "u_time", "u_dark", "u_rain", "u_evening", "u_lightning",
      "u_scrollZoom", "u_curtain", "u_starAngle", "u_sunDir", "u_moonDir",
      "u_invProjView", "u_res",
    ]);
    const terrainU = getUniforms(terrainProg, [
      "u_projView", "u_dark", "u_rain", "u_evening", "u_curtain",
    ]);
    const propU = getUniforms(propProg, [
      "u_projView", "u_wheelAngle", "u_wheelPivot", "u_dark", "u_rain",
      "u_evening", "u_sunDir", "u_moonDir",
    ]);
    const treeBarkU = getUniforms(treeBarkProg, [
      "u_projView", "u_grassPhase", "u_windAmp", "u_windDir", "u_pullVec", "u_pullOrigin", "u_treeBase",
      "u_dark", "u_rain", "u_evening", "u_sunDir", "u_moonDir",
    ]);
    const treeLeafU = getUniforms(treeLeafProg, [
      "u_projView", "u_grassPhase", "u_windAmp", "u_windDir", "u_pullVec", "u_pullOrigin", "u_treeBase", "u_canopyCenter",
      "u_dark", "u_rain", "u_evening", "u_sunDir", "u_moonDir",
    ]);
    const grassU = getUniforms(grassProg, [
      "u_projView", "u_grassPhase", "u_windAmp", "u_windDir", "u_scrollZoom",
      "u_curtain", "u_camDir", "u_rain", "u_dark", "u_evening", "u_hoverPos",
      "u_hoverStr", "u_trailActive", "u_trail", "u_trailStr",
    ]);
    const flowerU = getUniforms(flowerProg, [
      "u_projView", "u_grassPhase", "u_windAmp", "u_windDir", "u_curtain",
      "u_rain", "u_dark", "u_evening", "u_hoverPos", "u_hoverStr",
      "u_trailActive", "u_trail", "u_trailStr",
    ]);
    const lakeU = getUniforms(lakeProg, [
      "u_projView", "u_time", "u_dark", "u_rain", "u_evening", "u_lightning",
      "u_windAmp", "u_windDir", "u_cloudOffset", "u_camPos", "u_sunDir", "u_moonDir",
    ]);
    const bloomExtractU = getUniforms(bloomExtractProg, ["u_tex"]);
    const bloomBlurU = getUniforms(bloomBlurProg, ["u_tex", "u_dir"]);
    const compositeU = getUniforms(compositeProg, [
      "u_scene", "u_bloom", "u_bloomStrength", "u_texelSize",
      "u_scrollZoom", "u_curtain",
    ]);
    const lightningU = getUniforms(lightningProg, ["u_color", "u_intensity"]);

    let quadVao: WebGLVertexArrayObject | null = null;
    let quadBuf: WebGLBuffer | null = null;
    let lightningVao: WebGLVertexArrayObject | null = null;
    let lightningBuf: WebGLBuffer | null = null;
    let terrainVao: WebGLVertexArrayObject | null = null;
    let terrainBuf: WebGLBuffer | null = null;
    let terrainVertCount = 0;

    let propVao: WebGLVertexArrayObject | null = null;
    let propBuf: WebGLBuffer | null = null;
    let propVertCount = 0;
    let wheelPivot: [number, number, number] = [12.6, 4.2, -19.5];

    let treeBarkVao: WebGLVertexArrayObject | null = null;
    let treeBarkBuf: WebGLBuffer | null = null;
    let treeBarkVertCount = 0;
    let treeLeafVao: WebGLVertexArrayObject | null = null;
    let treeLeafQuadBuf: WebGLBuffer | null = null;
    let treeLeafInstPosBuf: WebGLBuffer | null = null;
    let treeLeafInstMetaBuf: WebGLBuffer | null = null;
    let treeLeafCount = 0;
    const treeInfo = buildTreeGeometry(isMobileTier);
    const treeBasePos = treeInfo.treeBase;
    const treeCanopyCenter = treeInfo.canopyCenter;

    let grassVao: WebGLVertexArrayObject | null = null;
    let bladeGeoBuf: WebGLBuffer | null = null;
    let grassInstPosBuf: WebGLBuffer | null = null;
    let grassInstMetaBuf: WebGLBuffer | null = null;
    const grassSegments = 3;

    let flowerVao: WebGLVertexArrayObject | null = null;
    let flowerGeoBuf: WebGLBuffer | null = null;
    let flowerInstPosBuf: WebGLBuffer | null = null;
    let flowerInstColBuf: WebGLBuffer | null = null;
    let lakeVao: WebGLVertexArrayObject | null = null;
    let lakeBuf: WebGLBuffer | null = null;
    let lakeVertCount = 0;

    // FBOs for HDR-style soft Bloom
    let sceneTarget: ReturnType<typeof createFboTexture> | null = null;
    let bloomTargetA: ReturnType<typeof createFboTexture> | null = null;
    let bloomTargetB: ReturnType<typeof createFboTexture> | null = null;
    let bloomW = 1;
    let bloomH = 1;

    if (useWebGL && gl) {
      quadVao = gl.createVertexArray();
      gl.bindVertexArray(quadVao);
      quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const terrainData = buildTerrainGeometry();
      terrainVertCount = terrainData.length / 3;
      terrainVao = gl.createVertexArray();
      gl.bindVertexArray(terrainVao);
      terrainBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, terrainBuf);
      gl.bufferData(gl.ARRAY_BUFFER, terrainData, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      const props = buildRanchPropsGeometry();
      wheelPivot = props.wheelPivot;
      propVertCount = props.data.length / 10;
      propVao = gl.createVertexArray();
      gl.bindVertexArray(propVao);
      propBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, propBuf);
      gl.bufferData(gl.ARRAY_BUFFER, props.data, gl.STATIC_DRAW);
      const stride = 10 * 4;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 3 * 4);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 6 * 4);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 9 * 4);

      const bladeVerts: number[] = [];
      for (let i = 0; i < grassSegments; i++) {
        const t0 = i / grassSegments;
        const t1 = (i + 1) / grassSegments;
        bladeVerts.push(-1, t0, 1, t0, -1, t1, -1, t1, 1, t0, 1, t1);
      }
      grassVao = gl.createVertexArray();
      gl.bindVertexArray(grassVao);
      bladeGeoBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bladeGeoBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bladeVerts), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const instPos = new Float32Array(bladeCount * 4);
      const instMeta = new Float32Array(bladeCount * 4);
      for (let i = 0; i < bladeCount; i++) {
        let ang: number;
        if (isMobileTier) {
          ang = rand() * Math.PI * 2;
        } else {
          // Smooth gradient from 1.50x density in Q1 (ang=0) to 0.80x in Q2-Q4 (no visible seam)
          let w = 1.0;
          do {
            ang = rand() * Math.PI * 2;
            const tQ1 = Math.max(0, Math.min(1, (Math.cos(ang) - 0.15) / 0.73));
            const smoothQ1 = tQ1 * tQ1 * (3 - 2 * tQ1);
            w = (0.8 + 0.7 * smoothQ1) / 1.5;
          } while (rand() > w);
        }
        let r: number;
        let wx: number;
        let wz: number;
        if (i < fgCurtainRingCount) {
          // 2 360° foreground curtain rings (13.5..14.8m and 17.5..19.0m) for clean full-screen reveal
          r = i % 2 === 0 ? 13.5 + rand() * 1.3 : 17.5 + rand() * 1.5;
          wx = Math.sin(ang) * r;
          wz = 17.0 - Math.cos(ang) * r;
        } else {
          // Match commit a4e4454 density (~4.35 blades/m² in r = 10..155m, ~7.6/m² foreground) across all 360°
          const isCrest = i >= fgCurtainRingCount + mainMeadowCount;
          r = isCrest
            ? 95.0 + Math.pow(rand(), 0.85) * 140.0
            : 10.0 + Math.pow(rand(), 0.72) * 145.0;
          wx = Math.sin(ang) * r;
          wz = 17.0 - Math.cos(ang) * r;
          if (wz > 58.0 && hillHeight(wx, wz) < LAKE_Y - 0.12) {
            // Keep blades out of the lake water while preserving uniform density up to the shoreline
            ang = (rand() * 1.45 - 0.725) * Math.PI;
            r = isCrest
              ? 95.0 + Math.pow(rand(), 0.85) * 140.0
              : 10.0 + Math.pow(rand(), 0.72) * 145.0;
            wx = Math.sin(ang) * r;
            wz = 17.0 - Math.cos(ang) * r;
            if (wz > 58.0 && hillHeight(wx, wz) < LAKE_Y - 0.12) {
              r = 10.0 + rand() * 50.0;
              wx = Math.sin(ang) * r;
              wz = 17.0 - Math.cos(ang) * r;
            }
          }
        }
        const height = 0.95 + rand() * 0.75;
        const yaw = rand() * Math.PI * 2;
        instPos.set([wx, wz, height, yaw], i * 4);

        const lean = rand() * 2 - 1;
        const phase = rand() * 6.2831;
        const colorSeed = rand();
        const stiffness = 0.7 + rand() * 0.6;
        instMeta.set([lean, phase, colorSeed, stiffness], i * 4);
      }

      grassInstPosBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, grassInstPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, instPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(1, 1);

      grassInstMetaBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, grassInstMetaBuf);
      gl.bufferData(gl.ARRAY_BUFFER, instMeta, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(2, 1);

      flowerVao = gl.createVertexArray();
      gl.bindVertexArray(flowerVao);
      flowerGeoBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, flowerGeoBuf);
      gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
        gl.STATIC_DRAW,
      );
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const fPos = new Float32Array(flowerCount * 4);
      const fCol = new Float32Array(flowerCount * 4);
      const flowerPalette: [number, number, number][] = [
        [0.98, 0.85, 0.28],
        [0.97, 0.97, 0.95],
        [0.44, 0.65, 0.96],
        [0.92, 0.56, 0.74],
      ];

      // Natural clustered flower patches + elevated sub-hill knolls (including bottom-right knoll)
      let placed = 0;
      let attempts = 0;
      while (placed < flowerCount && attempts < flowerCount * 8) {
        attempts++;
        let wz: number;
        let wx: number;
        if (placed < 1500) {
          const zT = Math.pow(rand(), 0.80);
          wz = -30.0 - zT * 96.0;
          const spreadX = 50.0 + (-30.0 - wz) * 0.95;
          wx = (rand() * 2 - 1) * spreadX;
        } else {
          // Spread wildflowers richly across the 90°/270° side knolls & lake-side slope
          if (placed < 2600 && rand() < 0.65) {
            const sideSign = placed % 2 === 0 ? -1 : 1;
            wx = sideSign * (24.0 + Math.pow(rand(), 0.75) * 95.0);
            wz = -28.0 + rand() * 82.0;
          } else {
            const ang = (rand() * 1.45 - 0.725) * Math.PI + Math.PI;
            const r = 14.0 + Math.pow(rand(), 0.78) * 135.0;
            wx = Math.sin(ang) * r;
            wz = 17.0 - Math.cos(ang) * r;
          }
          if (wz > 58.0 && hillHeight(wx, wz) < LAKE_Y - 0.12) continue;
        }

        const onRightKnoll = ((wx - 26.0) * (wx - 26.0)) / 480.0 + ((wz + 68.0) * (wz + 68.0)) / 320.0 < 1.1;
        const onLeftKnoll = ((wx + 28.0) * (wx + 28.0)) / 520.0 + ((wz + 82.0) * (wz + 82.0)) / 360.0 < 1.0;

        // Cluster mask: organic patches across the hillside, boosted on elevated knolls
        const cluster =
          Math.sin(wx * 0.16 + 0.8) * Math.cos(wz * 0.14 - 0.5) +
          0.45 * Math.sin(wx * 0.32 - wz * 0.28);
        if (!onRightKnoll && !onLeftKnoll && cluster < 0.30) continue;
        if ((onRightKnoll || onLeftKnoll) && cluster < -0.15) continue;

        const height = 0.85 + rand() * 0.55;
        const phase = rand() * 6.2831;
        fPos.set([wx, wz, height, phase], placed * 4);

        const c = flowerPalette[Math.floor(rand() * flowerPalette.length)];
        const sz = 0.14 + rand() * 0.09;
        fCol.set([c[0], c[1], c[2], sz], placed * 4);
        placed++;
      }

      flowerInstPosBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, flowerInstPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, fPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(1, 1);

      flowerInstColBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, flowerInstColBuf);
      gl.bufferData(gl.ARRAY_BUFFER, fCol, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(2, 1);

      const lakeVerts = buildLakeGeometry();
      lakeVertCount = lakeVerts.length / 3;
      lakeVao = gl.createVertexArray();
      gl.bindVertexArray(lakeVao);
      lakeBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, lakeBuf);
      gl.bufferData(gl.ARRAY_BUFFER, lakeVerts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      lightningVao = gl.createVertexArray();
      gl.bindVertexArray(lightningVao);
      lightningBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, lightningBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 12, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 12, 8);

      treeBarkVertCount = treeInfo.barkData.length / 10;
      treeBarkVao = gl.createVertexArray();
      gl.bindVertexArray(treeBarkVao);
      treeBarkBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, treeBarkBuf);
      gl.bufferData(gl.ARRAY_BUFFER, treeInfo.barkData, gl.STATIC_DRAW);
      const barkStride = 10 * 4;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, barkStride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, barkStride, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, barkStride, 24);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 1, gl.FLOAT, false, barkStride, 36);

      treeLeafCount = treeInfo.leafCount;
      treeLeafVao = gl.createVertexArray();
      gl.bindVertexArray(treeLeafVao);
      treeLeafQuadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, treeLeafQuadBuf);
      gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([
          -0.5, 0.0, 0.5, 0.0, 0.5, 1.0,
          -0.5, 0.0, 0.5, 1.0, -0.5, 1.0,
        ]),
        gl.STATIC_DRAW,
      );
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      treeLeafInstPosBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, treeLeafInstPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, treeInfo.leafInstPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(1, 1);

      treeLeafInstMetaBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, treeLeafInstMetaBuf);
      gl.bufferData(gl.ARRAY_BUFFER, treeInfo.leafInstMeta, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(2, 1);
    }

    const raindrops = Array.from({ length: isMobileTier ? 85 : 130 }, () => ({
      x: rand(),
      y: rand(),
      len: 12 + rand() * 16,
      speed: 1.15 + rand() * 0.65,
    }));
    const midRaindrops = Array.from({ length: isMobileTier ? 150 : 260 }, () => ({
      x: rand(),
      y: rand(),
      len: 6 + rand() * 8,
      speed: 0.62 + rand() * 0.36,
    }));
    const motes = Array.from({ length: 48 }, () => ({
      // World azimuth in first 3 quadrants [-135°, +135°] (excluded from 180° lake quadrant)
      x: (rand() * 2 - 1) * 2.32,
      y: 0.62 + rand() * 0.34,
      vx: 0.014 + rand() * 0.02,
      vy: (rand() - 0.5) * 0.008,
      size: 1.2 + rand() * 1.8,
      phase: rand() * 6.28,
    }));

    type HeadingCreature = {
      x: number;
      y: number;
      heading: number;
      targetHeading: number;
      pitch: number;
      targetPitch: number;
      speed: number;
      targetSpeed: number;
      size: number;
      phase: number;
      flapSpeed: number;
      color: string;
      perched: boolean;
      landing: boolean;
      landStartX: number;
      landStartY: number;
      landTargetY: number;
      landProgress: number;
      takeoffProgress: number;
      timer: number;
      airTime: number;
      steerTimer: number;
    };

    const butterflyPalette = ["#f59e0b", "#fef3c7", "#93c5fd", "#fda4af"];
    const butterflies: HeadingCreature[] = Array.from({ length: 6 }, (_, idx) => {
      const h = (rand() > 0.5 ? 0 : Math.PI) + (rand() - 0.5) * 0.9;
      const spd = 0.015 + rand() * 0.025;
      return {
        // World azimuth in first 3 quadrants [-135°, +135°] (excluded from 180° lake quadrant)
        x: (rand() * 2 - 1) * 2.25,
        y: 0.55 + rand() * 0.13,
        heading: h,
        targetHeading: h,
        pitch: (rand() - 0.5) * 0.3,
        targetPitch: (rand() - 0.5) * 0.3,
        speed: spd,
        targetSpeed: spd,
        size: (6.5 + rand() * 3.5) * 1.2,
        phase: rand() * 6.28,
        flapSpeed: 21.0 + rand() * 10.0,
        color: butterflyPalette[idx % butterflyPalette.length],
        perched: false,
        landing: false,
        landStartX: 0,
        landStartY: 0,
        landTargetY: 0,
        landProgress: 0,
        takeoffProgress: 1,
        timer: 2.0 + rand() * 3.5,
        airTime: 0,
        steerTimer: 0.3 + rand() * 0.7,
      };
    });

    let width = 0;
    let height = 0;
    let baseFovRadCached = (36 * Math.PI) / 180;
    let aspectCached = 1.5;
    let lastScrollZoom = -1;
    let lastCamYaw = -99;
    let camYaw = 0;
    let projView: Float32Array = new Float32Array(16);
    let invProjView: Float32Array = new Float32Array(16);

    const updateCameraMatrices = (zoomT: number, yawRad = camYaw) => {
      const proj = createPerspectiveMatrix(
        baseFovRadCached * (1 - zoomT * 0.42),
        aspectCached,
        0.5,
        360,
      );
      // Zoom down & forward along the current camera yaw so scroll reveal works identically at any 360° angle
      const eyeY = 20.0 + (4.2 - 20.0) * zoomT;
      const effYaw = yawRad;
      const dirX = Math.sin(effYaw);
      const dirZ = -Math.cos(effYaw);
      const forwardZoom = 11.5 * zoomT;
      const eyeX = dirX * forwardZoom;
      const eyeZ = 17.0 + dirZ * forwardZoom;
      const lookDist = 39.0 * (1 - zoomT) + 9.0 * zoomT;
      const lakeBlend = (1 - Math.cos(effYaw)) * 0.5;
      // Meadow looks slightly up (20.8); lake looks slightly down (-0.8) to frame grass bank + water + mountains
      const baseTargetY = 20.8 * (1 - lakeBlend) + 19.2 * lakeBlend;
      const targetY = baseTargetY + (2.0 - baseTargetY) * zoomT;
      const targetX = eyeX + dirX * lookDist;
      const targetZ = eyeZ + dirZ * lookDist;
      const view = createLookAtMatrix([eyeX, eyeY, eyeZ], [targetX, targetY, targetZ], [0, 1, 0]);
      projView = mulMat4(proj, view);
      invProjView = invertMat4(projView);
      lastScrollZoom = zoomT;
      lastCamYaw = yawRad;
    };

    // Persistent hover state + 16-point slow-ease-in & slow-reforming directional trail
    const hover = {
      wx: 0,
      wz: 0,
      targetWx: 0,
      targetWz: 0,
      targetStrength: 0,
      strength: 0,
      velX: 0,
      velZ: 0,
      targetVelX: 0,
      targetVelZ: 0,
    };
    const trail = new Float32Array(16 * 4);
    const trailStr = new Float32Array(16);
    const trailTarget = new Float32Array(16);
    let trailIdx = 0;
    let lastPtr = { wx: 0, wz: 0, active: false, time: 0, lastTrailWx: 0, lastTrailWz: 0 };

    const raycastHill = (ndcX: number, ndcY: number): [number, number] | null => {
      const near = unprojectPoint(ndcX, ndcY, -1, invProjView);
      const far = unprojectPoint(ndcX, ndcY, 1, invProjView);
      const dx = far[0] - near[0];
      const dy = far[1] - near[1];
      const dz = far[2] - near[2];

      let prevT = 0;
      const steps = 32;
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        const rx = near[0] + dx * t;
        const ry = near[1] + dy * t;
        const rz = near[2] + dz * t;
        if (rz < -150 || rz > 150) break;
        if (ry <= hillHeight(rx, rz) + 0.3) {
          let lo = prevT;
          let hi = t;
          for (let b = 0; b < 5; b++) {
            const mid = (lo + hi) * 0.5;
            const mx = near[0] + dx * mid;
            const my = near[1] + dy * mid;
            const mz = near[2] + dz * mid;
            if (my <= hillHeight(mx, mz) + 0.3) hi = mid;
            else lo = mid;
          }
          const ft = (lo + hi) * 0.5;
          return [near[0] + dx * ft, near[2] + dz * ft];
        }
        prevT = t;
      }
      return null;
    };

    const pushPointerSample = (clientX: number, clientY: number) => {
      const rect = glCanvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;

      const hit = raycastHill(ndcX, ndcY);
      const heroSection = container.parentElement;
      if (!hit) {
        hover.targetStrength = 0;
        lastPtr.active = false;
        if (!heldTuft && heroSection) heroSection.style.cursor = "";
        return;
      }
      if (heroSection) heroSection.style.cursor = heldTuft ? "grabbing" : "grab";
      const [wx, wz] = hit;
      const now = performance.now();
      const dt = Math.max(16, now - lastPtr.time);
      const velScale = isMobileTier ? 16 : 12;
      const velCap = isMobileTier ? 2.1 : 1.6;
      const vx = lastPtr.active
        ? Math.max(-velCap, Math.min(velCap, ((wx - lastPtr.wx) / dt) * velScale))
        : 0;
      const vz = lastPtr.active
        ? Math.max(-velCap, Math.min(velCap, ((wz - lastPtr.wz) / dt) * velScale))
        : 0;

      // Update persistent hover target with deadzone so minute jitters don't twitch the grass
      if (!lastPtr.active) {
        hover.wx = wx;
        hover.wz = wz;
      }
      hover.targetWx = wx;
      hover.targetWz = wz;
      hover.targetStrength = isMobileTier ? 1.85 : 1.0;
      if (isMobileTier) {
        hover.strength = Math.max(hover.strength, 1.35);
      }
      const velBlend = isMobileTier ? 0.55 : 0.18;
      hover.targetVelX = hover.targetVelX * (1 - velBlend) + vx * velBlend;
      hover.targetVelZ = hover.targetVelZ * (1 - velBlend) + vz * velBlend;

      // Drop a new trail sample every ~1.2m of cursor travel (0.7m on mobile); trailTarget eases strength in
      const trailStep = isMobileTier ? 0.7 : 1.2;
      const distSinceTrail = lastPtr.active
        ? Math.hypot(wx - lastPtr.lastTrailWx, wz - lastPtr.lastTrailWz)
        : 999;
      if (distSinceTrail > trailStep) {
        trail[trailIdx * 4] = wx;
        trail[trailIdx * 4 + 1] = wz;
        trail[trailIdx * 4 + 2] = isMobileTier ? hover.targetVelX : hover.velX;
        trail[trailIdx * 4 + 3] = isMobileTier ? hover.targetVelZ : hover.velZ;
        trailStr[trailIdx] = isMobileTier ? 0.85 : 0.08;
        trailTarget[trailIdx] = isMobileTier ? 1.6 : 1.0;
        trailIdx = (trailIdx + 1) % 16;
        lastPtr.lastTrailWx = wx;
        lastPtr.lastTrailWz = wz;
      }

      const speed = Math.hypot(vx, vz);
      if (speed > 0.12) {
        ambientAudio.triggerGrassRustle(Math.min(1, speed * 0.55));
      }
      lastPtr = {
        wx,
        wz,
        active: true,
        time: now,
        lastTrailWx: distSinceTrail > trailStep ? wx : lastPtr.lastTrailWx,
        lastTrailWz: distSinceTrail > trailStep ? wz : lastPtr.lastTrailWz,
      };
    };

    const heroEl = container.parentElement ?? window;

    type PluckedStrandSpec = {
      len: number;
      baseW: number;
      splay: number;
      curve: number;
      shade: number;
      flowerColor?: string;
      flowerSize?: number;
    };
    type HeldTuft = {
      pointerId: number;
      anchorX: number;
      anchorY: number;
      curX: number;
      curY: number;
      lastTime: number;
      vx: number;
      vy: number;
      snapped: boolean;
      localBladePx: number;
      strands: PluckedStrandSpec[];
    };
    type FlyingStrand = {
      x: number;
      y: number;
      vx: number;
      vy: number;
      angle: number;
      vAngle: number;
      len: number;
      baseW: number;
      curve: number;
      shade: number;
      flowerColor?: string;
      flowerSize?: number;
      groundY: number;
      life: number;
      resting: boolean;
    };

    const PLUCKED_FLOWER_COLORS = [
      "#fef08a",
      "#fde047",
      "#f9a8d4",
      "#ddd6fe",
      "#ffffff",
      "#fed7aa",
    ];
    const createPluckedStrand = (localBladePx: number): PluckedStrandSpec => {
      const hasFlower = Math.random() < 0.26;
      // ~20% of strands are ~2x the average plucked length (1.45-1.90x localBladePx)
      const isExtraLong = Math.random() < 0.20;
      const lenMult = isExtraLong
        ? 1.45 + Math.random() * 0.45
        : 0.25 + Math.random() * 1.00;
      return {
        len: localBladePx * lenMult,
        baseW: Math.max(0.7, localBladePx * (0.018 + Math.random() * 0.038)),
        splay: (Math.random() - 0.5) * 0.78,
        curve: (Math.random() - 0.5) * (localBladePx * 0.42),
        shade: Math.random(),
        flowerColor: hasFlower
          ? PLUCKED_FLOWER_COLORS[Math.floor(Math.random() * PLUCKED_FLOWER_COLORS.length)]
          : undefined,
        flowerSize: hasFlower
          ? Math.max(2.2, localBladePx * (0.065 + Math.random() * 0.055))
          : undefined,
      };
    };

    let heldTuft: HeldTuft | null = null;
    let heldTree: {
      pointerId: number;
      startX: number;
      startY: number;
      curX: number;
      curY: number;
      grabWorldPos: [number, number, number];
      distFromCam: number;
    } | null = null;
    const treeSpringPos: [number, number, number] = [0, 0, 0];
    const treeSpringVel: [number, number, number] = [0, 0, 0];
    const treePullTarget: [number, number, number] = [0, 0, 0];
    const treePullOrigin: [number, number, number] = [treeCanopyCenter[0], treeCanopyCenter[1], treeCanopyCenter[2]];

    const raycastTree = (ndcX: number, ndcY: number): { hitPos: [number, number, number]; dist: number } | null => {
      const pNear = unprojectPoint(ndcX, ndcY, -1, invProjView);
      const pFar = unprojectPoint(ndcX, ndcY, 1, invProjView);
      const dx = pFar[0] - pNear[0];
      const dy = pFar[1] - pNear[1];
      const dz = pFar[2] - pNear[2];
      const len = Math.hypot(dx, dy, dz) || 1;
      const rdx = dx / len;
      const rdy = dy / len;
      const rdz = dz / len;

      const testSphere = (cx: number, cy: number, cz: number, rad: number) => {
        const ocx = pNear[0] - cx;
        const ocy = pNear[1] - cy;
        const ocz = pNear[2] - cz;
        const b = ocx * rdx + ocy * rdy + ocz * rdz;
        const c = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
        const disc = b * b - c;
        if (disc < 0) return null;
        const t = -b - Math.sqrt(disc);
        if (t <= 0) return null;
        return {
          hitPos: [pNear[0] + rdx * t, pNear[1] + rdy * t, pNear[2] + rdz * t] as [number, number, number],
          dist: t,
        };
      };

      const canopyHit = testSphere(
        treeCanopyCenter[0] + treeSpringPos[0] * 0.85,
        treeCanopyCenter[1] + treeSpringPos[1] * 0.85,
        treeCanopyCenter[2] + treeSpringPos[2] * 0.85,
        14.8,
      );
      if (canopyHit) return canopyHit;
      return testSphere(
        treeBasePos[0] + treeSpringPos[0] * 0.35,
        treeBasePos[1] + 7.2 + treeSpringPos[1] * 0.35,
        treeBasePos[2] + treeSpringPos[2] * 0.35,
        4.4,
      );
    };

    let dragYawState: { pointerId: number; startX: number; startYaw: number } | null = null;
    const flyingStrands: FlyingStrand[] = [];
    type FallingTreeLeaf = {
      x: number;
      y: number;
      z: number;
      vx: number;
      vy: number;
      vz: number;
      rot: number;
      vRot: number;
      phase: number;
      size: number;
      shade: number;
      life: number;
    };
    const fallingLeaves: FallingTreeLeaf[] = [];
    let leafShedBudget = 0;
    let breezeShedBudget = 0;

    const onPointerDown = (e: Event) => {
      const pe = e as PointerEvent;
      if (pe.button !== 0 && pe.pointerType === "mouse") return;
      const targetEl = pe.target as HTMLElement | null;
      if (targetEl?.closest("button, a, input, [role='button']")) return;

      if (window.innerWidth < 768) {
        if (pe.pointerType === "mouse") {
          dragYawState = {
            pointerId: pe.pointerId,
            startX: pe.clientX,
            startYaw: targetYawRef.current,
          };
          try {
            if (heroEl instanceof HTMLElement) heroEl.setPointerCapture(pe.pointerId);
          } catch {
            // ignore if pointer capture is unsupported
          }
          document.body.style.cursor = "grabbing";
        }
        return;
      }

      const rect = glCanvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      const lx = pe.clientX - rect.left;
      const ly = pe.clientY - rect.top;
      const ndcX = (lx / rect.width) * 2 - 1;
      const ndcY = 1 - (ly / rect.height) * 2;
      const treeHit = raycastTree(ndcX, ndcY);
      if (treeHit) {
        heldTree = {
          pointerId: pe.pointerId,
          startX: pe.clientX,
          startY: pe.clientY,
          curX: pe.clientX,
          curY: pe.clientY,
          grabWorldPos: treeHit.hitPos,
          distFromCam: treeHit.dist,
        };
        treePullOrigin[0] = treeHit.hitPos[0];
        treePullOrigin[1] = treeHit.hitPos[1];
        treePullOrigin[2] = treeHit.hitPos[2];
        if (container.parentElement) container.parentElement.style.cursor = "grabbing";
        document.body.style.cursor = "grabbing";
        return;
      }
      const hit = raycastHill(ndcX, ndcY);
      if (!hit) {
        dragYawState = {
          pointerId: pe.pointerId,
          startX: pe.clientX,
          startYaw: targetYawRef.current,
        };
        document.body.style.cursor = "grabbing";
        return;
      }
      const [wx, wz] = hit;
      if (pe.pointerType !== "mouse") {
        pushPointerSample(pe.clientX, pe.clientY);
      }

      // Match screen-space size of 3D grass blades right at (wx, wz)
      const projectScreenY = (px: number, py: number, pz: number): number => {
        const cy = projView[1] * px + projView[5] * py + projView[9] * pz + projView[13];
        const cw = projView[3] * px + projView[7] * py + projView[11] * pz + projView[15];
        const sNdcY = cy / Math.max(0.001, cw);
        return (1 - sNdcY) * 0.5 * rect.height;
      };
      const gy = hillHeight(wx, wz);
      const distFromCam = Math.hypot(wx, wz - 17.0);
      const tNear = Math.max(0, Math.min(1, (distFromCam - 92.0) / (32.0 - 92.0)));
      const nearBoost = 1 + tNear * tNear * (3 - 2 * tNear);
      const localBladePx = Math.max(
        7,
        Math.min(220, Math.abs(projectScreenY(wx, gy, wz) - projectScreenY(wx, gy + 1.35 * nearBoost, wz))),
      );

      const minCount = 1 + Math.floor(Math.random() * 5);
      const strands: PluckedStrandSpec[] = Array.from({ length: minCount }, () =>
        createPluckedStrand(localBladePx),
      );

      heldTuft = {
        pointerId: pe.pointerId,
        anchorX: lx,
        anchorY: ly,
        curX: lx,
        curY: ly,
        lastTime: performance.now(),
        vx: 0,
        vy: 0,
        snapped: false,
        localBladePx,
        strands,
      };
      if (container.parentElement) container.parentElement.style.cursor = "grabbing";
      document.body.style.cursor = "grabbing";
    };

    const releasePluckedTuft = () => {
      if (heldTree) {
        const pullLen = Math.hypot(treePullTarget[0], treePullTarget[1], treePullTarget[2]);
        ambientAudio.stopTreeStretch(pullLen);
        heldTree = null;
        treePullTarget[0] = 0;
        treePullTarget[1] = 0;
        treePullTarget[2] = 0;
        document.body.style.cursor = "";
        const heroSection = container.parentElement;
        if (heroSection) heroSection.style.cursor = "";
      }
      if (dragYawState) {
        dragYawState = null;
        document.body.style.cursor = "";
      }
      if (!heldTuft) return;
      const tuft = heldTuft;
      heldTuft = null;
      document.body.style.cursor = "";
      const heroSection = container.parentElement;
      if (heroSection) heroSection.style.cursor = lastPtr.active ? "grab" : "";

      const pullDist = Math.hypot(tuft.curX - tuft.anchorX, tuft.curY - tuft.anchorY);
      if (!tuft.snapped && pullDist < 10) return;

      const baseX = tuft.snapped ? tuft.curX : tuft.anchorX;
      const baseY = tuft.snapped ? tuft.curY : tuft.anchorY;

      // Natural momentum preservation matching HangingBulbSwitch throw physics
      const baseVx = tuft.vx * 0.9;
      const baseVy = tuft.vy * 0.9;

      for (const s of tuft.strands) {
        const spreadVx = (Math.random() - 0.5) * 90;
        const spreadVy = -35 - Math.random() * 55;
        flyingStrands.push({
          x: baseX + (Math.random() - 0.5) * 8,
          y: baseY + (Math.random() - 0.5) * 8,
          vx: Math.max(-1250, Math.min(1250, baseVx + spreadVx)),
          vy: Math.max(-1300, Math.min(950, baseVy + spreadVy)),
          angle: s.splay,
          vAngle: (Math.random() - 0.5) * 6 + baseVx * 0.0028,
          len: s.len,
          baseW: s.baseW,
          curve: s.curve,
          shade: s.shade,
          flowerColor: s.flowerColor,
          flowerSize: s.flowerSize,
          groundY: tuft.anchorY,
          life: 1.0,
          resting: false,
        });
      }
      if (flyingStrands.length > 48) {
        flyingStrands.splice(0, flyingStrands.length - 48);
      }
    };

    const onPointerMove = (e: Event) => {
      const pe = e as PointerEvent;
      if (heldTree && pe.pointerId === heldTree.pointerId) {
        heldTree.curX = pe.clientX;
        heldTree.curY = pe.clientY;
        const dxPx = pe.clientX - heldTree.startX;
        const dyPx = pe.clientY - heldTree.startY;
        const vh = Math.max(320, window.innerHeight);
        const worldScale = (heldTree.distFromCam * 2 * Math.tan(baseFovRadCached * 0.5)) / vh;
        const rightX = Math.cos(camYaw);
        const rightZ = Math.sin(camYaw);
        let wx = rightX * dxPx * worldScale;
        let wy = -dyPx * worldScale;
        let wz = rightZ * dxPx * worldScale;
        const maxPull = 10.4;
        const pullLen = Math.hypot(wx, wy, wz);
        if (pullLen > maxPull) {
          const k = maxPull / pullLen;
          wx *= k;
          wy *= k;
          wz *= k;
        }
        treePullTarget[0] = wx;
        treePullTarget[1] = wy;
        treePullTarget[2] = wz;
        return;
      }
      if (dragYawState && pe.pointerId === dragYawState.pointerId) {
        const dx = pe.clientX - dragYawState.startX;
        if (Math.abs(dx) > 2) autoRotateRef.current = false;
        const vw = Math.max(320, window.innerWidth);
        const yawRange = isMobileTier ? Math.PI * 2.5 : Math.PI * 1.35;
        const nextYaw = dragYawState.startYaw - (dx / vw) * yawRange;
        targetYawRef.current = nextYaw;
        return;
      }
      const targetEl = pe.target as HTMLElement | null;
      if (!heldTuft && targetEl?.closest("button, a, input, [role='button']")) return;
      pushPointerSample(pe.clientX, pe.clientY);

      if (!heldTuft && pe.pointerType === "mouse" && window.innerWidth >= 768) {
        const rect = glCanvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const ndcX = ((pe.clientX - rect.left) / rect.width) * 2 - 1;
          const ndcY = 1 - ((pe.clientY - rect.top) / rect.height) * 2;
          if (raycastTree(ndcX, ndcY) && container.parentElement) {
            container.parentElement.style.cursor = "grab";
          }
        }
      }

      if (heldTuft && pe.pointerId === heldTuft.pointerId) {
        const rect = glCanvas.getBoundingClientRect();
        const lx = pe.clientX - rect.left;
        const ly = pe.clientY - rect.top;
        const now = performance.now();
        const dtSec = Math.max(0.008, (now - heldTuft.lastTime) / 1000);
        const instVx = (lx - heldTuft.curX) / dtSec;
        const instVy = (ly - heldTuft.curY) / dtSec;
        heldTuft.vx = heldTuft.vx * 0.45 + instVx * 0.55;
        heldTuft.vy = heldTuft.vy * 0.45 + instVy * 0.55;
        heldTuft.curX = lx;
        heldTuft.curY = ly;
        heldTuft.lastTime = now;

        if (!heldTuft.snapped && Math.hypot(lx - heldTuft.anchorX, ly - heldTuft.anchorY) > 26) {
          heldTuft.snapped = true;
          const snapSpeed = Math.hypot(heldTuft.vx, heldTuft.vy);
          // Slower cursor movement plucks more grass; sudden fast pull keeps initial minimum count
          const slowFactor = Math.max(0, Math.min(1, 1 - (snapSpeed - 45) / 500));
          const extraCount = Math.round(slowFactor * (5 + Math.random() * 7));
          for (let k = 0; k < extraCount; k++) {
            heldTuft.strands.push(createPluckedStrand(heldTuft.localBladePx));
          }
          ambientAudio.triggerGrassPluck(heldTuft.strands.length, snapSpeed);
        }
      }
    };
    const onPointerLeave = () => {
      hover.targetStrength = 0;
      lastPtr.active = false;
      if (!heldTuft && container.parentElement) container.parentElement.style.cursor = "";
    };
    const touchPan = {
      active: false,
      startX: 0,
      startY: 0,
      startYaw: 0,
      mode: "pending" as "pending" | "horizontal" | "vertical",
    };

    const onTouchStart = (e: Event) => {
      const te = e as TouchEvent;
      const targetEl = te.target as HTMLElement | null;
      if (targetEl?.closest("button, a, input, [role='button']")) {
        touchPan.active = false;
        return;
      }
      if (te.touches.length !== 1) {
        touchPan.active = false;
        return;
      }
      const t = te.touches[0];
      touchPan.active = true;
      touchPan.startX = t.clientX;
      touchPan.startY = t.clientY;
      touchPan.startYaw = targetYawRef.current;
      touchPan.mode = "pending";
    };

    const onTouchMove = (e: Event) => {
      const te = e as TouchEvent;
      const targetEl = te.target as HTMLElement | null;
      if (!touchPan.active && targetEl?.closest("button, a, input, [role='button']")) return;
      const t = te.touches[0];
      if (!t) return;
      if (window.innerWidth >= 768) {
        pushPointerSample(t.clientX, t.clientY);
      }

      if (!touchPan.active || te.touches.length !== 1) return;
      const dx = t.clientX - touchPan.startX;
      const dy = t.clientY - touchPan.startY;
      if (touchPan.mode === "pending") {
        if (Math.abs(dx) < 6 && Math.abs(dy) < 6) return;
        if (Math.abs(dx) >= Math.abs(dy)) {
          touchPan.mode = "horizontal";
          heldTuft = null;
          dragYawState = {
            pointerId: -1,
            startX: touchPan.startX,
            startYaw: touchPan.startYaw,
          };
        } else {
          touchPan.mode = "vertical";
          dragYawState = null;
          heldTuft = null;
          return;
        }
      }

      if (touchPan.mode === "horizontal") {
        te.preventDefault();
        autoRotateRef.current = false;
        const vw = Math.max(320, window.innerWidth);
        const yawRange = Math.PI * 3.0;
        targetYawRef.current = touchPan.startYaw - (dx / vw) * yawRange;
      }
    };

    const onTouchEnd = (e: Event) => {
      const targetEl = e.target as HTMLElement | null;
      touchPan.active = false;
      dragYawState = null;
      if (!heldTuft && targetEl?.closest("button, a, input, [role='button']")) return;
      hover.targetStrength = 0;
      lastPtr.active = false;
      releasePluckedTuft();
    };

    heroEl.addEventListener("pointerdown", onPointerDown, { passive: true });
    heroEl.addEventListener("pointermove", onPointerMove, { passive: true });
    heroEl.addEventListener("pointerleave", onPointerLeave, { passive: true });
    heroEl.addEventListener("touchstart", onTouchStart, { passive: true });
    heroEl.addEventListener("touchmove", onTouchMove, { passive: false });
    heroEl.addEventListener("touchend", onTouchEnd, { passive: true });
    heroEl.addEventListener("touchcancel", onTouchEnd, { passive: true });
    window.addEventListener("pointerup", releasePluckedTuft, { passive: true });
    window.addEventListener("pointercancel", releasePluckedTuft, { passive: true });

    const disposeFbos = () => {
      if (!gl) return;
      for (const target of [sceneTarget, bloomTargetA, bloomTargetB]) {
        if (target) {
          if (target.fbo) gl.deleteFramebuffer(target.fbo);
          if (target.tex) gl.deleteTexture(target.tex);
          if (target.depthRb) gl.deleteRenderbuffer(target.depthRb);
        }
      }
      sceneTarget = null;
      bloomTargetA = null;
      bloomTargetB = null;
    };

    let dprCap = isMobileTier ? 1.0 : Math.min(window.devicePixelRatio || 1, 1.5);
    const minDprCap = isMobileTier ? 0.75 : 1.0;
    let slowFrames = 0;
    let cachedRainFogGrad: CanvasGradient | null = null;

    const resize = () => {
      const cw = container.clientWidth;
      const ch = container.clientHeight;
      if (cw === 0 || ch === 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, dprCap);
      width = cw;
      height = ch;

      if (useWebGL && gl) {
        const glW = Math.floor(cw * dpr);
        const glH = Math.floor(ch * dpr);
        glCanvas.width = glW;
        glCanvas.height = glH;

        disposeFbos();
        if (enableBloom) {
          sceneTarget = createFboTexture(gl, glW, glH, true);
          bloomW = Math.max(2, Math.floor(glW * 0.25));
          bloomH = Math.max(2, Math.floor(glH * 0.25));
          bloomTargetA = createFboTexture(gl, bloomW, bloomH, false);
          bloomTargetB = createFboTexture(gl, bloomW, bloomH, false);
        }

        // Camera lifted 20m above valley floor, looking slightly upward (NOT facing downwards)
        aspectCached = cw / Math.max(1, ch);
        const baseFovRad = (36 * Math.PI) / 180;
        baseFovRadCached =
          aspectCached < 1.0
            ? 2 * Math.atan(Math.tan(baseFovRad / 2) * (1.15 / Math.max(0.4, aspectCached)))
            : baseFovRad;
        updateCameraMatrices(Math.max(0, lastScrollZoom));
      }

      overlayCanvas.width = Math.floor(cw * dpr);
      overlayCanvas.height = Math.floor(ch * dpr);
      ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
      const fg = ctx2d.createLinearGradient(0, ch * 0.08, 0, ch);
      fg.addColorStop(0, "rgba(14, 22, 34, 0.14)");
      fg.addColorStop(0.55, "rgba(22, 34, 50, 0.38)");
      fg.addColorStop(1, "rgba(18, 28, 42, 0.54)");
      cachedRainFogGrad = fg;
    };

    let darkVal = isDarkRef.current ? 1 : 0;
    let windVal = 0;
    let rainVal = 0;
    let wheelAngle = 0;
    let grassPhase = 0;
    let cloudOffsetX = 0;
    let cloudOffsetY = 0;
    let curWindDirX = windDirRef.current[0];
    let curWindDirZ = windDirRef.current[1];
    let lightningFlash = 0;
    let lightningPeak = 1.0;
    let lightningDecayRate = 7.5;
    let lightningFlashesLeft = 0;
    let lightningNextGap = 0;
    let lightningTimer = 5.6;
    let lightningYaw = 0;
    let lightningBolt: [number, number][] = [];
    let lightningBranches: [number, number][][] = [];
    let prevFrameCamYaw = camYaw;
    const thunderTimers = new Set<number>();
    let lastFrame = performance.now();
    let simTime = 0;
    let rafId = 0;
    let isVisible = true;

    const nowDate = new Date();
    const localHour = nowDate.getHours() + nowDate.getMinutes() / 60;
    let simAutoHour = isDarkRef.current
      ? localHour < 6.25 || localHour >= 17.75
        ? localHour
        : 22.0
      : localHour >= 6.25 && localHour < 17.75
        ? localHour
        : 14.5;
    let prevThemeIsDark = isDarkRef.current;
    let lastAutoUiHour = -1;
    let celestialHour = simAutoHour;

    const renderFrame = (now: number) => {
      if (width === 0 || height === 0) return;
      const scrollP = 0;
      const scrollZoom = 0;
      const curtainOpen = 0;
      const bgFadeOut = 0;
      const s01 = (a: number, b: number, x: number) => {
        const u = Math.max(0, Math.min(1, (x - a) / (b - a)));
        return u * u * (3 - 2 * u);
      };

      const rawDtMs = now - lastFrame;
      if (rawDtMs > 30 && rawDtMs < 250 && dprCap > minDprCap) {
        slowFrames++;
        if (slowFrames >= 10) {
          slowFrames = 0;
          dprCap = Math.max(minDprCap, Number((dprCap - 0.15).toFixed(2)));
          resize();
        }
      } else {
        slowFrames = Math.max(0, slowFrames - 1);
      }

      const dt = Math.min(rawDtMs / 1000, 0.04);
      lastFrame = now;
      simTime += dt;
      const t = simTime;

      if (autoRotateRef.current && !reduceMotion && !dragYawState) {
        targetYawRef.current += dt * 0.032;
      }
      const targetYaw = targetYawRef.current;
      camYaw += (targetYaw - camYaw) * Math.min(1, dt * 6.0);
      if (Math.abs(targetYaw - camYaw) < 0.001) camYaw = targetYaw;
      const deltaYaw = camYaw - prevFrameCamYaw;
      prevFrameCamYaw = camYaw;

      if (useWebGL && gl && Math.abs(camYaw - lastCamYaw) > 0.0005) {
        updateCameraMatrices(0, camYaw);
      }

      const customH = customHourRef.current;

      // Bidirectional celestial orbit matching slider direction + exact sunrise/sunset/moonrise/moonset
      const curMod = ((celestialHour % 24) + 24) % 24;
      const prevCelestialIsNight = curMod < 6.25 || curMod >= 17.75;
      let autoDiffH = 0;
      if (customH !== null && sliderTargetRef.current !== null) {
        const diff = sliderTargetRef.current - celestialHour;
        if (Math.abs(diff) > 0.002) {
          const rate = Math.abs(diff) > 1.5 ? 8.5 : 4.5;
          celestialHour += diff * Math.min(1, dt * rate);
        }
        prevThemeIsDark = isDarkRef.current;
      } else {
        if (isDarkRef.current !== prevThemeIsDark) {
          simAutoHour = isDarkRef.current ? 22.0 : 14.5;
          prevThemeIsDark = isDarkRef.current;
        }
        const targetMod = ((simAutoHour % 24) + 24) % 24;
        autoDiffH = (targetMod - curMod + 24) % 24;
        if (autoDiffH > 0.005) {
          const rate = autoDiffH > 1.5 ? 10.5 : 4.0;
          celestialHour += autoDiffH * Math.min(1, dt * rate);
        }
        sliderTargetRef.current = celestialHour;
      }
      const nextMod = ((celestialHour % 24) + 24) % 24;
      if (customH === null) {
        if (timeSliderRef.current) {
          timeSliderRef.current.value = nextMod.toFixed(2);
        }
        if (
          timeOpenRef.current &&
          (Math.abs(nextMod - lastAutoUiHour) >= 0.04 || Math.abs(nextMod - lastAutoUiHour) > 12)
        ) {
          lastAutoUiHour = nextMod;
          setAutoDisplayHour(nextMod);
        }
      }
      const nowCelestialIsNight = nextMod < 6.25 || nextMod >= 17.75;
      if (prevCelestialIsNight !== nowCelestialIsNight && customH === null && autoDiffH < 0.5) {
        if (nowCelestialIsNight !== isDarkRef.current) {
          prevThemeIsDark = nowCelestialIsNight;
          toggleTheme();
        }
      }

      // Sun: rises at 6:15 AM from the meadow-left east horizon, arcs 90° overhead (zenith), and sets completely below horizon by 5:45 PM
      const sunProgress = (nextMod - 6.25) / 11.5;
      const sunPClamped = Math.max(-0.18, Math.min(1.18, sunProgress));
      const sunPhi = (sunPClamped * 1.04 - 0.02) * Math.PI;
      const sunY = Math.sin(sunPhi);
      const sunHoriz = Math.cos(sunPhi);
      const sunX = -0.461 * sunHoriz;
      const sunZ = -0.887 * sunHoriz;
      const sunDir: [number, number, number] = [sunX, sunY, sunZ];
      const evening = Math.max(0, Math.min(1, 1 - (sunY + 0.05) / 0.20));

      const smoothstep01 = (edge0: number, edge1: number, x: number) => {
        const u = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
        return u * u * (3 - 2 * u);
      };
      // Sky only turns dark after the sun has dipped below the horizon
      const sunriseBias = Math.max(0, Math.min(1, (-sunX + 0.05) / 0.28));
      const targetDark =
        1 - smoothstep01(-0.16 - sunriseBias * 0.03, -0.035 - sunriseBias * 0.03, sunY);

      const wMode = weatherRef.current;
      const targetWind = wMode === "wind" ? 1 : wMode === "rain" ? 0.35 : 0;
      const targetRain = wMode === "rain" ? 1 : 0;

      darkVal += (targetDark - darkVal) * Math.min(1, dt * 4.5);
      windVal += (targetWind - windVal) * Math.min(1, dt * 3.2);
      rainVal += (targetRain - rainVal) * Math.min(1, dt * 3.2);

      // Cursor air-blower position tracks cursor speed directly; bend & reformation ease organically
      const hoverPosLerp = Math.min(1, dt * 32.0);
      hover.wx += (hover.targetWx - hover.wx) * hoverPosLerp;
      hover.wz += (hover.targetWz - hover.wz) * hoverPosLerp;
      const hoverStrRate = hover.targetStrength > hover.strength ? (isMobileTier ? 12.0 : 1.6) : 1.85;
      hover.strength += (hover.targetStrength - hover.strength) * Math.min(1, dt * hoverStrRate);
      const velEase = Math.min(1, dt * 2.1);
      hover.velX += (hover.targetVelX - hover.velX) * velEase;
      hover.velZ += (hover.targetVelZ - hover.velZ) * velEase;
      const velDecay = Math.exp(-dt * 1.75);
      hover.targetVelX *= velDecay;
      hover.targetVelZ *= velDecay;
      for (let i = 0; i < 16; i++) {
        if (trailTarget[i] > 0) {
          trailStr[i] += (1.0 - trailStr[i]) * Math.min(1, dt * 2.25);
          if (trailStr[i] > 0.60) trailTarget[i] = 0;
        } else {
          trailStr[i] = Math.max(0, trailStr[i] - dt * 1.35);
        }
      }

      // Smooth wind direction interpolation (shared by grass & clouds)
      const [targetWxDir, targetWzDir] = windDirRef.current;
      const dirLerp = Math.min(1, dt * 2.2);
      curWindDirX += (targetWxDir - curWindDirX) * dirLerp;
      curWindDirZ += (targetWzDir - curWindDirZ) * dirLerp;
      const dirLen = Math.hypot(curWindDirX, curWindDirZ) || 1;
      curWindDirX /= dirLen;
      curWindDirZ /= dirLen;

      // Accumulated phase integration -> freeze grass movement once zoom completes
      const windAmp = 0.14 + windVal * 0.42 + rainVal * 0.09;
      if (!reduceMotion && scrollZoom < 0.98) {
        const grassSpeed = (1.65 + windVal * 1.85 + rainVal * 0.65) * (1 - scrollZoom);
        grassPhase += dt * grassSpeed;
        const cloudSpeed = 0.012 + windVal * 0.032 + rainVal * 0.010;
        cloudOffsetX += dt * cloudSpeed * curWindDirX;
        cloudOffsetY += dt * cloudSpeed * curWindDirZ;
        wheelAngle += dt * (0.95 + windVal * 2.2 + rainVal * 0.7);
        const simMod = ((simAutoHour % 24) + 24) % 24;
        const simSunPhi = Math.max(-0.18, Math.min(1.18, (simMod - 6.25) / 11.5)) * Math.PI;
        const simMoonH = simMod >= 12.0 ? simMod - 18.25 : simMod + 5.75;
        const simMoonPhi = Math.max(-0.18, Math.min(1.18, simMoonH / 11.5)) * Math.PI;
        const nearHorizon = Math.max(
          1 - Math.min(1, Math.abs(Math.sin(simSunPhi)) / 0.34),
          1 - Math.min(1, Math.abs(Math.sin(simMoonPhi)) / 0.34),
        );
        const autoRate = 0.04 * (1 - nearHorizon * 0.82);
        simAutoHour = (simAutoHour + dt * autoRate) % 24;

        // Lightning & Thunder during rain
        if (rainVal > 0.55) {
          lightningTimer -= dt;
          if (lightningTimer <= 0) {
            lightningPeak = 1.15 + Math.random() * 0.35;
            lightningFlash = lightningPeak;
            lightningDecayRate = 7.5 + Math.random() * 6.5;
            lightningFlashesLeft = 1 + Math.floor(Math.random() * 2); // 2-3 total flashes
            lightningNextGap = 0.045 + Math.random() * 0.12;
            lightningTimer = 8.4 + Math.random() * 11.6;
            lightningYaw = camYaw + (Math.random() - 0.5) * 0.72;

            // Detailed, sharp jagged main bolt (relative dx from lightningYaw, y from top)
            const pts: [number, number][] = [[0, 0.01]];
            const branches: [number, number][][] = [];
            let cx = 0;
            let cy = 0.01;
            const segs = 17;
            for (let s = 0; s < segs; s++) {
              const kink = s % 3 === 0 ? 0.046 : 0.026;
              cx += (Math.random() - 0.5) * kink;
              cx = Math.max(-0.14, Math.min(0.14, cx));
              cy += 0.024 + Math.random() * 0.022;
              pts.push([cx, cy]);

              // Spawn 3-4 sharp forked sub-branches off upper/mid nodes
              if (s >= 2 && s <= 12 && branches.length < 4 && Math.random() < 0.42) {
                const dir = cx >= 0 ? 1 : -1;
                const bPts: [number, number][] = [[cx, cy]];
                let bx = cx;
                let by = cy;
                const bSegs = 4 + Math.floor(Math.random() * 4);
                for (let bs = 0; bs < bSegs; bs++) {
                  bx += dir * (0.008 + Math.random() * 0.018) + (Math.random() - 0.5) * 0.014;
                  by += 0.018 + Math.random() * 0.02;
                  bPts.push([bx, by]);
                }
                branches.push(bPts);
              }
            }
            lightningBolt = pts;
            lightningBranches = branches;

            const thunderDelay = 1500 + Math.random() * 1800;
            const tId = window.setTimeout(() => {
              thunderTimers.delete(tId);
              ambientAudio.triggerThunder(1.0);
            }, thunderDelay);
            thunderTimers.add(tId);
          }
        }
      }
      lightningFlash = Math.max(0, lightningFlash - dt * lightningDecayRate);
      if (lightningFlashesLeft > 0 && lightningFlash <= 0.14) {
        lightningNextGap -= dt;
        if (lightningNextGap <= 0) {
          lightningFlashesLeft--;
          lightningPeak = 0.8 + Math.random() * 0.65;
          lightningFlash = lightningPeak;
          lightningDecayRate = 6.5 + Math.random() * 8.0;
          lightningNextGap = 0.04 + Math.random() * 0.14;
        }
      }

      // Moon: follows real-life opposite cycle — rises in the east at 6:15 PM (18.25), peaks 12:00 AM, sets in the lake at 5:45 AM (5.75)
      const nightHours = nextMod >= 12.0 ? nextMod - 18.25 : nextMod + 5.75;
      const moonProgress = nightHours / 11.5;
      const moonPClamped = Math.max(-0.18, Math.min(1.18, moonProgress));
      const moonPhi = (moonPClamped * 1.04 - 0.02) * Math.PI;
      const moonY = Math.sin(moonPhi);
      const moonHoriz = Math.cos(moonPhi);
      const moonX = -0.461 * moonHoriz;
      const moonZ = -0.887 * moonHoriz;
      const moonDir: [number, number, number] = [moonX, moonY, moonZ];
      const starAxisDeg = (moonPhi * 180) / Math.PI;

      // Elastic spring-damper physics for interactive tree
      if (heldTree) {
        const follow = Math.min(1, dt * 18.0);
        for (let i = 0; i < 3; i++) {
          const prev = treeSpringPos[i];
          treeSpringPos[i] += (treePullTarget[i] - prev) * follow;
          treeSpringVel[i] = (treeSpringPos[i] - prev) / Math.max(0.008, dt);
        }
        const curPullLen = Math.hypot(treeSpringPos[0], treeSpringPos[1], treeSpringPos[2]);
        const curPullSpeed = Math.hypot(treeSpringVel[0], treeSpringVel[1], treeSpringVel[2]);
        ambientAudio.updateTreeStretch(curPullLen / 10.4, curPullSpeed);
      } else {
        const stiffness = 72.0;
        const damping = 6.2;
        const gustWave = reduceMotion
          ? 0
          : 0.55 +
            0.35 * Math.sin(t * 1.15) +
            0.25 * Math.sin(t * 2.35 + 1.1) +
            0.20 * Math.cos(t * 0.48 - 0.7);
        const windPush = reduceMotion ? 0 : (windVal * 2.35 + rainVal * 1.05 + 0.18) * gustWave;
        const windTargetX = curWindDirX * windPush;
        const windTargetZ = curWindDirZ * windPush;
        for (let i = 0; i < 3; i++) {
          const target = i === 0 ? windTargetX : i === 2 ? windTargetZ : 0;
          const acc = stiffness * (target - treeSpringPos[i]) - damping * treeSpringVel[i];
          treeSpringVel[i] += acc * dt;
          treeSpringPos[i] += treeSpringVel[i] * dt;
          if (Math.abs(treeSpringPos[i] - target) < 0.0005 && Math.abs(treeSpringVel[i]) < 0.0005) {
            treeSpringPos[i] = target;
            treeSpringVel[i] = 0;
          }
        }
      }

      // Shed leaves proportionally to violent tree movement / spring recoil
      const treeSpeed = Math.hypot(treeSpringVel[0], treeSpringVel[1], treeSpringVel[2]);
      if (!reduceMotion && treeSpeed > 6.5) {
        const intensity = Math.min(1.0, (treeSpeed - 6.5) / 28.0);
        leafShedBudget += (0.4 + intensity * 2.2) * (dt * 60);
        while (leafShedBudget >= 1 && fallingLeaves.length < 95) {
          leafShedBudget -= 1;
          const az = Math.random() * Math.PI * 2;
          const r = 2.0 + Math.random() * 9.5;
          const ly = (Math.random() - 0.35) * 11.0;
          fallingLeaves.push({
            x: treeCanopyCenter[0] + treeSpringPos[0] * 0.85 + Math.cos(az) * r,
            y: treeCanopyCenter[1] + treeSpringPos[1] * 0.85 + ly,
            z: treeCanopyCenter[2] + treeSpringPos[2] * 0.85 + Math.sin(az) * r,
            vx: treeSpringVel[0] * (0.27 + Math.random() * 0.33) + (Math.random() - 0.5) * 6.3,
            vy: treeSpringVel[1] * 0.24 + 1.2 + Math.random() * 3.6,
            vz: treeSpringVel[2] * (0.27 + Math.random() * 0.33) + (Math.random() - 0.5) * 6.3,
            rot: Math.random() * Math.PI * 2,
            vRot: (Math.random() - 0.5) * 7.5,
            phase: Math.random() * Math.PI * 2,
            size: 0.28 + Math.random() * 0.18,
            shade: Math.random(),
            life: 1.0,
          });
        }
      } else {
        leafShedBudget = 0;
      }

      // Shed leaves gently during breeze / windy rain
      const breezeStrength = Math.max(windVal, rainVal * 0.55);
      if (!reduceMotion && breezeStrength > 0.25) {
        breezeShedBudget += (breezeStrength - 0.25) * 0.14 * (dt * 60);
        while (breezeShedBudget >= 1 && fallingLeaves.length < 95) {
          breezeShedBudget -= 1;
          const az = Math.random() * Math.PI * 2;
          const r = 2.5 + Math.random() * 9.5;
          const ly = (Math.random() - 0.3) * 10.5;
          fallingLeaves.push({
            x: treeCanopyCenter[0] + treeSpringPos[0] * 0.85 + Math.cos(az) * r,
            y: treeCanopyCenter[1] + treeSpringPos[1] * 0.85 + ly,
            z: treeCanopyCenter[2] + treeSpringPos[2] * 0.85 + Math.sin(az) * r,
            vx: curWindDirX * (3.2 + Math.random() * 3.5) + (Math.random() - 0.5) * 1.8,
            vy: 0.2 + Math.random() * 1.4,
            vz: curWindDirZ * (3.2 + Math.random() * 3.5) + (Math.random() - 0.5) * 1.8,
            rot: Math.random() * Math.PI * 2,
            vRot: (Math.random() - 0.5) * 6.0,
            phase: Math.random() * Math.PI * 2,
            size: 0.28 + Math.random() * 0.18,
            shade: Math.random(),
            life: 1.0,
          });
        }
      } else {
        breezeShedBudget = 0;
      }

      const useBloomPass = Boolean(
        enableBloom &&
        bloomExtractProg &&
        bloomBlurProg &&
        compositeProg &&
        sceneTarget &&
        bloomTargetA &&
        bloomTargetB
      );

      if (
        useWebGL && gl && skyProg && terrainProg && propProg && grassProg && flowerProg
      ) {
        // ── Pass A: Render 3D Scene (to sceneTarget FBO if bloom enabled, else direct to backbuffer) ──
        gl.bindFramebuffer(
          gl.FRAMEBUFFER,
          useBloomPass && sceneTarget ? sceneTarget.fbo : null
        );
        gl.viewport(0, 0, glCanvas.width, glCanvas.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

        if (bgFadeOut < 0.999) {
          gl.disable(gl.DEPTH_TEST);
          gl.useProgram(skyProg);
          gl.bindVertexArray(quadVao);
          gl.uniform2f(skyU.u_cloudOffset, cloudOffsetX, cloudOffsetY);
          gl.uniform1f(skyU.u_time, reduceMotion ? 0 : t);
          gl.uniform1f(skyU.u_dark, darkVal);
          gl.uniform1f(skyU.u_rain, rainVal);
          gl.uniform1f(skyU.u_evening, evening);
          gl.uniform1f(skyU.u_lightning, lightningFlash);
          gl.uniform1f(skyU.u_scrollZoom, scrollZoom);
          gl.uniform1f(skyU.u_curtain, bgFadeOut);
          gl.uniform1f(skyU.u_starAngle, (starAxisDeg * Math.PI) / 180);
          gl.uniform3fv(skyU.u_sunDir, sunDir);
          gl.uniform3fv(skyU.u_moonDir, moonDir);
          gl.uniformMatrix4fv(skyU.u_invProjView, false, invProjView);
          gl.uniform2f(skyU.u_res, glCanvas.width, glCanvas.height);
          gl.drawArrays(gl.TRIANGLES, 0, 3);

          // Render lightning bolt in the sky layer (behind terrain, grass, flowers, props, and lake)
          if (lightningProg && lightningVao && lightningBuf && !reduceMotion && lightningFlash > 0.02 && lightningBolt.length > 1) {
            const halfHFovL = Math.atan(Math.tan(baseFovRadCached * 0.5) * aspectCached);
            const tanHalfHFovL = Math.max(0.15, Math.tan(halfHFovL));
            const relLAz = Math.atan2(Math.sin(lightningYaw - camYaw), Math.cos(lightningYaw - camYaw));
            if (Math.abs(relLAz) < halfHFovL * 1.45) {
              const centerX = 0.5 + Math.tan(relLAz) / (2 * tanHalfHFovL);
              const alpha = Math.min(1, lightningFlash * 1.15);
              const pushPolylineRibbon = (pts: [number, number][], halfPx: number, out: number[]) => {
                for (let i = 0; i < pts.length - 1; i++) {
                  const x0 = centerX + pts[i][0];
                  const y0 = pts[i][1];
                  const x1 = centerX + pts[i + 1][0];
                  const y1 = pts[i + 1][1];
                  const dx = (x1 - x0) * width;
                  const dy = (y1 - y0) * height;
                  const len = Math.hypot(dx, dy);
                  if (len < 0.5) continue;
                  const ox = (-dy / len) * halfPx;
                  const oy = (dx / len) * halfPx;
                  const ndx = (ox * 2) / width;
                  const ndy = (-oy * 2) / height;
                  const ax = x0 * 2 - 1;
                  const ay = 1 - y0 * 2;
                  const bx = x1 * 2 - 1;
                  const by = 1 - y1 * 2;
                  // Left wing (0 -> 1)
                  out.push(
                    ax + ndx, ay + ndy, 0,
                    ax, ay, 1,
                    bx + ndx, by + ndy, 0,
                    ax, ay, 1,
                    bx, by, 1,
                    bx + ndx, by + ndy, 0,
                  );
                  // Right wing (1 -> 0)
                  out.push(
                    ax, ay, 1,
                    ax - ndx, ay - ndy, 0,
                    bx, by, 1,
                    ax - ndx, ay - ndy, 0,
                    bx - ndx, by - ndy, 0,
                    bx, by, 1,
                  );
                }
              };

              gl.enable(gl.BLEND);
              gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
              gl.useProgram(lightningProg);
              gl.bindVertexArray(lightningVao);
              gl.bindBuffer(gl.ARRAY_BUFFER, lightningBuf);

              // Outer glow
              const glowVerts: number[] = [];
              pushPolylineRibbon(lightningBolt, 6.5, glowVerts);
              if (glowVerts.length > 0) {
                gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(glowVerts), gl.DYNAMIC_DRAW);
                gl.uniform3f(lightningU.u_color, 0.58, 0.80, 1.0);
                gl.uniform1f(lightningU.u_intensity, alpha * 0.7);
                gl.drawArrays(gl.TRIANGLES, 0, glowVerts.length / 3);
              }

              // Forked branches
              if (lightningBranches.length > 0) {
                const branchVerts: number[] = [];
                for (let br = 0; br < lightningBranches.length; br++) {
                  pushPolylineRibbon(lightningBranches[br], 1.25, branchVerts);
                }
                if (branchVerts.length > 0) {
                  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(branchVerts), gl.DYNAMIC_DRAW);
                  gl.uniform3f(lightningU.u_color, 0.86, 0.94, 1.0);
                  gl.uniform1f(lightningU.u_intensity, alpha * 0.9);
                  gl.drawArrays(gl.TRIANGLES, 0, branchVerts.length / 3);
                }
              }

              // Razor-sharp white-hot core
              const coreVerts: number[] = [];
              pushPolylineRibbon(lightningBolt, 1.65, coreVerts);
              if (coreVerts.length > 0) {
                gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(coreVerts), gl.DYNAMIC_DRAW);
                gl.uniform3f(lightningU.u_color, 1.0, 1.0, 1.0);
                gl.uniform1f(lightningU.u_intensity, Math.min(1.0, alpha * 1.35));
                gl.drawArrays(gl.TRIANGLES, 0, coreVerts.length / 3);
              }

              gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
              gl.disable(gl.BLEND);
            }
          }

          gl.enable(gl.DEPTH_TEST);
          gl.depthFunc(gl.LESS);

          gl.useProgram(terrainProg);
          gl.bindVertexArray(terrainVao);
          gl.uniformMatrix4fv(terrainU.u_projView, false, projView);
          gl.uniform1f(terrainU.u_dark, darkVal);
          gl.uniform1f(terrainU.u_rain, rainVal);
          gl.uniform1f(terrainU.u_evening, evening);
          gl.uniform1f(terrainU.u_curtain, bgFadeOut);
          gl.drawArrays(gl.TRIANGLES, 0, terrainVertCount);

          gl.useProgram(propProg);
          gl.bindVertexArray(propVao);
          gl.uniformMatrix4fv(propU.u_projView, false, projView);
          gl.uniform1f(propU.u_wheelAngle, wheelAngle);
          gl.uniform3fv(propU.u_wheelPivot, wheelPivot);
          gl.uniform1f(propU.u_dark, darkVal);
          gl.uniform1f(propU.u_rain, rainVal);
          gl.uniform1f(propU.u_evening, evening);
          gl.uniform3fv(propU.u_sunDir, sunDir);
          gl.uniform3fv(propU.u_moonDir, moonDir);
          gl.drawArrays(gl.TRIANGLES, 0, propVertCount);

          if (treeBarkProg && treeBarkVao && treeBarkVertCount > 0) {
            gl.useProgram(treeBarkProg);
            gl.bindVertexArray(treeBarkVao);
            gl.uniformMatrix4fv(treeBarkU.u_projView, false, projView);
            gl.uniform1f(treeBarkU.u_grassPhase, reduceMotion ? 0 : grassPhase);
            gl.uniform1f(treeBarkU.u_windAmp, windAmp);
            gl.uniform2f(treeBarkU.u_windDir, curWindDirX, curWindDirZ);
            gl.uniform3fv(treeBarkU.u_pullVec, treeSpringPos);
            gl.uniform3fv(treeBarkU.u_pullOrigin, treePullOrigin);
            gl.uniform3fv(treeBarkU.u_treeBase, treeBasePos);
            gl.uniform1f(treeBarkU.u_dark, darkVal);
            gl.uniform1f(treeBarkU.u_rain, rainVal);
            gl.uniform1f(treeBarkU.u_evening, evening);
            gl.uniform3fv(treeBarkU.u_sunDir, sunDir);
            gl.uniform3fv(treeBarkU.u_moonDir, moonDir);
            gl.drawArrays(gl.TRIANGLES, 0, treeBarkVertCount);
          }

          if (treeLeafProg && treeLeafVao && treeLeafCount > 0) {
            gl.useProgram(treeLeafProg);
            gl.bindVertexArray(treeLeafVao);
            gl.uniformMatrix4fv(treeLeafU.u_projView, false, projView);
            gl.uniform1f(treeLeafU.u_grassPhase, reduceMotion ? 0 : grassPhase);
            gl.uniform1f(treeLeafU.u_windAmp, windAmp);
            gl.uniform2f(treeLeafU.u_windDir, curWindDirX, curWindDirZ);
            gl.uniform3fv(treeLeafU.u_pullVec, treeSpringPos);
            gl.uniform3fv(treeLeafU.u_pullOrigin, treePullOrigin);
            gl.uniform3fv(treeLeafU.u_treeBase, treeBasePos);
            gl.uniform3fv(treeLeafU.u_canopyCenter, treeCanopyCenter);
            gl.uniform1f(treeLeafU.u_dark, darkVal);
            gl.uniform1f(treeLeafU.u_rain, rainVal);
            gl.uniform1f(treeLeafU.u_evening, evening);
            gl.uniform3fv(treeLeafU.u_sunDir, sunDir);
            gl.uniform3fv(treeLeafU.u_moonDir, moonDir);
            gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, treeLeafCount);
          }
        } else {
          gl.enable(gl.DEPTH_TEST);
          gl.depthFunc(gl.LESS);
        }

        const hoverVec: [number, number, number, number] = [
          hover.wx, hover.wz, hover.velX, hover.velZ,
        ];
        let trailActive = 0;
        for (let i = 0; i < 16; i++) {
          if (trailStr[i] > 0.01) {
            trailActive = 1;
            break;
          }
        }

        gl.useProgram(grassProg);
        gl.bindVertexArray(grassVao);
        gl.uniformMatrix4fv(grassU.u_projView, false, projView);
        gl.uniform1f(grassU.u_grassPhase, reduceMotion ? 0 : grassPhase);
        gl.uniform1f(grassU.u_windAmp, windAmp);
        gl.uniform2f(grassU.u_windDir, curWindDirX, curWindDirZ);
        gl.uniform1f(grassU.u_scrollZoom, scrollZoom);
        gl.uniform1f(grassU.u_curtain, curtainOpen);
        gl.uniform2f(grassU.u_camDir, Math.sin(camYaw), -Math.cos(camYaw));
        gl.uniform1f(grassU.u_rain, rainVal);
        gl.uniform1f(grassU.u_dark, darkVal);
        gl.uniform1f(grassU.u_evening, evening);
        gl.uniform4fv(grassU.u_hoverPos, hoverVec);
        gl.uniform1f(grassU.u_hoverStr, hover.strength);
        gl.uniform1f(grassU.u_trailActive, trailActive);
        gl.uniform4fv(grassU.u_trail, trail);
        gl.uniform1fv(grassU.u_trailStr, trailStr);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, grassSegments * 6, bladeCount);

        if (curtainOpen <= 0.001) {
          gl.useProgram(flowerProg);
          gl.bindVertexArray(flowerVao);
          gl.uniformMatrix4fv(flowerU.u_projView, false, projView);
          gl.uniform1f(flowerU.u_grassPhase, reduceMotion ? 0 : grassPhase);
          gl.uniform1f(flowerU.u_windAmp, windAmp);
          gl.uniform2f(flowerU.u_windDir, curWindDirX, curWindDirZ);
          gl.uniform1f(flowerU.u_curtain, curtainOpen);
          gl.uniform1f(flowerU.u_rain, rainVal);
          gl.uniform1f(flowerU.u_dark, darkVal);
          gl.uniform1f(flowerU.u_evening, evening);
          gl.uniform4fv(flowerU.u_hoverPos, hoverVec);
          gl.uniform1f(flowerU.u_hoverStr, hover.strength);
          gl.uniform1f(flowerU.u_trailActive, trailActive);
          gl.uniform4fv(flowerU.u_trail, trail);
          gl.uniform1fv(flowerU.u_trailStr, trailStr);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, flowerCount);
        }

        if (bgFadeOut < 0.999 && lakeProg && lakeVao) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.useProgram(lakeProg);
          gl.bindVertexArray(lakeVao);
          gl.uniformMatrix4fv(lakeU.u_projView, false, projView);
          gl.uniform1f(lakeU.u_time, reduceMotion ? 0 : t);
          gl.uniform1f(lakeU.u_dark, darkVal);
          gl.uniform1f(lakeU.u_rain, rainVal);
          gl.uniform1f(lakeU.u_evening, evening);
          gl.uniform1f(lakeU.u_lightning, lightningFlash);
          gl.uniform1f(lakeU.u_windAmp, windAmp);
          gl.uniform2f(lakeU.u_windDir, curWindDirX, curWindDirZ);
          gl.uniform2f(lakeU.u_cloudOffset, cloudOffsetX, cloudOffsetY);
          const eyeYNow = 20.0 + (4.2 - 20.0) * scrollZoom;
          const eyeXNow = Math.sin(camYaw) * (11.5 * scrollZoom);
          const eyeZNow = 17.0 - Math.cos(camYaw) * (11.5 * scrollZoom);
          gl.uniform3f(lakeU.u_camPos, eyeXNow, eyeYNow, eyeZNow);
          gl.uniform3fv(lakeU.u_sunDir, sunDir);
          gl.uniform3fv(lakeU.u_moonDir, moonDir);
          gl.drawArrays(gl.TRIANGLES, 0, lakeVertCount);
          gl.disable(gl.BLEND);
        }

        if (useBloomPass && sceneTarget && bloomTargetA && bloomTargetB) {
          // ── Pass B: Extract Bright Regions -> bloomTargetA ──
          gl.disable(gl.DEPTH_TEST);
          gl.bindVertexArray(quadVao);

          gl.bindFramebuffer(gl.FRAMEBUFFER, bloomTargetA.fbo);
          gl.viewport(0, 0, bloomW, bloomH);
          gl.useProgram(bloomExtractProg);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, sceneTarget.tex);
          gl.uniform1i(bloomExtractU.u_tex, 0);
          gl.drawArrays(gl.TRIANGLES, 0, 3);

          // ── Pass C: Separable Gaussian Blur (Horizontal + Vertical) ──
          gl.useProgram(bloomBlurProg);
          gl.uniform1i(bloomBlurU.u_tex, 0);

          // Horizontal: A -> B
          gl.bindFramebuffer(gl.FRAMEBUFFER, bloomTargetB.fbo);
          gl.bindTexture(gl.TEXTURE_2D, bloomTargetA.tex);
          gl.uniform2f(bloomBlurU.u_dir, 1.6 / bloomW, 0);
          gl.drawArrays(gl.TRIANGLES, 0, 3);

          // Vertical: B -> A
          gl.bindFramebuffer(gl.FRAMEBUFFER, bloomTargetA.fbo);
          gl.bindTexture(gl.TEXTURE_2D, bloomTargetB.tex);
          gl.uniform2f(bloomBlurU.u_dir, 0, 1.6 / bloomH);
          gl.drawArrays(gl.TRIANGLES, 0, 3);

          // ── Pass D: Composite Scene + Bloom to Default Backbuffer ──
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.viewport(0, 0, glCanvas.width, glCanvas.height);
          gl.useProgram(compositeProg);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, sceneTarget.tex);
          gl.uniform1i(compositeU.u_scene, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, bloomTargetA.tex);
          gl.uniform1i(compositeU.u_bloom, 1);
          const bloomIntensity = (0.36 + evening * 0.22) * (1.0 - rainVal * 0.55) + darkVal * 0.14;
          gl.uniform1f(compositeU.u_bloomStrength, bloomIntensity);
          gl.uniform2f(compositeU.u_texelSize, 1 / glCanvas.width, 1 / glCanvas.height);
          gl.uniform1f(compositeU.u_scrollZoom, scrollZoom);
          gl.uniform1f(compositeU.u_curtain, curtainOpen);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
      }

      ctx2d.clearRect(0, 0, width, height);
      if (!reduceMotion) {
        const halfHFov = Math.atan(Math.tan(baseFovRadCached * 0.5) * aspectCached);
        const tanHalfHFov = Math.max(0.15, Math.tan(halfHFov));
        const yawScreenShift = -deltaYaw / (2 * tanHalfHFov);

        if (lightningFlash > 0.02) {
          ctx2d.fillStyle = `rgba(225, 240, 255, ${Math.min(0.24, lightningFlash * 0.15).toFixed(3)})`;
          ctx2d.fillRect(0, 0, width, height);
        }
        if (rainVal > 0.03) {
          // Layer 3: Distant rain fog / mist (night only)
          if (darkVal > 0.05 && cachedRainFogGrad) {
            ctx2d.save();
            ctx2d.globalAlpha = darkVal * rainVal;
            ctx2d.fillStyle = cachedRainFogGrad;
            ctx2d.fillRect(0, 0, width, height);
            ctx2d.restore();
          }

          // Layer 2: Mid-ground denser, smaller, slower drops
          ctx2d.strokeStyle =
            darkVal > 0.5
              ? `rgba(165, 195, 230, ${(0.30 * rainVal).toFixed(2)})`
              : `rgba(218, 232, 246, ${(0.42 * rainVal).toFixed(2)})`;
          ctx2d.lineWidth = 0.9;
          ctx2d.beginPath();
          for (let i = 0; i < midRaindrops.length; i++) {
            const r = midRaindrops[i];
            r.y += r.speed * dt;
            r.x -= (0.08 + windVal * 0.09) * dt;
            r.x += yawScreenShift * 0.72;
            if (r.y > 1.05) {
              r.y = -0.05;
              r.x = Math.random();
            }
            if (r.x < -0.05) r.x += 1.1;
            else if (r.x > 1.05) r.x -= 1.1;
            const rx = r.x * width;
            const ry = r.y * height;
            ctx2d.moveTo(rx, ry);
            ctx2d.lineTo(rx - 2.0, ry + r.len);
          }
          ctx2d.stroke();

          // Layer 1: Foreground primary rain drops
          ctx2d.strokeStyle =
            darkVal > 0.5
              ? `rgba(170, 200, 235, ${(0.32 * rainVal).toFixed(2)})`
              : `rgba(225, 238, 250, ${(0.48 * rainVal).toFixed(2)})`;
          ctx2d.lineWidth = 1.1;
          ctx2d.beginPath();
          for (let i = 0; i < raindrops.length; i++) {
            const r = raindrops[i];
            r.y += r.speed * dt;
            r.x -= (0.14 + windVal * 0.15) * dt;
            r.x += yawScreenShift;
            if (r.y > 1.05) {
              r.y = -0.05;
              r.x = Math.random();
            }
            if (r.x < -0.05) r.x += 1.1;
            else if (r.x > 1.05) r.x -= 1.1;
            const rx = r.x * width;
            const ry = r.y * height;
            ctx2d.moveTo(rx, ry);
            ctx2d.lineTo(rx - 3.5, ry + r.len);
          }
          ctx2d.stroke();
        }

        const projectAzToScreenX = (az: number): number | null => {
          const relAz = Math.atan2(Math.sin(az - camYaw), Math.cos(az - camYaw));
          if (Math.abs(relAz) > halfHFov * 1.15) return null;
          return 0.5 + Math.tan(relAz) / (2 * tanHalfHFov);
        };

        // Night-only, clear-weather fireflies drifting in the direction of the wind / grass across the first 3 quadrants
        const fireflyNight = Math.max(0, Math.min(1, (darkVal - 0.35) / 0.35));
        if (rainVal < 0.6 && windVal < 0.6 && fireflyNight > 0.02) {
          const moteVis = (1 - rainVal) * (1 - windVal) * fireflyNight;
          const windScale = 1 + windVal * 2.8;
          for (let i = 0; i < motes.length; i++) {
            const m = motes[i];
            const driftSpeed = m.vx * windScale;
            m.x += curWindDirX * driftSpeed * 1.25 * dt;
            m.y += (curWindDirZ * driftSpeed * 0.35 + m.vy + Math.sin(t * 1.4 + m.phase) * 0.008) * dt;
            if (m.x > 2.35) m.x = -2.35;
            if (m.x < -2.35) m.x = 2.35;
            if (m.y < 0.55) m.y = 0.95;
            if (m.y > 0.97) m.y = 0.58;

            const sx = projectAzToScreenX(m.x);
            if (sx === null) continue;
            const pulse = 0.45 + 0.55 * Math.sin(t * 2.6 + m.phase);
            ctx2d.fillStyle = `rgba(190, 240, 155, ${(0.75 * pulse * moteVis).toFixed(2)})`;
            ctx2d.beginPath();
            ctx2d.arc(sx * width, m.y * height, m.size, 0, Math.PI * 2);
            ctx2d.fill();
          }
        }

        // Jerky forward-only heading movement + ease-in-out landing & takeoff on grass strands
        const stepButterfly = (c: HeadingCreature) => {
          c.timer -= dt;
          if (c.perched) {
            const pSx = projectAzToScreenX(c.x);
            const pHit = pSx !== null ? raycastHill(pSx * 2 - 1, 1 - c.y * 2) : null;
            const onPlain =
              pHit !== null &&
              pHit[1] <= 52 &&
              hillHeight(pHit[0], pHit[1]) >= LAKE_Y + 0.25 &&
              c.y >= 0.56;
            if (!onPlain || c.timer <= 0) {
              c.perched = false;
              c.airTime = 0;
              c.takeoffProgress = 0;
              const upAngle = -Math.PI * (0.2 + Math.random() * 0.6);
              c.heading = upAngle;
              c.targetHeading = upAngle;
              c.speed = 0;
              c.targetSpeed = 0.022 + Math.random() * 0.032;
              c.flapSpeed = 21.0 + Math.random() * 11.0;
              c.timer = 2.8 + Math.random() * 4.5;
              c.steerTimer = 0.25 + Math.random() * 0.55;
            }
            return;
          }

          if (c.landing) {
            c.airTime = 0;
            c.landProgress = Math.min(1, c.landProgress + dt / 0.65);
            const e = c.landProgress * c.landProgress * (3 - 2 * c.landProgress);
            c.y = c.landStartY + (c.landTargetY - c.landStartY) * e;
            c.speed *= Math.max(0, 1 - dt * 4.5);
            c.flapSpeed = 20 - e * 14;
            if (c.landProgress >= 1) {
              c.landing = false;
              c.perched = true;
              c.speed = 0;
              c.timer = 2.0 + Math.random() * 4.0;
            }
            return;
          }

          if (c.takeoffProgress < 1) {
            c.takeoffProgress = Math.min(1, c.takeoffProgress + dt / 0.55);
          }
          const takeoffEase =
            c.takeoffProgress < 1
              ? c.takeoffProgress * c.takeoffProgress * (3 - 2 * c.takeoffProgress)
              : 1;

          c.airTime += dt;

          c.steerTimer -= dt;
          if (c.steerTimer <= 0) {
            c.targetHeading = c.heading + (Math.random() - 0.5) * 2.4;
            c.targetPitch = (Math.random() - 0.5) * 0.65;
            c.targetSpeed = 0.014 + Math.random() * 0.038;
            c.flapSpeed = 19.0 + c.targetSpeed * 360;
            c.steerTimer = 0.32 + Math.random() * 0.6;
          }

          if (c.airTime >= 8.0) {
            c.targetHeading = c.x > 0 ? Math.PI : 0;
            c.targetPitch = c.y < 0.62 ? 0.25 : -0.15;
          } else if (c.y < 0.54) {
            c.targetHeading = Math.PI * (0.22 + Math.random() * 0.56);
            c.targetPitch = 0.18;
          } else if (c.y > 0.68) {
            c.targetHeading = -Math.PI * (0.22 + Math.random() * 0.56);
            c.targetPitch = -0.18;
          }

          const angleDiff = Math.atan2(
            Math.sin(c.targetHeading - c.heading),
            Math.cos(c.targetHeading - c.heading),
          );
          c.heading += angleDiff * Math.min(1, dt * 4.5);
          c.pitch += (c.targetPitch - c.pitch) * Math.min(1, dt * 4.5);
          c.speed += (c.targetSpeed * takeoffEase - c.speed) * Math.min(1, dt * 5.5);

          // Wing-beat-synced forward surge + 3D plane movement (left/right + towards/away from camera)
          const wingBeat = Math.abs(Math.sin(t * c.flapSpeed + c.phase));
          const surge = 0.35 + 1.25 * wingBeat * wingBeat;
          const flutterY = Math.sin(t * c.flapSpeed * 2.0 + c.phase) * 0.010;
          const aspectScale = width / Math.max(1, height);
          c.x += Math.cos(c.heading) * Math.cos(c.pitch) * c.speed * surge * 1.45 * dt;
          c.y +=
            ((Math.sin(c.heading) * 0.55 + Math.sin(c.pitch) * 0.5) *
              c.speed *
              surge *
              aspectScale +
              flutterY) *
            dt;

          if (c.x > 2.32) {
            c.x = 2.32;
            c.targetHeading = Math.PI + (Math.random() - 0.5) * 0.8;
          } else if (c.x < -2.32) {
            c.x = -2.32;
            c.targetHeading = (Math.random() - 0.5) * 0.8;
          }
          if (c.y < 0.52) c.y = 0.52;
          if (c.y > 0.71) c.y = 0.71;

          const forceLand = c.airTime >= 10.0;
          if ((c.timer <= 0 && takeoffEase >= 1) || forceLand) {
            const landSx = projectAzToScreenX(c.x);
            const hit = landSx !== null ? raycastHill(landSx * 2 - 1, 1 - c.y * 2) : null;
            if (hit && hit[1] <= 52 && hillHeight(hit[0], hit[1]) >= LAKE_Y + 0.25) {
              const [hx, hz] = hit;
              const hy = hillHeight(hx, hz) + 0.52;
              const cy = projView[1] * hx + projView[5] * hy + projView[9] * hz + projView[13];
              const cw = projView[3] * hx + projView[7] * hy + projView[11] * hz + projView[15];
              const strandNormY = (1 - cy / Math.max(0.001, cw)) * 0.5;
              const checkHit = landSx !== null ? raycastHill(landSx * 2 - 1, 1 - strandNormY * 2) : null;
              if (
                strandNormY >= 0.56 &&
                strandNormY <= 0.72 &&
                checkHit &&
                checkHit[1] <= 52 &&
                hillHeight(checkHit[0], checkHit[1]) >= LAKE_Y + 0.25
              ) {
                c.landing = true;
                c.airTime = 0;
                c.landStartX = c.x;
                c.landStartY = c.y;
                c.landTargetY = strandNormY;
                c.landProgress = 0;
                return;
              }
            }
            if (forceLand) {
              c.perched = true;
              c.landing = false;
              c.airTime = 0;
              c.speed = 0;
              c.x = Math.max(-1.0, Math.min(1.0, c.x));
              c.y = Math.max(0.58, Math.min(0.68, c.y));
              c.timer = 2.0 + Math.random() * 4.0;
            }
          }
        };

        // Realistic side/3-4 profile butterfly wing (tall broad forewing + rounded hindwing + delicate pattern)
        const drawButterflyWing = (s: number, color: string) => {
          // Forewing (tall, broad fan rising high above the thorax)
          ctx2d.fillStyle = color;
          ctx2d.strokeStyle = "rgba(17, 24, 39, 0.52)";
          ctx2d.lineWidth = 0.75;

          // Broad, tall forewing sweeping forward & upward
          ctx2d.beginPath();
          ctx2d.moveTo(s * 0.10, -s * 0.04);
          ctx2d.bezierCurveTo(s * 0.62, -s * 0.85, s * 0.42, -s * 1.68, -s * 0.22, -s * 1.48);
          ctx2d.bezierCurveTo(-s * 0.82, -s * 1.28, -s * 0.76, -s * 0.55, -s * 0.16, -s * 0.12);
          ctx2d.closePath();
          ctx2d.fill();
          ctx2d.stroke();

          // Hindwing equal in size to the forewing, sweeping backward & downward
          ctx2d.beginPath();
          ctx2d.moveTo(-s * 0.04, -s * 0.02);
          ctx2d.bezierCurveTo(-s * 0.78, -s * 0.46, -s * 1.46, -s * 0.66, -s * 1.32, s * 0.14);
          ctx2d.bezierCurveTo(-s * 1.16, s * 0.86, -s * 0.36, s * 0.76, s * 0.08, s * 0.08);
          ctx2d.closePath();
          ctx2d.fill();
          ctx2d.stroke();

          // Subtle butterfly wing vein / eye-spot accent
          ctx2d.strokeStyle = "rgba(17, 24, 39, 0.26)";
          ctx2d.lineWidth = 0.5;
          ctx2d.beginPath();
          ctx2d.moveTo(-s * 0.04, -s * 0.12);
          ctx2d.lineTo(-s * 0.22, -s * 1.15);
          ctx2d.moveTo(-s * 0.04, -s * 0.10);
          ctx2d.lineTo(s * 0.18, -s * 1.05);
          ctx2d.moveTo(-s * 0.10, -s * 0.02);
          ctx2d.lineTo(-s * 1.05, s * 0.06);
          ctx2d.moveTo(-s * 0.08, s * 0.02);
          ctx2d.lineTo(-s * 0.78, s * 0.42);
          ctx2d.stroke();

          // Subtle inner wing veins for butterfly detail
          ctx2d.strokeStyle = "rgba(17, 24, 39, 0.35)";
          ctx2d.lineWidth = 0.55;
          ctx2d.beginPath();
          ctx2d.moveTo(-s * 0.06, -s * 0.14);
          ctx2d.lineTo(-s * 0.78, -s * 1.48);
          ctx2d.moveTo(-s * 0.12, -s * 0.14);
          ctx2d.lineTo(-s * 1.02, -s * 1.05);
          ctx2d.moveTo(-s * 0.16, -s * 0.08);
          ctx2d.lineTo(-s * 0.95, -s * 0.25);
          ctx2d.stroke();
        };

        // Butterflies (max 4) — visible only during daytime in clear weather, fade out immediately on scroll
        const butterflyVis =
          Math.max(0, 1 - darkVal * 1.5) *
          Math.max(0, 1 - rainVal * 2.0) *
          Math.max(0, 1 - windVal * 1.6) *
          (1 - s01(0, 0.12, scrollP));
        if (butterflyVis > 0.02) {
          for (let i = 0; i < butterflies.length; i++) {
            const b = butterflies[i];
            stepButterfly(b);

            const swayX = b.perched ? Math.sin(t * 1.9 + b.phase) * 1.5 : 0;
            const bsx = projectAzToScreenX(b.x);
            if (bsx === null) continue;
            const bx = bsx * width + swayX;
            const by = b.y * height;
            const depthT = Math.max(0, Math.min(1, (b.y - 0.42) / 0.48));
            const depthScale = 0.25 + 0.95 * (depthT * depthT);
            const s = b.size * depthScale;
            const cosH = Math.cos(b.heading);
            const sinH = Math.sin(b.heading);
            const facing = cosH >= 0 ? 1 : -1;
            const isSideView = b.perched || Math.abs(cosH) >= 0.42;

            const tilt = b.perched
              ? Math.sin(b.phase) * 0.14
              : b.landing
                ? facing * sinH * 0.32 * (1 - b.landProgress)
                : facing * sinH * 0.32;
            // Keep wings tall (0.58..1.05) so they never flatten into housefly wings
            const wingOpen = b.perched
              ? 0.90 + 0.10 * Math.sin(t * 2.0 + b.phase)
              : 0.60 + 0.44 * Math.sin(t * b.flapSpeed + b.phase);

            // 1. Sideways profile view (left / right)
            if (isSideView) {
              ctx2d.save();
              ctx2d.translate(bx, by);
              ctx2d.rotate(tilt);
              ctx2d.scale(facing, 1);
              ctx2d.globalAlpha = 0.94 * butterflyVis;

              // Far wing opening slightly behind near wing during flight
              if (!b.perched) {
                ctx2d.save();
                ctx2d.translate(-s * 0.12, -s * 0.04);
                ctx2d.rotate(-0.18 * (1 - wingOpen));
                ctx2d.scale(0.90, 0.58 + 0.38 * Math.cos(t * b.flapSpeed + b.phase));
                ctx2d.globalAlpha = 0.62 * butterflyVis;
                drawButterflyWing(s, b.color);
                ctx2d.restore();
              }

              // Near side-profile butterfly wing
              ctx2d.save();
              ctx2d.scale(1, wingOpen);
              drawButterflyWing(s, b.color);
              ctx2d.restore();

              // Slender butterfly body + tiny curved antennae
              ctx2d.fillStyle = "#1f2937";
              ctx2d.beginPath();
              ctx2d.ellipse(-s * 0.06, 0.04, s * 0.28, 0.68, 0, 0, Math.PI * 2);
              ctx2d.fill();
              ctx2d.strokeStyle = "#111827";
              ctx2d.lineWidth = 0.55;
              ctx2d.beginPath();
              ctx2d.moveTo(s * 0.18, -0.2);
              ctx2d.quadraticCurveTo(s * 0.36, -s * 0.34, s * 0.44, -s * 0.26);
              ctx2d.stroke();
              ctx2d.restore();
            } else {
              // 2. 3D Towards-camera (sinH >= 0) & Away-from-camera (sinH < 0) V-wing view
              const towards = sinH >= 0;
              const flapPhase = 0.5 + 0.5 * Math.sin(t * b.flapSpeed + b.phase);
              // V angle from vertical: narrow closed V (0.20 rad) <-> wide open V (1.12 rad)
              const vAngle = 0.20 + 0.92 * flapPhase;
              const foreshortenY = towards ? 1.0 : 0.82;
              const antDir = towards ? 1 : -1;

              ctx2d.save();
              ctx2d.translate(bx, by);
              ctx2d.rotate(cosH * 0.22);
              ctx2d.globalAlpha = 0.94 * butterflyVis;

              // Left (-1) & right (+1) wings forming a crisp flapping V
              for (const side of [-1, 1] as const) {
                ctx2d.save();
                ctx2d.rotate(side * vAngle);
                ctx2d.scale(side, foreshortenY);

                ctx2d.fillStyle = b.color;
                ctx2d.strokeStyle = "rgba(17, 24, 39, 0.52)";
                ctx2d.lineWidth = 0.75;

                ctx2d.beginPath();
                ctx2d.moveTo(0, 0);
                ctx2d.bezierCurveTo(s * 0.52, -s * 0.36, s * 0.68, -s * 1.15, s * 0.18, -s * 1.48);
                ctx2d.bezierCurveTo(-s * 0.16, -s * 1.32, -s * 0.18, -s * 0.55, 0, 0);
                ctx2d.closePath();
                ctx2d.fill();
                ctx2d.stroke();

                // Subtle inner wing vein
                ctx2d.strokeStyle = "rgba(17, 24, 39, 0.28)";
                ctx2d.lineWidth = 0.5;
                ctx2d.beginPath();
                ctx2d.moveTo(0, -s * 0.08);
                ctx2d.lineTo(s * 0.22, -s * 1.18);
                ctx2d.stroke();

                ctx2d.restore();
              }

              // Center body + tiny V-antennae
              ctx2d.fillStyle = "#1f2937";
              ctx2d.beginPath();
              ctx2d.ellipse(0, 0, Math.max(0.85, s * 0.10), s * 0.22, 0, 0, Math.PI * 2);
              ctx2d.fill();

              ctx2d.strokeStyle = "#111827";
              ctx2d.lineWidth = 0.55;
              ctx2d.beginPath();
              ctx2d.moveTo(-s * 0.03, antDir * s * 0.16);
              ctx2d.quadraticCurveTo(-s * 0.14, antDir * s * 0.34, -s * 0.20, antDir * s * 0.30);
              ctx2d.moveTo(s * 0.03, antDir * s * 0.16);
              ctx2d.quadraticCurveTo(s * 0.14, antDir * s * 0.34, s * 0.20, antDir * s * 0.30);
              ctx2d.stroke();
              ctx2d.restore();
            }
          }
        }

        const dimHexForNight = (hex: string, factor: number) => {
          const clean = hex.replace("#", "");
          const n = parseInt(clean, 16);
          const r = Math.round(((n >> 16) & 255) * factor);
          const g = Math.round(((n >> 8) & 255) * factor);
          const b = Math.round((n & 255) * factor);
          return `rgb(${r}, ${g}, ${b})`;
        };

        // Plucked grass strands & flowers (held tuft + parabolic flying physics)
        const drawPluckedStrand = (
          bx: number,
          by: number,
          angle: number,
          len: number,
          baseW: number,
          curve: number,
          shade: number,
          alpha: number,
          flowerColor?: string,
          flowerSize?: number,
        ) => {
          ctx2d.save();
          ctx2d.translate(bx, by);
          ctx2d.rotate(angle);
          ctx2d.globalAlpha = alpha;
          const grad = ctx2d.createLinearGradient(0, 0, curve * 0.5, -len);
          if (darkVal > 0.5) {
            // Match GRASS_FRAG nightRoot / nightMid / nightTip brightness & contrast
            grad.addColorStop(0, shade > 0.5 ? "#061009" : "#08140c");
            grad.addColorStop(0.48, shade > 0.5 ? "#0e2416" : "#122b1b");
            grad.addColorStop(1, shade > 0.5 ? "#1c3d26" : "#244a30");
          } else {
            grad.addColorStop(0, shade > 0.5 ? "#467721" : "#558b28");
            grad.addColorStop(0.75, shade > 0.5 ? "#7db538" : "#8ec543");
            grad.addColorStop(1, "#b4d455");
          }
          ctx2d.fillStyle = grad;
          ctx2d.beginPath();
          ctx2d.moveTo(-baseW * 0.5, 0);
          ctx2d.quadraticCurveTo(curve * 0.25 - baseW * 0.14, -len * 0.52, curve, -len);
          ctx2d.quadraticCurveTo(curve * 0.25 + baseW * 0.14, -len * 0.52, baseW * 0.5, 0);
          ctx2d.closePath();
          ctx2d.fill();

          if (flowerColor && flowerSize) {
            const nightMul = 1 - darkVal * 0.58; // matches FLOWER_FRAG col * 0.42 at night
            ctx2d.translate(curve, -len);
            ctx2d.fillStyle = dimHexForNight(flowerColor, nightMul);
            const petalR = flowerSize * 0.42;
            const petalDist = flowerSize * 0.46;
            for (let p = 0; p < 5; p++) {
              const a = (p * Math.PI * 2) / 5;
              ctx2d.beginPath();
              ctx2d.arc(Math.cos(a) * petalDist, Math.sin(a) * petalDist, petalR, 0, Math.PI * 2);
              ctx2d.fill();
            }
            ctx2d.fillStyle = dimHexForNight("#f59e0b", nightMul);
            ctx2d.beginPath();
            ctx2d.arc(0, 0, petalR * 0.72, 0, Math.PI * 2);
            ctx2d.fill();
          }
          ctx2d.restore();
        };

        if (heldTuft) {
          if (!heldTuft.snapped) {
            const dx = heldTuft.curX - heldTuft.anchorX;
            const dy = heldTuft.curY - heldTuft.anchorY;
            const pullAngle = Math.atan2(dx, Math.max(18, -dy));
            const stretch = Math.min(1.45, 1 + Math.hypot(dx, dy) / 70);
            for (const s of heldTuft.strands) {
              drawPluckedStrand(
                heldTuft.anchorX,
                heldTuft.anchorY,
                pullAngle * 0.75 + s.splay * 0.45,
                s.len * stretch,
                s.baseW,
                s.curve,
                s.shade,
                0.96,
                s.flowerColor,
                s.flowerSize,
              );
            }
          } else {
            const sway = Math.max(-0.8, Math.min(0.8, -heldTuft.vx * 0.0008));
            for (const s of heldTuft.strands) {
              drawPluckedStrand(
                heldTuft.curX,
                heldTuft.curY + 14,
                sway + s.splay,
                s.len,
                s.baseW,
                s.curve,
                s.shade,
                0.98,
                s.flowerColor,
                s.flowerSize,
              );
            }
          }
        }

        // Shedding tree leaves fluttering down in 3D
        if (fallingLeaves.length > 0) {
          const dampH = Math.pow(0.96, dt * 60);
          const dampV = Math.pow(0.985, dt * 60);
          for (let i = fallingLeaves.length - 1; i >= 0; i--) {
            const fl = fallingLeaves[i];
            fl.vy -= 4.2 * dt;
            fl.vx = fl.vx * dampH + curWindDirX * (0.75 + windVal * 5.7) * dt;
            fl.vz = fl.vz * dampH + curWindDirZ * (0.75 + windVal * 5.7) * dt;
            fl.vy *= dampV;
            fl.x += (fl.vx + Math.sin(t * 4.2 + fl.phase) * 2.1) * dt;
            fl.y += fl.vy * dt;
            fl.z += (fl.vz + Math.cos(t * 3.7 + fl.phase) * 2.1) * dt;
            fl.rot += fl.vRot * dt;

            const floorY = Math.max(LAKE_Y, hillHeight(fl.x, fl.z)) + 0.15;
            if (fl.y <= floorY) {
              fl.y = floorY;
              fl.vx *= 0.7;
              fl.vz *= 0.7;
              fl.vy = 0;
              fl.life -= dt * 1.6;
            } else {
              fl.life -= dt * 0.11;
            }
            if (fl.life <= 0) {
              fallingLeaves.splice(i, 1);
              continue;
            }

            const cw = projView[3] * fl.x + projView[7] * fl.y + projView[11] * fl.z + projView[15];
            if (cw <= 0.5) continue;
            const cx = (projView[0] * fl.x + projView[4] * fl.y + projView[8] * fl.z + projView[12]) / cw;
            const cy = (projView[1] * fl.x + projView[5] * fl.y + projView[9] * fl.z + projView[13]) / cw;
            if (cx < -1.1 || cx > 1.1 || cy < -1.1 || cy > 1.1) continue;

            const sx = (cx * 0.5 + 0.5) * width;
            const sy = (0.5 - cy * 0.5) * height;
            const pxSize = Math.max(3.2, Math.min(13, (fl.size / cw) * height * 1.45));
            const alpha = Math.min(0.95, fl.life * 1.25);

            // Match grass/leaf time-of-day color
            const dayR = 68 + fl.shade * 52 + evening * 68 - rainVal * 18;
            const dayG = 128 + fl.shade * 58 - evening * 24 - rainVal * 26;
            const dayB = 34 + fl.shade * 18 - evening * 8 + rainVal * 16;
            const nightR = 22 + fl.shade * 14;
            const nightG = 52 + fl.shade * 26;
            const nightB = 34 + fl.shade * 16;
            const lr = Math.round(dayR + (nightR - dayR) * darkVal);
            const lg = Math.round(dayG + (nightG - dayG) * darkVal);
            const lb = Math.round(dayB + (nightB - dayB) * darkVal);

            ctx2d.save();
            ctx2d.translate(sx, sy);
            ctx2d.rotate(fl.rot);
            ctx2d.scale(1, 0.55 + 0.45 * Math.cos(t * 3.8 + fl.phase));
            ctx2d.fillStyle = `rgba(${lr}, ${lg}, ${lb}, ${alpha.toFixed(2)})`;
            ctx2d.beginPath();
            ctx2d.moveTo(0, -pxSize);
            ctx2d.quadraticCurveTo(pxSize * 0.72, -pxSize * 0.1, 0, pxSize * 0.85);
            ctx2d.quadraticCurveTo(-pxSize * 0.72, -pxSize * 0.1, 0, -pxSize);
            ctx2d.fill();
            ctx2d.restore();
          }
        }

        const GRAVITY = 1150;
        for (let i = flyingStrands.length - 1; i >= 0; i--) {
          const fs = flyingStrands[i];
          fs.vy += GRAVITY * dt;
          fs.vx *= Math.pow(0.992, dt * 60);
          fs.x += fs.vx * dt;
          fs.y += fs.vy * dt;
          fs.angle += fs.vAngle * dt;

          // Sink into the surrounding grass canopy and disappear once below groundY
          if (fs.y - fs.len > fs.groundY + 6 && fs.vy > 0) {
            flyingStrands.splice(i, 1);
            continue;
          }

          const fadeDist = Math.max(80, fs.len * 1.5);
          const approachFade =
            fs.vy > 0
              ? Math.max(0, Math.min(1, 1 - (fs.groundY - fs.y) / fadeDist))
              : 0;
          const sinkProgress =
            fs.y > fs.groundY
              ? Math.min(1, (fs.y - fs.groundY) / Math.max(8, fs.len))
              : 0;
          const alpha = 0.96 * Math.max(0, (1 - approachFade * 0.75) * (1 - sinkProgress));
          // Dynamic aerodynamic bend from air resistance + flutter while flying
          const airDragLocal = -fs.vx * Math.cos(fs.angle) - fs.vy * Math.sin(fs.angle);
          const dynamicCurve = Math.max(
            -fs.len * 0.72,
            Math.min(
              fs.len * 0.72,
              fs.curve + airDragLocal * 0.045 + Math.sin(t * 15 + fs.len) * fs.len * 0.12,
            ),
          );
          ctx2d.save();
          ctx2d.beginPath();
          ctx2d.rect(0, 0, width, fs.groundY);
          ctx2d.clip();
          drawPluckedStrand(
            fs.x,
            fs.y,
            fs.angle,
            fs.len,
            fs.baseW,
            dynamicCurve,
            fs.shade,
            alpha,
            fs.flowerColor,
            fs.flowerSize,
          );
          ctx2d.restore();
        }
      }
    };

    const loop = (now: number) => {
      if (!isVisible || document.hidden) {
        rafId = 0;
        return;
      }
      renderFrame(now);
      if (!reduceMotion) {
        rafId = requestAnimationFrame(loop);
      } else {
        rafId = 0;
      }
    };

    const startLoop = () => {
      if (rafId !== 0 || !isVisible || document.hidden) return;
      lastFrame = performance.now();
      rafId = requestAnimationFrame(loop);
    };

    const stopLoop = () => {
      if (rafId !== 0) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    const resizeObserver = new ResizeObserver(() => {
      resize();
      renderFrame(performance.now());
    });
    resizeObserver.observe(container);

    const intersectionObserver = new IntersectionObserver(
      (entries) => {
        isVisible = entries[0]?.isIntersecting ?? true;
        if (isVisible) {
          startLoop();
        } else {
          stopLoop();
        }
      },
      { threshold: 0.05 },
    );
    intersectionObserver.observe(container.parentElement ?? container);

    const onVisibility = () => {
      if (document.hidden) stopLoop();
      else if (isVisible) startLoop();
    };
    document.addEventListener("visibilitychange", onVisibility);

    resize();
    renderFrame(performance.now());
    if (!reduceMotion) startLoop();

    // Load all 3D assets (initial frames) and all ambient audio tracks upfront before revealing the scene
    let disposed = false;
    let sceneReady = false;
    let audioReady = false;
    let audioPct = 0;
    let initRaf1 = 0;
    let initRaf2 = 0;
    const syncProgress = () => {
      if (disposed) return;
      const pct = Math.min(100, Math.round((sceneReady ? 35 : 15) + audioPct * 0.65));
      setLoadProgress((prev) => Math.max(prev, pct));
      if (sceneReady && audioReady) {
        setLoadProgress(100);
        setIsSceneReady(true);
      }
    };

    initRaf1 = window.requestAnimationFrame(() => {
      initRaf2 = window.requestAnimationFrame(() => {
        sceneReady = true;
        syncProgress();
      });
    });

    const fallbackTimer = window.setTimeout(() => {
      sceneReady = true;
      audioReady = true;
      audioPct = 100;
      syncProgress();
    }, 6000);

    void ambientAudio
      .preloadAll((loaded, total) => {
        audioPct = total > 0 ? Math.round((loaded / total) * 100) : 100;
        syncProgress();
      })
      .finally(() => {
        audioReady = true;
        audioPct = 100;
        syncProgress();
      });
    void ambientAudio.startIfEnabled();
    const unlockAudio = async () => {
      const running = await ambientAudio.startIfEnabled();
      if (running) {
        document.removeEventListener("pointerdown", unlockAudio, true);
        document.removeEventListener("pointerup", unlockAudio, true);
        document.removeEventListener("click", unlockAudio, true);
        document.removeEventListener("keydown", unlockAudio, true);
        document.removeEventListener("touchend", unlockAudio, true);
      }
    };
    document.addEventListener("pointerdown", unlockAudio, { capture: true, passive: true });
    document.addEventListener("pointerup", unlockAudio, { capture: true, passive: true });
    document.addEventListener("click", unlockAudio, { capture: true, passive: true });
    document.addEventListener("keydown", unlockAudio, { capture: true, passive: true });
    document.addEventListener("touchend", unlockAudio, { capture: true, passive: true });

    return () => {
      disposed = true;
      window.cancelAnimationFrame(initRaf1);
      window.cancelAnimationFrame(initRaf2);
      window.clearTimeout(fallbackTimer);
      thunderTimers.forEach((tId) => window.clearTimeout(tId));
      thunderTimers.clear();
      document.removeEventListener("pointerdown", unlockAudio, true);
      document.removeEventListener("pointerup", unlockAudio, true);
      document.removeEventListener("click", unlockAudio, true);
      document.removeEventListener("keydown", unlockAudio, true);
      document.removeEventListener("touchend", unlockAudio, true);
      stopLoop();
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      heroEl.removeEventListener("pointerdown", onPointerDown);
      heroEl.removeEventListener("pointermove", onPointerMove);
      heroEl.removeEventListener("pointerleave", onPointerLeave);
      heroEl.removeEventListener("touchstart", onTouchStart);
      heroEl.removeEventListener("touchmove", onTouchMove);
      heroEl.removeEventListener("touchend", onTouchEnd);
      heroEl.removeEventListener("touchcancel", onTouchEnd);
      window.removeEventListener("pointerup", releasePluckedTuft);
      window.removeEventListener("pointercancel", releasePluckedTuft);
      if (container.parentElement) container.parentElement.style.cursor = "";
      document.body.style.cursor = "";
      disposeFbos();
      if (gl) {
        [quadBuf, lightningBuf, terrainBuf, propBuf, treeBarkBuf, treeLeafQuadBuf, treeLeafInstPosBuf, treeLeafInstMetaBuf, bladeGeoBuf, grassInstPosBuf, grassInstMetaBuf, flowerGeoBuf, flowerInstPosBuf, flowerInstColBuf, lakeBuf].forEach((b) => {
          if (b) gl.deleteBuffer(b);
        });
        [quadVao, lightningVao, terrainVao, propVao, treeBarkVao, treeLeafVao, grassVao, flowerVao, lakeVao].forEach((v) => {
          if (v) gl.deleteVertexArray(v);
        });
        [skyProg, lightningProg, terrainProg, propProg, treeBarkProg, treeLeafProg, grassProg, flowerProg, lakeProg, bloomExtractProg, bloomBlurProg, compositeProg].forEach((p) => {
          if (p) gl.deleteProgram(p);
        });
      }
      ambientAudio.dispose();
    };
  }, []);

  return (
    <>
      <div
        ref={containerRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-[2] block overflow-hidden select-none"
      >
        <canvas ref={glCanvasRef} className="relative z-[1] h-full w-full block" />
        <canvas ref={overlayCanvasRef} className="absolute inset-0 z-[2] h-full w-full block" />
      </div>

      {loaderMounted && (
        <div
          role="status"
          aria-live="polite"
          aria-label="Loading Lakeside Meadow"
          className={`fixed inset-0 z-[60] flex flex-col items-center justify-center gap-3.5 bg-[#060a12] text-white transition-opacity duration-700 select-none ${
            isSceneReady ? "pointer-events-none opacity-0" : "opacity-100"
          }`}
        >
          <p className="text-sm font-medium tracking-wide text-white/90">
            Lakeside Meadow
          </p>
          <div className="h-1 w-52 overflow-hidden rounded-full bg-white/15">
            <div
              className="h-full rounded-full bg-white/85 transition-[width] duration-300 ease-out"
              style={{ width: `${loadProgress}%` }}
            />
          </div>
          <p className="text-[11px] font-medium text-white/55 tabular-nums">
            Loading scenery &amp; audio… {loadProgress}%
          </p>
        </div>
      )}

      {/* Centered Vertically Stacked Controls & Credits */}
      <div
        ref={controlsRef}
        className="pointer-events-none select-none fixed bottom-[max(1.25rem,env(safe-area-inset-bottom))] inset-x-0 px-4 z-[40] flex flex-col items-center gap-2.5"
      >
        {timeOpen && (
          <div
            onTouchStart={(e) => e.stopPropagation()}
            onPointerDown={(e) => e.stopPropagation()}
            className="pointer-events-auto w-[calc(100vw-2rem)] sm:w-auto flex flex-col gap-1 rounded-2xl border border-white/35 bg-white/85 px-3 py-1.5 shadow-lg backdrop-blur-md dark:border-white/15 dark:bg-slate-900/85"
          >
            <div className="flex items-center gap-2.5">
              <span className="text-[11px] font-semibold text-slate-800 dark:text-slate-200 min-w-[64px]">
                {formatTime12h(customHour ?? autoDisplayHour)}
              </span>
              <input
                ref={timeSliderRef}
                type="range"
                min={0}
                max={23.75}
                step={0.05}
                value={customHour ?? autoDisplayHour}
                onChange={(e) => {
                  const nextH = parseFloat(e.target.value);
                  const nextIsDay = nextH >= 6.25 && nextH < 17.75;
                  if (prevSliderHourRef.current === null) {
                    const base = sliderTargetRef.current ?? (isDark ? 21.5 : 14.5);
                    const baseMod = ((base % 24) + 24) % 24;
                    let initDiff = nextH - baseMod;
                    if (initDiff > 12) initDiff -= 24;
                    if (initDiff < -12) initDiff += 24;
                    sliderTargetRef.current = base + initDiff;
                  } else {
                    const delta = nextH - prevSliderHourRef.current;
                    sliderTargetRef.current = (sliderTargetRef.current ?? nextH) + delta;
                  }
                  prevSliderHourRef.current = nextH;
                  setCustomHour(nextH);
                  const nextDark = !nextIsDay;
                  if (nextDark !== isDarkRef.current) {
                    toggleTheme();
                  }
                }}
                aria-label="Custom time of day"
                className="flex-1 min-w-0 sm:flex-none sm:w-64 xl:w-80 accent-slate-950 dark:accent-white cursor-pointer"
              />
              <button
                type="button"
                disabled={customHour === null}
                onClick={() => {
                  setCustomHour(null);
                  prevSliderHourRef.current = null;
                }}
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold transition-colors ${customHour === null
                  ? "bg-slate-900/15 text-slate-500 dark:bg-white/10 dark:text-slate-400 cursor-default"
                  : "bg-slate-900/10 text-slate-800 hover:bg-slate-900/20 dark:bg-white/15 dark:text-slate-100 dark:hover:bg-white/25 cursor-pointer"
                  }`}
              >
                Auto
              </button>
            </div>
            <div className="flex justify-between pl-[74px] pr-11 text-[9px] font-medium text-slate-600 dark:text-slate-400 select-none">
              <span>12 AM</span>
              <span>6 AM</span>
              <span>12 PM</span>
              <span>6 PM</span>
              <span>12 AM</span>
            </div>
          </div>
        )}

        <div className="pointer-events-auto flex items-center justify-end gap-2 touch-manipulation">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleRandomize}
              aria-label="Randomize weather, time, and view angle"
              title="Random weather, time & angle"
              className="flex h-8.5 w-8.5 items-center justify-center rounded-full border border-white/35 bg-white/75 text-slate-800 shadow-lg backdrop-blur-md transition-colors hover:bg-white/90 dark:border-white/15 dark:bg-slate-900/75 dark:text-slate-200 dark:hover:bg-slate-800/90 cursor-pointer"
            >
              <IconDice5 size={15} stroke={2.2} />
            </button>

            <div
              role="group"
              aria-label="Weather mode"
              className="flex items-center gap-0.5 rounded-full border border-white/35 bg-white/75 p-1 shadow-lg backdrop-blur-md dark:border-white/15 dark:bg-slate-900/75"
            >
              <button
                type="button"
                onClick={() => handleWeatherChange("clear")}
                title={isDark ? "Clear Night" : "Clear Day"}
                aria-pressed={weather === "clear"}
                className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${weather === "clear"
                  ? "bg-slate-900 text-white dark:bg-white dark:text-slate-950 shadow-xs"
                  : "text-slate-700 hover:bg-black/5 dark:text-slate-300 dark:hover:bg-white/10"
                  }`}
              >
                {isDark ? <IconMoon size={13} stroke={2.2} /> : <IconSun size={13} stroke={2.2} />}
                <span className="hidden sm:inline">Clear</span>
              </button>
              <button
                type="button"
                onClick={() => handleWeatherChange("wind")}
                title="Breezy Wind"
                aria-pressed={weather === "wind"}
                className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${weather === "wind"
                  ? "bg-slate-900 text-white dark:bg-white dark:text-slate-950 shadow-xs"
                  : "text-slate-700 hover:bg-black/5 dark:text-slate-300 dark:hover:bg-white/10"
                  }`}
              >
                <IconWind size={13} stroke={2.2} />
                <span className="hidden sm:inline">Breeze</span>
              </button>
              <button
                type="button"
                onClick={() => handleWeatherChange("rain")}
                title="Rain"
                aria-pressed={weather === "rain"}
                className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${weather === "rain"
                  ? "bg-slate-900 text-white dark:bg-white dark:text-slate-950 shadow-xs"
                  : "text-slate-700 hover:bg-black/5 dark:text-slate-300 dark:hover:bg-white/10"
                  }`}
              >
                <IconCloudRain size={13} stroke={2.2} />
                <span className="hidden sm:inline">Rain</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => setTimeOpen((prev) => !prev)}
              aria-label="Custom time of day"
              aria-pressed={timeOpen || customHour !== null}
              title="Custom time of day"
              className={`flex h-8.5 w-8.5 items-center justify-center rounded-full border shadow-lg backdrop-blur-md transition-colors cursor-pointer ${timeOpen || customHour !== null
                ? "border-slate-950/70 bg-slate-950 text-white dark:border-white/70 dark:bg-white dark:text-slate-950"
                : "border-white/35 bg-white/75 text-slate-800 hover:bg-white/90 dark:border-white/15 dark:bg-slate-900/75 dark:text-slate-200 dark:hover:bg-slate-800/90"
                }`}
            >
              <IconClock size={15} stroke={2.2} />
            </button>

            <button
              type="button"
              onClick={handleToggleSound}
              aria-label={soundOn ? "Mute ambient sound" : "Play ambient music and nature sound"}
              aria-pressed={soundOn}
              title={soundOn ? "Sound on" : "Sound off"}
              className={`flex h-8.5 w-8.5 items-center justify-center rounded-full border shadow-lg backdrop-blur-md transition-colors cursor-pointer ${soundOn
                ? "border-slate-950/70 bg-slate-950 text-white dark:border-white/70 dark:bg-white dark:text-slate-950"
                : "border-white/35 bg-white/75 text-slate-800 hover:bg-white/90 dark:border-white/15 dark:bg-slate-900/75 dark:text-slate-200 dark:hover:bg-slate-800/90"
                }`}
            >
              {soundOn ? <IconVolume size={15} stroke={2.2} /> : <IconVolumeOff size={15} stroke={2.2} />}
            </button>
          </div>
        </div>

        <div className="pointer-events-auto inline-flex items-center justify-center gap-1.5 text-[11px] font-semibold text-white/90 drop-shadow-[0_1px_2px_rgba(0,0,0,0.7)] select-none">
          <span>A project by</span>
          <a
            href="https://github.com/sourabhpy/lakeside-meadow"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 underline underline-offset-2 hover:text-white cursor-pointer touch-manipulation"
          >
            <IconBrandGithub size={13} stroke={2.1} aria-hidden="true" />
            <span>Sourabh Sharma</span>
            <IconArrowUpRight size={12} stroke={2.2} aria-hidden="true" />
          </a>
        </div>
      </div>
    </>
  );
}

export default memo(LakesideMeadowComponent);
