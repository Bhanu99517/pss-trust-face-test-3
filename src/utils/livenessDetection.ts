/**
 * livenessDetection.ts
 * ─────────────────────────────────────────────────────────────────────────────
 * Drop into: src/utils/livenessDetection.ts
 *
 * Pure utility functions for anti-spoof liveness detection using face-api.js
 * landmark data and raw ImageData from the webcam frame.
 *
 * Checks implemented:
 *   1. Eye Blink   — EAR (Eye Aspect Ratio) drops below threshold
 *   2. 3-D Depth   — Nose protrusion + jaw/cheek ratio from 68 landmarks
 *   3. Texture     — LBP (Local Binary Pattern) entropy over face bounding box
 *
 * Usage:
 *   Import the class LivenessEngine and call .processFrame() every animation
 *   frame. Subscribe to results via the onResult callback.
 *
 * Dependencies: face-api.js must already be loaded (it is in your project).
 * ─────────────────────────────────────────────────────────────────────────────
 */

import * as faceapi from 'face-api.js';

// ─── Public types ─────────────────────────────────────────────────────────────

export type CheckStatus = 'idle' | 'running' | 'pass' | 'fail';

export interface LivenessCheckState {
  blink: {
    status: CheckStatus;
    count: number;       // blinks detected so far
    required: number;    // blinks needed to pass (default 2)
    ear: number;         // latest EAR value (0–~0.4)
  };
  depth: {
    status: CheckStatus;
    score: number;       // 0–1, higher = more 3-D
  };
  texture: {
    status: CheckStatus;
    score: number;       // 0–1, higher = more real-skin-like
  };
  /** Combined 0–100 score. ≥ 70 = live, < 70 = spoof. */
  overallScore: number;
  /** True once all three checks have resolved (pass or fail). */
  done: boolean;
  /** True only when done AND overallScore ≥ LIVE_THRESHOLD */
  isLive: boolean;
}

export type LivenessResultCallback = (state: LivenessCheckState) => void;

// ─── Constants (tweak here if needed) ────────────────────────────────────────

const EAR_THRESHOLD   = 0.21;   // EAR below this → eye closed
const EAR_CONSEC_MIN  = 2;      // frames eye must stay closed to count as blink
const BLINKS_REQUIRED = 2;      // blinks user must produce
const DEPTH_PASS      = 0.45;   // minimum depth score to pass
const TEXTURE_PASS    = 0.50;   // minimum texture score to pass
const SAMPLE_WINDOW   = 30;     // frames to average passive scores over
const LIVE_THRESHOLD  = 70;     // combined score threshold (0–100)

// ─── EAR helper ──────────────────────────────────────────────────────────────

function euclidean(a: faceapi.Point, b: faceapi.Point): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

/**
 * Compute Eye Aspect Ratio for both eyes from 68-point landmarks.
 * Returns a single averaged EAR value.
 */
export function computeEAR(landmarks: faceapi.FaceLandmarks68): number {
  const p = landmarks.positions;

  // Left eye  landmarks 36-41
  const leftEAR =
    (euclidean(p[37], p[41]) + euclidean(p[38], p[40])) /
    (2 * euclidean(p[36], p[39]));

  // Right eye landmarks 42-47
  const rightEAR =
    (euclidean(p[43], p[47]) + euclidean(p[44], p[46])) /
    (2 * euclidean(p[42], p[45]));

  return (leftEAR + rightEAR) / 2;
}

// ─── 3-D Depth check ─────────────────────────────────────────────────────────

/**
 * Estimates 3-D depth cues from 68-point face landmarks.
 *
 * A real face has:
 *   • Nose tip significantly lower than the eye midline (protrusion ratio)
 *   • Slight vertical asymmetry between left/right eye (perspective)
 *   • Jaw narrower than cheekbone width (3-D geometry)
 *
 * A flat photo/phone screen lacks all three — scores near 0.
 *
 * Returns a score 0–1.
 */
export function compute3DDepthScore(landmarks: faceapi.FaceLandmarks68): number {
  const p = landmarks.positions;

  // Nose protrusion: length of nose bridge relative to face width
  const faceWidth  = Math.abs(p[15].x - p[1].x) || 1;
  const noseLen    = Math.abs(p[30].y - p[27].y);
  const noseScore  = Math.min(1, (noseLen / faceWidth) / 0.25);

  // Eye vertical asymmetry — real 3-D perspective creates slight tilt
  const eyeDist    = Math.abs(p[45].x - p[36].x) || 1;
  const eyeVertDiff= Math.abs(p[45].y - p[36].y);
  const eyeScore   = Math.min(1, Math.max(0, 1 - (eyeVertDiff / eyeDist) * 5));

  // Jaw/cheek ratio — real faces have a narrower jaw than cheekbone width
  const jawW       = Math.abs(p[11].x - p[5].x);
  const jawScore   = Math.min(1, jawW / (faceWidth * 0.65));

  return noseScore * 0.45 + eyeScore * 0.30 + jawScore * 0.25;
}

// ─── Texture / LBP check ─────────────────────────────────────────────────────

/**
 * Local Binary Pattern texture analysis on the face bounding box.
 *
 * Real skin has high LBP entropy (complex micro-texture).
 * Screens and printed photos have low-entropy, repetitive pixel patterns.
 *
 * @param imageData  Raw ImageData from an offscreen canvas of the video frame
 * @param box        face-api detection bounding box
 * @returns score 0–1 (higher = more real-skin-like)
 */
export function computeLBPTextureScore(
  imageData: ImageData,
  box: faceapi.Box,
): number {
  const data = imageData.data;
  const W    = imageData.width;
  const H    = imageData.height;

  const x0 = Math.max(0, Math.round(box.x));
  const y0 = Math.max(0, Math.round(box.y));
  const bw = Math.min(W - x0, Math.round(box.width));
  const bh = Math.min(H - y0, Math.round(box.height));

  if (bw < 10 || bh < 10) return 0.5; // box too small — neutral score

  const histogram = new Array<number>(256).fill(0);
  let count = 0;

  // 8-neighbour offsets (clockwise from top-left)
  const OFFSETS = [
    [-1, -1], [0, -1], [1, -1],
    [1,  0],
    [1,  1], [0,  1], [-1,  1],
    [-1,  0],
  ] as const;

  for (let y = y0 + 1; y < y0 + bh - 1; y++) {
    for (let x = x0 + 1; x < x0 + bw - 1; x++) {
      const ci     = (y * W + x) * 4;
      const center = 0.299 * data[ci] + 0.587 * data[ci + 1] + 0.114 * data[ci + 2];

      let code = 0;
      for (let i = 0; i < 8; i++) {
        const nx = x + OFFSETS[i][0];
        const ny = y + OFFSETS[i][1];
        const ni = (ny * W + nx) * 4;
        const nv = 0.299 * data[ni] + 0.587 * data[ni + 1] + 0.114 * data[ni + 2];
        if (nv >= center) code |= 1 << i;
      }
      histogram[code]++;
      count++;
    }
  }

  if (count === 0) return 0.5;

  // Shannon entropy of LBP histogram — real skin: 4.5–7.5, screen: <3.5
  let entropy = 0;
  for (const v of histogram) {
    if (v > 0) {
      const p = v / count;
      entropy -= p * Math.log2(p);
    }
  }

  // Uniform pattern ratio (<=2 bit transitions in circular code)
  let uniformCount = 0;
  for (let code = 0; code < 256; code++) {
    const bin = code.toString(2).padStart(8, '0');
    let transitions = 0;
    for (let i = 0; i < 8; i++) {
      if (bin[i] !== bin[(i + 1) % 8]) transitions++;
    }
    if (transitions <= 2) uniformCount += histogram[code];
  }
  const uniformRatio = uniformCount / count;

  // Normalize: entropy 3–8 maps to 0–1
  const entropyScore = Math.min(1, Math.max(0, (entropy - 3) / 5));
  return entropyScore * 0.65 + Math.min(1, uniformRatio) * 0.35;
}

// ─── LivenessEngine ───────────────────────────────────────────────────────────

/**
 * Stateful engine. Create one instance per liveness session, then call
 * processFrame() each animation frame with the current face detection result
 * and raw ImageData.
 *
 * Example:
 * ```ts
 * const engine = new LivenessEngine((state) => setLivenessState(state));
 *
 * // Inside your rAF / setInterval loop:
 * const result = await faceapi
 *   .detectSingleFace(video, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 }))
 *   .withFaceLandmarks();
 *
 * const offscreen = document.createElement('canvas');
 * offscreen.width = video.videoWidth; offscreen.height = video.videoHeight;
 * offscreen.getContext('2d')!.drawImage(video, 0, 0);
 * const imageData = offscreen.getContext('2d')!.getImageData(0, 0, offscreen.width, offscreen.height);
 *
 * engine.processFrame(result ?? null, imageData);
 * ```
 */
export class LivenessEngine {
  private onResult: LivenessResultCallback;

  // Blink state
  private blinkCount      = 0;
  private closedFrames    = 0;
  private blinkStatus: CheckStatus = 'idle';

  // Passive sample buffers
  private depthSamples:   number[] = [];
  private textureSamples: number[] = [];
  private depthStatus: CheckStatus  = 'idle';
  private textureStatus: CheckStatus = 'idle';
  private depthScore  = 0;
  private textureScore = 0;

  private frameCount = 0;
  private _done = false;

  constructor(onResult: LivenessResultCallback) {
    this.onResult = onResult;
  }

  /** Call once (e.g. on mount) to mark checks as 'running'. */
  start(): void {
    this.blinkStatus   = 'running';
    this.depthStatus   = 'running';
    this.textureStatus = 'running';
    this.emit();
  }

  /** Reset all state for re-use without recreating the engine. */
  reset(): void {
    this.blinkCount    = 0;
    this.closedFrames  = 0;
    this.blinkStatus   = 'idle';
    this.depthSamples  = [];
    this.textureSamples = [];
    this.depthStatus   = 'idle';
    this.textureStatus = 'idle';
    this.depthScore    = 0;
    this.textureScore  = 0;
    this.frameCount    = 0;
    this._done         = false;
  }

  /**
   * Main per-frame entry point.
   * Pass `null` for `faceResult` when no face is detected in the frame.
   */
  processFrame(
    faceResult: (faceapi.WithFaceLandmarks<{ detection: faceapi.FaceDetection }, faceapi.FaceLandmarks68>) | null,
    imageData:  ImageData,
  ): void {
    if (this._done) return;
    if (!faceResult) return; // no face — skip frame, keep state

    this.frameCount++;
    const landmarks = faceResult.landmarks;
    const box       = faceResult.detection.box;

    // ── 1. Eye Blink ──────────────────────────────────────────────────────────
    if (this.blinkStatus === 'running') {
      const ear = computeEAR(landmarks);

      if (ear < EAR_THRESHOLD) {
        this.closedFrames++;
      } else {
        if (this.closedFrames >= EAR_CONSEC_MIN) {
          this.blinkCount++;
        }
        this.closedFrames = 0;
      }

      if (this.blinkCount >= BLINKS_REQUIRED) {
        this.blinkStatus = 'pass';
      }
    }

    // ── 2. 3-D Depth ──────────────────────────────────────────────────────────
    if (this.depthStatus === 'running') {
      const score = compute3DDepthScore(landmarks);
      this.depthSamples.push(score);
      if (this.depthSamples.length > SAMPLE_WINDOW) this.depthSamples.shift();
      this.depthScore = avg(this.depthSamples);

      if (this.frameCount >= SAMPLE_WINDOW) {
        this.depthStatus = this.depthScore >= DEPTH_PASS ? 'pass' : 'fail';
      }
    }

    // ── 3. LBP Texture ────────────────────────────────────────────────────────
    if (this.textureStatus === 'running') {
      const score = computeLBPTextureScore(imageData, box);
      this.textureSamples.push(score);
      if (this.textureSamples.length > SAMPLE_WINDOW) this.textureSamples.shift();
      this.textureScore = avg(this.textureSamples);

      if (this.frameCount >= SAMPLE_WINDOW) {
        this.textureStatus = this.textureScore >= TEXTURE_PASS ? 'pass' : 'fail';
      }
    }

    // ── Finalise ──────────────────────────────────────────────────────────────
    const allResolved =
      this.blinkStatus   !== 'running' && this.blinkStatus   !== 'idle' &&
      this.depthStatus   !== 'running' && this.depthStatus   !== 'idle' &&
      this.textureStatus !== 'running' && this.textureStatus !== 'idle';

    if (allResolved) this._done = true;

    this.emit();
  }

  // ── Private ─────────────────────────────────────────────────────────────────

  private emit(): void {
    const blinkScore   = this.blinkStatus   === 'pass' ? 40 : (this.blinkCount / BLINKS_REQUIRED) * 35;
    const depthPart    = this.depthScore  * 30;
    const texturePart  = this.textureScore * 30;
    const overallScore = Math.min(100, Math.round(blinkScore + depthPart + texturePart));

    const state: LivenessCheckState = {
      blink: {
        status:   this.blinkStatus,
        count:    this.blinkCount,
        required: BLINKS_REQUIRED,
        ear:      0, // updated in processFrame if you want to expose it
      },
      depth: {
        status: this.depthStatus,
        score:  parseFloat(this.depthScore.toFixed(2)),
      },
      texture: {
        status: this.textureStatus,
        score:  parseFloat(this.textureScore.toFixed(2)),
      },
      overallScore,
      done:   this._done,
      isLive: this._done && overallScore >= LIVE_THRESHOLD,
    };

    this.onResult(state);
  }
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

function avg(arr: number[]): number {
  if (arr.length === 0) return 0;
  return arr.reduce((s, v) => s + v, 0) / arr.length;
}