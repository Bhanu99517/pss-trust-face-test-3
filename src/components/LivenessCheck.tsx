/**
 * LivenessCheck.tsx
 * ─────────────────────────────────────────────────────────────────────────────
 * Drop into: src/components/LivenessCheck.tsx
 *
 * A self-contained liveness verification step that sits BEFORE face matching
 * in your existing Attendance.tsx flow.
 *
 * How to integrate into Attendance.tsx
 * ──────────────────────────────────────
 * 1. Add a piece of state:
 *      const [livenessOk, setLivenessOk] = useState(false);
 *
 * 2. Before your face-matching UI render, gate it:
 *      if (!livenessOk) {
 *        return (
 *          <LivenessCheck
 *            videoRef={videoRef}          // pass your existing video ref
 *            onPass={() => setLivenessOk(true)}
 *            onFail={(score) => alert(`Liveness failed (score ${score}). Please try again.`)}
 *          />
 *        );
 *      }
 *      // … your existing attendance marking UI
 *
 * Props
 * ──────
 *  videoRef   — React ref pointing to the <video> element (already set up by
 *               your Attendance component). LivenessCheck does NOT open the
 *               camera itself; it only reads from the existing stream.
 *  onPass     — called when all three checks pass
 *  onFail     — called with the final score if any check fails after timeout
 *  timeoutMs  — seconds before failing if checks aren't done (default 20 000)
 *
 * Styling
 * ────────
 * Uses only Tailwind classes (already in your project). The overlay is
 * positioned absolute so it sits on top of your existing <video> element
 * without changing your camera layout.
 * ─────────────────────────────────────────────────────────────────────────────
 */

import { useEffect, useRef, useState, useCallback, RefObject } from 'react';
import * as faceapi from 'face-api.js';
import {
  LivenessEngine,
  LivenessCheckState,
  CheckStatus,
} from '../utils/livenessDetection';

// ─── Props ────────────────────────────────────────────────────────────────────

interface LivenessCheckProps {
  /** Ref to the existing <video> element in Attendance.tsx */
  videoRef: RefObject<HTMLVideoElement>;
  /** Called when liveness is confirmed — proceed to face matching */
  onPass: () => void;
  /** Called with final score when liveness fails */
  onFail?: (score: number) => void;
  /** Time limit in ms (default 20 000) */
  timeoutMs?: number;
}

// ─── Check badge component ────────────────────────────────────────────────────

function CheckBadge({
  label,
  status,
  detail,
}: {
  label: string;
  status: CheckStatus;
  detail: string;
}) {
  const colors: Record<CheckStatus, string> = {
    idle:    'bg-gray-700 text-gray-400 border-gray-600',
    running: 'bg-blue-900/40 text-blue-300 border-blue-500 animate-pulse',
    pass:    'bg-green-900/40 text-green-300 border-green-500',
    fail:    'bg-red-900/40   text-red-300   border-red-500',
  };

  const icon: Record<CheckStatus, string> = {
    idle:    '○',
    running: '◌',
    pass:    '✓',
    fail:    '✗',
  };

  return (
    <div className={`flex items-center gap-2 px-3 py-2 rounded-lg border text-sm ${colors[status]}`}>
      <span className="font-bold w-4 text-center">{icon[status]}</span>
      <div>
        <p className="font-semibold leading-tight">{label}</p>
        <p className="text-xs opacity-70">{detail}</p>
      </div>
    </div>
  );
}

// ─── Main component ───────────────────────────────────────────────────────────

export default function LivenessCheck({
  videoRef,
  onPass,
  onFail,
  timeoutMs = 20_000,
}: LivenessCheckProps) {
  const [state, setState] = useState<LivenessCheckState | null>(null);
  const [instruction, setInstruction] = useState('Look at the camera and blink naturally');
  const [faceDetected, setFaceDetected] = useState(false);

  const engineRef   = useRef<LivenessEngine | null>(null);
  const rafRef      = useRef<number>(0);
  const offscreenRef= useRef<HTMLCanvasElement | null>(null);
  const timerRef    = useRef<ReturnType<typeof setTimeout> | null>(null);
  const doneRef     = useRef(false);

  // ── Result handler (stable ref so rAF closure doesn't go stale) ────────────
  const handleResult = useCallback(
    (s: LivenessCheckState) => {
      if (doneRef.current) return;
      setState(s);

      // Update instruction text based on what's still pending
      if (s.blink.status === 'running') {
        setInstruction(`Blink ${s.blink.required - s.blink.count} more time${s.blink.count === s.blink.required - 1 ? '' : 's'}`);
      } else if (s.depth.status === 'running' || s.texture.status === 'running') {
        setInstruction('Hold still — analysing…');
      }

      if (s.done) {
        doneRef.current = true;
        cancelAnimationFrame(rafRef.current);
        if (timerRef.current) clearTimeout(timerRef.current);

        if (s.isLive) {
          setInstruction('✓ Liveness confirmed!');
          setTimeout(onPass, 800); // brief pause so user sees the green tick
        } else {
          setInstruction('Verification failed — please retry');
          onFail?.(s.overallScore);
        }
      }
    },
    [onPass, onFail],
  );

  // ── Detection loop ─────────────────────────────────────────────────────────
  const loop = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !engineRef.current || doneRef.current) return;

    // Detect face + landmarks
    const result = await faceapi
      .detectSingleFace(video, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 }))
      .withFaceLandmarks();

    setFaceDetected(!!result);

    if (result) {
      // Grab raw pixels from the video frame
      if (!offscreenRef.current) {
        offscreenRef.current = document.createElement('canvas');
      }
      const oc = offscreenRef.current;
      oc.width  = video.videoWidth;
      oc.height = video.videoHeight;
      const ctx = oc.getContext('2d')!;
      ctx.drawImage(video, 0, 0);
      const imageData = ctx.getImageData(0, 0, oc.width, oc.height);

      engineRef.current.processFrame(result, imageData);
    }

    if (!doneRef.current) {
      rafRef.current = requestAnimationFrame(loop);
    }
  }, [videoRef]);

  // ── Mount / unmount ────────────────────────────────────────────────────────
  useEffect(() => {
    engineRef.current = new LivenessEngine(handleResult);
    engineRef.current.start();
    rafRef.current = requestAnimationFrame(loop);

    // Hard timeout — fail if checks aren't done in time
    timerRef.current = setTimeout(() => {
      if (!doneRef.current) {
        doneRef.current = true;
        cancelAnimationFrame(rafRef.current);
        setInstruction('Timed out — please retry');
        onFail?.(state?.overallScore ?? 0);
      }
    }, timeoutMs);

    return () => {
      cancelAnimationFrame(rafRef.current);
      if (timerRef.current) clearTimeout(timerRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ── Derived values for the score ring ─────────────────────────────────────
  const score  = state?.overallScore ?? 0;
  const radius = 36;
  const circ   = 2 * Math.PI * radius;
  const offset = circ - (score / 100) * circ;
  const ringColor =
    score >= 70 ? '#10b981' :
    score >= 40 ? '#f59e0b' :
                  '#3b82f6';

  // ── Render ─────────────────────────────────────────────────────────────────
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-between p-4 bg-black/60 backdrop-blur-sm z-20 rounded-xl">

      {/* Header */}
      <div className="w-full text-center">
        <p className="text-white font-semibold text-base tracking-wide">
          Liveness Verification
        </p>
        <p
          className={`text-sm mt-1 font-medium transition-colors ${
            faceDetected ? 'text-cyan-300' : 'text-yellow-400'
          }`}
        >
          {faceDetected ? instruction : '⚠ No face detected — centre yourself'}
        </p>
      </div>

      {/* Score ring (centre of screen) */}
      <div className="flex flex-col items-center gap-2">
        <svg width={88} height={88} viewBox="0 0 88 88">
          {/* Track */}
          <circle
            cx={44} cy={44} r={radius}
            fill="none"
            stroke="#374151"
            strokeWidth={7}
          />
          {/* Fill */}
          <circle
            cx={44} cy={44} r={radius}
            fill="none"
            stroke={ringColor}
            strokeWidth={7}
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={offset}
            transform="rotate(-90 44 44)"
            style={{ transition: 'stroke-dashoffset 0.5s, stroke 0.4s' }}
          />
          {/* Label */}
          <text x={44} y={48} textAnchor="middle" fontSize={18} fontWeight="bold" fill="white">
            {score}
          </text>
        </svg>
        <span className="text-xs text-gray-400 tracking-widest uppercase">Live Score</span>
      </div>

      {/* Check list */}
      <div className="w-full flex flex-col gap-2">
        <CheckBadge
          label="Eye Blink"
          status={state?.blink.status ?? 'idle'}
          detail={
            state
              ? `${state.blink.count} / ${state.blink.required} blinks detected`
              : 'Waiting…'
          }
        />
        <CheckBadge
          label="3-D Depth"
          status={state?.depth.status ?? 'idle'}
          detail={
            state
              ? `Score: ${(state.depth.score * 100).toFixed(0)}%`
              : 'Waiting…'
          }
        />
        <CheckBadge
          label="Skin Texture"
          status={state?.texture.status ?? 'idle'}
          detail={
            state
              ? `Score: ${(state.texture.score * 100).toFixed(0)}%`
              : 'Waiting…'
          }
        />
      </div>

      {/* Pass / Fail badge once done */}
      {state?.done && (
        <div
          className={`w-full text-center py-2 rounded-lg font-bold text-sm tracking-widest uppercase ${
            state.isLive
              ? 'bg-green-600/80 text-white'
              : 'bg-red-600/80 text-white'
          }`}
        >
          {state.isLive ? '✓ Live Person Confirmed' : '✗ Spoof Detected'}
        </div>
      )}
    </div>
  );
}