import React, { useRef, useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Camera, CheckCircle2, AlertCircle, RefreshCw, ArrowLeft, Hash, MapPin, Loader2, Eye } from 'lucide-react';
import { supabase } from '../supabaseClient';
import * as faceapi from 'face-api.js';

interface AttendanceProps {
  onBack: () => void;
}

const MODEL_URL = '/models';

// ── Haversine formula — returns distance in meters between two coordinates ──
function getDistanceMeters(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371000;
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

// ══════════════════════════════════════════════════════════════════════════════
//  LIVENESS HELPERS
// ══════════════════════════════════════════════════════════════════════════════

// ── EAR (Eye Aspect Ratio) ────────────────────────────────────────────────────
function euclidean(a: faceapi.Point, b: faceapi.Point) {
  return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
}

function computeEAR(lm: faceapi.FaceLandmarks68): number {
  const p = lm.positions;
  const left  = (euclidean(p[37], p[41]) + euclidean(p[38], p[40])) / (2 * euclidean(p[36], p[39]));
  const right = (euclidean(p[43], p[47]) + euclidean(p[44], p[46])) / (2 * euclidean(p[42], p[45]));
  return (left + right) / 2;
}

// ── 3-D Depth score from landmarks (0–1) ─────────────────────────────────────
function computeDepthScore(lm: faceapi.FaceLandmarks68): number {
  const p = lm.positions;
  const faceWidth  = Math.abs(p[15].x - p[1].x) || 1;
  const noseLen    = Math.abs(p[30].y - p[27].y);
  const noseScore  = Math.min(1, (noseLen / faceWidth) / 0.25);

  const eyeDist     = Math.abs(p[45].x - p[36].x) || 1;
  const eyeVertDiff = Math.abs(p[45].y - p[36].y);
  const eyeScore    = Math.min(1, Math.max(0, 1 - (eyeVertDiff / eyeDist) * 5));

  const jawW     = Math.abs(p[11].x - p[5].x);
  const jawScore = Math.min(1, jawW / (faceWidth * 0.65));

  return noseScore * 0.45 + eyeScore * 0.30 + jawScore * 0.25;
}

// ── LBP Texture score from face bounding box (0–1) ───────────────────────────
function computeTextureScore(imageData: ImageData, box: faceapi.Box): number {
  const { data, width: W, height: H } = imageData;
  const x0 = Math.max(0, Math.round(box.x));
  const y0 = Math.max(0, Math.round(box.y));
  const bw = Math.min(W - x0, Math.round(box.width));
  const bh = Math.min(H - y0, Math.round(box.height));
  if (bw < 10 || bh < 10) return 0.5;

  const histogram = new Array<number>(256).fill(0);
  let count = 0;
  const OFFSETS = [[-1,-1],[0,-1],[1,-1],[1,0],[1,1],[0,1],[-1,1],[-1,0]] as const;

  for (let y = y0 + 1; y < y0 + bh - 1; y++) {
    for (let x = x0 + 1; x < x0 + bw - 1; x++) {
      const ci = (y * W + x) * 4;
      const center = 0.299 * data[ci] + 0.587 * data[ci + 1] + 0.114 * data[ci + 2];
      let code = 0;
      for (let i = 0; i < 8; i++) {
        const nx = x + OFFSETS[i][0], ny = y + OFFSETS[i][1];
        const ni = (ny * W + nx) * 4;
        const nv = 0.299 * data[ni] + 0.587 * data[ni + 1] + 0.114 * data[ni + 2];
        if (nv >= center) code |= 1 << i;
      }
      histogram[code]++;
      count++;
    }
  }
  if (count === 0) return 0.5;

  let entropy = 0;
  for (const v of histogram) {
    if (v > 0) { const p = v / count; entropy -= p * Math.log2(p); }
  }

  let uniformCount = 0;
  for (let code = 0; code < 256; code++) {
    const bin = code.toString(2).padStart(8, '0');
    let t = 0;
    for (let i = 0; i < 8; i++) { if (bin[i] !== bin[(i + 1) % 8]) t++; }
    if (t <= 2) uniformCount += histogram[code];
  }
  const uniformRatio = uniformCount / count;
  const entropyScore = Math.min(1, Math.max(0, (entropy - 3) / 5));
  return entropyScore * 0.65 + Math.min(1, uniformRatio) * 0.35;
}

// ── Liveness state type ───────────────────────────────────────────────────────
type CheckStatus = 'idle' | 'running' | 'pass' | 'fail';

interface LivenessState {
  blinkStatus:   CheckStatus;
  blinkCount:    number;
  depthStatus:   CheckStatus;
  depthScore:    number;
  textureStatus: CheckStatus;
  textureScore:  number;
  overallScore:  number;
  done:          boolean;
  isLive:        boolean;
}

const INITIAL_LIVENESS: LivenessState = {
  blinkStatus: 'idle', blinkCount: 0,
  depthStatus: 'idle', depthScore: 0,
  textureStatus: 'idle', textureScore: 0,
  overallScore: 0, done: false, isLive: false,
};

// Tuning constants
//
// EAR_THRESHOLD is NOT used directly anymore — we compute an adaptive threshold
// from each person's own open-eye baseline (see earBaseline ref below).
// EAR_RATIO_CLOSE = how far below baseline counts as "eye closed"  (30% drop)
// EAR_RATIO_OPEN  = how far above threshold counts as "eye re-opened" (5% margin)
const EAR_RATIO_CLOSE  = 0.82;  // eye closed when EAR < baseline * 0.82 (~18% drop)
const EAR_CONSEC_MIN   = 1;     // frames eye must stay closed (1 = catches fast blinks)
const BLINKS_REQUIRED  = 2;
const BASELINE_FRAMES  = 10;    // frames to collect open-eye baseline before blink check
const SAMPLE_WINDOW    = 30;    // frames to average passive scores over
const DEPTH_PASS       = 0.45;
const TEXTURE_PASS     = 0.50;
const LIVE_THRESHOLD   = 70;    // combined score (out of 100) to pass
const SHAKE_LIMIT      = 18;    // px nose drift to classify as camera shake not blink


// ══════════════════════════════════════════════════════════════════════════════
//  COMPONENT
// ══════════════════════════════════════════════════════════════════════════════

export default function Attendance({ onBack }: AttendanceProps) {
  const videoRef    = useRef<HTMLVideoElement>(null);
  const faceapiRef  = useRef<typeof faceapi | null>(null);
  const offscreenRef= useRef<HTMLCanvasElement | null>(null);
  const rafRef      = useRef<number>(0);

  const [isModelsLoaded, setIsModelsLoaded] = useState(false);
  const [isVerifying, setIsVerifying]       = useState(false);
  const [isSuccess, setIsSuccess]           = useState(false);
  const [error, setError]                   = useState<string | null>(null);
  const [faceDetected, setFaceDetected]     = useState(false);
  const [sid, setSid]                       = useState('');
  const [student, setStudent]               = useState<any>(null);
  // step 1 = SID entry, step 2 = liveness check, step 3 = face match
  const [step, setStep]                     = useState<1 | 2 | 3>(1);

  // Geofence
  const [geoStatus, setGeoStatus]   = useState<'idle' | 'checking' | 'allowed' | 'denied'>('idle');
  const [geoMessage, setGeoMessage] = useState<string | null>(null);

  // Liveness
  const [liveness, setLiveness]       = useState<LivenessState>(INITIAL_LIVENESS);
  const livenessRef                   = useRef<LivenessState>(INITIAL_LIVENESS);
  const blinkClosedFrames             = useRef(0);
  const depthSamples                  = useRef<number[]>([]);
  const textureSamples                = useRef<number[]>([]);
  const livenessFrameCount            = useRef(0);
  // Adaptive EAR baseline — collected from first BASELINE_FRAMES open-eye readings
  const earBaselineSamples            = useRef<number[]>([]);
  const earBaseline                   = useRef<number | null>(null);  // null = still calibrating
  const earCurrent                    = useRef<number>(0);            // latest raw EAR for debug display
  const [earDebug, setEarDebug]       = useState<string>('--');       // shown in UI
  // Dedicated blink refs — avoids stale-closure bug when reading from snapshot `cur`
  const blinkCountRef                 = useRef<number>(0);
  const blinkStatusRef                = useRef<CheckStatus>('idle');
  // Nose-position tracking for camera-shake guard
  const nosePositions                 = useRef<{x:number;y:number}[]>([]);
  const noseBaseline                  = useRef<{x:number;y:number}|null>(null);
  const [livenessInstruction, setLivenessInstruction] = useState('Look at the camera and blink naturally');

  // ── Load models ────────────────────────────────────────────────────────────
  useEffect(() => {
    const load = async () => {
      try {
        faceapiRef.current = faceapi;
        await faceapi.tf.ready();
        await Promise.all([
          faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL),
          faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
          faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
        ]);
        setIsModelsLoaded(true);
      } catch (err) {
        setError('Failed to load face detection models. Please refresh the page.');
      }
    };
    load();
    return () => { stopVideo(); cancelAnimationFrame(rafRef.current); };
  }, []);

  // ── Camera start/stop ──────────────────────────────────────────────────────
  const startVideo = () => {
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })
      .then(stream => { if (videoRef.current) videoRef.current.srcObject = stream; })
      .catch(() => setError('Could not access camera. Please check permissions.'));
  };

  const stopVideo = () => {
    if (videoRef.current?.srcObject) {
      (videoRef.current.srcObject as MediaStream).getTracks().forEach(t => t.stop());
      videoRef.current.srcObject = null;
    }
  };

  // Start camera once when entering step 2; keep the same stream alive through step 3.
  // Only stop when leaving back to step 1 or on unmount.
  useEffect(() => {
    if (step === 2) {
      // Fresh stream for liveness
      stopVideo();
      setTimeout(startVideo, 80);
    }
    // step 3 reuses the same stream — do NOT call startVideo again
  }, [step]);

  // ── Liveness rAF loop ──────────────────────────────────────────────────────
  const runLivenessLoop = useCallback(async () => {
    const video = videoRef.current;
    const fa    = faceapiRef.current;
    if (!video || !fa || video.readyState < 2) {
      rafRef.current = requestAnimationFrame(runLivenessLoop);
      return;
    }

    const result = await fa
      .detectSingleFace(video, new fa.SsdMobilenetv1Options({ minConfidence: 0.5 }))
      .withFaceLandmarks();

    if (!result) {
      setFaceDetected(false);
      rafRef.current = requestAnimationFrame(runLivenessLoop);
      return;
    }

    setFaceDetected(true);
    livenessFrameCount.current++;
    const lm  = result.landmarks;
    const box = result.detection.box;

    // ── Grab pixels ────────────────────────────────────────────────────────
    if (!offscreenRef.current) offscreenRef.current = document.createElement('canvas');
    const oc = offscreenRef.current;
    oc.width = video.videoWidth; oc.height = video.videoHeight;
    const ctx = oc.getContext('2d')!;
    ctx.drawImage(video, 0, 0);
    const imageData = ctx.getImageData(0, 0, oc.width, oc.height);

    // ── Snapshot of current liveness state via ref ─────────────────────────
    const cur = { ...livenessRef.current };
    if (cur.done) return; // stop loop once finalized

    // ── 1. Blink (adaptive EAR + nose-stability anti-shake guard) ───────────
    const ear = computeEAR(lm);
    earCurrent.current = ear;
    setEarDebug(ear.toFixed(3));

    // Nose-tip position to detect camera shake (shaking moves ALL landmarks)
    const noseTip = lm.positions[30];

    let blinkCount  = blinkCountRef.current;
    let blinkStatus = blinkStatusRef.current;

    if (blinkStatus === 'running') {
      if (earBaseline.current === null) {
        // Phase 1 — calibration: collect open-eye EAR samples above 0.15
        // Also record nose position baseline for shake detection
        if (ear > 0.15) {
          earBaselineSamples.current.push(ear);
          nosePositions.current.push({ x: noseTip.x, y: noseTip.y });
        }
        if (earBaselineSamples.current.length >= BASELINE_FRAMES) {
          const sorted = [...earBaselineSamples.current].sort((a, b) => b - a);
          const top = sorted.slice(0, Math.ceil(sorted.length * 0.8));
          earBaseline.current = avg(top);
          // Nose baseline = mean of collected positions
          const nxs = nosePositions.current.map(p => p.x);
          const nys = nosePositions.current.map(p => p.y);
          noseBaseline.current = {
            x: avg(nxs),
            y: avg(nys),
          };
        }
        setLivenessInstruction('Keep eyes open — calibrating…');
      } else {
        // Phase 2 — blink detection with camera-shake guard
        const threshold = earBaseline.current * EAR_RATIO_CLOSE;

        // Shake guard: if nose moved more than SHAKE_LIMIT px from baseline,
        // this is camera movement not an eye blink — skip the frame
        const noseDrift = noseBaseline.current
          ? Math.sqrt(
              (noseTip.x - noseBaseline.current.x) ** 2 +
              (noseTip.y - noseBaseline.current.y) ** 2
            )
          : 0;
        const isShaking = noseDrift > SHAKE_LIMIT;

        if (!isShaking) {
          if (ear < threshold) {
            blinkClosedFrames.current++;
          } else {
            if (blinkClosedFrames.current >= EAR_CONSEC_MIN) {
              blinkCount++;
              blinkCountRef.current = blinkCount;
            }
            blinkClosedFrames.current = 0;
          }
        } else {
          // Camera moved — reset closed counter to avoid false blink
          blinkClosedFrames.current = 0;
        }

        if (blinkCount >= BLINKS_REQUIRED && blinkStatus === 'running') {
          blinkStatus = 'pass';
          blinkStatusRef.current = 'pass';
        }
      }
    }

    // ── 2. Depth ───────────────────────────────────────────────────────────
    let { depthScore, depthStatus } = cur;
    if (depthStatus === 'running') {
      depthSamples.current.push(computeDepthScore(lm));
      if (depthSamples.current.length > SAMPLE_WINDOW) depthSamples.current.shift();
      depthScore = avg(depthSamples.current);
      if (livenessFrameCount.current >= SAMPLE_WINDOW)
        depthStatus = depthScore >= DEPTH_PASS ? 'pass' : 'fail';
    }

    // ── 3. Texture ─────────────────────────────────────────────────────────
    let { textureScore, textureStatus } = cur;
    if (textureStatus === 'running') {
      textureSamples.current.push(computeTextureScore(imageData, box));
      if (textureSamples.current.length > SAMPLE_WINDOW) textureSamples.current.shift();
      textureScore = avg(textureSamples.current);
      if (livenessFrameCount.current >= SAMPLE_WINDOW)
        textureStatus = textureScore >= TEXTURE_PASS ? 'pass' : 'fail';
    }

    // ── Score ──────────────────────────────────────────────────────────────
    // Always read blink values from their dedicated refs (not the stale snapshot)
    blinkCount  = blinkCountRef.current;
    blinkStatus = blinkStatusRef.current;

    const blinkPart    = blinkStatus === 'pass' ? 40 : (blinkCount / BLINKS_REQUIRED) * 35;
    const overallScore = Math.min(100, Math.round(blinkPart + depthScore * 30 + textureScore * 30));

    const allResolved =
      blinkStatus   !== 'running' && blinkStatus   !== 'idle' &&
      depthStatus   !== 'running' && depthStatus   !== 'idle' &&
      textureStatus !== 'running' && textureStatus !== 'idle';

    const done   = allResolved;
    const isLive = done && overallScore >= LIVE_THRESHOLD;

    // ── Update instruction ─────────────────────────────────────────────────
    if (blinkStatus === 'running' && earBaseline.current !== null) {
      const remaining = BLINKS_REQUIRED - blinkCount;
      setLivenessInstruction(`Blink ${remaining} more time${remaining === 1 ? '' : 's'}`);
    } else if (blinkStatus === 'running' && earBaseline.current === null) {
      setLivenessInstruction('Keep eyes open — calibrating…');
    } else if (depthStatus === 'running' || textureStatus === 'running') {
      setLivenessInstruction('Hold still — analysing face…');
    }

    const next: LivenessState = {
      blinkStatus, blinkCount,
      depthStatus, depthScore: parseFloat(depthScore.toFixed(2)),
      textureStatus, textureScore: parseFloat(textureScore.toFixed(2)),
      overallScore, done, isLive,
    };

    livenessRef.current = next;
    setLiveness(next);

    if (done) {
      if (isLive) {
        setLivenessInstruction('✓ Liveness confirmed! Proceeding…');
        setTimeout(() => setStep(3), 900);
      } else {
        setLivenessInstruction('Verification failed — please retry');
        setError(`Liveness check failed (score ${overallScore}/100). Please retry in good lighting.`);
      }
      return; // stop loop
    }

    rafRef.current = requestAnimationFrame(runLivenessLoop);
  }, []);

  // ── Start / stop liveness loop based on step ───────────────────────────────
  useEffect(() => {
    if (step === 2 && isModelsLoaded) {
      // Reset all liveness state
      livenessRef.current     = { ...INITIAL_LIVENESS, blinkStatus: 'running', depthStatus: 'running', textureStatus: 'running' };
      blinkCountRef.current   = 0;
      blinkStatusRef.current  = 'running';
      blinkClosedFrames.current = 0;
      depthSamples.current    = [];
      textureSamples.current  = [];
      livenessFrameCount.current = 0;
      earBaselineSamples.current = [];
      earBaseline.current = null;
      earCurrent.current  = 0;
      blinkCountRef.current  = 0;
      blinkStatusRef.current = 'running';
      nosePositions.current  = [];
      noseBaseline.current   = null;
      setEarDebug('--');
      setLiveness(livenessRef.current);
      setError(null);
      setFaceDetected(false);
      setLivenessInstruction('Look at the camera and blink naturally');
      rafRef.current = requestAnimationFrame(runLivenessLoop);
    }

    if (step === 3) {
      cancelAnimationFrame(rafRef.current); // liveness loop done
    }

    return () => cancelAnimationFrame(rafRef.current);
  }, [step, isModelsLoaded, runLivenessLoop]);

  // ── Step 3: Auto-verify as soon as face is detected ─────────────────────
  const autoVerifyDone = useRef(false); // prevent double-fire

  useEffect(() => {
    if (step !== 3 || !isModelsLoaded) return;
    autoVerifyDone.current = false;
    setFaceDetected(false);

    let id: ReturnType<typeof setInterval>;

    // Poll every 600ms — wait for a stable face, then fire verifyFace once
    id = setInterval(async () => {
      if (autoVerifyDone.current) { clearInterval(id); return; }
      if (!videoRef.current || videoRef.current.readyState < 2) return;

      const d = await faceapiRef.current!
        .detectSingleFace(videoRef.current, new faceapiRef.current!.SsdMobilenetv1Options({ minConfidence: 0.5 }))
        .withFaceLandmarks()
        .withFaceDescriptor();

      setFaceDetected(!!d);

      if (d && !autoVerifyDone.current) {
        autoVerifyDone.current = true;
        clearInterval(id);
        // Small pause so the green border flashes before verification starts
        setTimeout(() => verifyFace(), 400);
      }
    }, 600);

    return () => clearInterval(id);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, isModelsLoaded]);

  // ── STEP 1: Verify SID + geofence ─────────────────────────────────────────
  const handleVerifyId = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsVerifying(true);
    setError(null);
    setGeoStatus('idle');
    setGeoMessage(null);

    try {
      const { data: studentData, error: fetchError } = await supabase
        .from('students')
        .select('*')
        .eq('trust_id', sid.trim().toUpperCase())
        .single();
      if (fetchError) throw new Error('Student not found. Please check your SID.');

      const { data: branchData } = await supabase
        .from('branches')
        .select('name, latitude, longitude, radius')
        .eq('name', studentData.trust_branch)
        .single();

      if (!branchData || branchData.latitude === null || branchData.longitude === null) {
        setStudent(studentData);
        setStep(2);
        setIsVerifying(false);
        return;
      }

      setGeoStatus('checking');
      setIsVerifying(false);

      navigator.geolocation.getCurrentPosition(
        (position) => {
          const { latitude: userLat, longitude: userLon } = position.coords;
          const distance = getDistanceMeters(userLat, userLon, branchData.latitude, branchData.longitude);
          const allowedRadius = branchData.radius ?? 100;

          if (distance <= allowedRadius) {
            setGeoStatus('allowed');
            setGeoMessage(`✓ Location verified — ${Math.round(distance)}m from ${branchData.name} centre`);
            setStudent(studentData);
            setTimeout(() => setStep(2), 1000);
          } else {
            setGeoStatus('denied');
            setError(
              `You are ${Math.round(distance)}m away from the ${branchData.name} branch. ` +
              `You must be within ${allowedRadius}m to mark attendance.`
            );
          }
        },
        (geoError) => {
          setGeoStatus('idle');
          const msgs: Record<number, string> = {
            1: 'Location permission denied. Please allow location access and try again.',
            2: 'Location unavailable. Please check your GPS and try again.',
            3: 'Location request timed out. Please try again.',
          };
          setError(msgs[geoError.code] ?? 'Unable to get your location.');
        },
        { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
      );
    } catch (err: any) {
      setError(err.message);
      setIsVerifying(false);
      setGeoStatus('idle');
    }
  };

  // ── STEP 3: Face match + attendance insert ─────────────────────────────────
  const verifyFace = async () => {
    if (!videoRef.current || !student || !isModelsLoaded || !faceapiRef.current) return;
    setIsVerifying(true);
    setError(null);

    try {
      const fa = faceapiRef.current;
      const detection = await fa
        .detectSingleFace(videoRef.current, new fa.SsdMobilenetv1Options({ minConfidence: 0.3 }))
        .withFaceLandmarks()
        .withFaceDescriptor();

      if (!detection) {
        setError('No face detected. Please look directly at the camera.');
        autoVerifyDone.current = false; // allow retry
        setIsVerifying(false);
        return;
      }

      const { data: storedFace, error: fetchErr } = await supabase
        .from('attendance_faces')
        .select('face_descriptor')
        .eq('student_id', student.id)
        .single();

      if (fetchErr || !storedFace) {
        setError('No registered face found. Please register your face first.');
        setIsVerifying(false);
        return;
      }

      const storedDescriptor = new Float32Array(storedFace.face_descriptor);
      const distance = fa.euclideanDistance(detection.descriptor, storedDescriptor);

      if (distance > 0.6) {
        setError(`Face did not match. Please try again. (distance: ${distance.toFixed(2)})`);
        autoVerifyDone.current = false; // allow retry
        setIsVerifying(false);
        return;
      }

      const today = new Date().toISOString().split('T')[0];
      const { data: existing } = await supabase
        .from('attendance')
        .select('id')
        .eq('student_id', student.id)
        .gte('created_at', today)
        .maybeSingle();

      if (existing) {
        setError('Attendance already marked for today.');
        setIsVerifying(false);
        return;
      }

      const { error: insertError } = await supabase
        .from('attendance')
        .insert([{ student_id: student.id, status: 'present', method: 'face_recognition' }]);

      if (insertError) throw insertError;

      const { data: allLogs } = await supabase
        .from('attendance')
        .select('status')
        .eq('student_id', student.id);

      if (allLogs && allLogs.length > 0) {
        const presentDays = allLogs.reduce((acc: number, log: any) => {
          if (log.status === 'present') return acc + 1;
          if (log.status === 'H' || log.status === 'HP') return acc + 0.5;
          return acc;
        }, 0);
        const pct = parseFloat(((presentDays / 365) * 100).toFixed(2));
        await supabase.from('students').update({ trust_attendance_percentage: pct }).eq('id', student.id);
      }

      setIsSuccess(true);
      stopVideo();
      setTimeout(onBack, 3000);
    } catch (err: any) {
      setError('Verification failed: ' + err.message);
    } finally {
      setIsVerifying(false);
    }
  };

  // ── Retry liveness ─────────────────────────────────────────────────────────
  const retryLiveness = () => {
    setError(null);
    setFaceDetected(false);
    setLiveness(INITIAL_LIVENESS);
    livenessRef.current    = { ...INITIAL_LIVENESS, blinkStatus: 'running', depthStatus: 'running', textureStatus: 'running' };
    blinkCountRef.current  = 0;
    blinkStatusRef.current = 'running';
    blinkClosedFrames.current = 0;
    depthSamples.current   = [];
    textureSamples.current = [];
    livenessFrameCount.current = 0;
    earBaselineSamples.current = [];
    earBaseline.current    = null;
    nosePositions.current  = [];
    noseBaseline.current   = null;
    setEarDebug('--');
    setLivenessInstruction('Look at the camera and blink naturally');
    // Re-fire the loop without toggling step (camera stays alive)
    cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(runLivenessLoop);
  };

  // ── Score ring helper ──────────────────────────────────────────────────────
  const score  = liveness.overallScore;
  const radius = 32;
  const circ   = 2 * Math.PI * radius;
  const offset = circ - (score / 100) * circ;
  const ringColor = score >= 70 ? '#10b981' : score >= 40 ? '#f59e0b' : '#3b82f6';

  const statusColor = (s: CheckStatus) => ({
    idle:    'text-slate-400',
    running: 'text-blue-500 animate-pulse',
    pass:    'text-emerald-500',
    fail:    'text-red-500',
  }[s]);

  const statusIcon = (s: CheckStatus) => ({ idle: '○', running: '◌', pass: '✓', fail: '✗' }[s]);

  // ─────────────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-[#F8FAFC] py-12 px-6 lg:px-8">
      <div className="max-w-md mx-auto">
        <button
          onClick={onBack}
          className="flex items-center gap-2 text-slate-500 hover:text-slate-900 font-bold mb-8 transition-colors"
        >
          <ArrowLeft className="w-5 h-5" />
          <span>Back to Home</span>
        </button>

        <AnimatePresence mode="wait">

          {/* ════════════════════════════════════════════════════════════════
              STEP 1 — SID Entry
          ════════════════════════════════════════════════════════════════ */}
          {step === 1 && (
            <motion.div
              key="step1"
              initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -20 }}
              className="bg-white rounded-3xl shadow-xl border border-slate-100 overflow-hidden"
            >
              <div className="bg-slate-900 p-8 text-white">
                <h1 className="text-2xl font-bold mb-2">Daily Attendance</h1>
                <p className="text-slate-400 text-sm">Enter your SID to proceed</p>
              </div>

              <form onSubmit={handleVerifyId} className="p-8 space-y-6">
                <div>
                  <label className="block text-xs font-bold text-slate-400 uppercase tracking-wider mb-2">SID</label>
                  <div className="relative">
                    <Hash className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-slate-400" />
                    <input
                      required type="text" value={sid}
                      onChange={(e) => setSid(e.target.value)}
                      placeholder="Enter SID e.g. 2023-BHEL-001"
                      className="w-full pl-12 pr-4 py-3 rounded-xl border border-slate-100 bg-slate-50 focus:bg-white focus:border-slate-300 outline-none transition-all"
                    />
                  </div>
                </div>

                {geoStatus === 'checking' && (
                  <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
                    className="flex items-center gap-3 bg-blue-50 border border-blue-100 p-4 rounded-xl text-blue-700"
                  >
                    <Loader2 className="w-5 h-5 animate-spin shrink-0" />
                    <div>
                      <p className="text-sm font-bold">Checking your location…</p>
                      <p className="text-xs text-blue-500 mt-0.5">Please allow location access if prompted</p>
                    </div>
                  </motion.div>
                )}

                {geoStatus === 'allowed' && geoMessage && (
                  <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
                    className="flex items-center gap-3 bg-emerald-50 border border-emerald-100 p-4 rounded-xl text-emerald-700"
                  >
                    <MapPin className="w-5 h-5 shrink-0" />
                    <p className="text-sm font-bold">{geoMessage}</p>
                  </motion.div>
                )}

                {error && (
                  <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
                    className="flex items-start gap-3 text-red-600 bg-red-50 border border-red-100 p-4 rounded-xl text-sm"
                  >
                    <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
                    <p>{error}</p>
                  </motion.div>
                )}

                <button
                  type="submit"
                  disabled={isVerifying || geoStatus === 'checking'}
                  className="w-full py-4 bg-slate-900 text-white font-bold rounded-xl hover:bg-slate-800 transition-all flex items-center justify-center gap-2 disabled:opacity-50"
                >
                  {isVerifying || geoStatus === 'checking'
                    ? <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                    : <span>Next: Liveness Check</span>}
                </button>
              </form>
            </motion.div>
          )}

          {/* ════════════════════════════════════════════════════════════════
              STEP 2 — Liveness Check (new)
          ════════════════════════════════════════════════════════════════ */}
          {step === 2 && (
            <motion.div
              key="step2"
              initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.95 }}
              className="bg-white rounded-3xl shadow-xl border border-slate-100 overflow-hidden p-8 text-center"
            >
              <div className="flex items-center justify-center gap-2 mb-1">
                <Eye className="w-5 h-5 text-slate-700" />
                <h2 className="text-2xl font-bold text-slate-900">Liveness Check</h2>
              </div>
              <p className="text-slate-500 text-sm mb-6">
                {faceDetected
                  ? <span className="text-blue-600 font-medium">{livenessInstruction}</span>
                  : <span className="text-amber-500 font-medium">⚠ No face detected — centre yourself in the camera</span>}
              </p>

              {/* Camera + score ring overlay */}
              <div className="relative w-64 h-64 mx-auto mb-6">
                <div className={`w-full h-full rounded-full overflow-hidden border-4 transition-colors duration-300 ${
                  liveness.done && liveness.isLive ? 'border-emerald-500' :
                  liveness.done && !liveness.isLive ? 'border-red-500' :
                  faceDetected ? 'border-blue-400' : 'border-slate-300'
                }`}>
                  <video ref={videoRef} autoPlay muted playsInline
                    className="w-full h-full object-cover scale-x-[-1]" />
                </div>

                {/* Score ring */}
                <div className="absolute -bottom-3 -right-3">
                  <svg width={76} height={76} viewBox="0 0 76 76">
                    <circle cx={38} cy={38} r={radius} fill="white" stroke="#e2e8f0" strokeWidth={6} />
                    <circle cx={38} cy={38} r={radius} fill="none" stroke="#e2e8f0" strokeWidth={6} />
                    <circle cx={38} cy={38} r={radius} fill="none" stroke={ringColor} strokeWidth={6}
                      strokeLinecap="round" strokeDasharray={circ} strokeDashoffset={offset}
                      transform="rotate(-90 38 38)"
                      style={{ transition: 'stroke-dashoffset 0.5s, stroke 0.4s' }}
                    />
                    <text x={38} y={43} textAnchor="middle" fontSize={15} fontWeight="bold" fill="#0f172a">
                      {score}
                    </text>
                  </svg>
                </div>

                {/* Pass overlay */}
                {liveness.done && liveness.isLive && (
                  <div className="absolute inset-0 rounded-full bg-emerald-500/80 flex items-center justify-center">
                    <CheckCircle2 className="w-16 h-16 text-white" />
                  </div>
                )}
              </div>

              {/* Check badges */}
              <div className="flex flex-col gap-2 mb-6">
                {([
                  { label: 'Eye Blink', status: liveness.blinkStatus,   detail: `${liveness.blinkCount} / ${BLINKS_REQUIRED} blinks` },
                  { label: '3-D Depth', status: liveness.depthStatus,   detail: `Score ${(liveness.depthScore * 100).toFixed(0)}%` },
                  { label: 'Skin Texture', status: liveness.textureStatus, detail: `Score ${(liveness.textureScore * 100).toFixed(0)}%` },
                ] as const).map(({ label, status, detail }) => (
                  <div key={label}
                    className={`flex items-center gap-3 px-4 py-2.5 rounded-xl border text-sm transition-all ${
                      status === 'pass'    ? 'bg-emerald-50 border-emerald-200 text-emerald-700' :
                      status === 'fail'    ? 'bg-red-50 border-red-200 text-red-700' :
                      status === 'running' ? 'bg-blue-50 border-blue-200 text-blue-700' :
                                            'bg-slate-50 border-slate-200 text-slate-400'
                    }`}
                  >
                    <span className={`text-base font-bold w-5 text-center ${statusColor(status)}`}>
                      {statusIcon(status)}
                    </span>
                    <div className="text-left">
                      <p className="font-semibold leading-tight">{label}</p>
                      <p className="text-xs opacity-70">{detail}</p>
                    </div>
                  </div>
                ))}
              </div>

              {/* EAR debug strip — shows calibration status + live EAR value */}
              <div className="flex items-center justify-between px-3 py-1.5 bg-slate-50 border border-slate-100 rounded-lg mb-2 text-xs font-mono text-slate-500">
                <span>
                  {earBaseline.current === null
                    ? `Calibrating… ${earBaselineSamples.current.length}/${BASELINE_FRAMES} frames`
                    : `Baseline: ${earBaseline.current.toFixed(3)}  Threshold: ${(earBaseline.current * EAR_RATIO_CLOSE).toFixed(3)}`}
                </span>
                <span className="font-bold text-slate-700">EAR: {earDebug}</span>
              </div>

              {error && (
                <div className="flex items-start gap-2 text-red-600 bg-red-50 border border-red-100 p-4 rounded-xl mb-4 text-sm text-left">
                  <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
                  <p>{error}</p>
                </div>
              )}

              {/* Actions */}
              {liveness.done && !liveness.isLive && (
                <button onClick={retryLiveness}
                  className="w-full py-4 bg-slate-900 text-white font-bold rounded-xl hover:bg-slate-800 transition-all flex items-center justify-center gap-2"
                >
                  <RefreshCw className="w-4 h-4" /> Retry Liveness Check
                </button>
              )}

              {!liveness.done && !isModelsLoaded && (
                <p className="text-slate-400 text-sm animate-pulse">Loading face detection models…</p>
              )}

              <button
                onClick={() => { stopVideo(); cancelAnimationFrame(rafRef.current); setStep(1); setError(null); setGeoStatus('idle'); setGeoMessage(null); }}
                className="w-full mt-3 py-3 bg-slate-100 text-slate-600 font-bold rounded-xl hover:bg-slate-200 transition-all"
              >
                Back
              </button>
            </motion.div>
          )}

          {/* ════════════════════════════════════════════════════════════════
              STEP 3 — Face Match (your original step 2, unchanged)
          ════════════════════════════════════════════════════════════════ */}
          {step === 3 && (
            <motion.div
              key="step3"
              initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.9 }}
              className="bg-white rounded-3xl shadow-xl border border-slate-100 overflow-hidden p-8 text-center"
            >
              <h2 className="text-2xl font-bold text-slate-900 mb-1">Face Verification</h2>
              <p className="text-slate-500 mb-2">Hello, {student?.full_name}</p>

              {/* Liveness passed badge */}
              <div className="inline-flex items-center gap-1.5 px-3 py-1 bg-emerald-50 text-emerald-700 text-xs font-bold rounded-full mb-2">
                <CheckCircle2 className="w-3.5 h-3.5" /> Liveness verified ✓
              </div>

              {geoMessage && (
                <div className="inline-flex items-center gap-1.5 px-3 py-1 bg-emerald-50 text-emerald-700 text-xs font-bold rounded-full mb-6 ml-2">
                  <MapPin className="w-3.5 h-3.5" />
                  {geoMessage}
                </div>
              )}

              <div className="relative w-64 h-64 mx-auto mb-8">
                <div className={`w-full h-full rounded-full overflow-hidden border-4 transition-colors duration-300 ${faceDetected ? 'border-emerald-500' : 'border-red-500'}`}>
                  <video ref={videoRef} autoPlay muted playsInline className="w-full h-full object-cover scale-x-[-1]" />
                </div>
                {isVerifying && (
                  <div className="absolute inset-0 rounded-full bg-black/50 flex items-center justify-center">
                    <RefreshCw className="w-10 h-10 text-white animate-spin" />
                  </div>
                )}
                {isSuccess && (
                  <div className="absolute inset-0 rounded-full bg-emerald-500/90 flex items-center justify-center">
                    <CheckCircle2 className="w-16 h-16 text-white" />
                  </div>
                )}
              </div>

              {error && (
                <div className="flex items-center gap-2 text-red-600 bg-red-50 p-4 rounded-xl mb-6 text-sm">
                  <AlertCircle className="w-5 h-5 shrink-0" /><p>{error}</p>
                </div>
              )}

              {!isSuccess && (
                <div className="space-y-4">
                  {/* Auto-verify status — no manual button needed */}
                  <div className="w-full py-4 rounded-xl bg-slate-50 border border-slate-100 flex items-center justify-center gap-3 text-slate-600 font-medium text-sm">
                    {isVerifying ? (
                      <>
                        <div className="w-4 h-4 border-2 border-slate-400 border-t-slate-700 rounded-full animate-spin" />
                        <span>Verifying your face…</span>
                      </>
                    ) : faceDetected ? (
                      <>
                        <div className="w-4 h-4 border-2 border-emerald-400 border-t-emerald-600 rounded-full animate-spin" />
                        <span>Face detected — verifying…</span>
                      </>
                    ) : (
                      <>
                        <Camera className="w-4 h-4 text-slate-400" />
                        <span>Position your face in the circle</span>
                      </>
                    )}
                  </div>

                  {/* Only show retry button on error */}
                  {error && (
                    <button
                      onClick={() => { autoVerifyDone.current = false; setError(null); setFaceDetected(false); }}
                      className="w-full py-4 bg-slate-900 text-white font-bold rounded-xl hover:bg-slate-800 transition-all flex items-center justify-center gap-2"
                    >
                      <RefreshCw className="w-4 h-4" /> Try Again
                    </button>
                  )}

                  <button
                    onClick={() => { setStep(2); setError(null); setFaceDetected(false); autoVerifyDone.current = false; }}
                    className="w-full py-4 bg-slate-100 text-slate-600 font-bold rounded-xl hover:bg-slate-200 transition-all"
                  >
                    Back
                  </button>
                </div>
              )}

              {isSuccess && (
                <div className="space-y-2">
                  <p className="text-emerald-600 font-bold text-xl">Attendance Marked!</p>
                  <p className="text-slate-400 text-sm">Redirecting to home...</p>
                </div>
              )}

              {!isModelsLoaded && !error && (
                <p className="mt-4 text-slate-400 text-sm animate-pulse">Loading face detection models...</p>
              )}
            </motion.div>
          )}

        </AnimatePresence>
      </div>
    </div>
  );
}

// ── Utility ───────────────────────────────────────────────────────────────────
function avg(arr: number[]): number {
  if (arr.length === 0) return 0;
  return arr.reduce((s, v) => s + v, 0) / arr.length;
}
