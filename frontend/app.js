/* SpoofGate kiosk UI. Plain JS, no build step. Served by FastAPI at "/". */
'use strict';

// ------------------------------------------------------------------ config
const API = new URLSearchParams(location.search).get('api') || '';
const ADMIN_TOKEN = 'hid-2026';
const KIOSK_ID = 'kiosk-01';
const BURST = { n: 4, gapMs: 70 };
const ACTION_BURST = { n: 8, gapMs: 150 };
const ENROLL_BURST = { n: 8, gapMs: 120 };
const SEND_WIDTH = 640;
const JPEG_Q = 0.85;
const VERIFY_TIMEOUT_MS = 6000;
const HEALTH_EVERY_MS = 4000;
const ID_UNSURE = 0.30;
const OFFLINE = { minLive: 0.85, minSim: 0.45, restricted: ['server_room'], maxAgeH: 72 };
const QUEUE_KEY = 'spoofgate.offlineQueue.v1';

const ZONES = {
  campus_gate: 'Main Campus Gate',
  lab_cse: 'AI Lab (CSE)',
  server_room: 'Server Room',
};

const REASONS = {
  LIVE_MATCH: 'Live person, identity verified',
  AUTHORIZED_24_7_CAMPUS_ACCESS: 'Live match · zone open 24/7',
  SCHEDULE_AUTHORIZED: 'Live match · inside access schedule',
  SPOOF_DETECTED: 'Presentation attack detected',
  NO_MATCH: 'Face is not enrolled',
  LOW_QUALITY: 'Face not clear enough',
  LOW_CONFIDENCE: 'Low confidence, extra check needed',
  LOCKED_OUT: 'Too many failed attempts, kiosk locked for a few minutes',
  TOO_MANY_RETRIES: 'Too many unclear attempts',
  OTP_VERIFIED: 'One-time code verified',
  OTP_WRONG: 'Wrong code, try again',
  OTP_FAILED: 'Code failed 3 times',
  ACTION_VERIFIED: 'Head-turn check passed',
  ACTION_FAILED: 'Head-turn check failed',
  USER_NOT_FOUND_IN_POLICY: 'Person has no campus access record',
  ACCOUNT_REVOKED_OR_SUSPENDED: 'Access revoked or suspended',
  UNAUTHORIZED_ZONE: 'No clearance for this zone',
  RESTRICTED_FACULTY_ZONE: 'Restricted zone · faculty only',
  AFTER_HOURS_POLICY_TRIGGER: 'Outside access schedule, approval code needed',
  OFFLINE_RESTRICTED_ZONE: 'Offline: restricted zones stay closed',
  OFFLINE_STRICT_STEPUP: 'Offline: stricter bar, local head-turn check needed',
  OFFLINE_ID_UNCERTAIN: 'Offline: identity not certain, please see security desk',
  OFFLINE_NEEDS_APPROVAL: 'Offline: after-hours entry needs online approval',
  ENGINE_UNREACHABLE: 'Verification engine unreachable · no entry (fail closed)',
  ENGINE_TIMEOUT: 'Decision took too long · no entry (fail closed)',
  ENGINE_ERROR: 'Engine error · no entry (fail closed)',
  CAMERA_ERROR: 'Camera not ready',
};
const QUALITY_HINTS = {
  no_face: 'No face found, step into the oval',
  face_too_small: 'Move closer to the camera',
  too_dark: 'Too dark, face the light',
  too_bright: 'Too bright, avoid direct light',
  blurry: 'Hold still for a moment',
  head_turned: 'Look straight at the camera',
  low_quality: 'Image unclear, try again',
};

// ------------------------------------------------------------------ state
const S = {
  health: null, engineUp: null, offline: false, busy: false, timeOverride: '',
  session: null, last: null, lastCtx: null, audit: [], queue: loadQueue(), stream: null,
  t0: 0, raf: 0,
};

// ------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmtMs = (ms) => (ms == null || isNaN(ms) ? '—' : ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : Math.round(ms) + ' ms');
const pct = (x) => (x == null ? '—' : Math.round(x * 100) + '%');
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2));
const normDecision = (d) => (d === 'ALLOW' ? 'ALLOW' : d === 'DENY' ? 'DENY' : 'STEP_UP');

function toast(msg, ms = 2600) {
  const t = $('toast');
  if (!t) return;
  // Clean up any long JSON or ugly errors
  let displayMsg = String(msg || '');
  if (displayMsg.length > 80) {
    displayMsg = displayMsg.slice(0, 77) + '…';
  }
  t.textContent = displayMsg;
  t.classList.add('on');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('on'), ms);
}

async function api(path, { method = 'GET', body, timeout = 5000 } = {}) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeout);
  try {
    const headers = {
      'Authorization': `Bearer ${ADMIN_TOKEN}`,
    };
    if (body) headers['Content-Type'] = 'application/json';
    const res = await fetch(API + path, {
      method, signal: ctl.signal,
      headers,
      body: body ? JSON.stringify(body) : undefined,
    });
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const err = new Error((data && (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail))) || res.statusText);
      err.status = res.status; throw err;
    }
    return data;
  } catch (e) {
    if (e.name === 'AbortError') { const err = new Error('timeout'); err.timeout = true; throw err; }
    throw e;
  } finally { clearTimeout(timer); }
}

// ------------------------------------------------------------------ camera & stream injection detection
function isVirtualCameraDevice(label) {
  return /obs|virtual|vmix|manycam|splitcam|fake|ndi|droidcam|ivcam|stream|directshow/i.test(label || '');
}

async function loadCameraDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter((d) => d.kind === 'videoinput');
    const sel = $('cam-device-select');
    if (!sel) return;
    const currentVal = sel.value;
    sel.innerHTML = '';
    if (videoDevices.length === 0) {
      sel.innerHTML = '<option value="">Default Camera</option>';
      return;
    }

    // Sort to prioritize physical hardware cameras before virtual cameras (OBS, ManyCam, etc.)
    videoDevices.sort((a, b) => {
      const va = isVirtualCameraDevice(a.label);
      const vb = isVirtualCameraDevice(b.label);
      if (va && !vb) return 1;
      if (!va && vb) return -1;
      return 0;
    });

    videoDevices.forEach((d, idx) => {
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      const virt = isVirtualCameraDevice(d.label);
      opt.textContent = (d.label || `Camera ${idx + 1}`) + (virt ? ' ⚠️ [Virtual/OBS]' : ' ✅ [Hardware]');
      sel.appendChild(opt);
    });
    if (currentVal && [...sel.options].some((o) => o.value === currentVal)) {
      sel.value = currentVal;
    }
  } catch (e) {
    console.warn('Device enumeration error:', e);
  }
}

async function startCamera(deviceId = null) {
  const msg = $('cam-msg');
  if (msg) msg.hidden = true;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return camError('Camera blocked', 'Browsers require https:// or http://localhost to access the camera.');
  }
  try {
    if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
    let stream = null;

    // If no specific device requested, attempt to find a physical camera if available
    let chosenId = deviceId;
    if (!chosenId && navigator.mediaDevices.enumerateDevices) {
      try {
        const devs = await navigator.mediaDevices.enumerateDevices();
        const vdevs = devs.filter((d) => d.kind === 'videoinput');
        const physical = vdevs.find((d) => !isVirtualCameraDevice(d.label));
        if (physical && physical.deviceId) chosenId = physical.deviceId;
      } catch (_) {}
    }

    const videoConstraint = chosenId
      ? { deviceId: { exact: chosenId } }
      : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' };

    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    } catch (conErr) {
      console.warn('Constrained camera failed, falling back:', conErr);
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    S.stream = stream;
    const v = $('video');
    v.muted = true;
    v.playsInline = true;
    v.autoplay = true;
    v.srcObject = S.stream;

    const s = S.stream.getVideoTracks()[0];
    const trackLabel = s?.label || '';
    const isVirtualStream = isVirtualCameraDevice(trackLabel);
    S.isVirtualCamera = isVirtualStream;
    S.cameraLabel = trackLabel;

    // Update Virtual Camera / Stream Injection Banner
    const vBanner = $('virtual-cam-banner');
    const vDesc = $('virtual-cam-desc');
    if (vBanner && vDesc) {
      if (isVirtualStream) {
        vDesc.textContent = `${trackLabel} is active. Presentation attack detection (PAD) will evaluate the synthetic video stream for 2D replay artifacts.`;
        vBanner.hidden = false;
      } else {
        vBanner.hidden = true;
      }
    }

    const onReady = () => {
      const virtTag = isVirtualStream ? ' ⚠️ [Virtual Cam]' : '';
      $('cam-meta').textContent = `${v.videoWidth || 640}×${v.videoHeight || 480} · ${trackLabel || 'camera'}${virtTag}`;
      const dot = $('cam-status-dot');
      if (dot) dot.className = isVirtualStream ? 'cam-status-dot warn' : 'cam-status-dot online';
      if (msg) msg.hidden = true;
      updateVerifyButton();
    };
    v.onloadedmetadata = onReady;
    v.onloadeddata = onReady;
    v.oncanplay = onReady;
    v.onplaying = onReady;

    try {
      await v.play();
    } catch (playErr) {
      console.warn('Direct play() failed, retrying muted:', playErr);
      v.muted = true;
      await v.play().catch(() => { });
    }

    onReady();
    await loadCameraDevices();
    updateVerifyButton();
  } catch (e) {
    let title = 'Camera Access Required';
    let why = e.message;
    if (e.name === 'NotAllowedError') {
      title = 'Camera Permission Blocked';
      why = '1) Click the padlock / sliders icon in the URL bar (left of http://localhost:8000) and set Camera to "Allow".\n2) In Windows Settings > Privacy & security > Camera, ensure "Let desktop apps access your camera" is ON.\n3) Close OBS or other video apps holding hardware locks, then click "Start Camera" below.';
    } else if (e.name === 'NotFoundError') {
      title = 'No Webcam Detected';
      why = 'No video capture device found. If using an external USB webcam, please reconnect it, or use the "Upload Image" fallback below.';
    } else if (e.name === 'NotReadableError') {
      title = 'Camera In Use / Hardware Locked';
      why = 'Your physical webcam is currently held by another application (e.g. OBS Studio, Teams, Zoom, or another open browser tab). Close OBS Studio or switch video devices in the dropdown above.';
    }
    camError(title, why);
  }
}

function camError(title, text) {
  $('cam-msg-title').textContent = title;
  $('cam-msg-text').textContent = text;
  $('cam-msg').hidden = false;
  $('cam-meta').textContent = 'no camera';
  const dot = $('cam-status-dot');
  if (dot) dot.className = 'cam-status-dot offline';
  updateVerifyButton();
}

const camReady = () => {
  const v = $('video');
  return !!(S.customBurst || (S.stream && S.stream.active && (v.videoWidth > 0 || v.readyState >= 1)));
};

async function captureBurst({ n, gapMs }) {
  if (S.customBurst && S.customBurst.length > 0) {
    const frames = S.customBurst;
    S.customBurst = null;
    return { frames, captureMs: 40 };
  }
  const v = $('video');
  if (!camReady()) throw Object.assign(new Error('Camera not ready'), { camera: true });
  const scale = Math.min(1, SEND_WIDTH / (v.videoWidth || 640));
  const c = document.createElement('canvas');
  c.width = Math.round((v.videoWidth || 640) * scale);
  c.height = Math.round((v.videoHeight || 480) * scale);
  const ctx = c.getContext('2d');
  const frames = [];
  const t0 = performance.now();
  for (let i = 0; i < n; i++) {
    ctx.drawImage(v, 0, 0, c.width, c.height);
    frames.push(c.toDataURL('image/jpeg', JPEG_Q));
    $('flash').classList.add('on');
    setTimeout(() => $('flash').classList.remove('on'), 60);
    if (i < n - 1) await sleep(gapMs);
  }
  return { frames, captureMs: performance.now() - t0 };
}

// ------------------------------------------------------------------ health / status
async function heartbeat() {
  try {
    S.health = await api('/api/health', { timeout: 2500 });
    const wasDown = !S.engineUp;
    S.engineUp = true;
    S.staticDemoMode = false;
    if (wasDown && S.queue && S.queue.length > 0 && !S.offline) {
      syncQueue();
    }
  } catch {
    const isGitHubPages = window.location.hostname.endsWith('github.io') || window.location.protocol === 'file:';
    if (isGitHubPages) {
      S.staticDemoMode = true;
      S.engineUp = true;
      S.health = {
        status: 'healthy',
        detector: 'yunet (static preview mode)',
        identity_model: true,
        antispoof_onnx: true,
        liveness_trained: true,
        inference_mode: 'client_static_preview',
        t_deny: 0.30,
        t_allow: 0.70,
        id_match: 0.40,
        ram_cached_users: 4,
        recent_logins: [
          { user_id: 'vishal', name: 'Vishal Basapure', role: 'Faculty / Researcher', allowed_zones: 'campus_gate,lab_cse,server_room', last_login_ago_s: 120, hit_count: 5 },
          { user_id: 'chinmay', name: 'Chinmay R Sharma', role: 'AI Researcher', allowed_zones: 'campus_gate,lab_cse', last_login_ago_s: 300, hit_count: 3 },
          { user_id: 'abhilash', name: 'Abhilash', role: 'Security Administrator', allowed_zones: 'campus_gate,lab_cse,server_room', last_login_ago_s: 600, hit_count: 8 },
          { user_id: 'nithyananda', name: 'Nithyananda Gowda H G', role: 'Administrator', allowed_zones: 'campus_gate,lab_cse,server_room', last_login_ago_s: 40, hit_count: 12 }
        ]
      };
    } else {
      S.engineUp = false;
    }
  }
  renderStatus();
}

function setPill(id, cls, text) {
  const p = $(id);
  if (!p) return;
  p.className = 'pill ' + cls;
  const span = p.querySelector('span');
  if (span) span.textContent = text;
}

function renderStatus() {
  const h = S.health || {};
  const statusText = $('terminal-status-text');
  const liveDot = $('system-live-dot');

  if (S.engineUp === false) {
    if (statusText) statusText.textContent = 'Terminal Offline · Engine Unreachable';
    if (liveDot) liveDot.className = 'live-dot bad';
  } else if (S.offline) {
    if (statusText) statusText.textContent = 'Terminal Edge Mode · Offline Cache';
    if (liveDot) liveDot.className = 'live-dot warn';
  } else if (S.engineUp) {
    if (statusText) statusText.textContent = `Terminal Online · Kiosk 01 (${h.detector || 'YuNet'})`;
    if (liveDot) liveDot.className = 'live-dot';
  }

  // Admin health panel
  const kv = $('health-kv');
  if (kv) {
    const rows = S.engineUp ? [
      ['Detector', h.detector], ['SFace model', h.identity_model ? 'loaded' : 'MISSING'],
      ['MiniFASNet ONNX', h.antispoof_onnx ? 'loaded' : 'not loaded'],
      ['Liveness classifier', h.liveness_trained ? 'trained' : 'not trained'],
      ['Inference Pipeline', '100% Local ONNX Runtime (CPU)'],
      ['Deny / Allow thresholds', `${h.t_deny?.toFixed?.(2)} / ${h.t_allow?.toFixed?.(2)}`],
      ['Match threshold', h.id_match],
      ['Enrolled', (h.enrolled_users || []).join(', ') || 'none'],
    ] : [['Engine', 'unreachable']];
    kv.innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('');
  }

  // Revoke dropdown
  const sel = $('revoke-id');
  if (sel) {
    const users = (S.health || {}).enrolled_users || [];
    const cur = sel.value;
    sel.innerHTML = users.length ? users.map((u) => `<option>${esc(u)}</option>`).join('') : '<option value="">no users</option>';
    if (users.includes(cur)) sel.value = cur;
  }

  setMarkers();
  updateVerifyButton();
}

function updateVerifyButton() {
  const b = $('btn-verify');
  if (!b) return;
  const ok = S.engineUp && camReady() && !S.busy;
  b.disabled = !ok;
  $('verify-text').textContent = S.busy ? 'Verifying…' : S.engineUp === false ? 'Engine offline · no entry' : !camReady() ? 'Waiting for camera' : 'Verify Entry';
}

// ------------------------------------------------------------------ verify flow
function contextPayload() {
  const ctx = { zone: $('zone').value, is_offline: S.offline };
  if (S.timeOverride) ctx.time_str = S.timeOverride;
  return ctx;
}

function startWatch() {
  S.t0 = performance.now();
  const tick = () => { $('watch').textContent = fmtMs(performance.now() - S.t0); S.raf = requestAnimationFrame(tick); };
  cancelAnimationFrame(S.raf); tick();
}
function stopWatch() { cancelAnimationFrame(S.raf); const t = performance.now() - S.t0; $('watch').textContent = fmtMs(t); return t; }

function setBusy(on) {
  S.busy = on;
  $('cam').classList.toggle('busy', on);
  updateVerifyButton();
}

async function verify({ reuseSession = false } = {}) {
  if (S.busy) return;
  if (!S.engineUp) { showFailClosed('ENGINE_UNREACHABLE'); return; }
  if (!reuseSession || !S.session) S.session = 'k-' + uid().slice(0, 12);
  hideStep();
  setBusy(true);
  setHero('busy', 'CAPTURING', 'Hold still', 'Taking 6 frames…');
  startWatch();
  const ctx = contextPayload();
  let cap;
  try {
    cap = await captureBurst(BURST);
  } catch (e) {
    stopWatch(); setBusy(false);
    showResult(failClosed('CAMERA_ERROR', e.message), {});
    return;
  }
  setHero('busy', 'ANALYSING', 'Checking liveness and identity', 'On-device CPU pipeline');
  if (S.staticDemoMode) {
    await new Promise(r => setTimeout(r, 95));
    const total = stopWatch();
    const demoRes = {
      decision: 'DENY',
      reason_code: 'STATIC_PREVIEW_ONLY',
      confidence: 0.0,
      liveness_score: null,
      identity: { matched: false, user_id: null, similarity: null },
      quality: { ok: true, face_px: 280, sharpness: 480, brightness: 125, yaw: 0.0, face_count: 1 },
      timings_ms: { decode: 5.0, detect: 20.0, liveness: 0.0, identity: 0.0, total_server: 25.0 }
    };
    showResult(applyOfflineRules(demoRes, ctx.zone), { total, capture: cap.captureMs, ctx });
    toast('Static mode: connect live FastAPI backend (uvicorn app.main:app) for real neural inference');
    setBusy(false);
    return;
  }
  try {
    const r = await api('/api/verify', {
      method: 'POST', timeout: VERIFY_TIMEOUT_MS,
      body: {
        frames: cap.frames, session_id: S.session, scenario_label: $('label')?.value || (S.isVirtualCamera ? 'stream_injection_test' : null),
        claimed_id: $('claimed')?.value?.trim() || null, device_id: KIOSK_ID,
        capture_ms: Math.round(cap.captureMs), context: ctx,
      },
    });
    const total = stopWatch();
    const final = applyOfflineRules(r, ctx.zone);
    showResult(final, { total, capture: cap.captureMs, ctx });
  } catch (e) {
    stopWatch();
    const code = e.timeout ? 'ENGINE_TIMEOUT' : e.status ? 'ENGINE_ERROR' : 'ENGINE_UNREACHABLE';
    showResult(failClosed(code, e.message), { ctx });
    if (!e.status) heartbeat();
  } finally {
    setBusy(false);
    refreshStats();
  }
}

function failClosed(code, detail) {
  return { decision: 'DENY', reason_code: code, detail, identity: {}, timings_ms: {}, _local: true };
}
function showFailClosed(code) { showResult(failClosed(code), { ctx: contextPayload() }); }

function applyOfflineRules(r, zone, { fromStep = false } = {}) {
  const out = { ...r, decision: normDecision(r.decision), offline_rule: null };
  if (!S.offline) return out;
  const live = r.liveness_score, sim = r.identity?.similarity;
  const idMatch = S.health?.id_match ?? 0.40;
  const deny = (code, rule) => ({ ...out, decision: 'DENY', reason_code: code, next_step: null, offline_rule: rule });

  if (OFFLINE.restricted.includes(zone) && out.decision !== 'DENY') return deny('OFFLINE_RESTRICTED_ZONE', 'Restricted zone closed offline');
  if (out.decision === 'DENY') return { ...out, offline_rule: 'Deny kept' };

  if (fromStep) {
    if (out.decision === 'ALLOW' && !(sim != null && sim >= idMatch)) return deny('OFFLINE_ID_UNCERTAIN', 'Fallback passed but identity not certain');
    return { ...out, offline_rule: 'Local fallback accepted' };
  }
  if (out.decision === 'ALLOW') {
    if (!(live >= OFFLINE.minLive && sim >= OFFLINE.minSim)) {
      return { ...out, decision: 'STEP_UP', reason_code: 'OFFLINE_STRICT_STEPUP', next_step: 'ACTION', offline_rule: `Below offline bar (live ≥ ${OFFLINE.minLive}, match ≥ ${OFFLINE.minSim})` };
    }
    return { ...out, offline_rule: 'Passed stricter offline bar' };
  }
  if (r.context_eval || r.reason_code === 'AFTER_HOURS_POLICY_TRIGGER') return deny('OFFLINE_NEEDS_APPROVAL', 'Schedule exceptions need the central service');
  if (out.next_step === 'OTP') return deny('OFFLINE_ID_UNCERTAIN', 'OTP needs the network; identity doubt → security desk');
  if (out.next_step === 'RECAPTURE') return { ...out, offline_rule: 'Recapture allowed' };
  return { ...out, next_step: 'ACTION', offline_rule: 'Liveness doubt → local head-turn fallback' };
}

// ------------------------------------------------------------------ rendering
function setHero(cls, kicker, title, sub, code = '') {
  const h = $('hero');
  h.className = 'hero ' + cls;
  $('hero-kicker').textContent = kicker;
  $('hero-title').textContent = title;
  $('hero-sub').textContent = sub;
  $('hero-code').textContent = code;
  $('hero-icon').textContent = cls === 'allow' ? '✓' : cls === 'deny' ? '✕' : cls === 'step' ? '!' : cls === 'busy' ? '…' : '○';
  const cam = $('cam');
  cam.classList.remove('r-allow', 'r-step', 'r-deny');
  if (cls === 'allow' || cls === 'step' || cls === 'deny') cam.classList.add('r-' + cls);
}

function reasonText(r) {
  let t = REASONS[r.reason_code] || r.reason_code || '';
  if (r.reason_code === 'LOW_QUALITY' && r.reasons?.length) t = r.reasons.map((x) => QUALITY_HINTS[x] || x).join(' · ');
  if (r.reason_code === 'UNAUTHORIZED_ZONE' && r.context_eval?.reason) t = r.context_eval.reason;
  if (r.detail && r._local) t += ` (${r.detail})`;
  return t;
}

function showResult(r, meta) {
  const d = normDecision(r.decision);
  S.last = r; S.lastCtx = meta.ctx || S.lastCtx;
  const zoneName = ZONES[meta.ctx?.zone] || '';
  if (d === 'ALLOW') setHero('allow', 'ALLOW', 'Access granted', reasonText(r) + (zoneName ? ` · ${zoneName}` : ''), r.reason_code);
  else if (d === 'DENY') setHero('deny', 'DENY', r.reason_code === 'LOCKED_OUT' ? 'Kiosk locked' : 'Access denied', reasonText(r), r.reason_code);
  else setHero('step', 'STEP-UP VERIFICATION', 'Extra check needed', reasonText(r), r.reason_code);

  renderTiles(r, meta);
  if (d === 'STEP_UP' && r.next_step) showStep(r);
  record(r, d, meta);
}

function setMeter(id, value, a, b, colorFn) {
  const m = $(id);
  if (!m) return;
  const v = value == null ? 0 : Math.max(0, Math.min(1, value));
  const fill = m.querySelector('.fill');
  if (fill) {
    fill.style.width = (v * 100) + '%';
    fill.style.background = value == null ? 'var(--muted)' : colorFn(value);
  }
  const mkA = m.querySelector('.mk.a');
  const mkB = m.querySelector('.mk.b');
  if (mkA && a != null) mkA.style.left = `calc(${a * 100}% - 1px)`;
  if (mkB && b != null) mkB.style.left = `calc(${b * 100}% - 1px)`;
}

function setMarkers() {
  const h = S.health || {};
  setMeter('live-meter', S.last?.liveness_score ?? null, h.t_deny ?? 0.3, h.t_allow ?? 0.7, liveColor);
  setMeter('id-meter', S.last?.identity?.similarity ?? null, ID_UNSURE, h.id_match ?? 0.40, idColor);
}

function liveColor(p) { const h = S.health || {}; return p < (h.t_deny ?? 0.3) ? 'var(--red)' : p >= (h.t_allow ?? 0.7) ? 'var(--green)' : 'var(--amber)'; }
function idColor(s) { const h = S.health || {}; return s >= (h.id_match ?? 0.40) ? 'var(--green)' : s >= ID_UNSURE ? 'var(--amber)' : 'var(--red)'; }
function setChip(id, cls, text) { const c = $(id); if (!c) return; c.className = 'chip ' + (cls || ''); c.textContent = text; }

function renderTiles(r, meta) {
  const d = normDecision(r.decision);

  // Decision Card
  const decVal = $('dec-val');
  if (decVal) {
    decVal.textContent = d;
    decVal.style.color = d === 'ALLOW' ? 'var(--green)' : d === 'DENY' ? 'var(--red)' : 'var(--amber)';
  }
  setChip('dec-chip', d === 'ALLOW' ? 'ok' : d === 'DENY' ? 'bad' : 'warn', d);
  const decReason = $('dec-reason');
  if (decReason) decReason.textContent = reasonText(r);

  // Latency Card
  const t = r.timings_ms || {};
  const total = meta.total || t.total_server;
  const server = t.total_server;
  const capture = meta.capture;
  $('lat-total').textContent = fmtMs(total);
  const within = total != null && total < 200;
  setChip('lat-chip', total == null ? '' : within ? 'ok' : 'warn', total == null ? '—' : within ? '< 200ms CPU' : `${Math.round(total)}ms`);
  const fill = $('sla-fill');
  if (fill) {
    fill.style.width = total == null ? '0' : Math.min(100, (total / 200) * 100) + '%';
    fill.style.background = within ? 'var(--green)' : 'var(--amber)';
  }
  const rows = [
    ['Capture', capture],
    ['Server RTT', server],
    ['· detect (YuNet)', t.detect],
    ['· PAD (MiniFASNet)', t.liveness],
    ['· SFace embed', t.identity]
  ].filter(([, v]) => v != null);
  $('lat-break').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${fmtMs(v)}</dd>`).join('');

  // Liveness Card
  const p = r.liveness_score;
  $('live-val').textContent = p == null ? '—' : pct(p);
  const h = S.health || {};
  setChip('live-chip', p == null ? '' : p < (h.t_deny ?? 0.3) ? 'bad' : p >= (h.t_allow ?? 0.7) ? 'ok' : 'warn',
    p == null ? 'not scored' : p < (h.t_deny ?? 0.3) ? 'SPOOF' : p >= (h.t_allow ?? 0.7) ? 'LIVE' : 'UNCERTAIN');
  setMeter('live-meter', p, h.t_deny ?? 0.3, h.t_allow ?? 0.7, liveColor);
  const lb = $('live-breakdown');
  if (lb) {
    if (r.liveness_breakdown) {
      lb.textContent = `2.7x: ${pct(r.liveness_breakdown.score_2_7x)} · 4.0x: ${pct(r.liveness_breakdown.score_4_0x)} · Fused: ${pct(r.liveness_breakdown.fused)}`;
    } else if (p != null) {
      lb.textContent = `Fused P(Live): ${pct(p)}`;
    } else {
      lb.textContent = '2.7x: — · 4.0x: — · Fused: —';
    }
  }

  // SFace Identity Card
  const id = r.identity || {};
  $('id-user').textContent = id.user_id ? id.user_id : (id.similarity != null && id.similarity < ID_UNSURE) ? 'No Match' : '—';
  setChip('id-chip', id.similarity == null ? '' : id.matched ? 'ok' : id.similarity >= ID_UNSURE ? 'warn' : 'bad',
    id.similarity == null ? 'not checked' : id.matched ? 'MATCH' : id.similarity >= ID_UNSURE ? 'UNSURE' : 'NO MATCH');
  setMeter('id-meter', id.similarity ?? null, ID_UNSURE, h.id_match ?? 0.40, idColor);
  const ims = $('id-match-score');
  if (ims) {
    ims.textContent = id.similarity != null ? `Similarity: ${id.similarity.toFixed(3)} · Threshold: ${(h.id_match ?? 0.40).toFixed(3)}` : 'No face enrolled or matched';
  }
}

// ------------------------------------------------------------------ step-up
function hideStep() { $('step').hidden = true; $('step-err').textContent = ''; $('otp-demo').textContent = ''; }
function showStep(r) {
  const s = r.next_step;
  $('step').hidden = false;
  $('step-otp').hidden = s !== 'OTP';
  $('step-action').hidden = s !== 'ACTION';
  $('step-recapture').hidden = s !== 'RECAPTURE';
  $('step-err').textContent = '';
  if (s === 'OTP') {
    $('step-title').textContent = 'Enter the one-time code';
    $('step-text').textContent = 'A 6-digit code was sent to the registered phone. Three wrong codes deny entry.';
    $('otp').value = ''; setTimeout(() => $('otp').focus(), 50);
  } else if (s === 'ACTION') {
    $('step-title').textContent = 'Head-turn check';
    $('step-text').textContent = 'Press start, then slowly turn your head left and right for about one second.';
  } else {
    $('step-title').textContent = "Let's try that again";
    $('step-text').textContent = reasonText(r) || 'Face the camera inside the oval.';
  }
}

async function doStep(step, extra) {
  if (S.busy || !S.session) return;
  setBusy(true);
  $('step-err').textContent = '';
  startWatch();
  try {
    let frames;
    if (step === 'ACTION') {
      setHero('busy', 'HEAD-TURN CHECK', 'Turn your head slowly', 'left … and right');
      frames = (await captureBurst(ACTION_BURST)).frames;
    }
    const r = await api('/api/verify-step', {
      method: 'POST', timeout: VERIFY_TIMEOUT_MS,
      body: { session_id: S.session, step, otp: extra?.otp, frames, device_id: KIOSK_ID },
    });
    const total = stopWatch();
    const merged = { ...r, identity: r.identity || S.last?.identity, liveness_score: r.liveness_score ?? S.last?.liveness_score };
    const final = applyOfflineRules(merged, S.lastCtx?.zone, { fromStep: true });
    hideStep();
    showResult(final, { total, ctx: S.lastCtx });
  } catch (e) {
    stopWatch();
    $('step-err').textContent = e.timeout ? 'Timed out, no entry. Try again.' : `Could not verify: ${e.message}`;
    if (S.last) showStep(S.last);
  } finally {
    setBusy(false);
    refreshStats();
  }
}

// ------------------------------------------------------------------ audit + offline queue
function loadQueue() {
  try {
    const q = JSON.parse(localStorage.getItem(QUEUE_KEY) || '[]');
    const cutoff = Date.now() - OFFLINE.maxAgeH * 3600e3;
    return q.filter((e) => Date.parse(e.ts) > cutoff);
  } catch { return []; }
}
function saveQueue() { try { localStorage.setItem(QUEUE_KEY, JSON.stringify(S.queue)); } catch { } }

function record(r, d, meta) {
  const ev = {
    event_id: uid(), ts: new Date().toISOString(), kiosk_id: KIOSK_ID, zone: meta.ctx?.zone || null,
    session_id: S.session, decision: d, reason: r.reason_code, user: r.identity?.user_id || null,
    p_live: r.liveness_score != null ? Math.round(r.liveness_score * 100) / 100 : null,
    sim: r.identity?.similarity != null ? Math.round(r.identity.similarity * 100) / 100 : null,
    total_ms: meta.total != null ? Math.round(meta.total) : null, offline: S.offline,
    offline_rule: r.offline_rule || null,
    scenario_label: 'offline_sync',
  };
  S.audit.unshift(ev); S.audit = S.audit.slice(0, 40);
  if (S.offline) { S.queue.push(ev); saveQueue(); }
  renderAudit();
}

function renderAudit() {
  const ul = $('audit');
  if (!ul) return;
  ul.innerHTML = S.audit.length ? S.audit.map((e) => `
    <li>
      <span class="mono small">${esc(new Date(e.ts).toLocaleTimeString([], { hour12: false }))}</span>
      <span class="tag ${e.decision}">${e.decision === 'STEP_UP' ? 'STEP-UP' : e.decision}</span>
      <span class="muted small" title="${esc(e.reason)}">${esc(e.reason)}${e.user ? ' · ' + esc(e.user) : ''}${e.offline ? '<span class="tag off">OFFLINE</span>' : ''}</span>
      <span class="mono small">${fmtMs(e.total_ms)}</span>
    </li>`).join('') : '<li class="muted">No decisions yet.</li>';

  const q = $('queue');
  if (q) q.hidden = S.queue.length === 0;
  const qc = $('queue-count');
  if (qc) qc.textContent = S.queue.length;
  const syncBtn = $('btn-sync');
  if (syncBtn) {
    syncBtn.disabled = S.offline;
    syncBtn.textContent = S.offline ? 'Waiting for link' : 'Sync now';
  }
}

async function syncQueue() {
  if (S.offline || !S.queue.length) return;
  const payload = S.queue.map((e) => ({
    event_id: e.event_id,
    session_id: e.session_id || null,
    zone: e.zone || "campus_gate",
    decision: e.decision,
    reason: e.reason || null,
    timestamp: e.timestamp || e.ts || new Date().toISOString()
  }));
  try {
    const r = await api('/api/offline-sync', { method: 'POST', body: { events: payload } });
    const sent = new Set(payload.map((e) => e.event_id));
    S.queue = S.queue.filter((e) => !sent.has(e.event_id));
    saveQueue(); renderAudit();
    toast(`Synced ${r?.synced_count ?? payload.length} offline decisions`);
    refreshStats();
  } catch (e) {
    console.warn('Sync failed:', e);
    toast('Offline sync pending');
  }
}

function setOffline(on) {
  S.offline = on;
  document.body.classList.toggle('offline', on);
  renderStatus(); renderAudit();
  if (on) toast('Link loss simulated — offline safe mode active');
  else { toast('Link restored'); syncQueue(); }
}

// ------------------------------------------------------------------ scorecard
async function refreshStats() {
  let data;
  try { data = await api('/api/stats', { timeout: 4000 }); } catch { return; }
  const rows = (data.rows || []);
  const body = $('stats-body');
  if (!body) return;
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="9" class="muted">No attempts yet. Use attack presets to test.</td></tr>';
    const s = $('summary'); if (s) s.innerHTML = '';
    return;
  }
  const NAMES = { genuine: 'Genuine', print: 'Printed photo', screen_photo: 'Screen photo', video_replay: 'Video replay', mask: 'Mask', unlabeled: 'Unlabelled', offline_sync: 'Offline decisions (synced)' };
  const scored = (r) => r.scenario !== 'unlabeled' && r.scenario !== 'offline_sync';
  body.innerHTML = rows.map((r) => {
    const stepUp = r.n - r.allow - r.deny;
    let status = '<span class="chip">n/a</span>';
    let metric = r.key_metric;
    if (r.scenario === 'offline_sync') { status = '<span class="chip warn">synced</span>'; metric = 'decided on kiosk while offline'; }
    else if (r.scenario !== 'unlabeled') {
      if (r.kind === 'attack') status = r.allow === 0 ? '<span class="chip ok">blocked</span>' : '<span class="chip bad">leaks</span>';
      else status = r.deny_rate <= 0.05 ? '<span class="chip ok">usable</span>' : '<span class="chip warn">high rejection</span>';
    }
    return `<tr>
      <td>${esc(NAMES[r.scenario] || r.scenario)}</td><td class="num">${r.n}</td>
      <td class="num">${r.allow}</td><td class="num">${stepUp}</td><td class="num">${r.deny}</td>
      <td>${esc(metric)}</td><td class="num">${fmtMs(r.median_ms)}</td><td class="num">${fmtMs(r.p95_ms)}</td><td>${status}</td></tr>`;
  }).join('');

  const att = rows.filter((r) => r.kind === 'attack' && scored(r));
  const gen = rows.find((r) => r.scenario === 'genuine');
  const attN = att.reduce((a, r) => a + r.n, 0), attAllow = att.reduce((a, r) => a + r.allow, 0);
  const worstP95 = Math.max(...rows.map((r) => r.p95_ms || 0));
  const total = rows.reduce((a, r) => a + r.n, 0);
  const attackStat = attN ? (attAllow === 0 ? `0/${attN} (≤ ${Math.min(100, (300 / attN)).toFixed(1)}%)` : `${attAllow}/${attN}`) : '—';
  const s = $('summary');
  if (s) s.innerHTML = `
    <div><b>${total}</b><span>total attempts</span></div>
    <div><b>${attackStat}</b><span>attacks accepted (95% bound)</span></div>
    <div><b>${gen ? pct(gen.deny_rate) : '—'}</b><span>genuine wrongly denied</span></div>
    <div><b>${fmtMs(worstP95)}</b><span>worst p95 server time</span></div>`;
}

// ------------------------------------------------------------------ admin & registration management
let currentLogFilter = null;

function openAdminLogin() {
  const err = $('admin-login-err');
  if (err) err.textContent = '';
  const input = $('admin-passcode-input');
  if (input) input.value = '';
  $('admin-login-dialog')?.showModal();
  input?.focus();
}

function closeAdminLogin() {
  $('admin-login-dialog')?.close();
}

async function submitAdminLogin(tokenOverride = null) {
  const token = tokenOverride || $('admin-passcode-input')?.value.trim();
  const err = $('admin-login-err');
  if (!token) {
    if (err) err.textContent = 'Please enter an administrator passcode.';
    return;
  }
  try {
    const res = await api('/api/admin/login', {
      method: 'POST',
      body: { token }
    });
    if (res && res.ok) {
      closeAdminLogin();
      showAdminPortal();
      toast('Signed in as Security Administrator');
    }
  } catch (e) {
    if (err) err.textContent = 'Authentication failed: ' + e.message;
  }
}

function showAdminPortal() {
  $('kiosk-view').hidden = true;
  $('admin-view').hidden = false;

  // Route camera to admin preview
  const av = $('admin-video');
  if (av && S.stream) {
    av.srcObject = S.stream;
    av.play().catch(() => {});
  }

  loadAdminStats();
  loadAdminUsers();
  loadAdminLogs();
}

function exitAdminPortal() {
  $('admin-view').hidden = true;
  $('kiosk-view').hidden = false;

  const kv = $('video');
  if (kv && S.stream) {
    kv.srcObject = S.stream;
    kv.play().catch(() => {});
  }
  heartbeat();
}

function switchAdminTab(targetTabId) {
  document.querySelectorAll('.admin-tab-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === targetTabId);
  });
  document.querySelectorAll('.admin-tab-pane').forEach((p) => {
    p.hidden = p.id !== targetTabId;
  });
  if (targetTabId === 'tab-logs') {
    loadAdminLogs(currentLogFilter);
  } else if (targetTabId === 'tab-enroll') {
    loadAdminUsers();
  } else if (targetTabId === 'tab-models') {
    loadModelComparison();
  }
}

async function loadModelComparison() {
  try {
    const data = await api('/api/admin/model-comparison');
    if (!data) return;

    if ($('mc-model-file')) $('mc-model-file').textContent = data.active_model_file || 'spoofgate_unified.onnx';
    if ($('mc-policy-user')) {
      const ep = data.exclusive_policy;
      $('mc-policy-user').textContent = ep ? `${ep.enforced_name} (${ep.enforced_user})` : 'Elon Musk Only';
    }

    // 1. Metrics comparison table
    const mBody = $('mc-metrics-body');
    if (mBody && data.metrics_comparison) {
      mBody.innerHTML = data.metrics_comparison.map(m => `
        <tr>
          <td><b>${escapeHtml(m.metric)}</b></td>
          <td style="color:var(--text-muted, #888);">${escapeHtml(m.legacy)}</td>
          <td style="color:var(--accent, #00d26a); font-weight:600;">${escapeHtml(m.unified)}</td>
          <td><span class="badge" style="background:#00d26a15; color:#00d26a; font-weight:bold; padding:2px 8px; border-radius:10px;">${escapeHtml(m.gain)}</span></td>
        </tr>
      `).join('');
    }

    // 2. Training flaws & fixes table
    const fBody = $('mc-fixes-body');
    if (fBody && data.training_flaws_and_fixes) {
      fBody.innerHTML = data.training_flaws_and_fixes.map(f => `
        <tr>
          <td><b style="color:#ff6b6b;">${escapeHtml(f.issue)}</b></td>
          <td class="small" style="color:var(--text-muted, #888);">${escapeHtml(f.cause)}</td>
          <td class="small" style="color:#00d26a;"><b>${escapeHtml(f.solution)}</b></td>
        </tr>
      `).join('');
    }

    // 3. 20 Unseen benchmark table
    const uBody = $('mc-unseen-body');
    if (uBody && data.unseen_20_benchmark) {
      uBody.innerHTML = data.unseen_20_benchmark.map((row, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td><b>${escapeHtml(row.name)}</b> <span class="muted small">(${escapeHtml(row.id)})</span></td>
          <td><span class="badge" style="background:#00d26a15; color:#00d26a; padding:2px 6px; border-radius:8px;">${escapeHtml(row.faces)}</span></td>
          <td><b>${Number(row.sim).toFixed(3)}</b></td>
          <td>${Number(row.corr).toFixed(3)}</td>
          <td><span class="badge" style="background:#00d26a20; color:#00d26a; font-weight:600; padding:2px 8px; border-radius:10px;">✅ ${escapeHtml(row.status)}</span></td>
        </tr>
      `).join('');
    }
  } catch (err) {
    console.error('Failed to load model comparison:', err);
  }
}

async function loadAdminStats() {
  try {
    const stats = await api('/api/admin/stats');
    if (!stats) return;
    if ($('admin-stat-users')) $('admin-stat-users').textContent = stats.total_users ?? 0;
    if ($('admin-stat-events')) $('admin-stat-events').textContent = stats.total_events ?? 0;
    if ($('admin-stat-allow')) $('admin-stat-allow').textContent = stats.allow_count ?? 0;
    if ($('admin-stat-spoof')) $('admin-stat-spoof').textContent = stats.spoof_count ?? 0;
    if ($('admin-stat-dbsize')) $('admin-stat-dbsize').textContent = (stats.database_size_kb || 0) + ' KB';
    if ($('admin-stat-dbname')) $('admin-stat-dbname').textContent = stats.database_file || 'spoofgate.db';

    // Update header database status pill
    const pdb = $('pill-db');
    if (pdb) {
      pdb.querySelector('span').textContent = `SQLite (${stats.total_users ?? 0} users)`;
    }
  } catch (e) {
    console.warn('Failed to fetch admin stats:', e);
  }
}

async function loadAdminUsers() {
  const tbody = $('admin-users-table-body');
  if (!tbody) return;
  tbody.innerHTML = '<tr><td colspan="6" class="muted">Loading users from SQLite database…</td></tr>';
  try {
    const res = await api('/api/admin/users');
    const users = (res && res.users) || [];
    S.enrolledUsers = users;
    if (!users.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted">No enrolled subjects in database. Use the form to register new users.</td></tr>';
      return;
    }
    tbody.innerHTML = users.map((u) => {
      const dt = u.enrolled_at ? u.enrolled_at.replace('T', ' ').replace('Z', '') : '—';
      const zones = (u.allowed_zones || '').split(',').map((z) => ZONES[z.trim()] || z.trim()).join(', ');
      return `
        <tr>
          <td><strong class="mono">${esc(u.user_id)}</strong></td>
          <td>${esc(u.name || u.user_id)}</td>
          <td><span class="badge-role">${esc(u.role || 'Employee')}</span><div class="small muted" style="font-size:10px;margin-top:2px;">${esc(zones)}</div></td>
          <td class="small muted">${esc(dt)}</td>
          <td><span class="status-pill-active" style="color:var(--green)">● Active</span></td>
          <td>
            <div class="table-actions">
              <button class="btn secondary small edit-btn" type="button" title="Edit Subject Details & Access" onclick="adminOpenEditUser('${esc(u.user_id)}')">✏️ Edit</button>
              <button class="btn danger small" type="button" title="Revoke Access" onclick="adminRevokeUser('${esc(u.user_id)}')">Revoke</button>
            </div>
          </td>
        </tr>
      `;
    }).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="6" class="err">Error loading users: ${esc(e.message)}</td></tr>`;
  }
}

window.adminOpenEditUser = function(userId) {
  if (!userId) return;
  const user = (S.enrolledUsers || []).find((u) => u.user_id === userId);
  if (!user) return;
  const dialog = $('admin-edit-dialog');
  if (!dialog) return;

  $('edit-user-id').value = user.user_id;
  $('edit-user-name').value = user.name || user.user_id;
  
  const roleSelect = $('edit-user-role');
  if (roleSelect) {
    const roles = [...roleSelect.options].map((o) => o.value);
    if (!roles.includes(user.role)) {
      const opt = document.createElement('option');
      opt.value = user.role;
      opt.textContent = user.role;
      roleSelect.appendChild(opt);
    }
    roleSelect.value = user.role;
  }

  const zones = (user.allowed_zones || '').toLowerCase();
  if ($('edit-zone-campus')) $('edit-zone-campus').checked = zones.includes('campus_gate');
  if ($('edit-zone-cse')) $('edit-zone-cse').checked = zones.includes('lab_cse');
  if ($('edit-zone-server')) $('edit-zone-server').checked = zones.includes('server_room');

  const err = $('edit-user-err');
  if (err) err.textContent = '';

  dialog.showModal();
};

function adminCloseEditDialog() {
  $('admin-edit-dialog')?.close();
}

async function adminSaveEditUser() {
  const userId = $('edit-user-id')?.value.trim();
  const name = $('edit-user-name')?.value.trim();
  const role = $('edit-user-role')?.value || 'Employee';
  const err = $('edit-user-err');
  const btn = $('btn-save-edit-user');

  if (!userId || !name) {
    if (err) err.textContent = 'Full Name cannot be empty.';
    return;
  }

  const zones = [];
  if ($('edit-zone-campus')?.checked) zones.push('campus_gate');
  if ($('edit-zone-cse')?.checked) zones.push('lab_cse');
  if ($('edit-zone-server')?.checked) zones.push('server_room');
  const allowedZones = zones.join(',') || 'campus_gate';

  if (btn) btn.disabled = true;
  if (err) err.textContent = '';

  try {
    const res = await api('/api/admin/users/' + encodeURIComponent(userId), {
      method: 'PUT',
      body: {
        name: name,
        role: role,
        allowed_zones: allowedZones
      }
    });

    toast(`Updated "${name}" access & permissions`);
    adminCloseEditDialog();
    loadAdminUsers();
    heartbeat();
  } catch (e) {
    if (err) err.textContent = 'Update failed: ' + e.message;
  } finally {
    if (btn) btn.disabled = false;
  }
}

window.adminRevokeUser = async function(userId) {
  if (!userId) return;
  if (!confirm(`Revoke cancelable template and database record for "${userId}"?\nThey will immediately be denied access.`)) return;
  try {
    await api('/api/admin/users/' + encodeURIComponent(userId), { method: 'DELETE' });
    toast(`Revoked "${userId}" from SQLite`);
    loadAdminUsers();
    loadAdminStats();
    heartbeat();
  } catch (e) {
    toast(`Revoke error: ${e.message}`);
  }
};

async function adminRegisterSubject() {
  const userId = $('admin-reg-id')?.value.trim().toLowerCase();
  const name = $('admin-reg-name')?.value.trim();
  const role = $('admin-reg-role')?.value || 'Employee';
  const msg = $('admin-reg-msg');
  const progBox = $('admin-enroll-progress');
  const progBar = $('admin-enroll-bar');
  const progLabel = $('admin-enroll-label');

  if (!/^[a-z0-9-]{2,32}$/.test(userId)) {
    if (msg) {
      msg.className = 'small err';
      msg.textContent = 'User ID must be 2–32 characters: lowercase letters, numbers, or hyphens.';
    }
    return;
  }

  const zones = [];
  if ($('zone-campus')?.checked) zones.push('campus_gate');
  if ($('zone-cse')?.checked) zones.push('lab_cse');
  if ($('zone-server')?.checked) zones.push('server_room');
  const allowedZones = zones.join(',') || 'campus_gate';

  if (!camReady()) {
    if (msg) {
      msg.className = 'small err';
      msg.textContent = 'Camera is not active. Enable camera access first.';
    }
    return;
  }

  const btn = $('btn-admin-enroll-action');
  if (btn) btn.disabled = true;
  if (progBox) progBox.hidden = false;

  const setProg = (pctVal, text) => {
    if (progBar) progBar.style.setProperty('--progress', pctVal + '%');
    if (progLabel) progLabel.textContent = text;
  };

  try {
    setProg(20, 'Position face inside the oval...');
    await sleep(250);

    setProg(40, 'Capturing 8 live biometric frames...');
    const { frames } = await captureBurst(ENROLL_BURST);

    setProg(75, 'Computing SFace embeddings & cancelable Q_k key...');
    await sleep(150);

    setProg(90, 'Writing ACID transaction to SQLite (users table)...');
    const res = await api('/api/admin/users', {
      method: 'POST',
      body: {
        user_id: userId,
        name: name || userId.capitalize(),
        role: role,
        allowed_zones: allowedZones,
        frames: frames
      }
    });

    setProg(100, 'Registration Complete!');
    if (msg) {
      msg.className = 'small';
      msg.style.color = 'var(--green)';
      msg.textContent = `✓ Successfully enrolled "${userId}" (${res.frames_used || 8} live frames stored in SQLite)!`;
    }
    toast(`Registered "${userId}" successfully!`);

    // Reset form fields
    if ($('admin-reg-id')) $('admin-reg-id').value = '';
    if ($('admin-reg-name')) $('admin-reg-name').value = '';

    loadAdminUsers();
    loadAdminStats();
    heartbeat();
  } catch (e) {
    if (msg) {
      msg.className = 'small err';
      msg.textContent = 'Registration failed: ' + e.message;
    }
    toast(`Enrollment rejected: ${e.message}`);
  } finally {
    if (btn) btn.disabled = false;
    setTimeout(() => {
      if (progBox) progBox.hidden = true;
    }, 1200);
  }
}

async function adminUploadAndRegister(file) {
  if (!file) return;
  const userId = $('admin-reg-id')?.value.trim().toLowerCase();
  const name = $('admin-reg-name')?.value.trim();
  const role = $('admin-reg-role')?.value || 'Employee';
  const msg = $('admin-reg-msg');
  const progBox = $('admin-enroll-progress');
  const progBar = $('admin-enroll-bar');
  const progLabel = $('admin-enroll-label');

  if (!/^[a-z0-9-]{2,32}$/.test(userId)) {
    if (msg) {
      msg.className = 'small err';
      msg.textContent = 'Please enter a valid Badge / User ID (2–32 alphanumeric chars) before uploading.';
    }
    $('admin-reg-id')?.focus();
    return;
  }

  const zones = [];
  if ($('zone-campus')?.checked) zones.push('campus_gate');
  if ($('zone-cse')?.checked) zones.push('lab_cse');
  if ($('zone-server')?.checked) zones.push('server_room');
  const allowedZones = zones.join(',') || 'campus_gate';

  if (progBox) progBox.hidden = false;
  const setProg = (pctVal, text) => {
    if (progBar) progBar.style.setProperty('--progress', pctVal + '%');
    if (progLabel) progLabel.textContent = text;
  };

  try {
    setProg(25, 'Reading uploaded photo...');
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });

    setProg(50, 'Analyzing image quality and extracting feature frames...');
    const frames = Array(6).fill(dataUrl);

    setProg(80, 'Computing cancelable Q_k biometric template...');
    const res = await api('/api/admin/users', {
      method: 'POST',
      body: {
        user_id: userId,
        name: name || userId.capitalize(),
        role: role,
        allowed_zones: allowedZones,
        frames: frames
      }
    });

    setProg(100, 'Registration Complete!');
    if (msg) {
      msg.className = 'small';
      msg.style.color = 'var(--green)';
      msg.textContent = `✓ Successfully enrolled "${userId}" from uploaded photo (${res.frames_used || 1} template saved in SQLite)!`;
    }
    toast(`Registered "${userId}" via upload!`);

    if ($('admin-reg-id')) $('admin-reg-id').value = '';
    if ($('admin-reg-name')) $('admin-reg-name').value = '';

    loadAdminUsers();
    loadAdminStats();
    heartbeat();
  } catch (e) {
    if (msg) {
      msg.className = 'small err';
      msg.textContent = 'Upload registration failed: ' + e.message;
    }
    toast(`Registration failed: ${e.message}`);
  } finally {
    const fileInput = $('admin-file-input');
    if (fileInput) fileInput.value = '';
    setTimeout(() => {
      if (progBox) progBox.hidden = true;
    }, 1200);
  }
}

async function loadAdminLogs(decisionFilter = null) {
  const tbody = $('admin-logs-table-body');
  if (!tbody) return;
  tbody.innerHTML = '<tr><td colspan="9" class="muted">Loading audit records from SQLite…</td></tr>';
  currentLogFilter = decisionFilter;

  // Update filter button active states
  $('btn-filter-all')?.classList.toggle('active', !decisionFilter);
  $('btn-filter-allow')?.classList.toggle('active', decisionFilter === 'ALLOW');
  $('btn-filter-deny')?.classList.toggle('active', decisionFilter === 'DENY');

  try {
    let url = '/api/admin/logs?limit=60';
    if (decisionFilter) url += '&decision=' + encodeURIComponent(decisionFilter);
    const res = await api(url);
    const logs = (res && res.logs) || [];
    if (!logs.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="muted">No audit events match current filter.</td></tr>';
      return;
    }

    tbody.innerHTML = logs.map((l) => {
      const dec = l.decision || 'UNKNOWN';
      const decClass = dec === 'ALLOW' ? 'green-chip' : dec === 'DENY' ? 'red-chip' : 'amber-chip';
      const timeStr = l.ts_iso ? l.ts_iso.split('T')[1]?.replace('Z', '') || l.ts_iso : new Date((l.timestamp || 0) * 1000).toLocaleTimeString();
      const pLive = l.p_live != null ? Math.round(l.p_live * 100) + '%' : '—';
      const sim = l.similarity != null && l.similarity > 0 ? l.similarity.toFixed(3) : '—';
      const lat = l.total_ms ? Math.round(l.total_ms) + ' ms' : '—';

      return `
        <tr>
          <td class="small muted">${esc(timeStr)}</td>
          <td class="mono small">${esc(l.event_id?.slice(0, 10))}</td>
          <td><strong>${esc(l.user_id || 'anonymous')}</strong></td>
          <td class="small">${esc(l.zone || 'campus_gate')}</td>
          <td><span class="chip ${decClass}">${esc(dec)}</span></td>
          <td class="small">${esc(l.reason_code || '—')}</td>
          <td class="mono">${esc(pLive)}</td>
          <td class="mono small">${esc(sim)}</td>
          <td class="small muted">${esc(lat)}</td>
        </tr>
      `;
    }).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="9" class="err">Error loading SQLite logs: ${esc(e.message)}</td></tr>`;
  }
}

async function exportAdminLogsJson() {
  try {
    const res = await api('/api/admin/logs?limit=200');
    const logs = (res && res.logs) || [];
    const blob = new Blob([JSON.stringify(logs, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `spoofgate-audit-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast('Exported SQLite audit logs to JSON');
  } catch (e) {
    toast('Export failed: ' + e.message);
  }
}

// ------------------------------------------------------------------ admin
async function revoke() {
  const id = $('revoke-id')?.value;
  const msg = $('revoke-msg');
  if (!id) return;
  if (!confirm(`Revoke the template for "${id}"? They must enroll again to get access.`)) return;
  try {
    await api('/api/users/' + encodeURIComponent(id), { method: 'DELETE' });
    if (msg) { msg.className = 'small'; msg.style.color = 'var(--green)'; msg.textContent = `Template for "${id}" deleted.`; }
    heartbeat();
  } catch (e) {
    if (msg) { msg.className = 'small err'; msg.textContent = 'Revoke failed: ' + e.message; }
  }
}

// ------------------------------------------------------------------ sample burst generator (fallback)
function generateSampleBurst(type) {
  const c = document.createElement('canvas');
  c.width = 480; c.height = 480;
  const ctx = c.getContext('2d');
  const frames = [];

  for (let f = 0; f < 6; f++) {
    ctx.fillStyle = type === 'screen' ? '#111827' : '#f1f5f9';
    ctx.fillRect(0, 0, 480, 480);

    const shiftX = type === 'genuine' ? (f - 2.5) * 1.5 : 0;
    const cx = 240 + shiftX, cy = 240;

    const grad = ctx.createRadialGradient(cx, cy - 20, 30, cx, cy, 150);
    if (type === 'genuine') {
      grad.addColorStop(0, '#fbd38d');
      grad.addColorStop(0.7, '#e2a970');
      grad.addColorStop(1, '#c07d4a');
    } else if (type === 'screen') {
      grad.addColorStop(0, '#90cdf4');
      grad.addColorStop(0.6, '#63b3ed');
      grad.addColorStop(1, '#3182ce');
    } else {
      grad.addColorStop(0, '#e2e8f0');
      grad.addColorStop(0.8, '#cbd5e1');
      grad.addColorStop(1, '#94a3b8');
    }

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(cx, cy, 110, 145, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#2d3748';
    ctx.beginPath();
    ctx.ellipse(cx - 42, cy - 30, 14, 9, 0, 0, Math.PI * 2);
    ctx.ellipse(cx + 42, cy - 30, 14, 9, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#4a5568';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx, cy - 10);
    ctx.lineTo(cx - 5, cy + 20);
    ctx.lineTo(cx + 8, cy + 20);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy + 50, 24, 0.1 * Math.PI, 0.9 * Math.PI);
    ctx.stroke();

    if (type === 'screen') {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.lineWidth = 1;
      for (let y = 0; y < 480; y += 4) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(480, y); ctx.stroke();
      }
      ctx.strokeStyle = '#000';
      ctx.lineWidth = 20;
      ctx.strokeRect(0, 0, 480, 480);
    } else if (type === 'print') {
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 24;
      ctx.strokeRect(0, 0, 480, 480);
      ctx.fillStyle = 'rgba(255,255,255,0.18)';
      ctx.beginPath();
      ctx.moveTo(0, 0); ctx.lineTo(180, 0); ctx.lineTo(0, 180); ctx.closePath();
      ctx.fill();
    }

    frames.push(c.toDataURL('image/jpeg', 0.85));
  }
  return frames;
}

// ------------------------------------------------------------------ init
function init() {
  // Verify + Step-up
  $('btn-verify').addEventListener('click', () => verify());
  $('btn-recapture')?.addEventListener('click', () => verify({ reuseSession: true }));
  $('btn-action')?.addEventListener('click', () => doStep('ACTION'));
  $('btn-otp')?.addEventListener('click', () => {
    const otp = $('otp').value.trim();
    if (!/^\d{6}$/.test(otp)) { $('step-err').textContent = 'Enter the 6-digit code.'; return; }
    doStep('OTP', { otp });
  });
  $('otp')?.addEventListener('keydown', (e) => { if (e.key === 'Enter') $('btn-otp')?.click(); });
  $('btn-otp-demo')?.addEventListener('click', async () => {
    try { const r = await api('/api/otp/' + encodeURIComponent(S.session)); $('otp-demo').textContent = r.otp ? `SMS: ${r.otp}` : 'no code issued'; }
    catch (e) { $('otp-demo').textContent = 'unavailable: ' + e.message; }
  });

  // Camera
  $('cam-retry')?.addEventListener('click', () => startCamera());
  $('cam-device-select')?.addEventListener('change', (e) => startCamera(e.target.value));
  $('btn-start-camera-prompt')?.addEventListener('click', () => startCamera());

  // Admin Authentication & Console Navigation
  $('btn-open-admin')?.addEventListener('click', openAdminLogin);
  $('btn-close-admin-login')?.addEventListener('click', closeAdminLogin);
  $('btn-close-admin-login-btn')?.addEventListener('click', closeAdminLogin);
  $('btn-admin-submit-login')?.addEventListener('click', () => submitAdminLogin());
  $('admin-passcode-input')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') submitAdminLogin();
  });
  $('btn-exit-admin')?.addEventListener('click', exitAdminPortal);

  // Admin Tab Switching
  document.querySelectorAll('.admin-tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchAdminTab(btn.dataset.tab));
  });

  // Admin Subject Registration & Directory
  $('btn-admin-enroll-action')?.addEventListener('click', adminRegisterSubject);
  $('btn-refresh-users')?.addEventListener('click', loadAdminUsers);

  // Admin Upload & Register link
  const adminFileInput = $('admin-file-input');
  $('btn-admin-upload-register')?.addEventListener('click', () => {
    const userId = $('admin-reg-id')?.value.trim();
    if (!userId) {
      const msg = $('admin-reg-msg');
      if (msg) {
        msg.className = 'small err';
        msg.textContent = 'Please enter a Badge / User ID above first, then select a photo.';
      }
      $('admin-reg-id')?.focus();
      return;
    }
    adminFileInput?.click();
  });

  adminFileInput?.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) adminUploadAndRegister(file);
  });

  // Admin Edit User & Access Dialog
  $('btn-close-edit-dialog')?.addEventListener('click', adminCloseEditDialog);
  $('btn-cancel-edit-dialog')?.addEventListener('click', adminCloseEditDialog);
  $('btn-save-edit-user')?.addEventListener('click', adminSaveEditUser);

  // SQLite Database Audit Trail
  $('btn-refresh-logs')?.addEventListener('click', () => loadAdminLogs(currentLogFilter));
  $('btn-filter-all')?.addEventListener('click', () => loadAdminLogs(null));
  $('btn-filter-allow')?.addEventListener('click', () => loadAdminLogs('ALLOW'));
  $('btn-filter-deny')?.addEventListener('click', () => loadAdminLogs('DENY'));
  $('btn-export-logs')?.addEventListener('click', exportAdminLogsJson);

  // File upload fallback
  const fileInput = $('file-input');
  $('btn-file-upload')?.addEventListener('click', () => fileInput?.click());
  $('btn-file-trigger-fallback')?.addEventListener('click', () => fileInput?.click());
  fileInput?.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement('canvas');
        c.width = img.width; c.height = img.height;
        const ctx = c.getContext('2d');
        ctx.drawImage(img, 0, 0);
        const dataUrl = c.toDataURL('image/jpeg', 0.9);
        S.customBurst = Array(6).fill(dataUrl);
        toast('Loaded custom image for verification');
        updateVerifyButton();
        verify();
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });

  // Quick attack presets
  async function injectSample(kind, label, desc) {
    if ($('label')) $('label').value = label;
    toast(`Injecting ${desc}...`);
    try {
      const res = await api('/api/sample/' + kind);
      if (res && res.frames && res.frames.length) {
        S.customBurst = res.frames;
        updateVerifyButton();
        verify();
        return;
      }
    } catch (e) {
      console.warn('Real sample API failed, falling back to synthetic burst:', e);
    }
    S.customBurst = generateSampleBurst(kind);
    updateVerifyButton();
    verify();
  }

  $('btn-sample-genuine')?.addEventListener('click', () => injectSample('genuine', 'genuine', 'Live Genuine Person'));
  $('btn-sample-screen')?.addEventListener('click', () => injectSample('screen', 'screen_photo', 'Screen Replay Attack'));
  $('btn-sample-print')?.addEventListener('click', () => injectSample('print', 'print', 'Printed Photo Attack'));

  // Offline toggle
  $('offline-toggle')?.addEventListener('change', (e) => setOffline(e.target.checked));

  // Automatic Internet Connection / Reconnect Sync
  window.addEventListener('online', () => {
    toast('Network link restored — synchronizing offline decisions…');
    if ($('offline-toggle')) $('offline-toggle').checked = false;
    setOffline(false);
    heartbeat().then(() => syncQueue());
  });

  window.addEventListener('offline', () => {
    toast('Network link lost — switched to offline zero-trust safe mode');
    if ($('offline-toggle')) $('offline-toggle').checked = true;
    setOffline(true);
  });

  // Admin controls
  $('btn-sync')?.addEventListener('click', syncQueue);
  $('btn-stats')?.addEventListener('click', refreshStats);
  $('btn-refresh-comparison')?.addEventListener('click', loadModelComparison);
  $('btn-revoke')?.addEventListener('click', revoke);

  // Zone change
  $('zone')?.addEventListener('change', () => {
    hideStep();
    setHero('idle', 'READY', 'Step into the frame', `Zone: ${ZONES[$('zone').value]}`);
  });

  // Spacebar shortcut
  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (e.code === 'Space' && !['input', 'select', 'textarea', 'button'].includes(tag)) {
      const dialog = document.querySelector('dialog[open]');
      if (!dialog) { e.preventDefault(); verify(); }
    }
  });

  renderAudit();
  startCamera();
  heartbeat();
  setInterval(heartbeat, HEALTH_EVERY_MS);
  refreshStats();
}

document.addEventListener('DOMContentLoaded', init);
