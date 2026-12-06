/**
 * Sign Your Name — ASL Fingerspelling Game
 * Second-generation game controller.
 *
 * Architecture:
 *   Camera Manager  →  MediaPipe HandLandmarker  →  Feature Extraction
 *   →  ASL Classifier  →  Recognition Result  →  Game Controller  →  UI Renderer
 *
 * The typed name is authoritative. The ML classifier only validates whether
 * the current gesture matches the current target letter; it never changes the name.
 *
 * Mirror convention: <video> is CSS-mirrored (scaleX(-1)) for user comfort.
 * MediaPipe always receives the raw, unmirrored video frame. Never flip before
 * passing to detectForVideo().
 */

// ── CDN URLS ──────────────────────────────────────────────────────────────────
const MEDIAPIPE_BUNDLE =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MEDIAPIPE_WASM =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const HAND_MODEL_URL   = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

// ── CENTRALIZED CONSTANTS ─────────────────────────────────────────────────────
const TARGET_CONFIDENCE_THRESHOLD = 0.75;
const STABILIZATION_COUNT         = 1;       // qualifying frames needed — 1 = immediate accept
const TARGET_FALLBACK_MS          = 10000;   // 10 s per letter, then it's skipped (and the player is told)
const REPEATED_LETTER_RESET_MS    = 300;     // ms of no-hand OR different prediction to reset
const POST_ACCEPT_COOLDOWN_MS     = 500;     // ms after accepting a letter before next can register
const MAX_NAME_LENGTH             = 10;

// Feedback messages (success / wrong letter / hints)
const WRONG_CONFIDENCE            = 0.75;    // only call a wrong letter when the model is fairly sure
const WRONG_HOLD_MS               = 700;     // the same wrong letter must be held this long
const ALMOST_HOLD_MS              = 900;     // right letter, low confidence, held this long → "almost"
const NO_HAND_HINT_MS             = 4000;    // no hand for this long → "show your hand"
const FEEDBACK_COOLDOWN_MS        = 1800;    // min gap between non-success messages
const FEEDBACK_SHOW_MS            = 1800;    // how long a message stays up

// Asset base URL — resolved relative to the page, so it works on GitHub Pages
// sub-paths (e.g. /sign-your-name/) as well as at a domain root.
const ASSET_BASE = new URL('./', document.baseURI).href;
const GUIDE_BASE = `${ASSET_BASE}guides/`;

// Centralized guide mapping (all lowercase keys → file at GUIDE_BASE)
const GUIDE_MAP = {};
'abcdefghijklmnopqrstuvwxyz'.split('').forEach(l => {
  GUIDE_MAP[l.toUpperCase()] = `${GUIDE_BASE}asl-${l}.png`;
});

// ── DOM REFERENCES ────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

const screens = {
  landing:    $('screen-landing'),
  language:   $('screen-language'),
  nameentry:  $('screen-nameentry'),
  gameplay:   $('screen-gameplay'),
};

// Landing
const btnStartGame  = $('btn-start-game');
const btnHowToPlay  = $('btn-how-to-play');

// How to Play modal
const modalHtp   = $('modal-htp');
const btnHtpDone = $('btn-htp-done');

// Language
const btnLangAsl  = $('lang-asl');
const btnLangInfo = $('btn-lang-info');
const modalLangs  = $('modal-langs');
const btnLangsDone = $('btn-langs-done');

// Name entry
const nameDisplay   = $('name-display');
const nameText      = $('name-text');
const nameCursor    = $('name-cursor');
const nameInput     = $('name-input');
const nameSticker   = $('name-sticker');
const nameSubmitBtn = $('name-submit-btn');

// Gameplay
const gpLayout         = $('gp-layout');
const gpVideo          = $('gp-video');
const camPlaceholder   = $('cam-placeholder');
const camPlaceholderTx = $('cam-placeholder-text');
const camTryAgainBtn   = $('cam-try-again');
const camSwitchBtn     = $('cam-switch-btn');
const gpLetters        = $('gp-letters');
const gpStickerSub     = $('gp-sticker-subtitle');
const gpStickerBody    = $('gp-sticker-body');
const gpFeedback       = $('gp-feedback');
const gpGuideImgA      = $('gp-guide-img-a');
const gpGuideImgB      = $('gp-guide-img-b');
const gpGuideFallback  = $('gp-guide-fallback');
const gpGuideWrap      = $('gp-guide-wrap');
const tutorialPopup    = $('tutorial-popup');
const tpNum            = $('tp-num');
const tpText           = $('tp-text');
const tpPrivacy        = $('tp-privacy');
const tpActions        = $('tp-actions');
const gpCompletionFooter = $('gp-completion-footer');
const completionMsg    = $('completion-msg');
const completionFact   = $('completion-fact');
const btnRetry         = $('btn-retry');
const btnTryNewName    = $('btn-try-new-name');

// ── GAME STATE ────────────────────────────────────────────────────────────────
const G = {
  // Screen
  screen: 'landing',  // 'landing' | 'language' | 'nameentry' | 'gameplay'

  // Game
  language: 'asl',
  name: '',
  letters: [],         // e.g. ['K','A','Y','L','E','E']
  targetIndex: 0,
  completed: false,
  skipped: new Set(),   // indexes of letters skipped after the time limit

  // Feedback tracking
  wrongLabel: null,      // wrong letter currently being held
  wrongSince: null,
  almostSince: null,     // right letter but below the confidence threshold
  noHandSince: null,     // no hand while a letter is active
  noHandHinted: false,   // only nudge once per letter
  lastFeedbackAt: 0,

  // Recognition
  recogSubState: 'idle', // 'idle' | 'active' | 'awaiting_reset'
  stabCount: 0,          // consecutive qualifying classifier frames
  prevLetter: null,      // letter that was just accepted (for repeated-letter logic)
  lastAcceptedAt: null,  // timestamp of last accepted letter (for post-accept cooldown)

  // Fallback timer
  attemptStartedAt: null,   // when hand was first detected for current target
  fallbackElapsedBeforeHide: 0, // ms accumulated before page hidden
  fallbackPaused: false,

  // Repeated-letter reset tracking
  resetNoHandSince: null,    // when no-hand period started during awaiting_reset
  resetDifferentSince: null, // when different prediction started during awaiting_reset

  // Camera
  cameraState: 'idle',  // 'idle' | 'requesting' | 'active' | 'denied' | 'error' | 'unavailable'
  videoStream: null,
  facingMode: 'user',
  hasMultipleCameras: false,
  cameraInterrupted: false,

  // ML
  modelState: 'idle',  // 'idle' | 'loading' | 'ready' | 'error'
  mpState: 'idle',     // 'idle' | 'loading' | 'ready' | 'error'
  model: null,
  labels: [],
  handLandmarker: null,

  // Desktop onboarding (desktop only; suppressed on mobile)
  isMobile: window.innerWidth <= 850,
  onboarding: 'none',  // 'none' | 'pre_camera' | 'camera_active' | 'first_letter' | 'first_success' | 'done'
  onboardingSkipped: false,
  firstLetterShown: false,
  firstLetterAccepted: false,

  // Loop control
  rafId: null,
  loopActive: false,

  // Page visibility
  hiddenAt: null,

  // Name input (during entry)
  nameValue: '',
};

// ── UTILITY ───────────────────────────────────────────────────────────────────
function isMobile() { return window.innerWidth <= 850; }

// ── SCREEN MANAGEMENT ─────────────────────────────────────────────────────────
function showScreen(name) {
  G.screen = name;
  Object.entries(screens).forEach(([key, el]) => {
    el.classList.toggle('active', key === name);
  });
}

// ── MODAL: HOW TO PLAY ────────────────────────────────────────────────────────
function openHtp() {
  modalHtp.classList.add('active');
  btnHtpDone.focus();
}
function closeHtp() {
  modalHtp.classList.remove('active');
  btnHowToPlay.focus();
}

btnHowToPlay.addEventListener('click', openHtp);
btnHtpDone.addEventListener('click', closeHtp);
modalHtp.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeHtp();
});

// ── MODAL: ABOUT SIGN LANGUAGES ───────────────────────────────────────────────
function openLangs() {
  modalLangs.classList.add('active');
  btnLangsDone.focus({ preventScroll: true });
  modalLangs.querySelector('.langs-card').scrollTop = 0; // always open at the top
}
function closeLangs() {
  modalLangs.classList.remove('active');
  btnLangInfo.focus();
}
btnLangInfo.addEventListener('click', openLangs);
btnLangsDone.addEventListener('click', closeLangs);
modalLangs.addEventListener('click', e => { if (e.target === modalLangs) closeLangs(); });

// ── LANDING ───────────────────────────────────────────────────────────────────
btnStartGame.addEventListener('click', () => {
  showScreen('language');
  btnLangAsl.focus();
});

// ── LANGUAGE SELECTION ────────────────────────────────────────────────────────
btnLangAsl.addEventListener('click', () => {
  G.language = 'asl';
  showScreen('nameentry');
  // Focus the real input inside the click, so mobile keyboards open
  focusNameInput();
});

// ── NAME ENTRY ────────────────────────────────────────────────────────────────
function normalizeNameInput(raw) {
  return raw.toUpperCase().replace(/[^A-Z]/g, '').slice(0, MAX_NAME_LENGTH);
}

function renderNameEntry() {
  const v = G.nameValue; // always uppercase internally
  // Display as capitalize-first (e.g. "Alex" not "ALEX")
  nameText.textContent = v.length > 0 ? v[0] + v.slice(1).toLowerCase() : '';
}

// Name entry uses ONE source of truth: the real (visually hidden) <input>.
// The big handwritten name is only a mirror of it.
//
// Bug fix: the old version had two typing paths (a keydown handler on the
// display div AND the hidden input), and it rewrote the input's value on every
// keystroke — including while a phone keyboard was still composing a word.
// On Android/iOS that garbles the text and can stop Backspace from working.
// Now we never touch the input's value mid-composition.
let nameComposing = false;

function focusNameInput() {
  nameInput.value = G.nameValue;
  nameInput.focus({ preventScroll: true });
  try { nameInput.setSelectionRange(nameInput.value.length, nameInput.value.length); } catch {}
}

function syncNameFromInput() {
  const normalized = normalizeNameInput(nameInput.value);
  G.nameValue = normalized;
  if (!nameComposing && nameInput.value !== normalized) {
    nameInput.value = normalized;
    try { nameInput.setSelectionRange(normalized.length, normalized.length); } catch {}
  }
  renderNameEntry();
}

nameDisplay.addEventListener('click', focusNameInput);
nameInput.addEventListener('compositionstart', () => { nameComposing = true; });
nameInput.addEventListener('compositionend', () => {
  nameComposing = false;
  syncNameFromInput();
});
nameInput.addEventListener('input', syncNameFromInput);
nameInput.addEventListener('focus', () => nameDisplay.classList.add('is-focused'));
nameInput.addEventListener('blur',  () => nameDisplay.classList.remove('is-focused'));

// Enter submits (ignored while a phone keyboard is mid-word)
nameInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.isComposing && !nameComposing) {
    e.preventDefault();
    submitName();
  }
});

// Mobile submit button
nameSubmitBtn.addEventListener('click', () => submitName());

function submitName() {
  const name = G.nameValue.trim();
  if (!name) {
    // Shake the sticker as a subtle on-brand indicator
    nameSticker.classList.remove('name-shake');
    void nameSticker.offsetWidth; // reflow to restart animation
    nameSticker.classList.add('name-shake');
    focusNameInput();
    return;
  }
  nameInput.blur(); // close the phone keyboard before the game starts

  G.name = name;
  G.letters = name.split('');
  G.targetIndex = 0;
  G.completed = false;
  G.skipped = new Set();
  G.firstLetterAccepted = false;
  G.prevLetter = null;

  // Brief WELCOME transition on name sticker
  const subtitleEl = nameSticker.querySelector('.sticker-subtitle');
  if (subtitleEl) subtitleEl.textContent = 'WELCOME!';
  // Display capitalize-first
  nameText.textContent = name.length > 0 ? name[0] + name.slice(1).toLowerCase() : name;

  setTimeout(() => {
    enterGameplay();
  }, 450);
}

// ── ENTER GAMEPLAY ────────────────────────────────────────────────────────────
function enterGameplay() {
  showScreen('gameplay');

  G.onboarding = isMobile() ? 'done' : 'pre_camera';
  G.onboardingSkipped = false;
  G.firstLetterShown = false;

  // Restore guide in case complete() hid it with inline styles
  gpGuideWrap.style.transition = '';
  gpGuideWrap.style.opacity    = '';
  gpGuideWrap.style.maxHeight  = '';
  gpGuideWrap.style.overflow   = '';
  gpGuideWrap.style.display    = '';
  gpLayout.classList.remove('gp-layout--complete');

  // Reset post-accept cooldown so a fresh game starts without any lockout
  G.lastAcceptedAt = null;

  // Render initial state
  renderLetters();
  updateGuide();
  gpStickerSub.textContent = 'MY NAME IS';
  gpCompletionFooter.classList.remove('visible');
  tutorialPopup.classList.remove('visible');
  hideFeedback();
  resetFeedbackTracking();

  // Start ML init in parallel with camera (non-blocking)
  // Reset states so a fresh init runs even after a previous error
  if (G.modelState === 'error') G.modelState = 'idle';
  if (G.mpState === 'error') G.mpState = 'idle';

  // Kick off MediaPipe + model in parallel; loop starts when both are ready
  Promise.all([initMediaPipe(), loadAslModel()]).then(maybeStartLoop);

  // Camera
  if (isMobile()) {
    // Mobile: request camera immediately
    startCamera(G.facingMode);
  } else {
    // Desktop: stop any existing stream so the old camera feed cannot drive the
    // game loop while the "Allow Camera" prompt is showing.  maybeStartLoop()
    // guards on G.cameraState === 'active', so resetting it here ensures the
    // loop stays paused until the user explicitly clicks Allow Camera.
    stopLoop();
    if (G.videoStream) {
      G.videoStream.getTracks().forEach(t => t.stop());
      G.videoStream = null;
    }
    G.cameraState = 'idle';

    showDesktopOnboardingStep('pre_camera');
    showCameraWaiting('We\'ll need permission to use your camera.');
  }
}

// ── CAMERA MANAGEMENT ─────────────────────────────────────────────────────────
async function startCamera(mode) {
  G.facingMode = mode;
  G.cameraState = 'requesting';
  G.cameraInterrupted = false;

  if (G.videoStream) {
    G.videoStream.getTracks().forEach(t => t.stop());
    G.videoStream = null;
  }

  // Reset stabilization when camera changes
  resetStabilization();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: mode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });

    G.videoStream = stream;
    gpVideo.srcObject = stream;

    await new Promise(res => {
      gpVideo.onloadedmetadata = res;
    });
    await gpVideo.play();

    G.cameraState = 'active';
    camPlaceholder.classList.add('hidden');

    // Watch for unexpected stream end
    stream.getTracks().forEach(track => {
      track.addEventListener('ended', onCameraInterrupted);
    });

    await checkMultipleCameras();

    // Desktop: show next onboarding step
    if (!isMobile() && !G.onboardingSkipped && G.onboarding === 'pre_camera') {
      G.onboarding = 'camera_active';
      showDesktopOnboardingStep('camera_active');
    }

    maybeStartLoop();

  } catch (err) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      G.cameraState = 'denied';
      showCameraError('We need your camera for the game :(\n\nCheck your browser\'s camera permissions and try again.', true);
    } else if (err.name === 'NotFoundError' || err.name === 'OverconstrainedError') {
      G.cameraState = 'unavailable';
      showCameraError('We need your camera for the game :(\n\nNo camera was found on this device.', false);
    } else {
      G.cameraState = 'error';
      showCameraError('We need your camera for the game :(\n\nTry reloading or check your camera settings.', true);
    }
  }
}

function onCameraInterrupted() {
  if (G.completed) return;
  G.cameraInterrupted = true;
  G.cameraState = 'error';
  stopLoop();
  pauseFallbackTimer();
  showCameraError('Camera was interrupted.\n\nTry again to resume.', true);
}

function showCameraWaiting(msg) {
  camPlaceholder.classList.remove('hidden');
  camPlaceholderTx.textContent = msg;
  camTryAgainBtn.classList.add('hidden');
}

function showCameraError(msg, showRetry) {
  camPlaceholder.classList.remove('hidden');
  camPlaceholderTx.textContent = msg;
  if (showRetry) {
    camTryAgainBtn.classList.remove('hidden');
  } else {
    camTryAgainBtn.classList.add('hidden');
  }
}

async function checkMultipleCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    G.hasMultipleCameras = devices.filter(d => d.kind === 'videoinput').length > 1;
  } catch {
    G.hasMultipleCameras = false;
  }
  // Camera switch: show only on mobile with multiple cameras
  if (isMobile() && G.hasMultipleCameras) {
    camSwitchBtn.classList.remove('hidden');
  } else {
    camSwitchBtn.classList.add('hidden');
  }
}

camTryAgainBtn.addEventListener('click', () => {
  if (G.screen !== 'gameplay') return;
  startCamera(G.facingMode);
});

camSwitchBtn.addEventListener('click', () => {
  const newMode = G.facingMode === 'user' ? 'environment' : 'user';
  stopLoop();
  startCamera(newMode).then(maybeStartLoop);
});

// ── MEDIAPIPE INIT ────────────────────────────────────────────────────────────
let mediaPipeInitPromise = null;

function initMediaPipe() {
  if (G.mpState === 'ready') {
    return Promise.resolve();
  }

  // If MediaPipe is already loading, everyone waits for
  // the same initialization instead of starting another one.
  if (mediaPipeInitPromise) {
    return mediaPipeInitPromise;
  }

  G.mpState = 'loading';

  mediaPipeInitPromise = (async () => {
    try {
      const { HandLandmarker, FilesetResolver } =
        await import(/* @vite-ignore */ MEDIAPIPE_BUNDLE);

      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);

      if (G.handLandmarker) {
        try {
          G.handLandmarker.close();
        } catch {}

        G.handLandmarker = null;
      }

      G.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: HAND_MODEL_URL,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      G.mpState = 'ready';

      console.log('[SignYourName] MediaPipe ready');

      // Important: if this was background preload,
      // start the game once camera + ASL model are also ready.
      maybeStartLoop();

    } catch (err) {
      console.error('[SignYourName] MediaPipe init failed:', err);
      console.error('[SignYourName] MediaPipe error detail:', err?.message || err);

      G.mpState = 'error';

      if (G.screen === 'gameplay') {
        showInitError('mediapipe');
      }

      throw err;

    } finally {
      mediaPipeInitPromise = null;
    }
  })();

  return mediaPipeInitPromise;
}

// ── ASL MODEL LOADER (format-aware; preserves generalized BISINDO architecture) ──
async function loadAslModel() {
  if (G.modelState === 'ready' || G.modelState === 'loading') return;
  G.modelState = 'loading';

  const base = `${ASSET_BASE}models/asl/`;

  try {
    const resp = await fetch(`${base}model.json`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const modelJson = await resp.json();
    const format = modelJson.format;

    const tf = window.tf;
    if (!tf) throw new Error('TF.js not found');

    let model;
    if (format === 'graph-model') {
      model = await tf.loadGraphModel(`${base}model.json`);
    } else {
      model = await tf.loadLayersModel(`${base}model.json`);
    }

    const labelsResp = await fetch(`${base}labels.json`);
    if (!labelsResp.ok) throw new Error(`labels HTTP ${labelsResp.status}`);
    const labels = await labelsResp.json();

    G.model = model;
    G.labels = labels;
    G.modelState = 'ready';
    console.log(`[SignYourName] ASL model ready — ${format}, ${labels.length} classes`);
  } catch (err) {
    console.error('[SignYourName] ASL model load failed:', err);
    G.modelState = 'error';
    if (G.screen === 'gameplay') showInitError('model');
  }
}

// loadModel() kept as the generalized entry point for future BISINDO support
async function loadModel(lang) {
  if (lang === 'asl') return loadAslModel();
  // BISINDO preserved for future activation:
  const base = `${ASSET_BASE}models/${lang}/`;
  // ... (preserved loader architecture; not called from active gameplay)
}

function showInitError(which) {
  // Guard: only show when on the gameplay screen
  if (G.screen !== 'gameplay') return;

  // Use the stable overlay div — never replace gpStickerBody innerHTML
  const overlay = $('gp-init-error');
  if (!overlay) return;

  // Hide letters row, reveal overlay
  gpLetters.classList.add('hidden');
  overlay.classList.remove('hidden');

  // Build UI via safe DOM methods — no innerHTML injection of any error text
  overlay.textContent = '';

  const msgEl = document.createElement('div');
  msgEl.style.cssText = 'font-size:14px;font-weight:600;color:#333;text-align:center;line-height:1.4;';
  msgEl.textContent = which === 'model'
    ? "Oops! We couldn't load the game :("
    : "Couldn't initialize hand tracking :(";
  overlay.appendChild(msgEl);

  const btn = document.createElement('button');
  btn.className = 'btn btn-sm';
  btn.textContent = 'Try Again';
  btn.addEventListener('click', () => {
    // Restore stable DOM — letters div was always here, just hidden
    overlay.classList.add('hidden');
    gpLetters.classList.remove('hidden');
    renderLetters();

    if (which === 'model') {
      G.modelState = 'idle';
      loadAslModel().then(maybeStartLoop);
    } else {
      G.mpState = 'idle';
      G.handLandmarker = null;
      mediaPipeInitPromise = null;
      initMediaPipe().then(maybeStartLoop).catch(() => {});
    }
  });
  overlay.appendChild(btn);
}

// ── FEATURE EXTRACTION ────────────────────────────────────────────────────────
// 86-float vector: [left_42, right_42, dx, dy]
//
// IMPORTANT — slot assignment must match training exactly (see MODEL_ASSET_MANIFEST.md):
//
// ASL training (prepare_asl_alphabet.py → make_features_single_hand):
//   Always takes landmarks_list[0] regardless of handedness and puts it in
//   slot 0–41, with zeros in 42–83.  Handedness is IGNORED.
//   → singleHand=true: first detected hand → slot 0-41, second slot stays zero.
//
// BISINDO training uses actual left/right assignment via MediaPipe handedness labels,
// with the mirroring caveat from the manifest (run MediaPipe on raw unmirrored frame).
//   → singleHand=false: route by MediaPipe 'Left'/'Right' label as before.
//
// Bug that caused zero recognition on ASL: routing 'Right' hands to slot 42–83
// (the second slot) left slot 0–41 all zeros, so the model always predicted NOTHING.
function assembleFeatureVector(landmarks, handedness, singleHand = false) {
  const leftSlot  = new Array(42).fill(0);
  const rightSlot = new Array(42).fill(0);
  let leftCenter  = null;
  let rightCenter = null;

  const count = Math.min(landmarks.length, handedness.length);

  if (singleHand) {
    // ASL path: first detected hand always goes into slot 0–41, ignoring handedness.
    // This matches how the training script extracts features (extract_primary_hand
    // → make_features_single_hand which hard-codes the hand into index 0).
    if (count > 0) {
      const lms = landmarks[0];
      const xs = lms.map(l => l.x);
      const ys = lms.map(l => l.y);
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const spanX = Math.max(maxX - minX, 1e-6);
      const spanY = Math.max(maxY - minY, 1e-6);
      const flat = [];
      for (const l of lms) {
        flat.push((l.x - minX) / spanX);
        flat.push((l.y - minY) / spanY);
      }
      leftSlot.splice(0, 42, ...flat);
    }
    // dx, dy stay 0 (only one hand slot used)
    return [...leftSlot, ...rightSlot, 0, 0];
  }

  // BISINDO path: route by MediaPipe handedness label.
  for (let i = 0; i < count; i++) {
    const lms  = landmarks[i];
    const side = handedness[i]?.categories?.[0]?.categoryName; // 'Left' | 'Right'
    if (!side) continue;

    const xs = lms.map(l => l.x);
    const ys = lms.map(l => l.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const spanX = Math.max(maxX - minX, 1e-6);
    const spanY = Math.max(maxY - minY, 1e-6);

    const rawCx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const rawCy = ys.reduce((a, b) => a + b, 0) / ys.length;

    const flat = [];
    for (const l of lms) {
      flat.push((l.x - minX) / spanX);
      flat.push((l.y - minY) / spanY);
    }

    if (side === 'Left') {
      leftSlot.splice(0, 42, ...flat);
      leftCenter = { x: rawCx, y: rawCy };
    } else {
      rightSlot.splice(0, 42, ...flat);
      rightCenter = { x: rawCx, y: rawCy };
    }
  }

  let dx = 0, dy = 0;
  if (leftCenter && rightCenter) {
    dx = rightCenter.x - leftCenter.x;
    dy = rightCenter.y - leftCenter.y;
  }

  return [...leftSlot, ...rightSlot, dx, dy];
}

// ── CLASSIFIER ────────────────────────────────────────────────────────────────
// Returns { predictedLabel, confidence } or null (when NOTHING / model not ready).
function runClassifier(featureVector) {
  if (!G.model || !G.labels || G.modelState !== 'ready') return null;
  const tf = window.tf;
  if (!tf) return null;

  let scores;
  try {
    scores = tf.tidy(() => {
      const input  = tf.tensor2d([featureVector], [1, 86]);
      const output = G.model.predict(input);
      return Array.from(output.dataSync());
    });
  } catch { return null; }

  let topIdx = 0;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[topIdx]) topIdx = i;
  }

  const predictedLabel = G.labels[topIdx];
  const confidence     = scores[topIdx];

  if (predictedLabel === 'NOTHING') return null;
  return { predictedLabel, confidence };
}

// ── GAME CONTROLLER ───────────────────────────────────────────────────────────

function currentTarget() {
  return G.letters[G.targetIndex] || null;
}

function resetStabilization() {
  G.stabCount = 0;
  G.recogSubState = 'idle';
  G.resetNoHandSince = null;
  G.resetDifferentSince = null;
}

function pauseFallbackTimer() {
  if (G.attemptStartedAt !== null && !G.fallbackPaused) {
    G.fallbackElapsedBeforeHide += (performance.now() - G.attemptStartedAt);
    G.attemptStartedAt = null;
    G.fallbackPaused = true;
  }
}

function resumeFallbackTimer() {
  if (G.fallbackPaused) {
    G.attemptStartedAt = performance.now();
    G.fallbackPaused = false;
  }
}

function resetFallbackTimer() {
  G.attemptStartedAt = null;
  G.fallbackElapsedBeforeHide = 0;
  G.fallbackPaused = false;
}

function fallbackElapsedMs(now) {
  const base = G.fallbackElapsedBeforeHide;
  if (G.attemptStartedAt !== null) {
    return base + (now - G.attemptStartedAt);
  }
  return base;
}

// ── FEEDBACK MESSAGES ─────────────────────────────────────────────────────────
// kind: 'success' | 'error' | 'hint' | 'skip'
let _feedbackTimer = null;

function showFeedback(kind, text) {
  clearTimeout(_feedbackTimer);
  gpFeedback.className = `gp-feedback gp-feedback--${kind}`;
  gpFeedback.textContent = text;
  void gpFeedback.offsetWidth; // restart the pop animation
  gpFeedback.classList.add('visible');
  G.lastFeedbackAt = performance.now();
  _feedbackTimer = setTimeout(hideFeedback, kind === 'skip' ? 2400 : FEEDBACK_SHOW_MS);
}

function hideFeedback() {
  clearTimeout(_feedbackTimer);
  gpFeedback.classList.remove('visible');
}

function resetFeedbackTracking() {
  G.wrongLabel = null;
  G.wrongSince = null;
  G.almostSince = null;
  G.noHandSince = null;
  G.noHandHinted = false;
}

function feedbackReady(now) {
  return (now - G.lastFeedbackAt) >= FEEDBACK_COOLDOWN_MS;
}

// "an S", "a B" — letters whose names start with a vowel sound take "an"
function withArticle(letter) {
  return ('AEFHILMNORSX'.includes(letter) ? 'an ' : 'a ') + letter;
}

const SUCCESS_LINES = ['Nice!', 'You got it!', 'Perfect!', 'Great sign!'];

// Shown on the completion screen — short, checkable facts.
const FACTS = [
  "There's no universal sign language. More than 300 are used around the world.",
  "ASL and BSL are different languages, even though the US and UK both speak English.",
  "ASL fingerspelling uses one hand. BSL fingerspelling uses two.",
  "ASL is more closely related to French Sign Language than to British Sign Language.",
  "Many Deaf people have a name sign, given by their community. Fingerspelling is how you'd introduce yourself before you have one.",
  "Indonesia's Deaf community signs BISINDO (Bahasa Isyarat Indonesia).",
];

function acceptCurrentTarget({ skipped = false } = {}) {
  const acceptedIndex = G.targetIndex;
  if (skipped) {
    G.skipped.add(acceptedIndex);
    showFeedback('skip', `Tricky one! Skipping ${G.letters[acceptedIndex]} for now.`);
  } else {
    const line = SUCCESS_LINES[Math.floor(Math.random() * SUCCESS_LINES.length)];
    showFeedback('success', `✅ ${line} That's ${withArticle(G.letters[acceptedIndex])}.`);
  }
  resetFeedbackTracking();
  G.targetIndex++;
  G.prevLetter = G.letters[acceptedIndex];
  G.lastAcceptedAt = performance.now(); // start post-accept cooldown

  resetStabilization();
  resetFallbackTimer();

  // Mark letter done in UI
  renderLetters();

  // Desktop first-success popup
  if (!G.firstLetterAccepted && !isMobile() && !G.onboardingSkipped) {
    G.firstLetterAccepted = true;
    G.onboarding = 'first_success';
    showDesktopOnboardingStep('first_success');
    // If game is also complete, complete() will be called after popup is dismissed
  } else {
    G.firstLetterAccepted = true;
  }

  if (G.targetIndex >= G.letters.length) {
    // On desktop, if the first_success popup just appeared (single-letter name),
    // defer complete() to the popup's Next/Skip handler so it doesn't fire while
    // the popup is open.
    if (G.onboarding === 'first_success') return;
    complete();
    return;
  }

  // Start next target
  updateGuide();

  // Repeated-letter reset
  const nextTarget = currentTarget();
  if (nextTarget === G.prevLetter) {
    G.recogSubState = 'awaiting_reset';
  }
}

function complete() {
  G.completed = true;
  stopLoop();

  // Smooth guide removal:
  //   1. Snap max-height to the element's current rendered height so the
  //      browser has a concrete "from" value to animate from.
  //   2. Fade opacity and collapse max-height simultaneously — the layout
  //      contracts naturally as the guide shrinks, rather than jumping.
  //   3. Only after both transitions finish do we set display:none and
  //      flip justify-content, so there is no visible snap.
  const guideH = gpGuideWrap.offsetHeight;
  gpGuideWrap.style.overflow   = 'hidden';
  gpGuideWrap.style.maxHeight  = guideH + 'px';

  // Kick off both transitions on the next paint so the browser records
  // the starting max-height before we change it.
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      gpGuideWrap.style.transition = 'opacity 0.3s ease, max-height 0.45s ease';
      gpGuideWrap.style.opacity    = '0';
      gpGuideWrap.style.maxHeight  = '0px';
    });
  });

  // After both transitions finish, finalize layout
  setTimeout(() => {
    gpGuideWrap.style.display = 'none';
    gpLayout.classList.add('gp-layout--complete');
  }, 520);

  // Show completion UI
  gpCompletionFooter.classList.add('visible');
  const displayName = G.name.charAt(0) + G.name.slice(1).toLowerCase();
  const total  = G.letters.length;
  const signed = total - G.skipped.size;
  completionMsg.textContent = G.skipped.size === 0
    ? `Great job, ${displayName}! You signed every letter. Nice to see you!`
    : `Nice try, ${displayName}! You signed ${signed} of ${total} letters. Retry to get them all!`;
  completionFact.textContent = `Did you know? ${FACTS[Math.floor(Math.random() * FACTS.length)]}`;
  setTimeout(hideFeedback, 1200);
  tutorialPopup.classList.remove('visible');
}

// ── RECOGNITION LOOP ──────────────────────────────────────────────────────────

function maybeStartLoop() {
  if (G.loopActive) return;
  if (G.mpState !== 'ready') return;
  if (G.modelState !== 'ready') return;
  if (G.cameraState !== 'active') return;
  if (G.screen !== 'gameplay') return;
  if (G.completed) return;

  G.loopActive = true;
  G.rafId = requestAnimationFrame(gameLoop);
}

function stopLoop() {
  G.loopActive = false;
  if (G.rafId !== null) {
    cancelAnimationFrame(G.rafId);
    G.rafId = null;
  }
}

function gameLoop(ts) {
  if (!G.loopActive) return;
  G.rafId = requestAnimationFrame(gameLoop);

  // Guard: only run when camera is ready and video is playing
  if (G.cameraState !== 'active' || gpVideo.readyState < 2 || gpVideo.paused) return;

  const target = currentTarget();
  if (!target) return;

  // ── MediaPipe inference ──
  let mpResult;
  try {
    mpResult = G.handLandmarker.detectForVideo(gpVideo, ts);
  } catch { return; }

  const numHands = mpResult.landmarks.length;
  const handPresent = numHands > 0;

  const now = performance.now();

  // ── No hand ──────────────────────────────────────────────────────────────
  if (!handPresent) {
    if (G.recogSubState === 'awaiting_reset') {
      // Track how long no-hand has been present for repeated-letter reset
      if (!G.resetNoHandSince) G.resetNoHandSince = now;
      else if ((now - G.resetNoHandSince) >= REPEATED_LETTER_RESET_MS) {
        // Reset satisfied by no-hand
        G.recogSubState = 'active';
        G.resetNoHandSince = null;
        G.resetDifferentSince = null;
        resetFallbackTimer();
      }
    } else {
      // No hand = no input. Clear stabilization. Fallback not triggered.
      G.stabCount = 0;
      G.wrongLabel = null; G.wrongSince = null; G.almostSince = null;
      // Gentle nudge if the player seems to have lost the camera
      if (G.onboarding === 'done' || G.onboardingSkipped) {
        if (!G.noHandSince) G.noHandSince = now;
        else if (!G.noHandHinted && (now - G.noHandSince) >= NO_HAND_HINT_MS && feedbackReady(now)) {
          G.noHandHinted = true;
          showFeedback('hint', `✋ Show your hand to the camera to sign ${target}.`);
        }
      }
    }
    return;
  }

  // Hand is present —————————————————————————————————————————————————————————
  G.resetNoHandSince = null; // no-hand streak broken
  G.noHandSince = null;

  if (G.recogSubState === 'idle') {
    // Transition to active on first hand detection for this target
    G.recogSubState = 'active';
  }

  if (G.recogSubState === 'awaiting_reset') {
    // Need reset: check if prediction has moved away from prevLetter
    const fv   = assembleFeatureVector(mpResult.landmarks, mpResult.handedness, G.language === 'asl');
    const pred = runClassifier(fv);

    if (pred && pred.predictedLabel !== G.prevLetter) {
      // Reset satisfied by different prediction
      if (!G.resetDifferentSince) {
        G.resetDifferentSince = now;
      } else if ((now - G.resetDifferentSince) >= REPEATED_LETTER_RESET_MS) {
        G.recogSubState = 'active';
        G.resetDifferentSince = null;
        resetFallbackTimer();
      }
    } else {
      G.resetDifferentSince = null;
    }
    return; // Don't run stabilization while awaiting reset
  }

  // ── Post-accept cooldown ──────────────────────────────────────────────────
  // Block classifier for a short window after each accepted letter so the
  // lingering hand pose cannot immediately register the next letter (G→H→I skip).
  if (G.lastAcceptedAt !== null && (now - G.lastAcceptedAt) < POST_ACCEPT_COOLDOWN_MS) {
    G.stabCount = 0;
    return;
  }

  // ── State: active ─────────────────────────────────────────────────────────
  // Start fallback timer on first hand detection for this target
  if (G.attemptStartedAt === null && !G.fallbackPaused) {
    G.attemptStartedAt = now;
    G.fallbackElapsedBeforeHide = 0;
  } else if (G.fallbackPaused) {
    resumeFallbackTimer();
  }

  // Time limit per letter: skip it, and tell the player (it's marked on the sticker)
  if (fallbackElapsedMs(now) >= TARGET_FALLBACK_MS) {
    console.log(`[SignYourName] Time limit reached for target ${target} — skipping`);
    acceptCurrentTarget({ skipped: true });
    return;
  }

  // ── Classifier ────────────────────────────────────────────────────────────
  const fv   = assembleFeatureVector(mpResult.landmarks, mpResult.handedness, G.language === 'asl');
  const pred = runClassifier(fv);

  if (!pred) {
    // NOTHING class or model not ready — reset stabilization, don't advance
    G.stabCount = 0;
    G.wrongLabel = null; G.wrongSince = null; G.almostSince = null;
    return;
  }

  const { predictedLabel, confidence } = pred;

  // Does this result qualify for the current target?
  const qualifies = (
    predictedLabel === target &&
    confidence >= TARGET_CONFIDENCE_THRESHOLD
  );

  if (qualifies) {
    G.stabCount++;
    if (G.stabCount >= STABILIZATION_COUNT) {
      // Target accepted!
      acceptCurrentTarget();
    }
    return;
  }

  // Wrong letter or insufficient confidence — reset stabilization run
  G.stabCount = 0;

  if (predictedLabel === target) {
    // Right shape, not confident yet → "almost"
    G.wrongLabel = null; G.wrongSince = null;
    if (!G.almostSince) G.almostSince = now;
    else if ((now - G.almostSince) >= ALMOST_HOLD_MS && feedbackReady(now)) {
      showFeedback('hint', `Almost! Hold your ${target} steady.`);
      G.almostSince = null;
    }
    return;
  }

  G.almostSince = null;
  if (confidence < WRONG_CONFIDENCE) {
    G.wrongLabel = null; G.wrongSince = null;
    return;
  }

  // A different letter, held clearly → tell the player what we're seeing
  if (G.wrongLabel !== predictedLabel) {
    G.wrongLabel = predictedLabel;
    G.wrongSince = now;
  } else if ((now - G.wrongSince) >= WRONG_HOLD_MS && feedbackReady(now)) {
    showFeedback('error', `Not quite. That looks like ${withArticle(predictedLabel)}. Try ${target}, and check the guide.`);
    G.wrongSince = now;
  }
}

// ── GUIDE ─────────────────────────────────────────────────────────────────────

// Letters whose guide image benefits from full-width right-aligned display
// (H has a wide two-hand composition; the rightmost hand aligns to screen edge)
const GUIDE_LARGE_LETTERS = new Set(['H']);

// Two-slot crossfade: one img fades out while the other fades in simultaneously.
// This guarantees no overlap — the old letter can never be visible on top of
// the new one because they are independent DOM elements.
let _guideGen    = 0;
let _guideSlot   = 0; // index into _guideSlots; alternates 0/1 each transition

const _guideSlots = [gpGuideImgA, gpGuideImgB];

function updateGuide() {
  const target = currentTarget();
  const gen    = ++_guideGen;

  gpGuideWrap.classList.remove('guide-large');

  if (!target) {
    _guideSlots.forEach(img => { img.style.opacity = '0'; });
    return;
  }

  const src = GUIDE_MAP[target];
  if (!src) {
    _guideSlots.forEach(img => { img.style.opacity = '0'; });
    gpGuideFallback.style.display = 'block';
    return;
  }

  gpGuideFallback.style.display = 'none';

  // The slot currently showing is the "old" image; the other is the staging slot.
  const oldSlot     = _guideSlot;
  const newSlot     = 1 - oldSlot;
  const outgoingImg = _guideSlots[oldSlot];
  const incomingImg = _guideSlots[newSlot];

  // Preload into the incoming slot, then crossfade atomically.
  const preload    = new Image();
  preload.onload   = () => {
    if (gen !== _guideGen) return; // superseded — drop silently
    gpGuideWrap.classList.toggle('guide-large', GUIDE_LARGE_LETTERS.has(target));
    incomingImg.src = src;
    incomingImg.alt = `ASL sign for letter ${target}`;
    // One rAF to let the browser register the new src before we start fading,
    // then a second rAF so the opacity change happens in its own paint frame.
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        if (gen !== _guideGen) return;
        incomingImg.style.opacity = '1'; // new letter fades in
        outgoingImg.style.opacity = '0'; // old letter fades out
        _guideSlot = newSlot;            // advance the active slot
      });
    });
  };
  preload.onerror  = () => {
    if (gen !== _guideGen) return;
    _guideSlots.forEach(img => { img.style.opacity = '0'; });
    gpGuideFallback.style.display = 'block';
    gpGuideFallback.textContent   = `Guide for ${target} unavailable — gameplay continues.`;
  };
  preload.src = src;
}

// ── LETTERS RENDER ────────────────────────────────────────────────────────────
function renderLetters() {
  // gpLetters is always stable — the error overlay now hides/shows separately
  const container = gpLetters;
  container.innerHTML = '';
  G.letters.forEach((letter, idx) => {
    const span = document.createElement('span');
    let cls = 'letter-chip';
    if (idx < G.targetIndex) cls += G.skipped.has(idx) ? ' done skipped' : ' done';
    else if (idx === G.targetIndex && !G.completed) cls += ' current';
    span.className = cls;
    // Capitalize-first display: first letter uppercase, rest lowercase
    span.textContent = idx === 0 ? letter.toUpperCase() : letter.toLowerCase();
    const labelSuffix = idx < G.targetIndex ? (G.skipped.has(idx) ? ', skipped' : ', completed') : (idx === G.targetIndex && !G.completed ? ', current' : '');
    span.setAttribute('aria-label', `${letter}${labelSuffix}`);
    container.appendChild(span);
  });
}

// ── DESKTOP ONBOARDING ────────────────────────────────────────────────────────
function showDesktopOnboardingStep(step) {
  if (isMobile() || G.onboardingSkipped) return;

  G.onboarding = step;
  tutorialPopup.classList.add('visible');
  tpPrivacy.classList.add('hidden');
  tpActions.innerHTML = '';

  switch (step) {
    case 'pre_camera': {
      tpNum.textContent = '1';
      tpText.textContent = "We'll need permission to use your camera.";
      tpPrivacy.textContent = 'Your camera is only used for the game and isn\'t recorded or uploaded.';
      tpPrivacy.classList.remove('hidden');

      const allowBtn = document.createElement('button');
      allowBtn.className = 'btn btn-sm';
      allowBtn.textContent = 'Allow Camera';
      allowBtn.addEventListener('click', () => {
        tutorialPopup.classList.remove('visible');
        startCamera(G.facingMode);
      });
      tpActions.appendChild(allowBtn);

      positionPopup('top-camera');
      break;
    }
    case 'camera_active': {
      tpNum.textContent = '2';
      tpText.textContent = "Good to see you! Here's where you can see yourself do the gestures.";

      const nextBtn = makePopupBtn('Next', () => {
        G.firstLetterShown = false;
        showDesktopOnboardingStep('first_letter');
      });
      const skipBtn = makePopupSkip();
      tpActions.append(nextBtn, skipBtn);

      positionPopup('bottom-camera');
      break;
    }
    case 'first_letter': {
      tpNum.textContent = '3';
      tpText.textContent = "Let's start with the first letter of your name. See the guide to pose!";
      G.firstLetterShown = true;

      // No buttons — this popup auto-dismisses when the first letter is accepted

      positionPopup('bottom-center');
      break;
    }
    case 'first_success': {
      tpNum.textContent = '4';
      tpText.textContent = "Congratulations! You unlocked your first ASL Alphabet!";

      // No buttons — auto-fades after 1.5 s then dismisses
      setTimeout(() => {
        tutorialPopup.style.transition = 'opacity 0.35s ease';
        tutorialPopup.style.opacity    = '0';
        setTimeout(() => {
          tutorialPopup.classList.remove('visible');
          tutorialPopup.style.opacity    = '';
          tutorialPopup.style.transition = '';
          G.onboarding = 'done';
          if (G.completed) return;
          if (G.targetIndex >= G.letters.length) { complete(); return; }
          maybeStartLoop();
        }, 380);
      }, 1500);

      positionPopup('top-right');
      break;
    }
    default: {
      tutorialPopup.classList.remove('visible');
    }
  }
}

function makePopupBtn(label, onClick) {
  const btn = document.createElement('button');
  btn.className = 'btn btn-sm';
  btn.textContent = label;
  btn.addEventListener('click', onClick);
  return btn;
}

function makePopupSkip() {
  const btn = document.createElement('button');
  btn.className = 'btn btn-sm btn-secondary';
  btn.innerHTML = 'Skip ▷';
  btn.addEventListener('click', () => {
    G.onboardingSkipped = true;
    G.onboarding = 'done';
    tutorialPopup.classList.remove('visible');
    // If the game was already complete when this popup was showing
    // (e.g., single-letter name), trigger completion now.
    if (!G.completed && G.targetIndex >= G.letters.length) {
      complete();
      return;
    }
    maybeStartLoop();
  });
  return btn;
}

function positionPopup(location) {

  // Positions relative to gp-layout (full-screen).
  // Camera: left 12%, width 46% (right edge ~58%).
  // Sticker: left 48%, width 40%.
  const positions = {
    'top-camera':   { top: '14%', left: '36%' }, // top-right of camera frame
    'bottom-camera':{ top: '64%', left: '12%' }, // below camera, raised (item 1)
    'bottom-center':{ top: '78%', left: '56%' }, // near hand guide — popup right overlaps guide left
    'top-right':    { top: '24%', left: '49%' }, // closer to sticker top (item 4)
  };

  const pos = positions[location] || positions['bottom-camera'];
  tutorialPopup.style.top   = pos.top;
  tutorialPopup.style.left  = pos.left;
  tutorialPopup.style.right = 'auto';
  tutorialPopup.style.bottom = 'auto';
}

// ── COMPLETION ACTIONS ────────────────────────────────────────────────────────
btnRetry.addEventListener('click', () => {
  G.completed = false;
  G.targetIndex = 0;
  G.skipped = new Set();
  G.prevLetter = null;
  G.lastAcceptedAt = null;
  G.firstLetterAccepted = false;
  G.onboarding = 'done'; // No tutorial on Retry
  G.onboardingSkipped = true;

  resetStabilization();
  resetFallbackTimer();
  resetFeedbackTracking();
  hideFeedback();

  gpCompletionFooter.classList.remove('visible');
  tutorialPopup.classList.remove('visible');
  gpStickerSub.textContent = 'MY NAME IS';

  // Restore guide (undoes the fade-then-hide from complete())
  gpGuideWrap.style.transition = '';
  gpGuideWrap.style.opacity   = '';
  gpGuideWrap.style.maxHeight = '';
  gpGuideWrap.style.overflow  = '';
  gpGuideWrap.style.display   = '';
  gpLayout.classList.remove('gp-layout--complete');

  renderLetters();
  updateGuide();

  // Reuse existing camera stream if healthy
  if (G.cameraState === 'active' && G.videoStream) {
    maybeStartLoop();
  } else {
    startCamera(G.facingMode).then(maybeStartLoop);
  }
});

btnTryNewName.addEventListener('click', () => {
  // Go directly to name entry, preserving camera/session
  G.name = '';
  G.nameValue = '';
  G.letters = [];
  G.targetIndex = 0;
  G.completed = false;
  G.skipped = new Set();
  G.prevLetter = null;
  G.firstLetterAccepted = false;
  G.onboarding = 'done';
  G.onboardingSkipped = true;

  stopLoop();
  resetStabilization();
  resetFallbackTimer();

  // Reset name entry sticker text
  const subtitleEl = nameSticker.querySelector('.sticker-subtitle');
  if (subtitleEl) subtitleEl.textContent = 'MY NAME IS';
  renderNameEntry();
  hideFeedback();

  showScreen('nameentry');
  focusNameInput();
});

// ── PAGE VISIBILITY ───────────────────────────────────────────────────────────
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    G.hiddenAt = performance.now();
    pauseFallbackTimer();
    stopLoop();
  } else {
    G.hiddenAt = null;
    // Verify camera is still alive
    if (G.screen === 'gameplay' && !G.completed) {
      if (G.videoStream && G.videoStream.active) {
        G.cameraState = 'active';
        resetStabilization();
        resumeFallbackTimer();
        maybeStartLoop();
      } else if (G.cameraState === 'active') {
        onCameraInterrupted();
      }
    }
  }
});

// ── ORIENTATION / RESIZE ──────────────────────────────────────────────────────
window.addEventListener('resize', () => {
  const wasMobile = G.isMobile;
  G.isMobile = isMobile();
  if (wasMobile !== G.isMobile && G.screen === 'gameplay') {
    // Layout changed — clear transient recognition state, keep game progress
    resetStabilization();
    updateGuide();
    // Camera switch button visibility
    if (isMobile() && G.hasMultipleCameras) {
      camSwitchBtn.classList.remove('hidden');
    } else {
      camSwitchBtn.classList.add('hidden');
    }
  }
});

// ── NAME ENTRY: restore subtitle when re-entering ────────────────────────────
// (in case Welcome! was set before)
screens.nameentry.addEventListener('transitionend', () => {
  if (G.screen === 'nameentry') {
    const sub = nameSticker.querySelector('.sticker-subtitle');
    if (sub && sub.textContent !== 'MY NAME IS') sub.textContent = 'MY NAME IS';
  }
});

// ── KEYBOARD: ESCAPE to dismiss applicable modals ────────────────────────────
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    if (modalHtp.classList.contains('active')) { closeHtp(); return; }
    if (modalLangs.classList.contains('active')) { closeLangs(); return; }
    if (G.screen === 'gameplay' && tutorialPopup.classList.contains('visible')) {
      G.onboardingSkipped = true;
      G.onboarding = 'done';
      tutorialPopup.classList.remove('visible');
      maybeStartLoop();
    }
  }
});

// ── INIT ──────────────────────────────────────────────────────────────────────
// Pre-warm model and MediaPipe in background while user is on landing/name entry
// (non-blocking; errors handled when gameplay starts)
function backgroundPreload() {
  // Only pre-load MediaPipe silently in background
  initMediaPipe().catch(() => {});
}

// Small delay so the landing screen renders first
setTimeout(backgroundPreload, 1000);
