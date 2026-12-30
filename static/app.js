import { highlightLoose, mergeLoose } from "./loose-marks.js?v=4";
import { bindMixedAudioKaraoke } from "./karaoke-sync.js?v=1";
import { speakerNamesFromCall } from "./speaker-names.js?v=1";
import { bindCallPlayers, callPlayerMarkup } from "./call-player.js?v=6";
import {
  goLogin,
  refreshSession,
  startSessionKeepAlive,
  stopSessionKeepAlive,
} from "./session-keep.js?v=1";

const SAMPLE_RATE = 16000;
const MIC_STORAGE_KEY = "whisperasr.microphoneId";
const MIC_LABEL_KEY = "whisperasr.microphoneLabel";
const VOICE_STORAGE_KEY = "whisperasr.voiceURI";
const REPLY_TOGGLE_KEY = "whisperasr.voiceReply";

const SPEECH_RMS = 0.018;
const END_SILENCE_MS = 800;
const MIN_SPEECH_MS = 350;
const MIN_UTTERANCE_MS = 550;
const POST_ANSWER_PAUSE_MS = 250;

const toggleBtn = document.getElementById("toggleBtn");
const micLabel = toggleBtn.querySelector(".mic-label");
const statusEl = document.getElementById("status");
const perfEl = document.getElementById("perf");
const transcriptEl = document.getElementById("transcript");
const replyEl = document.getElementById("reply");
const languageEl = document.getElementById("language");
const microphoneEl = document.getElementById("microphone");
const refreshMicsBtn = document.getElementById("refreshMicsBtn");
const voiceSelect = document.getElementById("voiceSelect");
const voiceReplyToggle = document.getElementById("voiceReplyToggle");
const historyList = document.getElementById("historyList");
const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
const speakCueEl = document.getElementById("speakCue");
const canvas = document.getElementById("levelCanvas");
const ctx = canvas.getContext("2d");

const GREETINGS = {
  he: "שלום! אני כאן ומוכן להקשיב. אפשר להתחיל לדבר עכשיו.",
  en: "Hi! I'm ready and listening. You can start speaking now.",
  ar: "مرحباً! أنا جاهز للاستماع. يمكنك البدء بالحديث الآن.",
};

let ws = null;
let audioContext = null;
let mediaStream = null;
let workletNode = null;
let processorFallback = null;
let source = null;
let muteNode = null;

let conversationActive = false;
let starting = false;
let micPermissionGranted = false;
let placeholder = true;
let latestTranscript = "";
let awaitingFinal = false;
let finalWaiters = [];

let phase = "idle"; // idle | starting | greeting | listening | speaking | processing | answering
let speechStartedAt = 0;
let lastLoudAt = 0;
let utteranceStartedAt = 0;
let sendingUtterance = false;
let endingUtterance = false;
let currentAudio = null;

voiceReplyToggle.checked = localStorage.getItem(REPLY_TOGGLE_KEY) !== "0";

const SERVER_VOICES = {
  he: [
    { value: "noa", label: "Noa (BlueTTS V3, מקומי)" },
    { value: "maya", label: "Maya (BlueTTS V3, מקומי)" },
    { value: "tamar", label: "Tamar (BlueTTS V3, מקומי)" },
    { value: "adam", label: "Adam (BlueTTS V3, מקומי)" },
    { value: "Carmit", label: "Carmit (macOS, מהיר)" },
  ],
  en: [
    { value: "noa", label: "Noa (BlueTTS V3, local)" },
    { value: "Samantha", label: "Samantha (macOS, local)" },
  ],
  ar: [
    { value: "noa", label: "Noa (BlueTTS V3)" },
    { value: "Maged", label: "Maged (macOS)" },
  ],
};

function setStatus(text, mode = "") {
  statusEl.textContent = text;
  statusEl.className = `status ${mode}`.trim();
}

function setSpeakCue(text, mode = "") {
  speakCueEl.textContent = text;
  speakCueEl.className = `speak-cue ${mode}`.trim();
}

function setTranscript(text, { emptyHint = false } = {}) {
  placeholder = false;
  latestTranscript = text || "";
  transcriptEl.classList.toggle("placeholder", emptyHint || !text);
  transcriptEl.textContent = text || (emptyHint ? "לא זוהה דיבור — נסה שוב קרוב למיקרופון" : "");
}

function setReply(text, { placeholderText = false } = {}) {
  replyEl.classList.toggle("placeholder", placeholderText || !text);
  replyEl.textContent = text || "התשובה הקולית תופיע כאן…";
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function drawLevel(rms) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const bars = 28;
  const gap = 4;
  const barW = (w - gap * (bars - 1)) / bars;
  for (let i = 0; i < bars; i += 1) {
    const wobble = Math.abs(Math.sin(i * 0.55 + rms * 40));
    const height = Math.max(4, Math.min(h - 6, rms * h * 14 * wobble + 4));
    const x = i * (barW + gap);
    const y = (h - height) / 2;
    ctx.fillStyle = `rgba(61, 214, 198, ${0.35 + Math.min(1, rms * 2)})`;
    ctx.fillRect(x, y, barW, height);
  }
}

function floatTo16BitPCM(float32Array) {
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < float32Array.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return buffer;
}

function downsample(buffer, inRate, outRate) {
  if (outRate === inRate) {
    return buffer;
  }
  const ratio = inRate / outRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i += 1) {
      accum += buffer[i];
      count += 1;
    }
    result[offsetResult] = count ? accum / count : 0;
    offsetResult += 1;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

function rmsOf(samples) {
  let sum = 0;
  for (let i = 0; i < samples.length; i += 1) {
    sum += samples[i] * samples[i];
  }
  return Math.sqrt(sum / Math.max(1, samples.length));
}

function micErrorMessage(err) {
  const name = err?.name || "";
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "לא נמצא מיקרופון — בחר AirPods מהרשימה או לחץ רענון";
  }
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "הגישה למיקרופון נחסמה בדפדפן";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "המיקרופון תפוס ע״י אפליקציה אחרת";
  }
  if (name === "OverconstrainedError") {
    return "לא ניתן לפתוח את המיקרופון שנבחר";
  }
  if (String(err?.message || "").includes("websocket")) {
    return "שגיאת חיבור";
  }
  return "אין גישה למיקרופון";
}

function normalizeLabel(label) {
  return (label || "").trim().toLowerCase();
}

function labelsMatch(a, b) {
  const left = normalizeLabel(a);
  const right = normalizeLabel(b);
  if (!left || !right) {
    return false;
  }
  return left === right || left.includes(right) || right.includes(left);
}

function findDeviceByLabel(devices, label) {
  const wanted = normalizeLabel(label);
  if (!wanted) {
    return null;
  }
  return (
    devices.find((d) => normalizeLabel(d.label) === wanted) ||
    devices.find((d) => labelsMatch(d.label, wanted)) ||
    null
  );
}

function preferredMicId(devices, preferredLabel = "") {
  const label = preferredLabel || localStorage.getItem(MIC_LABEL_KEY) || "";
  const byLabel = findDeviceByLabel(devices, label);
  if (byLabel) {
    return byLabel.deviceId;
  }
  const savedId = localStorage.getItem(MIC_STORAGE_KEY);
  if (savedId && devices.some((d) => d.deviceId === savedId)) {
    return savedId;
  }
  return "";
}

function rememberMicSelection(deviceId, label) {
  if (deviceId && deviceId !== "default") {
    localStorage.setItem(MIC_STORAGE_KEY, deviceId);
  } else if (deviceId === "default") {
    localStorage.removeItem(MIC_STORAGE_KEY);
  }
  if (label && label !== "ברירת מחדל של המערכת") {
    localStorage.setItem(MIC_LABEL_KEY, label);
  }
}

function selectedMicLabel() {
  return microphoneEl.selectedOptions[0]?.textContent || localStorage.getItem(MIC_LABEL_KEY) || "";
}

function looksHebrew(text) {
  return /[\u0590-\u05FF]/.test(text || "");
}

function populateVoices() {
  const lang = languageEl.value || "he";
  const options = SERVER_VOICES[lang] || SERVER_VOICES.he;
  const previous = voiceSelect.value || localStorage.getItem(VOICE_STORAGE_KEY) || "";
  voiceSelect.innerHTML = "";
  options.forEach((voice) => {
    const option = document.createElement("option");
    option.value = voice.value;
    option.textContent = voice.label;
    voiceSelect.appendChild(option);
  });
  if (previous && [...voiceSelect.options].some((o) => o.value === previous)) {
    voiceSelect.value = previous;
  } else {
    voiceSelect.value = options[0].value;
    localStorage.setItem(VOICE_STORAGE_KEY, options[0].value);
  }
}

function selectedServerVoice(text) {
  if (voiceSelect.value) {
    return voiceSelect.value;
  }
  if (looksHebrew(text) || languageEl.value === "he") {
    return "noa";
  }
  if (languageEl.value === "ar") {
    return "noa";
  }
  return "noa";
}

function canSendAudio() {
  return (
    conversationActive &&
    sendingUtterance &&
    (phase === "speaking" || phase === "listening") &&
    ws &&
    ws.readyState === WebSocket.OPEN &&
    audioContext
  );
}

function isListeningPhase() {
  return phase === "listening" || phase === "speaking";
}

function resetVadForListen() {
  phase = "listening";
  speechStartedAt = 0;
  lastLoudAt = 0;
  utteranceStartedAt = 0;
  sendingUtterance = false;
  awaitingFinal = false;
  endingUtterance = false;
  latestTranscript = "";
}

async function handleAudioFrame(float32) {
  if (!conversationActive || !audioContext) {
    return;
  }
  if (!isListeningPhase()) {
    drawLevel(0);
    return;
  }

  const down = downsample(float32, audioContext.sampleRate, SAMPLE_RATE);
  const rms = rmsOf(down);
  drawLevel(rms);
  const now = performance.now();

  if (rms >= SPEECH_RMS) {
    lastLoudAt = now;
    if (!speechStartedAt) {
      speechStartedAt = now;
      utteranceStartedAt = now;
      sendingUtterance = true;
      phase = "speaking";
      setStatus("שומע אותך…", "live");
      setSpeakCue("מקליט… אפשר להמשיך לדבר", "busy");
      setReply("", { placeholderText: true });
    } else if (phase === "listening") {
      phase = "speaking";
      sendingUtterance = true;
      setStatus("שומע אותך…", "live");
      setSpeakCue("מקליט… אפשר להמשיך לדבר", "busy");
    }
  }

  if (sendingUtterance && canSendAudio()) {
    ws.send(floatTo16BitPCM(down));
  }

  const spokeLongEnough = speechStartedAt && now - speechStartedAt >= MIN_SPEECH_MS;
  const utteranceLongEnough = utteranceStartedAt && now - utteranceStartedAt >= MIN_UTTERANCE_MS;
  const silentLongEnough = lastLoudAt && now - lastLoudAt >= END_SILENCE_MS;

  if (
    phase === "speaking" &&
    spokeLongEnough &&
    utteranceLongEnough &&
    silentLongEnough &&
    sendingUtterance &&
    !endingUtterance
  ) {
    endUtteranceAndAnswer();
  }
}

async function endUtteranceAndAnswer() {
  if (endingUtterance || phase === "processing" || phase === "answering" || !conversationActive) {
    return;
  }
  endingUtterance = true;
  phase = "processing";
  sendingUtterance = false;
  setStatus("מעבד את דבריך…", "busy");

  try {
    const text = await finalizeUtterance();
    if (!conversationActive) {
      return;
    }

    if (!text) {
      setTranscript("", { emptyHint: true });
      resetVadForListen();
      setSpeakCue("לא נשמע דיבור — אפשר לנסות שוב", "ready");
      setStatus("מקשיב — דבר כשאתה מוכן", "live");
      return;
    }

    phase = "answering";
    setStatus("עונה…", "busy");
    try {
      await answerFromTranscript(text);
    } catch (err) {
      console.error(err);
      setStatus("שגיאה בתשובה");
    }

    if (!conversationActive) {
      return;
    }

    // Keep the same mic/websocket session alive for the next turn.
    await sleep(POST_ANSWER_PAUSE_MS);
    await ensureLiveMic();
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "reset" }));
    }
    resetVadForListen();
    setSpeakCue("אפשר לדבר שוב", "ready");
    setStatus("מקשיב — דבר כשאתה מוכן", "live");
  } finally {
    endingUtterance = false;
  }
}

function waitForFinal(timeoutMs = 60000) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      awaitingFinal = false;
      resolve(latestTranscript || "");
    }, timeoutMs);
    finalWaiters.push((text) => {
      clearTimeout(timer);
      resolve(text || "");
    });
  });
}

async function finalizeUtterance() {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    return latestTranscript || "";
  }
  awaitingFinal = true;
  const pending = waitForFinal();
  ws.send(JSON.stringify({ type: "stop" }));
  return pending;
}

async function reportTts(historyId, meta) {
  try {
    await fetch("/api/history/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: historyId, ...meta }),
    });
    loadHistory();
  } catch (err) {
    console.warn("failed to persist tts meta", err);
  }
}

async function loadHistory() {
  try {
    const response = await fetch("/api/history?limit=20");
    if (!response.ok) {
      return;
    }
    const data = await response.json();
    if (!data.items?.length) {
      historyList.innerHTML = '<p class="history-meta">עדיין אין שיחות שמורות</p>';
      return;
    }
    historyList.innerHTML = data.items
      .map((item) => {
        const when = item.ts ? new Date(item.ts * 1000).toLocaleString() : "";
        const tts = item.tts_voice ? ` · TTS ${item.tts_voice}` : "";
        return `<article class="history-item">
          <div class="history-meta">${when} · ${item.provider || "?"} · ${item.language || "?"}${tts}</div>
          <p class="history-q"><strong>ש:</strong> ${escapeHtml(item.question || "")}</p>
          <p class="history-a"><strong>ת:</strong> ${escapeHtml(item.answer || "")}</p>
        </article>`;
      })
      .join("");
  } catch (err) {
    console.warn("history load failed", err);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function requestReply(text) {
  if (!text) {
    setReply("לא התקבל טקסט לתשובה", { placeholderText: true });
    return null;
  }
  setStatus("חושב על תשובה…", "busy");
  const voice = selectedServerVoice(text);
  const response = await fetch("/api/reply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      language: languageEl.value,
      microphone: selectedMicLabel(),
      tts_voice: voice,
      tts_lang: languageEl.value === "he" ? "he-IL" : languageEl.value,
    }),
  });
  if (!response.ok) {
    throw new Error("reply failed");
  }
  const data = await response.json();
  setReply(data.reply || "");
  if (data.processing_ms) {
    perfEl.textContent = `reply ${Math.round(data.processing_ms)} ms · ${data.provider}`;
  }
  loadHistory();
  return data;
}

async function speakText(text, historyId = null) {
  if (!voiceReplyToggle.checked || !text) {
    return null;
  }

  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }

  const voice = selectedServerVoice(text);
  const language = looksHebrew(text) ? "he" : languageEl.value;
  setStatus(`מדבר · ${voice}`, "busy");

  try {
    const response = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, language, voice }),
    });
    if (!response.ok) {
      throw new Error(`tts http ${response.status}`);
    }
    const engineVoice = response.headers.get("X-TTS-Voice") || voice;
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    currentAudio = audio;

    const meta = {
      tts_voice: engineVoice,
      tts_lang: language,
      tts_spoken: true,
      notes: "server_tts",
    };

    await new Promise((resolve, reject) => {
      audio.onended = () => resolve();
      audio.onerror = () => reject(new Error("audio playback failed"));
      audio.play().catch(reject);
    });

    URL.revokeObjectURL(url);
    currentAudio = null;
    if (historyId) {
      await reportTts(historyId, meta);
    }
    return meta;
  } catch (err) {
    console.error("server tts failed", err);
    const meta = {
      tts_voice: voice,
      tts_lang: language,
      tts_spoken: false,
      notes: `tts_error:${err.message || "unknown"}`,
    };
    if (historyId) {
      await reportTts(historyId, meta);
    }
    setStatus("שגיאה בהשמעת תשובה");
    return meta;
  }
}

async function answerFromTranscript(text) {
  if (!voiceReplyToggle.checked) {
    return;
  }
  const data = await requestReply(text);
  if (data?.reply) {
    await speakText(data.reply, data.history_id);
  }
}

async function ensureMicPermission() {
  try {
    const chosenId = microphoneEl.value;
    const audio =
      chosenId && chosenId !== "default" ? { deviceId: { ideal: chosenId } } : true;
    const probe = await navigator.mediaDevices.getUserMedia({ audio, video: false });
    probe.getTracks().forEach((track) => track.stop());
    micPermissionGranted = true;
    await sleep(120);
    return true;
  } catch (err) {
    console.warn("mic permission probe failed", err);
    setStatus(micErrorMessage(err));
    return false;
  }
}

async function refreshMicrophones({ requestPermission = false, preserveLabel = "" } = {}) {
  if (!navigator.mediaDevices?.enumerateDevices) {
    microphoneEl.innerHTML = '<option value="">אין תמיכה בבחירת מיקרופון</option>';
    return [];
  }

  const wantedLabel =
    preserveLabel || selectedMicLabel() || localStorage.getItem(MIC_LABEL_KEY) || "";

  if (requestPermission || !micPermissionGranted) {
    await ensureMicPermission();
  }

  let devices = (await navigator.mediaDevices.enumerateDevices()).filter(
    (device) => device.kind === "audioinput"
  );

  if (!devices.length || devices.every((d) => !d.label)) {
    for (let i = 0; i < 3 && (!devices.length || devices.every((d) => !d.label)); i += 1) {
      await sleep(200);
      if (!micPermissionGranted) {
        await ensureMicPermission();
      }
      devices = (await navigator.mediaDevices.enumerateDevices()).filter(
        (device) => device.kind === "audioinput"
      );
    }
  }

  const previousId = microphoneEl.value;
  microphoneEl.innerHTML = "";

  if (!devices.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "לא נמצאו מיקרופונים";
    microphoneEl.appendChild(option);
    setStatus("לא נמצא מיקרופון — חבר AirPods ולחץ רענון");
    return [];
  }

  const defaultOption = document.createElement("option");
  defaultOption.value = "default";
  defaultOption.textContent = "ברירת מחדל של המערכת";
  microphoneEl.appendChild(defaultOption);

  devices.forEach((device, index) => {
    const option = document.createElement("option");
    option.value = device.deviceId || `device-${index}`;
    option.textContent = device.label || `מיקרופון ${index + 1}`;
    microphoneEl.appendChild(option);
  });

  const byLabel = findDeviceByLabel(devices, wantedLabel);
  const preferred = preferredMicId(devices, wantedLabel);
  const nextValue =
    (byLabel && byLabel.deviceId) ||
    (previousId && [...microphoneEl.options].some((o) => o.value === previousId) && previousId) ||
    (preferred && [...microphoneEl.options].some((o) => o.value === preferred) && preferred) ||
    "default";
  microphoneEl.value = nextValue;
  rememberMicSelection(nextValue, selectedMicLabel() || wantedLabel);

  if (!conversationActive && !starting) {
    setStatus(`${devices.length} מיקרופונים זמינים`);
  }
  return devices;
}

function constraintsForDevice(deviceId) {
  const audio = {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  };
  if (deviceId && deviceId !== "default") {
    audio.deviceId = { exact: deviceId };
  }
  return { audio, video: false };
}

async function openMicrophoneStream() {
  const requestedLabel = selectedMicLabel() || localStorage.getItem(MIC_LABEL_KEY) || "";
  await refreshMicrophones({ requestPermission: true, preserveLabel: requestedLabel });

  const chosenId = microphoneEl.value;
  const chosenLabel = selectedMicLabel() || requestedLabel;
  if (!chosenId) {
    throw Object.assign(new Error("no microphone"), { name: "NotFoundError" });
  }

  let lastError = null;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const fresh = await refreshMicrophones({
      requestPermission: false,
      preserveLabel: chosenLabel,
    });
    const match = findDeviceByLabel(fresh, chosenLabel);
    const deviceId = match?.deviceId || (chosenId !== "default" ? chosenId : "");
    const constraints = constraintsForDevice(deviceId || "default");

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      const track = stream.getAudioTracks()[0];
      const openedLabel = track?.label || "";
      const openedId = track?.getSettings?.().deviceId || deviceId;

      if (chosenLabel && chosenLabel !== "ברירת מחדל של המערכת" && openedLabel) {
        if (!labelsMatch(openedLabel, chosenLabel)) {
          stream.getTracks().forEach((t) => t.stop());
          lastError = Object.assign(
            new Error(`opened ${openedLabel}, expected ${chosenLabel}`),
            { name: "OverconstrainedError" }
          );
          await sleep(250);
          continue;
        }
      }

      if (openedId && [...microphoneEl.options].some((o) => o.value === openedId)) {
        microphoneEl.value = openedId;
      }
      rememberMicSelection(microphoneEl.value, chosenLabel || openedLabel);
      return stream;
    } catch (err) {
      lastError = err;
      console.warn("getUserMedia exact attempt failed", constraints, err);
      await sleep(250);
    }
  }

  throw lastError || Object.assign(new Error("no microphone"), { name: "NotFoundError" });
}

function wireMicTrackWatchdogs(stream) {
  const track = stream.getAudioTracks()[0];
  if (!track) {
    return;
  }
  track.onended = async () => {
    if (!conversationActive) {
      return;
    }
    console.warn("mic track ended; reacquiring");
    setStatus("מחבר מחדש את המיקרופון…", "busy");
    await ensureLiveMic(true);
  };
}

async function setupCapture() {
  mediaStream = await openMicrophoneStream();
  micPermissionGranted = true;
  wireMicTrackWatchdogs(mediaStream);

  audioContext = new AudioContext();
  if (audioContext.state === "suspended") {
    await audioContext.resume();
  }

  source = audioContext.createMediaStreamSource(mediaStream);
  muteNode = audioContext.createGain();
  muteNode.gain.value = 0;

  try {
    await audioContext.audioWorklet.addModule("/static/pcm-processor.js?v=8");
    workletNode = new AudioWorkletNode(audioContext, "pcm-processor");
    workletNode.port.onmessage = (event) => {
      handleAudioFrame(event.data);
    };
    source.connect(workletNode);
    workletNode.connect(muteNode);
    muteNode.connect(audioContext.destination);
  } catch (err) {
    console.warn("AudioWorklet unavailable, falling back to ScriptProcessor", err);
    processorFallback = audioContext.createScriptProcessor(4096, 1, 1);
    processorFallback.onaudioprocess = (event) => {
      handleAudioFrame(event.inputBuffer.getChannelData(0));
    };
    source.connect(processorFallback);
    processorFallback.connect(muteNode);
    muteNode.connect(audioContext.destination);
  }
}

async function teardownCapture() {
  if (workletNode) {
    workletNode.port.onmessage = null;
    workletNode.disconnect();
    workletNode = null;
  }
  if (processorFallback) {
    processorFallback.onaudioprocess = null;
    processorFallback.disconnect();
    processorFallback = null;
  }
  if (source) {
    source.disconnect();
    source = null;
  }
  if (muteNode) {
    muteNode.disconnect();
    muteNode = null;
  }
  if (audioContext) {
    await audioContext.close().catch(() => {});
    audioContext = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
    mediaStream = null;
  }
  drawLevel(0);
}

async function ensureLiveMic(force = false) {
  const track = mediaStream?.getAudioTracks?.()[0];
  const alive = track && track.readyState === "live" && track.enabled;
  if (!force && alive && audioContext && audioContext.state !== "closed") {
    if (audioContext.state === "suspended") {
      await audioContext.resume();
    }
    return;
  }
  await teardownCapture();
  await sleep(200);
  await setupCapture();
}

function connectSocket() {
  return new Promise((resolve, reject) => {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${protocol}://${location.host}/ws/transcribe`);
    socket.binaryType = "arraybuffer";

    const onError = () => reject(new Error("websocket failed"));

    socket.addEventListener("open", () => {
      socket.send(
        JSON.stringify({ type: "config", language: languageEl.value, partials: false })
      );
      resolve(socket);
    });
    socket.addEventListener("error", onError);

    socket.addEventListener("message", (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "ready") {
        if (conversationActive && phase === "listening") {
          setStatus("ממתין לדיבור…", "live");
        }
        return;
      }
      if (msg.type === "partial" || msg.type === "final") {
        if (msg.text) {
          setTranscript(msg.text);
        } else if (msg.type === "final") {
          // keep previous partial if final is empty
          if (!latestTranscript) {
            setTranscript("", { emptyHint: true });
          }
        }
        if (msg.processing_ms) {
          const rms = typeof msg.rms === "number" ? ` · rms ${msg.rms.toFixed(3)}` : "";
          perfEl.textContent = `${Math.round(msg.processing_ms)} ms · RTF ${msg.realtime_factor}${rms}`;
        }
        if (msg.type === "final" && awaitingFinal) {
          awaitingFinal = false;
          const text = msg.text || latestTranscript || "";
          const waiters = finalWaiters.splice(0, finalWaiters.length);
          waiters.forEach((fn) => fn(text));
        } else if (msg.type === "partial" && phase === "speaking") {
          setStatus("שומע אותך…", "live");
        }
        return;
      }
      if (msg.type === "error") {
        setStatus(msg.message || "שגיאה");
      }
    });

    socket.addEventListener("close", () => {
      if (conversationActive) {
        setStatus("החיבור נסגר — מנסה מחדש…", "busy");
        reconnectSocket();
      }
    });
  });
}

async function reconnectSocket() {
  if (!conversationActive) {
    return;
  }
  try {
    ws = await connectSocket();
    setStatus("ממתין לדיבור…", "live");
  } catch (err) {
    console.error(err);
    setStatus("שגיאת חיבור");
  }
}

async function playGreeting() {
  const lang = languageEl.value || "he";
  const greeting = GREETINGS[lang] || GREETINGS.he;
  setReply(greeting);
  setSpeakCue("הבוט מברך אותך — עוד רגע אפשר לדבר", "busy");
  setStatus("מברך…", "busy");
  phase = "greeting";
  // Always speak the intro, even if auto-reply toggle is off.
  const previous = voiceReplyToggle.checked;
  voiceReplyToggle.checked = true;
  try {
    await speakText(greeting);
  } finally {
    voiceReplyToggle.checked = previous;
  }
}

async function startConversation() {
  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }
  starting = true;
  phase = "starting";
  conversationActive = true;
  toggleBtn.setAttribute("aria-pressed", "true");
  micLabel.textContent = "סיים שיחה";
  microphoneEl.disabled = true;
  refreshMicsBtn.disabled = true;

  setStatus("מכין את השיחה…", "busy");
  setSpeakCue("מתחבר למיקרופון ומכין את הקול — אל תדבר עדיין", "busy");
  setReply("", { placeholderText: true });
  setTranscript("", { placeholderText: false });
  transcriptEl.classList.add("placeholder");
  transcriptEl.textContent = "התמליל יופיע כאן בזמן שאתה מדבר…";
  placeholder = true;

  try {
    await refreshMicrophones({
      requestPermission: true,
      preserveLabel: selectedMicLabel() || localStorage.getItem(MIC_LABEL_KEY) || "",
    });
    if (![...microphoneEl.options].some((o) => o.value)) {
      throw Object.assign(new Error("no microphone"), { name: "NotFoundError" });
    }

    setSpeakCue("פותח חיבור ומפעיל האזנה…", "busy");
    ws = await connectSocket();
    await setupCapture();

    if (!conversationActive) {
      return;
    }

    await playGreeting();

    if (!conversationActive) {
      return;
    }

    await sleep(200);
    resetVadForListen();
    setSpeakCue("אפשר לדבר עכשיו", "ready");
    setStatus("מקשיב — דבר כשאתה מוכן", "live");
  } finally {
    starting = false;
  }
}

async function stopConversation() {
  conversationActive = false;
  phase = "idle";
  sendingUtterance = false;
  awaitingFinal = false;
  finalWaiters.splice(0, finalWaiters.length).forEach((fn) => fn(latestTranscript || ""));

  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }

  toggleBtn.setAttribute("aria-pressed", "false");
  micLabel.textContent = "התחל שיחה";
  microphoneEl.disabled = false;
  refreshMicsBtn.disabled = false;
  setStatus("מסיים…", "busy");

  await teardownCapture();

  if (ws && ws.readyState === WebSocket.OPEN) {
    try {
      ws.send(JSON.stringify({ type: "reset" }));
    } catch (_) {
      // ignore
    }
    ws.close();
    ws = null;
  }

  await refreshMicrophones({
    requestPermission: true,
    preserveLabel: localStorage.getItem(MIC_LABEL_KEY) || "",
  });
  setSpeakCue("לחץ התחל שיחה — הבוט יברך אותך ואז אפשר לדבר");
  setStatus("הושלם");
}

toggleBtn.addEventListener("click", async () => {
  try {
    if (conversationActive) {
      await stopConversation();
    } else {
      await startConversation();
    }
  } catch (err) {
    console.error(err);
    setStatus(micErrorMessage(err));
    conversationActive = false;
    starting = false;
    phase = "idle";
    toggleBtn.setAttribute("aria-pressed", "false");
    micLabel.textContent = "התחל שיחה";
    microphoneEl.disabled = false;
    refreshMicsBtn.disabled = false;
    await teardownCapture();
    if (ws) {
      ws.close();
      ws = null;
    }
  }
});

languageEl.addEventListener("change", () => {
  populateVoices();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "config", language: languageEl.value }));
  }
});

microphoneEl.addEventListener("change", () => {
  rememberMicSelection(microphoneEl.value, selectedMicLabel());
});

voiceSelect.addEventListener("change", () => {
  if (voiceSelect.value) {
    localStorage.setItem(VOICE_STORAGE_KEY, voiceSelect.value);
  } else {
    localStorage.removeItem(VOICE_STORAGE_KEY);
  }
});

voiceReplyToggle.addEventListener("change", () => {
  localStorage.setItem(REPLY_TOGGLE_KEY, voiceReplyToggle.checked ? "1" : "0");
  if (!voiceReplyToggle.checked && currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }
});

refreshMicsBtn.addEventListener("click", async () => {
  refreshMicsBtn.disabled = true;
  try {
    await refreshMicrophones({
      requestPermission: true,
      preserveLabel: localStorage.getItem(MIC_LABEL_KEY) || "",
    });
  } finally {
    refreshMicsBtn.disabled = conversationActive;
  }
});

refreshHistoryBtn.addEventListener("click", () => {
  loadHistory();
});

if (navigator.mediaDevices?.addEventListener) {
  navigator.mediaDevices.addEventListener("devicechange", () => {
    if (!conversationActive && !starting) {
      refreshMicrophones({
        requestPermission: false,
        preserveLabel: localStorage.getItem(MIC_LABEL_KEY) || "",
      });
    }
  });
}

populateVoices();
transcriptEl.classList.add("placeholder");
replyEl.classList.add("placeholder");
drawLevel(0);
refreshMicrophones({ requestPermission: false });
loadHistory();

/* ---- Live PBX call transcripts ---- */
const liveCallsStatus = document.getElementById("liveCallsStatus");
const liveCallsEmpty = document.getElementById("liveCallsEmpty");
const liveCallsList = document.getElementById("liveCallsList");
const liveCallCards = new Map();
let liveCallsWs = null;
let liveCallsRetryMs = 1500;

function setLiveCallsStatus(text, mode = "") {
  if (!liveCallsStatus) return;
  liveCallsStatus.textContent = text;
  liveCallsStatus.className = mode ? `status ${mode}` : "status";
}

const callDetailDialog = document.getElementById("callDetailDialog");
const callDetailTitle = document.getElementById("callDetailTitle");
const callDetailMeta = document.getElementById("callDetailMeta");
const callDetailAudio = document.getElementById("callDetailAudio");
const callDetailSpeakers = document.getElementById("callDetailSpeakers");
const callDetailRaw = document.getElementById("callDetailRaw");
const retranscribeBtn = document.getElementById("retranscribeBtn");
const callDetailRetranscribeStatus = document.getElementById(
  "callDetailRetranscribeStatus"
);
let activeCallDetailId = "";
let activeCallDetailTurns = [];
let unbindKaraoke = null;

function stopKaraokeSync() {
  if (typeof unbindKaraoke === "function") {
    try {
      unbindKaraoke();
    } catch (_) {
      /* ignore */
    }
  }
  unbindKaraoke = null;
}

function startKaraokeSync() {
  stopKaraokeSync();
  if (!callDetailAudio || !callDetailSpeakers) return;
  unbindKaraoke = bindMixedAudioKaraoke({
    audioRoot: callDetailAudio,
    speakersRoot: callDetailSpeakers,
    getTurns: () => activeCallDetailTurns,
  });
}

function speakerLabel(speaker, names) {
  const given = names && names[speaker];
  if (given) return given;
  if (speaker === "caller") return "לקוח";
  if (speaker === "agent") return "נציג";
  return "משולב";
}

function formatDateTime(value, timeZone = "Asia/Jerusalem") {
  if (value == null || value === "") return "";
  const raw = String(value).trim();
  const dt = new Date(raw);
  if (Number.isNaN(dt.getTime())) return raw;
  try {
    return new Intl.DateTimeFormat("he-IL", {
      timeZone: timeZone || "Asia/Jerusalem",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(dt);
  } catch (_) {
    return dt.toLocaleString("he-IL", { hour12: false });
  }
}

function renderCallDetail(call, callId) {
  call.speaker_names = speakerNamesFromCall(call);
  const id = call.call_id || callId;
  activeCallDetailId = id;
  const who = call.caller || call.source_phone || call.channel || id;
  callDetailTitle.textContent = who;
  callDetailMeta.textContent = [
    formatDateTime(call.started_at, call.display_timezone),
    call.connected_line ? `שלוחה/יעד ${call.connected_line}` : "",
    call.status || "",
    (call.speakers || []).map(speakerLabel).join(" · "),
  ]
    .filter(Boolean)
    .join(" · ");

  const audio = call.audio || {};
  const kinds = [
    ["mixed", "הקלטה מלאה"],
    ["caller", "ערוץ לקוח"],
    ["agent", "ערוץ נציג"],
  ];
  const hasAudio = Boolean(audio.mixed || audio.caller || audio.agent);
  if (retranscribeBtn) {
    retranscribeBtn.disabled = !hasAudio;
    retranscribeBtn.title = hasAudio
      ? "תמלול מחדש לפי ערוץ לקוח/נציג (הפרדת דוברים)"
      : "אין הקלטה מקומית לתמלול מחדש";
  }
  callDetailAudio.innerHTML = kinds
    .filter(([k]) => audio[k])
    .map(([k, label]) =>
      callPlayerMarkup(label, `/api/calls/${encodeURIComponent(id)}/audio/${k}`)
    )
    .join("") ||
    `<p class="live-empty">ההקלטה המקומית תישמר בסיום השיחה לשיפור תמלול לאורך זמן.</p>`;
  bindCallPlayers(callDetailAudio);

  const segments = Array.isArray(call.segments) ? call.segments : [];
  if (segments.length) {
    const turns = [];
    for (const seg of segments) {
      const speaker = seg.speaker || "mixed";
      const text = (seg.text || "").trim();
      if (!text) continue;
      const last = turns[turns.length - 1];
      const isFinal = !!seg.final;
      const reviewed = seg.source === "correction";
      const loose = reviewed || !Array.isArray(seg.loose) ? [] : seg.loose;
      const reviewedText = reviewed ? text : "";
      if (last && last.speaker === speaker) {
        if (!isFinal && !last.final) {
          last.text = text;
          last.t1 = seg.t1 ?? last.t1;
          last.loose = loose;
          last.reviewedText = reviewedText;
        } else if (isFinal && last.final) {
          last.text = `${last.text} ${text}`.trim();
          last.t1 = seg.t1 ?? last.t1;
          last.loose = mergeLoose(last.loose, loose);
          last.reviewedText = [last.reviewedText, reviewedText].filter(Boolean).join(" ");
        } else if (isFinal && !last.final) {
          last.text = text;
          last.final = true;
          last.t1 = seg.t1 ?? last.t1;
          last.loose = loose;
          last.reviewedText = reviewedText;
        } else {
          turns.push({ speaker, text, t0: seg.t0, t1: seg.t1, final: isFinal, loose, reviewedText });
        }
      } else {
        turns.push({ speaker, text, t0: seg.t0, t1: seg.t1, final: isFinal, loose, reviewedText });
      }
    }
    for (const turn of turns) {
      const reviewedText = String(turn.reviewedText || "");
      if (!reviewedText || !Array.isArray(turn.loose)) continue;
      turn.loose = turn.loose.filter((mark) => {
        const token = String(typeof mark === "string" ? mark : mark?.text || "").trim();
        return token && !reviewedText.includes(token);
      });
    }
    activeCallDetailTurns = turns;
    callDetailSpeakers.innerHTML = turns
      .map(
        (t, index) => `
        <article class="speaker-turn ${t.speaker}" data-turn-index="${index}" data-t0="${t.t0 ?? ""}" data-t1="${t.t1 ?? ""}">
          <div class="who">${speakerLabel(t.speaker, call.speaker_names)}${t.t0 != null ? ` · ${Number(t.t0).toFixed(1)}s` : ""}</div>
          <p dir="auto">${highlightLoose(t.text, t.loose, (value) =>
            String(value ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;")
          )}</p>
        </article>`
      )
      .join("");
  } else {
    activeCallDetailTurns = [];
    const text = call.text || call.final_text || call.partial_text || "";
    callDetailSpeakers.innerHTML = text
      ? `<article class="speaker-turn mixed"><div class="who">משולב</div><p dir="auto">${String(text).replace(/</g, "&lt;")}</p></article>`
      : `<p class="live-empty">אין תמליל עדיין.</p>`;
  }
  callDetailRaw.textContent = call.text || call.final_text || call.partial_text || "";
  startKaraokeSync();
}

callDetailDialog?.addEventListener("close", () => {
  stopKaraokeSync();
});

async function openCallDetail(callId) {
  if (!callDetailDialog || !callId) return;
  stopKaraokeSync();
  activeCallDetailId = callId;
  activeCallDetailTurns = [];
  callDetailTitle.textContent = "טוען שיחה…";
  callDetailMeta.textContent = "";
  if (callDetailRetranscribeStatus) callDetailRetranscribeStatus.textContent = "";
  callDetailAudio.innerHTML = "";
  callDetailSpeakers.innerHTML = `<p class="live-empty">טוען תמליל מלא…</p>`;
  callDetailRaw.textContent = "";
  callDetailDialog.showModal();
  try {
    const res = await fetch(`/api/calls/live/${encodeURIComponent(callId)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const call = await res.json();
    renderCallDetail(call, callId);
  } catch (err) {
    callDetailSpeakers.innerHTML = `<p class="live-empty">לא ניתן לפתוח את השיחה.</p>`;
  }
}

async function retranscribeActiveCall() {
  if (!activeCallDetailId || !retranscribeBtn) return;
  retranscribeBtn.disabled = true;
  if (callDetailRetranscribeStatus) {
    callDetailRetranscribeStatus.textContent = "מתמלל מחדש מההקלטה המקומית…";
  }
  try {
    const res = await fetch(
      `/api/calls/${encodeURIComponent(activeCallDetailId)}/retranscribe`,
      { method: "POST" }
    );
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(detail || `HTTP ${res.status}`);
    }
    const result = await res.json();
    renderCallDetail(
      {
        call_id: result.call_id || activeCallDetailId,
        text: result.text,
        final_text: result.text,
        segments: result.segments || [],
        audio: result.audio || {},
        speakers: ["mixed"],
        status: "ended",
        ...(result.manifest || {}),
      },
      activeCallDetailId
    );
    if (callDetailRetranscribeStatus) {
      const ms = result.processing_ms != null ? ` · ${Math.round(result.processing_ms)}ms` : "";
      callDetailRetranscribeStatus.textContent = `תמלול מחדש הושלם${ms}`;
    }
  } catch (err) {
    if (callDetailRetranscribeStatus) {
      callDetailRetranscribeStatus.textContent = "תמלול מחדש נכשל — נסה שוב.";
    }
    retranscribeBtn.disabled = false;
  }
}

retranscribeBtn?.addEventListener("click", (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  retranscribeActiveCall();
});

function renderLiveCall(call) {
  if (!liveCallsList || !call?.call_id) return;
  liveCallsEmpty?.classList.add("hidden");
  if (liveCallsEmpty) liveCallsEmpty.style.display = "none";

  let card = liveCallCards.get(call.call_id);
  if (!card) {
    card = document.createElement("article");
    card.className = "live-call";
    card.dataset.callId = call.call_id;
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.innerHTML = `
      <div class="live-call-meta">
        <span class="live-call-who"></span>
        <span class="live-call-state"></span>
      </div>
      <p class="live-call-text pending" dir="auto"></p>
      <p class="live-call-hint">לחץ לפתיחת תמליל מלא + דוברים + הקלטה מקומית</p>
    `;
    card.addEventListener("click", () => openCallDetail(call.call_id));
    card.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openCallDetail(call.call_id);
      }
    });
    liveCallsList.prepend(card);
    liveCallCards.set(call.call_id, card);
  }

  const who = card.querySelector(".live-call-who");
  const state = card.querySelector(".live-call-state");
  const textEl = card.querySelector(".live-call-text");
  const caller = call.caller || call.channel || call.call_id;
  const dest = call.connected_line ? ` → ${call.connected_line}` : "";
  who.textContent = `${caller}${dest}`;
  state.textContent =
    call.status === "live"
      ? "חי"
      : call.status === "ended"
        ? "הסתיים"
        : call.status === "error"
          ? "שגיאה"
          : "מתחיל…";
  const text = call.preview || call.text || call.partial_text || call.final_text || "";
  if (text) {
    textEl.textContent = text;
    textEl.classList.remove("pending");
  } else {
    textEl.textContent = "מקשיב לשיחה…";
    textEl.classList.add("pending");
  }
}

function applyLiveSnapshot(calls) {
  if (!Array.isArray(calls) || !calls.length) {
    if (liveCallsEmpty) liveCallsEmpty.style.display = "";
    return;
  }
  for (const call of calls) renderLiveCall(call);
}

let livePollTimer = null;

function handleLiveMessage(msg) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "snapshot") {
    applyLiveSnapshot(msg.calls || []);
    const n = (msg.calls || []).filter((c) => c.status === "live" || c.status === "starting").length;
    setLiveCallsStatus(n ? `${n} שיחות חיות` : "ממתין לשיחות", "live");
  } else if (msg.type === "call_started" || msg.type === "call_live" || msg.type === "call_ended") {
    renderLiveCall(msg.call);
    if (msg.type === "call_ended") {
      setLiveCallsStatus("שיחה הסתיימה — ממתין להבא", "live");
    } else {
      setLiveCallsStatus("שיחה חיה", "live");
    }
  } else if (msg.type === "partial" || msg.type === "final") {
    renderLiveCall(msg.call || { call_id: msg.call_id, text: msg.text, status: "live" });
    setLiveCallsStatus("מתמלל בזמן אמת", "live");
  }
}

let liveWsAuthFailed = false;
let liveWsReconnectTimer = null;

async function pollLiveCallsOnce() {
  try {
    const res = await fetch("/api/calls/live", { credentials: "same-origin" });
    if (res.status === 401) {
      markLiveAuthFailed();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    handleLiveMessage({ type: "snapshot", calls: data.items || [] });
  } catch (_) {
    setLiveCallsStatus("ממתין לשרת…", "busy");
  }
}

function startLivePolling() {
  if (livePollTimer || liveWsAuthFailed) return;
  setLiveCallsStatus("שידור חי דרך HTTP…", "busy");
  pollLiveCallsOnce();
  livePollTimer = setInterval(pollLiveCallsOnce, 1500);
}

function stopLivePolling() {
  if (!livePollTimer) return;
  clearInterval(livePollTimer);
  livePollTimer = null;
}

function scheduleLiveWsReconnect(delayMs) {
  if (liveWsReconnectTimer || liveWsAuthFailed) return;
  liveWsReconnectTimer = setTimeout(() => {
    liveWsReconnectTimer = null;
    connectLiveCallsWs();
  }, delayMs);
}

function markLiveAuthFailed() {
  liveWsAuthFailed = true;
  stopLivePolling();
  if (liveWsReconnectTimer) {
    clearTimeout(liveWsReconnectTimer);
    liveWsReconnectTimer = null;
  }
  try {
    liveCallsWs?.close();
  } catch (_) {}
  goLogin("/");
}

async function connectLiveCallsWs() {
  if (!liveCallsStatus || liveWsAuthFailed) return;
  const session = await refreshSession();
  if (!session.ok) {
    markLiveAuthFailed();
    return;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/live-calls`;
  setLiveCallsStatus("מתחבר ל-PBX…", "busy");
  try {
    liveCallsWs?.close();
  } catch (_) {}
  let opened = false;
  liveCallsWs = new WebSocket(url);
  liveCallsWs.addEventListener("open", () => {
    opened = true;
    liveCallsRetryMs = 1500;
    liveWsAuthFailed = false;
    stopLivePolling();
    setLiveCallsStatus("ממתין לשיחות", "live");
    liveCallsWs.send(JSON.stringify({ type: "ping" }));
  });
  liveCallsWs.addEventListener("message", (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (_) {
      return;
    }
    handleLiveMessage(msg);
  });
  liveCallsWs.addEventListener("close", async (ev) => {
    if (liveWsAuthFailed) return;
    // 4401 / never-opened (HTTP 403 reject) → session missing on this host
    if (ev.code === 4401 || !opened) {
      const again = await refreshSession();
      if (!again.ok) {
        markLiveAuthFailed();
        return;
      }
    }
    startLivePolling();
    setLiveCallsStatus("נותק — מתחבר מחדש…", "busy");
    scheduleLiveWsReconnect(liveCallsRetryMs);
    liveCallsRetryMs = Math.min(liveCallsRetryMs * 1.6, 10000);
  });
  liveCallsWs.addEventListener("error", () => {
    try {
      liveCallsWs.close();
    } catch (_) {}
  });
}

document.getElementById("logoutBtn")?.addEventListener("click", async () => {
  stopSessionKeepAlive();
  liveWsAuthFailed = true;
  stopLivePolling();
  try {
    liveCallsWs?.close();
  } catch (_) {}
  try {
    await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
  } catch (_) {
    /* still leave */
  }
  goLogin("/");
});

startSessionKeepAlive({ onSessionExpired: () => markLiveAuthFailed() });
connectLiveCallsWs();
