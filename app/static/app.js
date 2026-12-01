const $ = (id) => document.getElementById(id);
const liveVideo = $("liveVideo");
const overlay = $("liveOverlay");
const frameCanvas = $("frameCanvas");
const context = overlay.getContext("2d");
let mode = "live";
let cameraStream = null;
let socket = null;
let frameTimer = null;
let currentState = "MONITORING";
let toastTimer = null;

function toast(message) {
  const node = $("toast");
  node.textContent = message;
  node.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove("show"), 3200);
}

function timeLabel(seconds) {
  const value = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function addTimeline(state, label, seconds = Date.now() / 1000, note = "") {
  const list = $("timelineList");
  list.querySelector(".timeline-empty")?.remove();
  const item = document.createElement("div");
  item.className = `timeline-item${state === "FALL" ? " alert" : ""}`;
  const time = document.createElement("time");
  time.textContent = typeof seconds === "number" && seconds < 1000000000
    ? timeLabel(seconds)
    : new Date(seconds * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const track = document.createElement("span");
  track.className = "timeline-track";
  track.innerHTML = "<i></i>";
  const copy = document.createElement("span");
  copy.className = "timeline-copy";
  const title = document.createElement("b");
  title.textContent = label;
  const detail = document.createElement("small");
  detail.textContent = note || (state === "FALL" ? "E1 classifier crossed the configured threshold" : "Classifier state changed");
  copy.append(title, detail);
  item.append(time, track, copy);
  list.prepend(item);
}

function updateState(data) {
  const state = data.classifier_label || data.state || "COLLECTING WINDOW";
  const title = $("stateTitle");
  const description = $("stateDescription");
  const icon = $("stateIcon");
  const card = $("stateCard");
  const poseQuality = data.pose_quality ?? data.valid_pose_fraction;
  const quality = Math.max(0, Math.min(100, Math.round((poseQuality || 0) * 100)));
  $("qualityValue").textContent = poseQuality == null ? "—" : `${quality}%`;
  $("qualityMeter").style.width = `${quality}%`;
  $("scoreValue").textContent = data.classifier_score == null ? "—" : data.classifier_score.toFixed(3);
  $("thresholdValue").textContent = data.classifier_threshold == null ? "—" : Number(data.classifier_threshold).toFixed(3);
  icon.classList.toggle("suspected", state === "COLLECTING WINDOW" || state === "INSUFFICIENT POSE");
  icon.classList.toggle("confirmed", state === "FALL");
  card.dataset.state = state;
  if (state === "FALL") {
    title.textContent = "Fall classified";
    description.textContent = `E1 score ${Number(data.classifier_score).toFixed(3)} is at or above the threshold.`;
    $("alertBanner").classList.add("visible");
  } else if (state === "COLLECTING WINDOW") {
    title.textContent = "Collecting pose window";
    description.textContent = "The E1 classifier needs a complete 64-frame window.";
    $("alertBanner").classList.remove("visible");
  } else if (state === "INSUFFICIENT POSE") {
    title.textContent = "Pose not sufficient";
    description.textContent = "The current window does not contain enough valid pose data.";
    $("alertBanner").classList.remove("visible");
  } else {
    title.textContent = "No fall classified";
    description.textContent = "The E1 window score is below the configured threshold.";
    $("alertBanner").classList.remove("visible");
  }
  if (state !== currentState) {
    addTimeline(state, state === "FALL" ? "Fall window classified" : state,
      Date.now() / 1000, data.classifier_score == null ? "Waiting for a valid model window" : `E1 score ${data.classifier_score.toFixed(3)} · threshold ${Number(data.classifier_threshold).toFixed(3)}`);
    currentState = state;
  }
}

function drawPose(data) {
  if (!overlay.width || !data.keypoints?.length) {
    context.clearRect(0, 0, overlay.width, overlay.height);
    return;
  }
  const sourceW = frameCanvas.width;
  const sourceH = frameCanvas.height;
  const scale = Math.min(overlay.width / sourceW, overlay.height / sourceH);
  const offsetX = (overlay.width - sourceW * scale) / 2;
  const offsetY = (overlay.height - sourceH * scale) / 2;
  const pts = data.keypoints;
  const scores = data.scores || [];
  const edges = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
  const alert = data.state === "FALL";
  context.clearRect(0, 0, overlay.width, overlay.height);
  context.lineWidth = Math.max(2, overlay.width / 400);
  context.strokeStyle = alert ? "#ff785f" : "#b9ed68";
  context.fillStyle = "#efffd5";
  const xy = (p) => [offsetX + p[0] * scale, offsetY + p[1] * scale];
  for (const [a, b] of edges) {
    if ((scores[a] || 0) < .25 || (scores[b] || 0) < .25) continue;
    const [ax, ay] = xy(pts[a]);
    const [bx, by] = xy(pts[b]);
    context.beginPath(); context.moveTo(ax, ay); context.lineTo(bx, by); context.stroke();
  }
  pts.forEach((point, index) => {
    if ((scores[index] || 0) < .25) return;
    const [x, y] = xy(point);
    context.beginPath(); context.arc(x, y, Math.max(2, overlay.width / 220), 0, Math.PI * 2); context.fill();
  });
}

function stopCamera() {
  clearInterval(frameTimer);
  frameTimer = null;
  if (socket) { socket.close(); socket = null; }
  if (cameraStream) { cameraStream.getTracks().forEach((track) => track.stop()); cameraStream = null; }
  liveVideo.pause();
  liveVideo.srcObject = null;
  liveVideo.classList.remove("active");
  overlay.classList.remove("active");
  context.clearRect(0, 0, overlay.width, overlay.height);
  $("cameraButton").innerHTML = '<span class="button-dot"></span> Start monitoring';
  $("sourceLabel").textContent = "NO SOURCE";
  $("viewSubhead").textContent = "Choose a camera or video source";
  $("stageEmpty").classList.remove("hidden");
  $("stateTitle").textContent = "Standing by";
  $("stateDescription").textContent = "Start monitoring to read the pose stream.";
  $("qualityValue").textContent = "—";
  $("qualityMeter").style.width = "0";
  $("scoreValue").textContent = "—";
  $("thresholdValue").textContent = "—";
}

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    liveVideo.srcObject = cameraStream;
    await liveVideo.play();
    liveVideo.classList.add("active");
    overlay.width = liveVideo.videoWidth;
    overlay.height = liveVideo.videoHeight;
    overlay.classList.add("active");
    $("resultVideo").classList.remove("active");
    $("stageEmpty").classList.add("hidden");
    $("sourceLabel").textContent = "LIVE CAMERA";
    $("viewSubhead").textContent = "Live pose stream · sampled at 5 frames / second; model window is 2.56 seconds";
    $("fpsLabel").textContent = "5 FPS INPUT · 25 FPS MODEL";
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/api/live`);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => {
      $("cameraButton").innerHTML = "■ Stop monitoring";
      const canvas = frameCanvas.getContext("2d");
      frameTimer = setInterval(() => {
        if (!socket || socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > 256 * 1024 || liveVideo.readyState < 2) return;
        const ratio = Math.min(1, 640 / liveVideo.videoWidth);
        frameCanvas.width = Math.round(liveVideo.videoWidth * ratio);
        frameCanvas.height = Math.round(liveVideo.videoHeight * ratio);
        canvas.drawImage(liveVideo, 0, 0, frameCanvas.width, frameCanvas.height);
        frameCanvas.toBlob(async (blob) => {
          if (blob && socket?.readyState === WebSocket.OPEN) socket.send(await blob.arrayBuffer());
        }, "image/jpeg", .72);
      }, 200);
    };
    socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.error) { toast(data.error); return; }
      updateState(data);
      drawPose(data);
    };
    socket.onerror = () => toast("Could not connect to the local pose server.");
    socket.onclose = () => {
      if (cameraStream) toast("Live analysis connection closed.");
    };
    currentState = "MONITORING";
  } catch (error) {
    stopCamera();
    toast(error.name === "NotAllowedError" ? "Allow camera access in your browser to start." : error.message);
  }
}

function switchMode(next) {
  if (mode === next) return;
  stopCamera();
  mode = next;
  document.querySelectorAll(".mode-button").forEach((button) => {
    const active = button.dataset.mode === next;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  $("liveControls").classList.toggle("hidden", next !== "live");
  $("fileControls").classList.toggle("hidden", next !== "file");
  $("resultVideo").classList.remove("active");
  $("stageEmpty").classList.remove("hidden");
  $("sourceLabel").textContent = "NO SOURCE";
  $("viewSubhead").textContent = next === "live" ? "Choose a camera or video source" : "Upload a recording for annotated review";
}

function formatBytes(bytes) {
  return bytes > 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
}

function selectFile(file) {
  if (!file) return;
  if (file.size > 200 * 1024 * 1024) { toast("Video upload limit is 200 MB."); return; }
  const preview = $("resultVideo");
  preview.src = URL.createObjectURL(file);
  preview.classList.add("active");
  $("stageEmpty").classList.add("hidden");
  $("sourceLabel").textContent = "VIDEO PREVIEW";
  $("viewSubhead").textContent = "Ready to analyze · source is removed after processing";
  $("selectedFile").textContent = `${file.name} · ${formatBytes(file.size)}`;
  $("fileDrop").classList.add("hidden");
  $("fileActions").classList.remove("hidden");
  $("alertBanner").classList.remove("visible");
  currentState = "MONITORING";
}

function analyzeFile() {
  const file = $("fileInput").files[0];
  if (!file) return;
  const button = $("analyzeButton");
  button.disabled = true;
  button.textContent = "Analyzing…";
  $("progressWrap").classList.remove("hidden");
  $("progressLabel").textContent = "Uploading video…";
  $("progressValue").textContent = "0%";
  $("progressFill").style.width = "0%";
  const request = new XMLHttpRequest();
  request.open("POST", "/api/analyze");
  request.upload.onprogress = (event) => {
    if (!event.lengthComputable) return;
    const pct = Math.round(event.loaded / event.total * 70);
    $("progressValue").textContent = `${pct}%`;
    $("progressFill").style.width = `${pct}%`;
  };
  request.upload.onload = () => {
    $("progressLabel").textContent = "Extracting pose and classifying E1 windows…";
    $("progressValue").textContent = "70%";
    $("progressFill").style.width = "70%";
  };
  request.onload = () => {
    button.disabled = false;
    button.innerHTML = 'Analyze video <span>→</span>';
    if (request.status < 200 || request.status >= 300) {
      let message = "Analysis failed. Check that the pose model is installed.";
      try { message = JSON.parse(request.responseText).detail || message; } catch (_) {}
      $("progressWrap").classList.add("hidden");
      toast(message);
      return;
    }
    const result = JSON.parse(request.responseText);
    $("progressValue").textContent = "100%";
    $("progressFill").style.width = "100%";
    $("progressLabel").textContent = "Analysis complete";
    const preview = $("resultVideo");
    preview.src = result.video_url;
    preview.load();
    preview.classList.add("active");
    $("liveVideo").classList.remove("active");
    $("liveOverlay").classList.remove("active");
    $("stageEmpty").classList.add("hidden");
    $("sourceLabel").textContent = "ANALYZED VIDEO";
    $("viewSubhead").textContent = `${result.frames} frames · ${result.duration_s}s · annotated playback`;
    $("fpsLabel").textContent = `${result.fps} FPS SOURCE`;
    $("qualityValue").textContent = `${Math.round(result.pose_frames / Math.max(result.frames, 1) * 100)}% frames with pose`;
    $("qualityMeter").style.width = `${Math.min(100, result.pose_frames / Math.max(result.frames, 1) * 100)}%`;
    $("stateTitle").textContent = result.confirmed_falls ? "Fall classified" : "Review complete";
    $("stateDescription").textContent = result.confirmed_falls
      ? `${result.confirmed_falls} fall event(s) crossed the E1 threshold (${Number(result.classifier_threshold).toFixed(3)}).`
      : `No E1 window crossed the threshold (${Number(result.classifier_threshold).toFixed(3)}).`;
    $("scoreValue").textContent = "—";
    $("thresholdValue").textContent = Number(result.classifier_threshold).toFixed(3);
    $("timelineList").innerHTML = "";
    if (!result.events.length) addTimeline("NO FALL", "No fall classified", 0, `${result.windows_scored} E1 windows scored`);
    result.events.forEach((event) => addTimeline(event.state, event.label, event.time_s, `E1 score ${Number(event.score).toFixed(3)} · threshold ${Number(result.classifier_threshold).toFixed(3)}`));
    $("alertBanner").classList.toggle("visible", result.confirmed_falls > 0);
    currentState = result.confirmed_falls ? "FALL" : "NO FALL";
    setTimeout(() => $("progressWrap").classList.add("hidden"), 1300);
  };
  request.onerror = () => {
    button.disabled = false;
    button.innerHTML = 'Analyze video <span>→</span>';
    toast("Could not reach the local analysis server.");
  };
  const form = new FormData();
  form.append("file", file);
  request.send(form);
}

document.querySelectorAll(".mode-button").forEach((button) => button.addEventListener("click", () => switchMode(button.dataset.mode)));
$("cameraButton").addEventListener("click", () => cameraStream ? stopCamera() : startCamera());
$("fileInput").addEventListener("change", (event) => selectFile(event.target.files[0]));
$("analyzeButton").addEventListener("click", analyzeFile);
$("fileDrop").addEventListener("dragover", (event) => { event.preventDefault(); $("fileDrop").classList.add("dragover"); });
$("fileDrop").addEventListener("dragleave", () => $("fileDrop").classList.remove("dragover"));
$("fileDrop").addEventListener("drop", (event) => {
  event.preventDefault();
  $("fileDrop").classList.remove("dragover");
  const file = event.dataTransfer.files[0];
  if (file) {
    const transfer = new DataTransfer(); transfer.items.add(file); $("fileInput").files = transfer.files; selectFile(file);
  }
});
$("dismissAlert").addEventListener("click", () => $("alertBanner").classList.remove("visible"));
$("clearLog").addEventListener("click", () => {
  $("timelineList").innerHTML = '<div class="timeline-empty"><span>◷</span><p>Events will appear here<br>when monitoring starts.</p></div>';
});
$("helpButton").addEventListener("click", () => $("aboutDialog").showModal());
$("closeDialog").addEventListener("click", () => $("aboutDialog").close());
$("doneDialog").addEventListener("click", () => $("aboutDialog").close());
setInterval(() => { $("stageClock").textContent = new Date().toLocaleTimeString([], { hour12: false }); }, 1000);

fetch("/api/health").then((response) => response.json()).then((health) => {
  const status = $("systemStatus");
  const ready = health.pose_weights_available && health.classifier_available;
  status.querySelector(".status-orb").classList.add(ready ? "ready" : "error");
  status.querySelector("b").textContent = ready ? `${health.classifier} ready` : "Model weights missing or invalid";
  status.querySelector("small").textContent = `${health.device.toUpperCase()} · E1 threshold ${Number(health.classifier_threshold).toFixed(3)} · loads on first run`;
}).catch(() => {
  $("systemStatus").querySelector(".status-orb").classList.add("error");
  $("systemStatus").querySelector("b").textContent = "Server unavailable";
  $("systemStatus").querySelector("small").textContent = "Start the FallWatch web server";
});

window.addEventListener("beforeunload", stopCamera);
