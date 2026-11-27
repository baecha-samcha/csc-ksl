"use strict";

const $ = id => document.getElementById(id);
const video = $("camera-video");
const visionCdn = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const handModel = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const initials = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ";
const vowels = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ";
const finals = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ";
const practiceWords = ["나무", "바다", "사람", "하늘", "학교", "사랑", "반갑다"];

const practiceMeanings = {
  나무: "tree",
  바다: "sea",
  사람: "person",
  하늘: "sky",
  학교: "school",
  사랑: "love",
  반갑다: "nice to meet you"
};

const sampleInterval = 65;
const holdDuration = 650;
const releaseDuration = 250;
const minConfidence = 0.45;

let mode = "recognition";
const transcript = [];
let wordIndex = 0;
let step = 0;
let camera = null;
let cameraRequest = 0;
let starting = false;
let frameId = 0;
let assets;
let candidate = "";
let candidateSince = 0;
let candidateFrames = 0;
let lastAccepted = "";
let missingSince = null;
let lastFrameAt = null;

function composeHangul(tokens) {
  let result = "";
  for (let i = 0; i < tokens.length;) {
    const onset = initials.indexOf(tokens[i]);
    const nucleus = i + 1 < tokens.length ? vowels.indexOf(tokens[i + 1]) : -1;
    if (onset === -1 || nucleus === -1) {
      result += tokens[i++];
      continue;
    }
    i += 2;
    let coda = 0;
    if (i < tokens.length && tokens[i] !== " " && finals.includes(tokens[i]) &&
        (i + 1 === tokens.length || !vowels.includes(tokens[i + 1]))) {
      coda = finals.indexOf(tokens[i++]);
    }
    result += String.fromCodePoint(0xac00 + (onset * 21 + nucleus) * 28 + coda);
  }
  return result;
}

function decomposeHangul(word) {
  return [...word].flatMap(letter => {
    const syllable = letter.codePointAt(0) - 0xac00;
    const coda = syllable % 28;
    const jamo = [initials[Math.floor(syllable / 588)], vowels[Math.floor(syllable / 28) % 21]];
    if (coda) jamo.push(finals[coda]);
    return jamo;
  });
}

function renderTranscript() {
  $("transcript").textContent = composeHangul(transcript) || "—";
  $("jamo").textContent = transcript.length
    ? transcript.map(token => token === " " ? "␣" : token).join(" ")
    : "Entered Hangul letters will appear here.";
  $("space").disabled = !transcript.length || transcript.at(-1) === " ";
  for (const id of ["backspace", "clear", "copy"]) $(id).disabled = !transcript.length;
  $("edit-status").textContent = "";
}

function renderPractice(feedback) {
  const word = practiceWords[wordIndex];
  const target = decomposeHangul(word);
  $("practice-word").textContent = word + " (" + practiceMeanings[word] + ")";
  $("practice-count").textContent = step + " / " + target.length;
  $("practice-steps").replaceChildren(...target.map((letter, i) => {
    const item = document.createElement("li");
    item.textContent = letter;
    if (i === step) item.setAttribute("aria-current", "step");
    if (i < step) {
      item.className = "done";
      item.setAttribute("aria-label", letter + " (correct)");
    }
    return item;
  }));
  $("practice-feedback").textContent = feedback ?? (step === target.length
    ? "Correct! Try the next word."
    : "Show the handshape for " + target[step] + ".");
}

function accept(label) {
  if (mode === "recognition") {
    transcript.push(label);
    renderTranscript();
    return;
  }
  const expected = decomposeHangul(practiceWords[wordIndex])[step];
  if (!expected) return;
  if (label === expected) {
    step++;
    renderPractice();
  } else {
    $("practice-feedback").textContent = "Recognized " + label + ". Try the handshape for " + expected + " again.";
  }
}

const candidateRows = Array.from({ length: 3 }, (_, i) => {
  const li = document.createElement("li");
  const rank = document.createElement("span");
  const label = document.createElement("span");
  const meter = document.createElement("meter");
  const score = document.createElement("span");
  rank.className = "rank";
  rank.textContent = i + 1;
  label.className = "candidate-letter";
  score.className = "percent";
  meter.setAttribute("aria-hidden", "true");
  li.append(rank, label, meter, score);
  $("candidates").append(li);
  return { label, meter, score };
});

function renderCandidates(result) {
  candidateRows.forEach((row, i) => {
    const prediction = result?.top3[i];
    row.label.textContent = prediction?.label ?? "—";
    row.meter.value = prediction?.score ?? 0;
    row.score.textContent = prediction ? Math.round(prediction.score * 100) + "%" : "—";
  });
}

function clearCandidate() {
  candidate = "";
  candidateFrames = 0;
}

function clearTracking() {
  clearCandidate();
  lastAccepted = "";
  missingSince = null;
  lastFrameAt = null;
  renderCandidates(null);
}

function describeTracking(message) {
  if ($("tracking-status").textContent !== message) $("tracking-status").textContent = message;
}

function observe(result, time) {
  if (lastFrameAt !== null && time - lastFrameAt > 300) clearCandidate();
  lastFrameAt = time;
  renderCandidates(result);
  if (!result) {
    clearCandidate();
    missingSince ??= time;
    if (time - missingSince >= releaseDuration) lastAccepted = "";
    describeTracking("No hand detected. Show one hand in the center of the frame.");
    return;
  }
  missingSince = null;
  if (result.confidence < minConfidence) {
    clearCandidate();
    describeTracking("Handshape unclear. Hold your hand so all fingers are visible.");
    return;
  }
  if (result.label === lastAccepted) {
    clearCandidate();
    describeTracking("Show the next letter. To repeat a letter, lower your hand briefly, then show it again.");
    return;
  }
  if (candidate !== result.label) {
    candidate = result.label;
    candidateSince = time;
    candidateFrames = 0;
  }
  candidateFrames++;
  if (time - candidateSince >= holdDuration && candidateFrames >= 4) {
    lastAccepted = candidate;
    clearCandidate();
    accept(lastAccepted);
    describeTracking("Recognized " + lastAccepted + ".");
  } else {
    describeTracking("Hold the handshape briefly.");
  }
}

function loadAssets() {
  if (!assets) {
    assets = (async () => {
      const modelPromise = fetch("./ksl-model.json").then(response => {
        if (!response.ok) throw new Error("Model HTTP " + response.status);
        return response.json();
      });
      const [model, vision] = await Promise.all([modelPromise, import(visionCdn + "/vision_bundle.mjs")]);
      if (typeof predict !== "function" || model.model_type !== "ensemble" ||
          model.feature_kind !== "ksl-55-v1" || model.feature_dim !== 55 ||
          model.labels?.length !== 31 || model.labels.includes("ㅆ") ||
          practiceWords.some(word => decomposeHangul(word).some(letter => !model.labels.includes(letter)))) {
        throw new Error("Unexpected KSL demo model");
      }
      const fileset = await vision.FilesetResolver.forVisionTasks(visionCdn + "/wasm");
      const detector = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: handModel },
        runningMode: "VIDEO",
        numHands: 1
      });
      return { model, detector };
    })().catch(error => {
      assets = null;
      throw error;
    });
  }
  return assets;
}

function releaseCamera(message) {
  cameraRequest++;
  starting = false;
  cancelAnimationFrame(frameId);
  camera?.getTracks().forEach(track => track.stop());
  camera = null;
  video.srcObject = null;
  video.hidden = true;
  $("camera-empty").hidden = false;
  $("camera-start").disabled = false;
  $("camera-start").textContent = "Start camera";
  $("camera-stop").hidden = true;
  $("camera-state").textContent = "Off";
  $("camera-message").textContent = "Show your hand in the frame.";
  describeTracking(message);
  clearTracking();
}

async function startCamera() {
  if (starting || camera) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    describeTracking("Open this page over HTTPS or on localhost to use the camera.");
    return;
  }
  starting = true;
  const request = ++cameraRequest;
  $("camera-start").disabled = true;
  $("camera-state").textContent = "Starting";
  $("camera-message").textContent = "Checking camera permissions.";
  describeTracking("Allow camera access in your browser.");
  let phase = "permission";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }
    });
    if (request !== cameraRequest) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    camera = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (request === cameraRequest) releaseCamera("Camera disconnected. Start it again.");
      }, { once: true });
    }
    $("camera-stop").hidden = false;
    phase = "assets";
    $("camera-message").textContent = "Loading the recognition model.";
    describeTracking("Setting up recognition. This may take a moment the first time.");
    const { model, detector } = await loadAssets();
    if (request !== cameraRequest) return;
    phase = "video";
    video.srcObject = stream;
    await video.play();
    if (request !== cameraRequest) return;
    starting = false;
    video.hidden = false;
    $("camera-empty").hidden = true;
    $("camera-state").textContent = "On";
    describeTracking("Show your right hand in the center of the frame.");

    let lastVideoTime = -1;
    let sampledAt = -Infinity;
    function loop(time) {
      if (request !== cameraRequest) return;
      if (!document.hidden && video.readyState >= 2 && video.currentTime !== lastVideoTime &&
          time - sampledAt >= sampleInterval) {
        lastVideoTime = video.currentTime;
        sampledAt = time;
        try {
          const hand = detector.detectForVideo(video, time).landmarks[0];
          observe(hand ? predict(model, hand) : null, time);
        } catch (error) {
          console.error(error);
          releaseCamera("Recognition stopped. Start the camera again.");
          return;
        }
      }
      frameId = requestAnimationFrame(loop);
    }
    frameId = requestAnimationFrame(loop);
  } catch (error) {
    if (request !== cameraRequest) return;
    console.error(error);
    const message = phase === "assets" ? "Could not load the recognition model. Check your internet connection and try again."
      : error.name === "NotAllowedError" ? "Camera access was denied. Allow access in your browser settings."
      : error.name === "NotFoundError" ? "No camera found."
      : "Could not open the camera. Check whether another app is using it.";
    releaseCamera(message);
  }
}

function selectMode(selected) {
  if (mode === selected) return;
  mode = selected;
  for (const item of ["recognition", "practice"]) {
    $(item + "-mode").setAttribute("aria-pressed", String(mode === item));
    $(item + "-panel").hidden = mode !== item;
  }
  clearCandidate();
}

$("camera-start").addEventListener("click", startCamera);
$("camera-stop").addEventListener("click", () => releaseCamera("Camera is off. Start it again to continue."));
$("recognition-mode").addEventListener("click", () => selectMode("recognition"));
$("practice-mode").addEventListener("click", () => selectMode("practice"));
$("space").addEventListener("click", () => { transcript.push(" "); renderTranscript(); });
$("backspace").addEventListener("click", () => { transcript.pop(); renderTranscript(); });
$("clear").addEventListener("click", () => { transcript.length = 0; renderTranscript(); });
$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(composeHangul(transcript));
    $("edit-status").textContent = "Copied.";
  } catch {
    $("edit-status").textContent = "Could not copy. Select the recognized text and copy it manually.";
  }
});
$("practice-reset").addEventListener("click", () => { step = 0; clearCandidate(); renderPractice(); });
$("practice-next").addEventListener("click", () => {
  wordIndex = (wordIndex + 1) % practiceWords.length;
  step = 0;
  clearCandidate();
  renderPractice();
});
window.addEventListener("pagehide", () => {
  if (camera || starting) releaseCamera("Start the camera again to continue.");
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearCandidate();
});

renderCandidates(null);
renderPractice();
