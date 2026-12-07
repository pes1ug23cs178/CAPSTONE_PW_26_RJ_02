// GRACE in the browser: the Quick check (S3fh student, ONNX Runtime Web) runs on the visitor's device; nothing is
// uploaded. The steps follow app/pipeline.py and app/render.py:
//   frames at the training positions -> face landmarks (MediaPipe Face Landmarker) -> crop mapped to the training
//   crop (SFD box x 0.93, eye-levelled; mapping fitted on 365 FF++/DFO frames, 7 Dec 2026) -> head-pose filter ->
//   student -> mean calibrated probability -> page scale with the model's DFD band cuts -> verdict and clues.
// All text is set with textContent.
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = (id) => document.getElementById(id);
const MODEL = "model/";
const N_FRAMES = 32;
const SIZE = 224;
const MARGIN = 0.93;
// MediaPipe landmark box -> SFD detector box (the box the training crops were cut from)
const BOX = { side: [0.3360, 0.8525], dx: -0.0047, dy: -0.0849 };
// MediaPipe head-pose proxies -> the 68-landmark proxies of the training data (linear fit)
const YAW = [0.8326, 0.0020], PITCH = [0.9235, 0.0659];
const POSE = { yaw: [-0.576, 0.571], pitch: [0.174, 0.641] };   // 0.1st-99.9th percentile of FF++ training faces
const L_EYE = [33, 133, 160, 159, 158, 144, 145, 153], R_EYE = [362, 263, 387, 386, 385, 373, 374, 380];
const STRONG = 0.6, SOME = 0.25;
const CONCEPTS = ["Blend strength", "Colour mismatch", "Blur in a region", "Over-sharpened region", "Resampling traces",
  "Mouth region edited", "Eye region edited", "Whole face swapped", "Misaligned geometry", "Irregular blend boundary"];
const PLAIN = [
  ["The face looks pasted on", "The face seems blended onto the head, like a sticker.", "The face sits naturally on the head"],
  ["Skin colour does not quite match", "The face is a slightly different tone from the neck and ears.", "Skin colour matches"],
  ["Part of the face is unusually blurry", "One area is softer than the rest, which editing often leaves behind.", "No unusual blur"],
  ["Part of the face looks over-sharpened", "Some edges look harsher than a normal camera would make them.", "No harsh sharpening"],
  ["Signs of resizing", "Parts of the face look stretched or re-drawn.", "No signs of resizing"],
  ["The mouth area looks edited", "Lips and teeth look different from the rest of the face, a common sign of a swap.", "The mouth looks natural"],
  ["The eye area looks edited", "Eyes or eyebrows look different from the rest of the face.", "The eyes look natural"],
  ["The whole face may be replaced", "Clues cover the entire face, not just one part.", "No sign of a full face swap"],
  ["The face is slightly out of place", "Features do not line up perfectly with the head.", "Features line up with the head"],
  ["The edge around the face is uneven", "There is a visible seam along the jaw, cheeks or hairline.", "No seam around the face"],
];
const VERDICT_UI = {
  "Likely fake": ["Likely fake", "This {n} is likely fake", "We found clear signs that the face in this {n} was edited or swapped onto someone else.", "#B4410E", "#FCEBDD", "warn"],
  "Inconclusive": ["Can't tell", "We can't tell for sure", "Some clues point to editing, others don't. Treat this {n} with care and check where it came from.", "#4E5560", "#ECEDEF", "question"],
  "Likely real": ["Looks real", "This {n} looks real", "We didn't find signs that the face was edited. That is not a guarantee, but it is a good sign.", "#1F55B8", "#E3ECFA", "check"],
};
const ICONS = {
  warn: '<path d="M12 3l9 16H3z"/><path d="M12 10v4"/><path d="M12 17h.01"/>',
  question: '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7"/><path d="M12 17h.01"/>',
  check: '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 10"/>',
};

let session = null, meta = null, T = 1, cuts = [0.35, 0.65], landmarker = null;
let current = null;      // last analysis (for overlay, re-score, report)
let cancelled = false;

// ---------- small helpers ----------
function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function show(which) {
  $("status").hidden = which !== "status";
  $("message").hidden = which !== "message";
  $("result").hidden = which !== "result";
}
function message(title, body) {
  $("message-title").textContent = title;
  $("message-body").textContent = body;
  show("message");
  $("message").scrollIntoView({ block: "nearest" });
}
function status(title, sub, pct) {
  $("status-title").textContent = title;
  $("status-sub").textContent = sub || "";
  $("bar").style.width = `${Math.max(0, Math.min(100, pct))}%`;
}
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const nextPaint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
function canvas(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }

// Same mapping as app/pipeline.py to_display: the model's band cuts land on 0.35 and 0.65 of the page scale.
function toDisplay(p) {
  const [lo, hi] = cuts;
  if (p < lo) return 0.35 * p / lo;
  if (p < hi) return 0.35 + 0.30 * (p - lo) / Math.max(hi - lo, 1e-6);
  return 0.65 + 0.35 * (p - hi) / (1 - hi);
}
function band(p) { return p < 0.35 ? "Likely real" : p < 0.65 ? "Inconclusive" : "Likely fake"; }

// ---------- loading ----------
async function init() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    const [m, t, b] = await Promise.all(["grace_student.json", "grace_student_s3_temperature.json", "grace_student_s3_bands.json"]
      .map((f) => fetch(MODEL + f).then((r) => r.json())));
    meta = m; T = t.temperature; cuts = [b.likely_real_below, b.likely_fake_from];
    session = await ort.InferenceSession.create(MODEL + "grace_student.onnx", { executionProviders: ["wasm"] });
    const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    landmarker = await FaceLandmarker.createFromOptions(fs, {
      baseOptions: { modelAssetPath: MODEL + "face_landmarker.task", delegate: "CPU" }, runningMode: "IMAGE", numFaces: 1,
    });
    $("load-state").textContent = "Model ready. Your file stays on this device.";
    $("go").disabled = !pickedFile();
    window.__graceReady = true;
  } catch (e) {
    $("load-state").textContent = "The model could not be loaded in this browser. Try a recent Chrome, Edge, Firefox or Safari.";
    console.error(e);
  }
  const sel = $("t-concept");
  CONCEPTS.forEach((c, i) => sel.append(el("option", { value: String(i) }, c)));
  CONCEPTS.forEach((c, i) => {
    const lab = el("label");
    lab.append(el("input", { type: "checkbox", value: String(i) }), document.createTextNode(c));
    $("t-off").append(lab);
  });
}

function pickedFile() { return $("file").files[0] || null; }

function onFileChosen() {
  const f = pickedFile();
  $("drop").classList.toggle("has-file", !!f);
  $("go").disabled = !f || !session;
  const t = $("drop-text");
  t.textContent = "";
  if (f) {
    t.append(el("b", {}, f.name), document.createTextNode(` · ${(f.size / 1e6).toFixed(1)} MB`));
    if (!$("message").hidden) show("none");
  } else {
    t.append(el("b", {}, "Choose a photo or video"), document.createTextNode(" or drop it here"));
  }
}

// ---------- reading frames ----------
function frameTimes(duration) {
  // training rule: frame numbers linspace(5, n - 5, 32, endpoint=False); n estimated at 25 frames per second
  const fps = 25, n = Math.max(1, Math.round(duration * fps));
  if (n <= 10 + N_FRAMES) return Array.from({ length: Math.min(N_FRAMES, n) }, (_, k) => (k * (n - 1) / Math.max(N_FRAMES - 1, 1) + 0.5) / fps);
  return Array.from({ length: N_FRAMES }, (_, k) => (Math.floor(5 + k * (n - 10) / N_FRAMES) + 0.5) / fps);
}

function loadVideo(url) {
  return new Promise((resolve, reject) => {
    const v = document.createElement("video");
    v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
    v.onloadeddata = () => resolve(v);
    v.onerror = () => reject(new Error("decode"));
  });
}

function seek(v, t) {
  return new Promise((resolve) => {
    const done = () => { v.removeEventListener("seeked", done); resolve(); };
    v.addEventListener("seeked", done);
    v.currentTime = Math.min(t, Math.max(v.duration - 0.05, 0));
  });
}

// ---------- faces ----------
function findFace(frame, prev) {
  const W = frame.width, H = frame.height, regions = [];
  if (prev) {
    const half = 1.5 * prev.s;
    regions.push([Math.max(prev.cx - half, 0), Math.max(prev.cy - half, 0), Math.min(prev.cx + half, W), Math.min(prev.cy + half, H)].map(Math.floor));
  }
  regions.push([0, 0, W, H]);
  for (const y0 of [0, H >> 2, H >> 1]) for (const x0 of [0, W >> 2, W >> 1]) regions.push([x0, y0, x0 + (W >> 1), y0 + (H >> 1)]);
  for (const [x0, y0, x1, y1] of regions) {
    if (x1 - x0 < 32 || y1 - y0 < 32) continue;
    let src = frame;
    if (x0 || y0 || x1 !== W || y1 !== H) {
      src = canvas(x1 - x0, y1 - y0);
      src.getContext("2d").drawImage(frame, x0, y0, x1 - x0, y1 - y0, 0, 0, x1 - x0, y1 - y0);
    }
    const r = landmarker.detect(src);
    if (r.faceLandmarks && r.faceLandmarks.length) {
      return r.faceLandmarks[0].map((q) => [x0 + q.x * (x1 - x0), y0 + q.y * (y1 - y0)]);
    }
  }
  return null;
}

function cropFace(frame, p) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of p) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const mw = x1 - x0, mh = y1 - y0;
  const cx = (x0 + x1) / 2 + BOX.dx * mw, cy = (y0 + y1) / 2 + BOX.dy * mh;
  const side = (BOX.side[0] * mw + BOX.side[1] * mh) * MARGIN;
  const avg = (ids) => ids.reduce((s, i) => [s[0] + p[i][0] / ids.length, s[1] + p[i][1] / ids.length], [0, 0]);
  const le = avg(L_EYE), re = avg(R_EYE);
  const ang = Math.atan2(re[1] - le[1], re[0] - le[0]);
  const c = canvas(SIZE, SIZE), g = c.getContext("2d");
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.translate(SIZE / 2, SIZE / 2); g.scale(SIZE / side, SIZE / side); g.rotate(-ang); g.translate(-cx, -cy);
  g.drawImage(frame, 0, 0);
  const eyes = [(le[0] + re[0]) / 2, (le[1] + re[1]) / 2];
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const dl = d(p[4], p[234]), dr = d(p[4], p[454]);
  const yaw = YAW[0] * (dl - dr) / (dl + dr) + YAW[1];
  const pitch = PITCH[0] * d(p[4], eyes) / d(p[152], eyes) + PITCH[1];
  const reliable = yaw >= POSE.yaw[0] && yaw <= POSE.yaw[1] && pitch >= POSE.pitch[0] && pitch <= POSE.pitch[1];
  return { crop: c, yaw, pitch, reliable };
}

// ---------- model ----------
async function runModel(faces) {
  const n = faces.length, x = new Float32Array(n * 3 * SIZE * SIZE), plane = SIZE * SIZE;
  faces.forEach((f, i) => {
    const px = f.crop.getContext("2d").getImageData(0, 0, SIZE, SIZE).data;
    for (let j = 0; j < plane; j++) {
      x[i * 3 * plane + j] = px[4 * j] / 255;
      x[i * 3 * plane + plane + j] = px[4 * j + 1] / 255;
      x[i * 3 * plane + 2 * plane + j] = px[4 * j + 2] / 255;
    }
  });
  const out = await session.run({ image: new ort.Tensor("float32", x, [n, 3, SIZE, SIZE]) });
  const lg = out.logit.data, cs = out.concepts.data, ms = out.maps.data, mh = out.maps.dims[2], mw = out.maps.dims[3];
  faces.forEach((f, i) => {
    f.logit = lg[i];
    f.prob = sigmoid(lg[i] / T);
    f.concepts = Array.from({ length: 10 }, (_, k) => sigmoid(cs[i * 10 + k]));
    f.contrib = f.concepts.map((s, k) => meta.w[k] * s);
    f.maps = Array.from({ length: 10 }, (_, k) => Array.from(ms.subarray((i * 10 + k) * mh * mw, (i * 10 + k + 1) * mh * mw), sigmoid));
    f.mapDims = [mh, mw];
  });
}

// ---------- images for the page ----------
function mapCanvas(face, k, colour) {   // concept map upsampled to the crop size, as a coloured layer with alpha
  const [mh, mw] = face.mapDims, small = canvas(mw, mh), g = small.getContext("2d"), img = g.createImageData(mw, mh);
  face.maps[k].forEach((v, j) => {
    const [r, gg, b, a] = colour(v);
    img.data.set([r, gg, b, a], 4 * j);
  });
  g.putImageData(img, 0, 0);
  const big = canvas(SIZE, SIZE), bg = big.getContext("2d");
  bg.imageSmoothingEnabled = true;
  bg.drawImage(small, 0, 0, SIZE, SIZE);
  return big;
}
function jet(v) {   // matplotlib "jet"
  const r = Math.min(Math.max(1.5 - Math.abs(4 * v - 3), 0), 1), g = Math.min(Math.max(1.5 - Math.abs(4 * v - 2), 0), 1),
    b = Math.min(Math.max(1.5 - Math.abs(4 * v - 1), 0), 1);
  return [r * 255, g * 255, b * 255, 255];
}
function glowImage(face, k) {   // orange glow where the map is high (render.glow: alpha 0.42 * m^2)
  const c = canvas(SIZE, SIZE), g = c.getContext("2d");
  g.drawImage(face.crop, 0, 0);
  g.drawImage(mapCanvas(face, k, (v) => [232, 106, 26, 255 * 0.42 * v * v]), 0, 0);
  return c.toDataURL("image/jpeg", 0.88);
}
function overlayImage(face, k, opacity) {
  const c = canvas(SIZE, SIZE), g = c.getContext("2d");
  g.drawImage(face.crop, 0, 0);
  g.globalAlpha = opacity;
  g.drawImage(mapCanvas(face, k, jet), 0, 0);
  return c.toDataURL("image/jpeg", 0.88);
}

// ---------- analysis ----------
async function analyse(file) {
  const isVideo = file.type.startsWith("video/");
  const url = URL.createObjectURL(file);
  const frames = [];
  let preview = null, length = "";
  try {
    if (isVideo) {
      status("Reading the video…", file.name, 5);
      const v = await loadVideo(url);
      const times = frameTimes(v.duration);
      const s = Math.round(v.duration);
      length = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      for (const [i, t] of times.entries()) {
        if (cancelled) return null;
        await seek(v, t);
        const c = canvas(v.videoWidth, v.videoHeight);
        c.getContext("2d").drawImage(v, 0, 0);
        frames.push(c);
        if (i === Math.floor(times.length / 2)) preview = c;
        status(`Reading the video… · ${i + 1} of ${times.length}`, "", 5 + 25 * (i + 1) / times.length);
        await nextPaint();
      }
    } else {
      const img = await createImageBitmap(file);
      const c = canvas(img.width, img.height);
      c.getContext("2d").drawImage(img, 0, 0);
      frames.push(c);
      preview = c;
    }
  } catch (e) {
    return { error: [`We can't read this ${isVideo ? "video" : "photo"}`, isVideo ?
      "Your browser could not play this file. Try an MP4 (H.264) or WEBM video." : "Try a JPG or PNG photo."] };
  } finally {
    URL.revokeObjectURL(url);
  }
  const faces = [];
  let prev = null;
  for (const [i, fr] of frames.entries()) {
    if (cancelled) return null;
    status(`Finding faces… · ${i + 1} of ${frames.length}`, "", 30 + 55 * (i + 1) / frames.length);
    await nextPaint();
    const p = findFace(fr, prev);
    if (!p) continue;
    const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
    prev = { cx: (Math.min(...xs) + Math.max(...xs)) / 2, cy: (Math.min(...ys) + Math.max(...ys)) / 2,
      s: Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) };
    faces.push(Object.assign(cropFace(fr, p), { frame: i }));
  }
  const minFaces = isVideo ? 4 : 1;
  if (faces.length < minFaces) {
    return { error: ["We couldn't find a face", isVideo ?
      `Only ${faces.length} of ${frames.length} moments show a face we can check. Use a clip in which a face is clearly visible.` :
      "Use a photo in which a face is clearly visible and facing the camera."] };
  }
  status("Looking for signs of editing…", "", 90);
  await nextPaint();
  await runModel(faces);
  const used = faces.filter((f) => f.reliable);
  const a = { faces, isVideo, nFrames: frames.length, name: file.name, file, preview, length, message: "" };
  if (used.length >= minFaces) {
    a.used = used; a.raw = mean(used.map((f) => f.prob)); a.prob = toDisplay(a.raw); a.verdict = band(a.prob);
  } else {
    a.used = faces; a.raw = mean(faces.map((f) => f.prob)); a.prob = toDisplay(a.raw); a.verdict = "Inconclusive";
    a.message = `Only ${used.length} of ${faces.length} faces are front-facing enough for a reliable verdict (the model was trained on near-frontal faces).`;
  }
  window.__graceLast = { raw: a.raw, display: a.prob, verdict: a.verdict, faces: faces.length, used: used.length };
  return a;
}

// ---------- result ----------
function svgIcon(name) {
  const ns = "http://www.w3.org/2000/svg", s = document.createElementNS(ns, "svg");
  for (const [k, v] of Object.entries({ width: 18, height: 18, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    "stroke-width": 2.2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" })) s.setAttribute(k, v);
  s.innerHTML = ICONS[name];   // fixed strings from this file
  return s;
}

function clues(a) {
  const faces = a.used;
  const score = CONCEPTS.map((_, k) => mean(faces.map((f) => f.concepts[k])));
  const contrib = CONCEPTS.map((_, k) => mean(faces.map((f) => f.contrib[k])));
  const byContrib = [...contrib.keys()].sort((i, j) => contrib[j] - contrib[i]);
  const found = byContrib.filter((k) => score[k] >= SOME).slice(0, 3);
  let title, picks;
  if (a.verdict === "Likely real" || !found.length) { title = "What we checked"; picks = [9, 1, 5]; }
  else {
    title = a.verdict === "Likely fake" ? "Why we think so" : "What we noticed";
    const normal = [...score.keys()].sort((i, j) => score[i] - score[j]).filter((k) => !found.includes(k));
    picks = found.concat(normal.slice(0, 3 - found.length));
  }
  const cards = picks.map((k) => {
    if (score[k] >= SOME && a.verdict !== "Likely real") {
      const best = faces.reduce((b, f) => (f.concepts[k] > b.concepts[k] ? f : b));
      const strong = score[k] >= STRONG;
      return { img: glowImage(best, k), tag: strong ? "Strong clue" : "Some clue", level: strong ? "strong" : "some",
        title: PLAIN[k][0], body: PLAIN[k][1] };
    }
    return { img: faces[0].crop.toDataURL("image/jpeg", 0.88), tag: "Looks normal", level: "ok", title: PLAIN[k][2],
      body: "We checked this and found nothing unusual." };
  });
  return { title, cards, hint: a.verdict !== "Likely real", contrib };
}

function drawTimeline(a) {
  const c = $("t-timeline"), g = c.getContext("2d"), W = c.width, H = c.height, L = 44, B = 28, R = 10, Tp = 10;
  g.clearRect(0, 0, W, H);
  g.font = "12px Inter, system-ui, sans-serif"; g.fillStyle = "#545A64";
  const y = (p) => Tp + (1 - p) * (H - Tp - B), x = (i) => L + (a.faces.length > 1 ? i / (a.faces.length - 1) : 0.5) * (W - L - R);
  g.fillStyle = "rgba(255,165,0,0.12)";
  g.fillRect(L, y(cuts[1]), W - L - R, y(cuts[0]) - y(cuts[1]));
  g.strokeStyle = "#C9CBC4"; g.strokeRect(L, Tp, W - L - R, H - Tp - B);
  g.fillStyle = "#545A64";
  [0, 0.5, 1].forEach((p) => g.fillText(p.toFixed(1), 8, y(p) + 4));
  g.fillText("face frame (time order)", W / 2 - 60, H - 8);
  g.strokeStyle = "rgba(31,85,184,0.5)"; g.beginPath();
  a.faces.forEach((f, i) => (i ? g.lineTo(x(i), y(f.prob)) : g.moveTo(x(i), y(f.prob))));
  g.stroke();
  a.faces.forEach((f, i) => { g.fillStyle = f.reliable ? "#1F55B8" : "#C9CBC4"; g.beginPath(); g.arc(x(i), y(f.prob), 3.5, 0, 7); g.fill(); });
}

function drawConcepts(contrib) {
  const c = $("t-concepts"), g = c.getContext("2d"), W = c.width, H = c.height, L = 190, row = (H - 20) / 10;
  g.clearRect(0, 0, W, H);
  g.font = "12px Inter, system-ui, sans-serif";
  const order = [...contrib.keys()].sort((i, j) => contrib[j] - contrib[i]);
  const max = Math.max(...contrib.map(Math.abs), 1e-6);
  order.forEach((k, r) => {
    const yy = 10 + r * row;
    g.fillStyle = "#3A3F47"; g.fillText(CONCEPTS[k], 4, yy + row * 0.65);
    g.fillStyle = "#C0392B"; g.fillRect(L, yy + 3, (W - L - 50) * Math.max(contrib[k], 0) / max, row - 6);
    g.fillStyle = "#545A64"; g.fillText(contrib[k].toFixed(2), L + (W - L - 50) * Math.max(contrib[k], 0) / max + 6, yy + row * 0.65);
  });
}

function topFaces(a, k = 4) {
  return [...a.faces.keys()].sort((i, j) => (a.faces[i].reliable === a.faces[j].reliable ? a.faces[j].prob - a.faces[i].prob :
    a.faces[i].reliable ? -1 : 1)).slice(0, k);
}

function gallery() {
  const a = current, k = Number($("t-concept").value), op = Number($("t-opacity").value), box = $("t-gallery");
  box.textContent = "";
  for (const i of topFaces(a)) {
    const f = a.faces[i], fig = el("figure"), cap = `face ${i}: p=${f.prob.toFixed(2)}${f.reliable ? "" : " (extreme pose, not used)"}`;
    fig.append(el("img", { src: overlayImage(f, k, op), alt: cap }), el("figcaption", {}, cap));
    box.append(fig);
  }
}

function render(a) {
  const noun = a.isVideo ? "video" : "image";
  const [label, head, sub, colour, tint, ic] = VERDICT_UI[a.verdict];
  const pv = canvas(Math.min(a.preview.width, 720), Math.round(a.preview.height * Math.min(a.preview.width, 720) / a.preview.width));
  pv.getContext("2d").drawImage(a.preview, 0, 0, pv.width, pv.height);
  $("r-media").src = pv.toDataURL("image/jpeg", 0.85);
  $("r-media").alt = `Your ${noun}`;
  $("r-pill").textContent = a.isVideo ? (a.length ? `Your video · ${a.length}` : "Your video") : "Your photo";
  $("r-caption").textContent = `${a.name} · checked ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
  const badge = $("r-badge");
  badge.textContent = ""; badge.style.background = tint; badge.style.color = colour;
  badge.append(svgIcon(ic), el("span", {}, label));
  $("r-headline").textContent = head.replace("{n}", noun);
  $("r-expl").textContent = sub.replace("{n}", noun);
  $("r-knob").style.left = `${Math.min(Math.max(a.prob, 0.03), 0.97) * 100}%`;
  $("r-meter").setAttribute("aria-label", `Position on the scale from looks real to likely fake: ${label}`);
  const nUsed = a.faces.filter((f) => f.reliable).length, skipped = a.faces.length - nUsed;
  $("r-basis").textContent = a.isVideo ? `Based on ${nUsed} clear view${nUsed === 1 ? "" : "s"} of the face` +
    (skipped ? `. ${skipped} ${skipped === 1 ? "was" : "were"} skipped because the head was turned away.` : ".") :
    (nUsed ? "Based on the face in this image." : "The face is turned too far for a reliable answer.");
  $("r-note").hidden = !a.message; $("r-note").textContent = a.message;

  const cl = clues(a);
  $("r-clues-title").textContent = cl.title;
  const grid = $("r-clues"); grid.textContent = "";
  for (const c of cl.cards) {
    const art = el("article", { class: "g-card g-reason" });
    art.append(el("img", { src: c.img, alt: "" }), el("span", { class: `g-tag g-tag-${c.level}` }, c.tag), el("h3", {}, c.title), el("p", {}, c.body));
    grid.append(art);
  }
  $("r-hint").hidden = !cl.hint;

  const usedTxt = skipped ? `verdict from ${nUsed} of ${a.faces.length} faces (${skipped} skipped: head turned or tilted beyond the training range)` :
    `${a.faces.length} faces from ${a.nFrames} frames`;
  $("t-summary").textContent = `${a.verdict} · score ${a.prob.toFixed(2)} (0 = real, 1 = fake; band limits 0.35 and 0.65) · ` +
    `Quick check (S3fh student, in your browser) · ${usedTxt}`;
  $("t-timeline-fig").hidden = a.faces.length < 2;
  drawTimeline(a);
  drawConcepts(CONCEPTS.map((_, k) => mean(a.faces.map((f) => f.contrib[k]))));
  $("t-concept").value = "0"; $("t-opacity").value = "0.45";
  gallery();
  document.querySelectorAll("#t-off input").forEach((i) => { i.checked = false; });
  $("t-rescore-out").textContent = "";
  report(a, cl);
  show("result");
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function rescore() {
  const a = current;
  if (!a) return;
  const off = [...document.querySelectorAll("#t-off input:checked")].map((i) => Number(i.value));
  // exact switch-off (Eq. do in the paper): remove the chosen concepts' contributions from each face's logit
  const p = mean(a.used.map((f) => sigmoid((f.logit - off.reduce((s, k) => s + f.contrib[k], 0)) / T)));
  const d = toDisplay(p);
  $("t-rescore-out").textContent = `With ${off.length ? off.map((k) => CONCEPTS[k]).join(", ") : "no concepts"} switched off: score ` +
    `${d.toFixed(2)} → ${band(d)} (was ${a.prob.toFixed(2)}, ${a.verdict}).`;
}

async function report(a, cl) {
  let hash = "";
  try {
    const buf = await crypto.subtle.digest("SHA-256", await a.file.arrayBuffer());
    hash = [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
  } catch (e) { hash = "(not available)"; }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const rows = CONCEPTS.map((c, k) => `<tr><td>${esc(c)}</td><td>${cl.contrib[k].toFixed(3)}</td></tr>`).join("");
  const cards = cl.cards.map((c) => `<figure><img src="${c.img}" width="180"><figcaption><b>${esc(c.tag)}</b>: ${esc(c.title)}</figcaption></figure>`).join("");
  const html = `<!doctype html><html><head><meta charset="utf-8"><title>GRACE result</title>
<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;color:#16181D}figure{display:inline-block;margin:6px}td{padding:2px 10px}</style></head><body>
<h1>GRACE deepfake check</h1><p><b>File:</b> ${esc(a.name)}<br><b>SHA-256:</b> ${hash}<br><b>Checked:</b> ${esc(new Date().toString())}</p>
<h2>Verdict: ${esc(a.verdict)} (score ${a.prob.toFixed(2)} on the 0-1 scale of the page)</h2>
<p>Quick check (GRACE S3fh student) run in the browser on ${a.faces.length} faces; ${a.used.length} used for the verdict.</p>
${cards}<h3>Concept contributions (mean over faces)</h3><table>${rows}</table>
<p><i>Trained on FaceForensics++ face swaps and reenactments; it may miss other kinds of fakes. A result is evidence, not proof.</i></p></body></html>`;
  const link = $("r-save");
  if (link.dataset.url) URL.revokeObjectURL(link.dataset.url);
  link.dataset.url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  link.href = link.dataset.url;
}

// ---------- wiring ----------
async function submit(ev) {
  ev.preventDefault();
  const f = pickedFile();
  if (!f) { message("Choose a file first", "Upload a photo or a short video that shows a face, then press Check."); return; }
  if (!/^(image\/(jpeg|png|webp)|video\/)/.test(f.type)) {
    message("We can't read this file type", "Please upload a photo (JPG, PNG, WEBP) or a video (MP4, MOV, WEBM)."); return;
  }
  cancelled = false;
  show("status");
  $("go").disabled = true;
  try {
    const a = await analyse(f);
    if (!a) { show("none"); return; }
    if (a.error) { message(...a.error); return; }
    current = a;
    status("Done", "", 100);
    render(a);
  } catch (e) {
    console.error(e);
    message("Something went wrong", "This browser could not finish the check. Try a shorter clip or another browser.");
  } finally {
    $("go").disabled = !pickedFile() || !session;
  }
}

function again() {
  cancelled = true;
  $("file").value = "";
  onFileChosen();
  show("none");
  $("tech").open = false;
  $("upload").scrollIntoView({ behavior: "smooth", block: "start" });
}

init();
$("file").addEventListener("change", onFileChosen);
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) { $("file").files = e.dataTransfer.files; onFileChosen(); } });
$("upload").addEventListener("submit", submit);
$("cancel").addEventListener("click", () => { cancelled = true; });
document.querySelectorAll(".js-again").forEach((b) => b.addEventListener("click", again));
$("t-concept").addEventListener("change", gallery);
$("t-opacity").addEventListener("input", gallery);
$("t-rescore").addEventListener("click", rescore);
