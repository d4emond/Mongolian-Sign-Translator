"use strict";

const TOKEN = document.querySelector('meta[name="studio-token"]').content;
const $ = (sel) => document.querySelector(sel);
const SOURCE = "https://mnsl.mn/";

// ------------------------------------------------------------------ strings

const STR = {
  mn: {
    brand: "Дохио орчуулагч",
    langMongolian: "Монгол хэл",
    langSign: "Монгол дохионы хэл",
    swap: "Чиглэл солих",
    viewLabel: "Харагдац",
    viewSkeleton: "Араг яс",
    viewVideo: "Бичлэг",
    connecting: "Камер холбогдож байна…",
    noModel: "Сургасан дохио алга. «Дохио сургах» хэсэгт өөрийн дохиог бичиж болно.",
    noHands: "Гараа камерт харуулна уу. Хуруу бүрийн байрлал энд гарна.",
    fingerLayouts: "Хурууны байрлал",
    settings: "Тохиргоо ба дасгал",
    autoSpeak: "Автоматаар унших",
    wordsEmpty: "Танигдсан дохио энд монгол үг болж гарна",
    readAloud: "Чангаар унших", copy: "Хуулах", copied: "Хуулсан",
    undo: "Буцаах", clear: "Арилгах", voice: "Хоолой",
    noVoice: "Энэ хөтөчид монгол хоолой алга. Microsoft Edge хөтөч монгол хоолойтой (Bataa, Yesui). Одоогоор ойролцоо хоолойгоор уншина.",
    noVoiceAtAll: "Энэ хөтөчид унших хоолой алга. Microsoft Edge эсвэл Chrome ашиглана уу.",
    sayLabel: "Монгол өгүүлбэр",
    sayPlaceholder: "Монголоор бичнэ үү",
    listen: "Сонсох", listening: "Сонсож байна…",
    showSigns: "Дохио болгох",
    micUnsupported: "Яриа таних боломжгүй хөтөч. Chrome эсвэл Edge ашиглана уу.",
    micDenied: "Микрофон ашиглах зөвшөөрөл олгоно уу.",
    micNetwork: "Яриа таних үйлчилгээ интернэт шаарддаг.",
    micNothing: "Яриа сонсогдсонгүй. Дахин оролдоно уу.",
    micPrivacy: "Яриаг хөтөчийн үйлчилгээ (Google эсвэл Microsoft) танина.",
    playerEmpty: "Монголоор бичээд «Дохио болгох» дарахад дохиог энд араг яс эсвэл бичлэгээр үзүүлнэ.",
    openSource: "mnsl.mn дээр нээх",
    prev: "Өмнөх", replay: "Дахин", next: "Дараах", speed: "Хурд", loop: "Давтах",
    credit: "Дохиог mnsl.mn толь бичгийн бичлэгээс авсан. Энэ нь үгчилсэн дохио бөгөөд дохионы хэлний дүрмийн орчуулга биш.",
    downloadDict: "Толь бичиг татах",
    dictMissing: "Бичвэрийг дохио болгохын тулд mnsl.mn толь бичгийн жагсаалтыг нэг удаа татна.",
    dictBusy: "Толь бичиг татаж байна…",
    dictEntries: (n) => `Толь бичиг: ${n}`,
    dictNone: "Толь бичиг алга",
    fps: (f) => `Камер ${f} кадр/с`,
    cameraWait: "Камер хүлээж байна",
    disconnected: "Холболт тасарсан",
    noPose: "Араг ясны өгөгдөл алга тул бичлэгээр үзүүлж байна.",
    kinds: { word: "үг", approx: "ойролцоо", number: "тоо", spelled: "хурууны үсэг", particle: "нүүрний хувирлаар", missing: "бичлэг алга" },
    guessesTitle: "Таамаг",
    capturing: "Дохио бичиж байна…",
    autoAdd: "Итгэлтэй бол нэмэх",
    leftHanded: "Зүүн гараар дохиолно",
    scope: "Хайх хүрээ",
    scopeAll: (n) => `Бүх дохио (${n})`,
    scopeWords: "Үгс",
    scopeNumbers: "Тоо",
    scopeLetters: "Хурууны үсэг",
    scopeMine: "Миний дасгалласан дохио",
    practiceStart: "Энэ хүрээгээр дасгал хийх",
    practiceHow: "Бичлэгийг үзээд дохиог нэг удаа давтан, гараа буулгана. Таны хөдөлгөөн жишээ болж хадгалагдаад дараагийн дохио руу шилжинэ.",
    practicePos: (i, n) => `${i} / ${n}`,
    skip: "Алгасах",
    practiceStop: "Дуусгах",
    framingBad: (x, n) => `Камер таныг нүүрнээс доош ${x} нүүрний өргөн хүртэл л харж байна. Бэлхүүс хүртэл харагдахаар хойш суугаарай (одоо ${n} дохио танигдана).`,
    framingGood: (n) => `Камерын хүрээ сайн: ${n} дохио танигдана.`,
    lexiconHow: "Дохиолоод гараа буулгана. Зөв таамгийг дарвал текстэд орж, таны жишээ болно.",
    lexiconMissing: "Бүх дохиог таних сан хараахан алга: handtracker lexicon build",
    lexiconNoFace: "Нүүрээ камерт харуулна уу.",
    lexiconReady: (n, p) => `${n} дохио` + (p ? `, таны ${p} жишээ` : ""),
    playGuess: "Дохиог үзэх",
    mine: "таны жишээ",
    teach: "Дохио сургах",
    teachIntro: "Дохио бүрийг 5–10 удаа, бага зэрэг өөрчилж бичнэ. «background» нь дохио биш энгийн хөдөлгөөн. Өөр өдөр бичсэн сессийг «Шалгах сесс» болговол нарийвчлалыг хэмжинэ.",
    session: "Сесс", sign: "Дохио", addWord: "Толь бичгээс үг нэмэх", add: "Нэмэх",
    record: "Бичих (R)", ready: "Бэлэн: R дарж сүүлийн 0.6 секундыг хадгална", notReady: "Гараа 0.6 секунд тасралтгүй харуулна уу",
    holdout: "Шалгах сесс", holdoutNone: "Байхгүй (бүгдээр сургах)", train: "Сургах", training: "Сургаж байна…",
    model: (n) => `Загвар: ${n} дохио`, noModelPill: "Загвар алга",
    background: "background (дохио биш)",
    refBackground: "Дохио биш хөдөлгөөн: гараа сул хөдөлгөх, нүүр маажих, шилжих хөдөлгөөн.",
    refMissing: "Энэ үгийн бичлэг толь бичигт олдсонгүй.",
    countsSign: "Дохио",
    fingers: { thumb: "Эрхий", index: "Долоовор", middle: "Дунд", ring: "Ядам", pinky: "Чигчий" },
    states: { extended: "тэнийсэн", half: "хагас", curled: "атгасан" },
    sides: { Left: "Зүүн гар", Right: "Баруун гар" },
    palms: { camera: "Алга камер руу", away: "Алга гадагш", side: "Алга хажуу тийш" },
  },
  en: {
    brand: "Sign Translator",
    langMongolian: "Mongolian",
    langSign: "Mongolian Sign Language",
    swap: "Swap direction",
    viewLabel: "View",
    viewSkeleton: "Skeleton",
    viewVideo: "Video",
    connecting: "Connecting to the camera…",
    noModel: "No taught signs yet. You can record your own in “Teach signs”.",
    noHands: "Show your hands to the camera. Each finger’s position appears here.",
    fingerLayouts: "Finger layout",
    settings: "Settings and practice",
    autoSpeak: "Speak automatically",
    wordsEmpty: "Recognized signs appear here as Mongolian words",
    readAloud: "Read aloud", copy: "Copy", copied: "Copied",
    undo: "Undo", clear: "Clear", voice: "Voice",
    noVoice: "This browser has no Mongolian voice. Microsoft Edge includes Mongolian voices (Bataa, Yesui). Using the closest voice for now.",
    noVoiceAtAll: "This browser has no voices for reading aloud. Use Microsoft Edge or Chrome.",
    sayLabel: "Mongolian sentence",
    sayPlaceholder: "Type in Mongolian",
    listen: "Listen", listening: "Listening…",
    showSigns: "Translate",
    micUnsupported: "This browser can’t recognize speech. Use Chrome or Edge.",
    micDenied: "Allow microphone access to use Listen.",
    micNetwork: "Speech recognition needs an internet connection.",
    micNothing: "No speech heard. Try again.",
    micPrivacy: "Speech is recognized by the browser’s service (Google or Microsoft).",
    playerEmpty: "Type Mongolian and press Translate to see the signs here as a skeleton or as video.",
    openSource: "Open on mnsl.mn",
    prev: "Previous", replay: "Replay", next: "Next", speed: "Speed", loop: "Repeat",
    credit: "Signs come from the mnsl.mn dictionary videos. This is a word-by-word sign gloss, not a grammatical MSL translation.",
    downloadDict: "Download dictionary",
    dictMissing: "To turn text into signs, download the mnsl.mn dictionary listing once.",
    dictBusy: "Downloading dictionary…",
    dictEntries: (n) => `Dictionary: ${n}`,
    dictNone: "No dictionary",
    fps: (f) => `Camera ${f} fps`,
    cameraWait: "Waiting for camera",
    disconnected: "Disconnected",
    noPose: "No skeleton data for this sign, showing the video.",
    kinds: { word: "word", approx: "near match", number: "number", spelled: "fingerspelled", particle: "facial expression", missing: "no video" },
    guessesTitle: "Guesses",
    capturing: "Capturing sign…",
    autoAdd: "Add when confident",
    leftHanded: "I sign left-handed",
    scope: "Search in",
    scopeAll: (n) => `All signs (${n})`,
    scopeWords: "Words",
    scopeNumbers: "Numbers",
    scopeLetters: "Fingerspelling letters",
    scopeMine: "Signs I practised",
    practiceStart: "Practise these signs",
    practiceHow: "Watch the video, sign it once, then lower your hands. Your movement is saved as your example and the next sign comes up.",
    practicePos: (i, n) => `${i} of ${n}`,
    skip: "Skip",
    practiceStop: "Finish",
    framingBad: (x, n) => `The camera sees only ${x} face-widths below your face. Move back until you’re visible down to the waist (${n} signs recognizable now).`,
    framingGood: (n) => `Good framing: ${n} signs recognizable.`,
    lexiconHow: "Sign, then lower your hands. Click the right guess to add it and save your example.",
    lexiconMissing: "The all-signs recognizer isn’t built yet: handtracker lexicon build",
    lexiconNoFace: "Keep your face in view.",
    lexiconReady: (n, p) => `${n} signs` + (p ? `, ${p} of your examples` : ""),
    playGuess: "Watch the sign",
    mine: "your example",
    teach: "Teach signs",
    teachIntro: "Record each sign 5–10 times with small variations. “background” is ordinary movement that is not a sign. Choose a session recorded on another day as the test session to measure accuracy.",
    session: "Session", sign: "Sign", addWord: "Add a word from the dictionary", add: "Add",
    record: "Record (R)", ready: "Ready: press R to save the last 0.6 s", notReady: "Keep your hands in view for 0.6 s",
    holdout: "Test session", holdoutNone: "None (train on all)", train: "Train", training: "Training…",
    model: (n) => `Model: ${n} signs`, noModelPill: "No model",
    background: "background (not a sign)",
    refBackground: "Movement that isn’t a sign: resting hands, scratching, moving between signs.",
    refMissing: "No dictionary video for this word.",
    countsSign: "Sign",
    fingers: { thumb: "Thumb", index: "Index", middle: "Middle", ring: "Ring", pinky: "Pinky" },
    states: { extended: "extended", half: "half", curled: "curled" },
    sides: { Left: "Left hand", Right: "Right hand" },
    palms: { camera: "Palm to camera", away: "Palm away", side: "Palm sideways" },
  },
};

function readPref(key, fallback) {
  try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; }
}
function writePref(key, value) {
  try { localStorage.setItem(key, value); } catch { /* private mode */ }
}

let lang = readPref("lang", "mn") === "en" ? "en" : "mn";
const t = (key) => STR[lang][key] ?? STR.mn[key] ?? key;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ------------------------------------------------------------------ server

function apiUrl(path, params = {}) {
  const url = new URL(path, location.origin);
  url.searchParams.set("token", TOKEN);
  for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v);
  return url;
}

async function api(path, params) {
  const response = await fetch(apiUrl(path, params));
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function act(action, extra = {}) {
  return fetch("/api/action", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Studio-Token": TOKEN },
    body: JSON.stringify({ action, ...extra }),
  }).catch(() => {});
}

const safeUrl = (u) => (typeof u === "string" && u.startsWith(SOURCE) ? u : "");

// ------------------------------------------------------------------ direction

const translator = $("#translator");
let dir = readPref("dir", "text-to-sign") === "sign-to-text" ? "sign-to-text" : "text-to-sign";

function applyDir() {
  translator.dataset.dir = dir;
  const signFirst = dir === "sign-to-text";
  $("#lang-from").textContent = signFirst ? t("langSign") : t("langMongolian");
  $("#lang-to").textContent = signFirst ? t("langMongolian") : t("langSign");
  $("#hands-panel").open = signFirst;
  if (signFirst) connectStream();
  else disconnectStream();
}

$("#swap").addEventListener("click", () => {
  dir = dir === "text-to-sign" ? "sign-to-text" : "text-to-sign";
  writePref("dir", dir);
  applyDir();
});

// ------------------------------------------------------------------ language

function applyLang() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const value = t(node.dataset.i18n);
    if (typeof value === "string") node.textContent = value;
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => { node.placeholder = t(node.dataset.i18nPlaceholder); });
  document.querySelectorAll("[data-i18n-label]").forEach((node) => {
    node.setAttribute("aria-label", t(node.dataset.i18nLabel));
    node.title = t(node.dataset.i18nLabel);
  });
  document.querySelectorAll(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  $("#words").dataset.empty = t("wordsEmpty");
  handCards.length = 0;
  $("#hands").querySelectorAll(".hand").forEach((node) => node.remove());
  applyDir();
  if (lastState) render(lastState, true);
  renderGloss();
  updateVoiceNote();
}

document.querySelectorAll(".lang button").forEach((b) =>
  b.addEventListener("click", () => { lang = b.dataset.lang; writePref("lang", lang); applyLang(); })
);

// ------------------------------------------------------------------ camera stream (sign -> text only)

const stream = $("#stream");
let streamOn = false;
function connectStream() {
  if (streamOn) return;
  streamOn = true;
  stream.src = apiUrl("/stream.mjpg", { r: Date.now() }).toString();
}
function disconnectStream() {
  streamOn = false;
  stream.removeAttribute("src");
}
stream.addEventListener("error", () => { if (streamOn) setTimeout(() => { streamOn = false; connectStream(); }, 2000); });

// ------------------------------------------------------------------ live state

let lastState = null;
const events = new EventSource(apiUrl("/events"));
events.onmessage = (e) => render(JSON.parse(e.data));
events.onerror = () => {
  const pill = $("#st-camera");
  pill.textContent = t("disconnected");
  pill.className = "pill warn";
};

function render(state, force = false) {
  const prev = lastState;
  lastState = state;
  const cam = $("#st-camera");
  cam.textContent = state.fps > 0 ? t("fps")(Math.round(state.fps)) : t("cameraWait");
  cam.className = state.fps > 0 ? "pill ok" : "pill";
  $("#stage-empty").hidden = state.fps > 0;
  $("#model-note").hidden = state.model.loaded || state.lexicon.ready;
  renderHands(state.hands);
  renderGuesses(state.lexicon, prev && prev.lexicon, force);
  renderWords(state, prev);
  renderDictionary(state.dictionary);
  renderTraining(state, prev, force);
}

// ------------------------------------------------------------------ text -> sign: input

const sayText = $("#say-text");
function updateCounter() {
  $("#counter").textContent = `${sayText.value.length} / 500`;
  $("#btn-clear-text").hidden = !sayText.value;
}
sayText.addEventListener("input", updateCounter);
sayText.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#say").requestSubmit(); }
});
$("#btn-clear-text").addEventListener("click", () => { sayText.value = ""; updateCounter(); sayText.focus(); });
$("#say").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = sayText.value.trim();
  if (text) translate(text);
});
$("#btn-read-text").addEventListener("click", () => speak(sayText.value, true));

// ------------------------------------------------------------------ speech in

const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const mic = $("#btn-mic");
let recognizer = null;
function micNote(key) { $("#mic-note").textContent = key ? t(key) : ""; }

if (!Recognition) {
  mic.disabled = true;
  mic.title = t("micUnsupported");
} else {
  mic.addEventListener("click", () => {
    if (recognizer) { recognizer.stop(); return; }
    recognizer = new Recognition();
    recognizer.lang = "mn-MN";
    recognizer.interimResults = true;
    recognizer.continuous = false;
    let finalText = "";
    recognizer.onstart = () => { mic.setAttribute("aria-pressed", "true"); micNote("micPrivacy"); };
    recognizer.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const piece = event.results[i][0].transcript;
        if (event.results[i].isFinal) finalText += piece; else interim += piece;
      }
      sayText.value = (finalText + interim).trim();
      updateCounter();
    };
    recognizer.onerror = (event) => {
      const key = { "not-allowed": "micDenied", "service-not-allowed": "micDenied", network: "micNetwork", "no-speech": "micNothing" }[event.error];
      if (key) micNote(key);
    };
    recognizer.onend = () => {
      mic.setAttribute("aria-pressed", "false");
      recognizer = null;
      if (finalText.trim()) { micNote(""); translate(finalText.trim()); }
    };
    recognizer.start();
  });
}

// ------------------------------------------------------------------ text -> sign: playlist

let segments = [];
let playlist = []; // {id, video, page, label, title, seg, letter}
let current = -1;
let view = readPref("view", "skeleton") === "video" ? "video" : "skeleton";

async function translate(text) {
  try {
    segments = (await api("/api/translate", { text })).segments;
  } catch (err) {
    segments = [];
    $("#dict-box").hidden = false;
    $("#dict-message").textContent = String(err.message || err);
  }
  playlist = [];
  segments.forEach((seg, s) => seg.items.forEach((item, i) => {
    if (safeUrl(item.video)) playlist.push({ ...item, seg: s, letter: seg.kind === "spelled" ? i : -1 });
  }));
  renderGloss();
  playlist.forEach((item) => loadPose(item.id));  // start fetching every sign's motion
  if (playlist.length) playAt(0);
}

function renderGloss() {
  const kinds = t("kinds");
  $("#gloss").replaceChildren(...segments.map((seg, s) => {
    const chip = el("button", `chip ${seg.kind}`);
    chip.type = "button";
    chip.dataset.seg = s;
    chip.title = [kinds[seg.kind], seg.note].filter(Boolean).join(": ");
    if (seg.kind === "spelled") {
      const letters = el("span", "letters");
      seg.items.forEach((item, i) => {
        const tile = el("span", "letter", item.label);
        tile.dataset.letter = i;
        letters.append(tile);
      });
      chip.append(letters);
    } else {
      chip.append(el("span", "", seg.kind === "approx" ? seg.items[0].label : seg.text));
      if (seg.kind === "approx") chip.append(el("span", "hint", seg.text));
      if (seg.kind === "number" && seg.items.length > 1) chip.append(el("span", "hint", seg.note));
    }
    if (seg.kind === "particle" || seg.kind === "missing") chip.disabled = true;
    else chip.addEventListener("click", () => {
      const index = playlist.findIndex((p) => p.seg === s);
      if (index >= 0) playAt(index);
    });
    return chip;
  }));
  $("#out-empty").textContent = playlist.length ? "" : t("playerEmpty");
  highlight();
}

function highlight() {
  const item = playlist[current];
  document.querySelectorAll("#gloss .chip").forEach((chip) => {
    const on = item && Number(chip.dataset.seg) === item.seg;
    chip.classList.toggle("current", Boolean(on));
    chip.querySelectorAll(".letter").forEach((tile) =>
      tile.classList.toggle("current", Boolean(on && Number(tile.dataset.letter) === item.letter))
    );
  });
}

function speed() { return Number($("#speed").value) || 1; }

function playAt(index) {
  if (index < 0 || index >= playlist.length) return;
  current = index;
  const item = playlist[index];
  $("#cap-word").textContent = item.label;
  const link = $("#cap-link");
  const page = safeUrl(encodeURI(item.page || ""));
  link.hidden = !page;
  if (page) link.href = page;
  $("#out-empty").textContent = "";
  highlight();
  if (view === "video") playVideo(item);
  else playSkeleton(item);
}

function finishItem() {
  if (current < playlist.length - 1) playAt(current + 1);
  else if ($("#loop").checked) playAt(0);
}

function setProgress(fraction) {
  const total = Math.max(playlist.length, 1);
  $("#progress").style.width = `${Math.min(100, ((current + fraction) / total) * 100)}%`;
}

// -- video view

const video = $("#video");
const preload = document.createElement("video");
preload.preload = "auto";
preload.muted = true;

function playVideo(item) {
  stopSkeleton();
  showVideo(true);
  video.src = safeUrl(item.video);
  video.defaultPlaybackRate = speed();
  video.playbackRate = speed();
  video.play().catch(() => {});
  const next = playlist[current + 1];
  if (next) preload.src = safeUrl(next.video);
}
video.addEventListener("timeupdate", () => { if (video.duration) setProgress(video.currentTime / video.duration); });
video.addEventListener("ended", finishItem);
video.addEventListener("error", () => { if (current >= 0 && current < playlist.length - 1) setTimeout(finishItem, 600); });

function showVideo(on) {
  video.hidden = !on;
  $("#skeleton").hidden = on;
  document.querySelector(".stage-out").classList.toggle("video", on);
  if (!on) video.pause();
}

// -- skeleton view

const canvas = $("#skeleton");
const ctx = canvas.getContext("2d");
const poses = new Map();
const COLORS = {};
let anim = null; // {item, pose, ref, start, held}

function cssColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
}
["thumb", "index", "middle", "ring", "pinky", "palm", "knuckle"].forEach((n) => { COLORS[n] = cssColor(n); });

function loadPose(id) {
  if (!id) return Promise.resolve(null);
  if (!poses.has(id)) poses.set(id, api("/api/pose", { id }).catch(() => null));
  return poses.get(id);
}

const FINGER_CHAINS = { thumb: [0, 1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], pinky: [17, 18, 19, 20] };
const PALM_LINKS = [[0, 5], [5, 9], [9, 13], [13, 17], [0, 17]];
const BODY_LINKS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];

function median(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : NaN;
}

// Where to put the signer: shoulders centred and the same width for every sign and signer.
function poseFrame(pose) {
  const a = pose.aspect;
  const mids = [], widths = [], faces = [];
  for (const f of pose.frames) {
    if (f.body && f.body[11][2] > 0.5 && f.body[12][2] > 0.5) {
      mids.push([(f.body[11][0] + f.body[12][0]) / 2 * a, (f.body[11][1] + f.body[12][1]) / 2]);
      widths.push(Math.abs(f.body[11][0] - f.body[12][0]) * a);
    }
    if (f.face) faces.push(f.face);
  }
  if (mids.length) {
    // Shoulders at 40% height and 26% of the width: room for the head above and the waist below.
    return { ox: median(mids.map((m) => m[0])), oy: median(mids.map((m) => m[1])), unit: median(widths), anchorY: 0.4, size: 0.26 };
  }
  if (faces.length) {
    return { ox: median(faces.map((f) => f[0] * a)), oy: median(faces.map((f) => f[1])), unit: median(faces.map((f) => f[2] * a)), anchorY: 0.2, size: 0.12 };
  }
  return { ox: a / 2, oy: 0.5, unit: 0.4, anchorY: 0.5, size: 0.5 };
}

function drawPose(pose, frame, ref) {
  const W = canvas.width, H = canvas.height, a = pose.aspect;
  const scale = (W * ref.size) / (ref.unit || 1);
  const P = (x, y) => [W / 2 + (x * a - ref.ox) * scale, H * ref.anchorY + (y - ref.oy) * scale];
  ctx.clearRect(0, 0, W, H);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const body = frame.body;
  if (body) {
    ctx.strokeStyle = "#c3c9d3";
    ctx.lineWidth = 14;
    for (const [i, j] of BODY_LINKS) {
      if (body[i][2] < 0.4 || body[j][2] < 0.4) continue;
      const [x1, y1] = P(body[i][0], body[i][1]);
      const [x2, y2] = P(body[j][0], body[j][1]);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
  }
  if (frame.face) {
    const [cx, cy] = P(frame.face[0], frame.face[1]);
    const rx = (frame.face[2] * a * scale) / 2;
    if (body && body[11][2] > 0.4 && body[12][2] > 0.4) {
      const [sx, sy] = P((body[11][0] + body[12][0]) / 2, (body[11][1] + body[12][1]) / 2);
      ctx.strokeStyle = "#c3c9d3"; ctx.lineWidth = 14;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(cx, cy + rx * 1.2); ctx.stroke();
    }
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#8a92a0";
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.ellipse(cx, cy, rx, rx * 1.25, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    if (body) {
      ctx.fillStyle = "#5b6270";
      for (const k of [2, 5]) {
        if (body[k][2] < 0.4) continue;
        const [ex, ey] = P(body[k][0], body[k][1]);
        ctx.beginPath(); ctx.arc(ex, ey, Math.max(3, rx * 0.09), 0, Math.PI * 2); ctx.fill();
      }
      if (body[9][2] > 0.4 && body[10][2] > 0.4) {
        const [m1x, m1y] = P(body[9][0], body[9][1]);
        const [m2x, m2y] = P(body[10][0], body[10][1]);
        ctx.strokeStyle = "#5b6270"; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(m1x, m1y); ctx.lineTo(m2x, m2y); ctx.stroke();
      }
    }
  }
  for (const hand of frame.hands) {
    if (!hand) continue;
    const pts = hand.map(([x, y]) => P(x, y));
    ctx.lineWidth = 8;
    ctx.strokeStyle = COLORS.palm;
    for (const [i, j] of PALM_LINKS) {
      ctx.beginPath(); ctx.moveTo(...pts[i]); ctx.lineTo(...pts[j]); ctx.stroke();
    }
    for (const [name, chain] of Object.entries(FINGER_CHAINS)) {
      ctx.strokeStyle = COLORS[name];
      ctx.beginPath(); ctx.moveTo(...pts[chain[0]]);
      for (const k of chain.slice(1)) ctx.lineTo(...pts[k]);
      ctx.stroke();
    }
    for (const k of [0, 1, 5, 9, 13, 17]) {
      ctx.fillStyle = COLORS.knuckle;
      ctx.beginPath(); ctx.arc(...pts[k], 5.5, 0, Math.PI * 2); ctx.fill();
    }
  }
}

function stopSkeleton() {
  if (anim && anim.raf) cancelAnimationFrame(anim.raf);
  anim = null;
}

async function playSkeleton(item) {
  stopSkeleton();
  const token = {};
  anim = token;
  const pose = await loadPose(item.id);
  if (anim !== token) return;  // the user moved on while it loaded
  if (!pose || !pose.frames.length) {
    $("#out-empty").textContent = t("noPose");
    playVideo(item);
    return;
  }
  showVideo(false);
  token.pose = pose;
  token.ref = poseFrame(pose);
  token.start = performance.now();
  const holdMs = 280; // a short pause on the last frame marks the end of each sign
  const step = (now) => {
    if (anim !== token) return;
    // rAF timestamps can be a little earlier than the start time taken with performance.now().
    const frameIndex = Math.max(0, Math.floor(((now - token.start) / 1000) * pose.fps * speed()));
    const last = pose.frames.length - 1;
    drawPose(pose, pose.frames[Math.min(frameIndex, last)], token.ref);
    setProgress(Math.min(1, frameIndex / Math.max(last, 1)));
    if (frameIndex > last && now - token.start > (last / (pose.fps * speed())) * 1000 + holdMs) {
      anim = null;
      finishItem();
      return;
    }
    token.raf = requestAnimationFrame(step);
  };
  token.raf = requestAnimationFrame(step);
}

function setView(next) {
  view = next;
  writePref("view", view);
  document.querySelectorAll("#view-toggle button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === view)));
  if (current >= 0) playAt(current);
  else showVideo(view === "video" && false);
}
document.querySelectorAll("#view-toggle button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

$("#btn-prev").addEventListener("click", () => playAt(Math.max(0, current - 1)));
$("#btn-next").addEventListener("click", () => playAt(Math.min(playlist.length - 1, current + 1)));
$("#btn-play").addEventListener("click", () => playAt(current < 0 ? 0 : current));
$("#speed").addEventListener("change", () => {
  video.defaultPlaybackRate = speed();
  video.playbackRate = speed();
  if (anim && anim.pose) anim.start = performance.now();
});

// ------------------------------------------------------------------ sign -> text: guesses

let topicsLoaded = false;
let practiceShown = null;

function renderGuesses(lexicon, prev, force) {
  $("#capture").hidden = !lexicon.capturing;
  $("#auto-add").checked = lexicon.auto;
  $("#left-handed").checked = lexicon.left_handed;
  if (lexicon.ready && (force || !topicsLoaded || !prev || prev.signs !== lexicon.signs)) {
    if (!loadScopes.busy) { loadScopes.busy = true; loadScopes(lexicon).finally(() => { loadScopes.busy = false; }); }
  }
  const scope = $("#scope");
  if (document.activeElement !== scope && scope.options.length && scope.value !== lexicon.scope) scope.value = lexicon.scope;

  const framing = $("#framing");
  framing.hidden = !lexicon.ready || lexicon.framing === null;
  if (lexicon.framing !== null) {
    const good = lexicon.framing >= lexicon.framing_good;
    framing.className = good ? "framing good" : "framing";
    framing.textContent = good ? t("framingGood")(lexicon.visible) : t("framingBad")(lexicon.framing.toFixed(1), lexicon.visible);
  }
  const note = $("#lexicon-note");
  if (lexicon.message) note.textContent = lexicon.message;
  else if (!lexicon.ready) note.textContent = t("lexiconMissing");
  else if (!lexicon.face && lexicon.capturing) note.textContent = t("lexiconNoFace");
  else note.textContent = `${t("lexiconReady")(lexicon.signs, lexicon.personal)} · ${t("lexiconHow")}`;

  renderPractice(lexicon);
  const same = prev && prev.segment === lexicon.segment && prev.added === lexicon.added && prev.candidates.length === lexicon.candidates.length;
  if (same && !force) return;
  $("#guesses").replaceChildren(...lexicon.candidates.map((c, i) => {
    const li = el("li", "guess" + (i === 0 ? " first" : ""));
    const pick = el("button", "guess-pick");
    pick.type = "button";
    const bar = el("span", "bar");
    const fill = el("span");
    fill.style.width = `${Math.round(c.score * 100)}%`;
    bar.append(fill);
    const word = el("span", "word", c.label);
    word.title = c.title;
    if (c.personal) word.append(" ", el("span", "mine", t("mine")));
    pick.append(el("span", "rank", String(i + 1)), word, bar, el("span", "pct", `${Math.round(c.score * 100)}%`));
    pick.addEventListener("click", () => act("pick", { segment: lexicon.segment, index: i }));
    const play = el("button", "icon-btn guess-play", "▶");
    play.type = "button";
    play.title = t("playGuess");
    play.setAttribute("aria-label", `${t("playGuess")}: ${c.label}`);
    play.addEventListener("click", () => peek(c));
    li.append(pick, play);
    return li;
  }));
}

// Show a guessed sign's dictionary video in the output pane without leaving the camera.
function peek(candidate) {
  if (!safeUrl(candidate.video)) return;
  const box = $("#practice");
  box.hidden = false;
  box.dataset.peek = "1";
  $("#practice-pos").textContent = "";
  $("#practice-label").textContent = candidate.label;
  const v = $("#practice-video");
  v.src = candidate.video;
  v.play().catch(() => {});
  box.querySelector(".row").hidden = true;
}

async function loadScopes(lexicon) {
  const select = $("#scope");
  const options = [
    ["all", t("scopeAll")(lexicon.signs)],
    ["words", t("scopeWords")],
    ["numbers", t("scopeNumbers")],
    ["letters", t("scopeLetters")],
    ["mine", t("scopeMine")],
  ].map(([value, text]) => { const o = el("option", "", text); o.value = value; return o; });
  let topics = [];
  try { topics = (await api("/api/topics")).topics; topicsLoaded = true; } catch { /* dictionary not ready yet */ }
  const group = el("optgroup");
  group.label = "—";
  for (const topic of topics) {
    const o = el("option", "", `${topic.name} (${topic.count})`);
    o.value = `topic:${topic.name}`;
    group.append(o);
  }
  select.replaceChildren(...options, ...(topics.length ? [group] : []));
  select.value = lexicon.scope;
}

function renderPractice(lexicon) {
  const practice = lexicon.practice;
  const box = $("#practice");
  $("#practice-message").textContent = practice.message || "";
  if (!practice.active) {
    if (practiceShown !== null) { box.hidden = true; practiceShown = null; }
    return;
  }
  box.hidden = false;
  delete box.dataset.peek;
  box.querySelector(".row").hidden = false;
  $("#practice-pos").textContent = t("practicePos")(practice.index + 1, practice.total);
  $("#practice-label").textContent = practice.label;
  if (practiceShown !== practice.id && safeUrl(practice.video)) {
    practiceShown = practice.id;
    const v = $("#practice-video");
    v.src = practice.video;
    v.play().catch(() => {});
  }
}

$("#auto-add").addEventListener("change", (e) => act("auto_add", { value: e.target.checked }));
$("#left-handed").addEventListener("change", (e) => act("left_handed", { value: e.target.checked }));
$("#scope").addEventListener("change", (e) => act("scope", { value: e.target.value }));
$("#btn-practice").addEventListener("click", () => {
  act("practice_start");
  if (dir !== "sign-to-text") { dir = "sign-to-text"; writePref("dir", dir); applyDir(); }
});
$("#btn-practice-prev").addEventListener("click", () => act("practice_prev"));
$("#btn-practice-next").addEventListener("click", () => act("practice_next"));
$("#btn-practice-stop").addEventListener("click", () => act("practice_stop"));

// ------------------------------------------------------------------ finger layout cards

const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const CHAINS = { thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], pinky: [17, 18, 19, 20] };
const PALM = [[0, 1], [0, 5], [5, 9], [9, 13], [13, 17], [0, 17]];
const KNUCKLES = new Set([0, 1, 5, 9, 13, 17]);
const SVGNS = "http://www.w3.org/2000/svg";
const handCards = [];

function svgEl(tag, attrs) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function makeHandCard() {
  const root = el("article", "hand");
  const svg = svgEl("svg", { viewBox: "0 0 100 100", role: "img" });
  const lines = [];
  for (const [a, b] of PALM) {
    const line = svgEl("line", { stroke: "var(--palm)", "stroke-width": 2.4, "stroke-linecap": "round" });
    svg.append(line);
    lines.push([line, a, b]);
  }
  for (const f of FINGERS) {
    const chain = CHAINS[f];
    for (let i = 0; i < chain.length - 1; i++) {
      const line = svgEl("line", { stroke: `var(--${f})`, "stroke-width": 3.4, "stroke-linecap": "round" });
      svg.append(line);
      lines.push([line, chain[i], chain[i + 1]]);
    }
  }
  const dots = [];
  for (let i = 0; i < 21; i++) {
    const knuckle = KNUCKLES.has(i);
    const dot = svgEl("circle", { r: knuckle ? 2.6 : 1.9, fill: knuckle ? "var(--knuckle)" : "#ffffff", stroke: "#9aa1ad", "stroke-width": knuckle ? 0 : 0.6 });
    svg.append(dot);
    dots.push(dot);
  }
  const info = el("div");
  const title = el("h3");
  const palm = el("p", "palm");
  const list = el("ul", "fingers");
  const rows = {};
  for (const f of FINGERS) {
    const li = el("li", "finger");
    li.style.setProperty("--c", `var(--${f})`);
    const bar = el("span", "bar");
    const fill = el("span");
    bar.append(fill);
    const state = el("span", "state");
    li.append(el("span", "sw"), el("span", "", t("fingers")[f]), bar, state);
    list.append(li);
    rows[f] = { fill, state, li };
  }
  info.append(title, palm, list);
  root.append(svg, info);
  return { root, svg, lines, dots, title, palm, rows };
}

function renderHands(hands) {
  $("#hands-empty").hidden = hands.length > 0;
  while (handCards.length < hands.length) {
    const card = makeHandCard();
    $("#hands").append(card.root);
    handCards.push(card);
  }
  handCards.forEach((card, i) => {
    const hand = hands[i];
    card.root.hidden = !hand;
    if (!hand) return;
    const p = hand.points.map(([x, y]) => [x * 100, y * 100]);
    for (const [line, a, b] of card.lines) {
      line.setAttribute("x1", p[a][0]); line.setAttribute("y1", p[a][1]);
      line.setAttribute("x2", p[b][0]); line.setAttribute("y2", p[b][1]);
    }
    card.dots.forEach((dot, j) => { dot.setAttribute("cx", p[j][0]); dot.setAttribute("cy", p[j][1]); });
    card.title.textContent = t("sides")[hand.handedness] || hand.handedness;
    card.palm.textContent = t("palms")[hand.palm] || hand.palm;
    for (const finger of hand.fingers) {
      const row = card.rows[finger.name];
      row.fill.style.width = `${Math.round((1 - finger.bend) * 100)}%`;
      row.state.textContent = t("states")[finger.state] || finger.state;
      row.state.className = `state ${finger.state}`;
      row.li.title = finger.angles.map((a) => `${a}°`).join(" / ");
    }
  });
}

// ------------------------------------------------------------------ sign -> text: output + speech out

const spoken = { epoch: null, count: 0 };

function renderWords(state, prev) {
  const box = $("#words");
  const changed = !prev || prev.epoch !== state.epoch || prev.words.join("\u0000") !== state.words.join("\u0000");
  if (changed) {
    const before = prev && prev.epoch === state.epoch ? prev.words.length : state.words.length;
    box.replaceChildren(...state.words.flatMap((w, i) => {
      const span = el("span", i >= before ? "new" : "", w);
      return i ? [document.createTextNode(" "), span] : [span];
    }));
  }
  if (spoken.epoch !== state.epoch) {
    spoken.epoch = state.epoch;
    spoken.count = state.words.length;
    return;
  }
  if (state.words.length < spoken.count) spoken.count = state.words.length;
  if (state.words.length > spoken.count) {
    const fresh = state.words.slice(spoken.count);
    spoken.count = state.words.length;
    if ($("#auto-speak").checked) speak(fresh.join(" "));
  }
}

$("#btn-speak").addEventListener("click", () => lastState && speak(lastState.words.join(" "), true));
$("#btn-undo").addEventListener("click", () => act("undo"));
$("#btn-clear").addEventListener("click", () => act("clear"));
$("#btn-copy").addEventListener("click", async () => {
  if (!lastState) return;
  try {
    await navigator.clipboard.writeText(lastState.words.join(" "));
    $("#btn-copy").title = t("copied");
  } catch { /* clipboard blocked */ }
});
$("#auto-speak").checked = readPref("autoSpeak", "1") === "1";
$("#auto-speak").addEventListener("change", (e) => writePref("autoSpeak", e.target.checked ? "1" : "0"));

const synth = window.speechSynthesis;
let voices = [];

function loadVoices() {
  if (!synth) return;
  const rank = (v) => (v.lang.toLowerCase().startsWith("mn") ? 0 : v.lang.toLowerCase().startsWith("ru") ? 1 : 2);
  voices = [...synth.getVoices()].sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name));
  const select = $("#voice");
  const saved = readPref("voice", "");
  select.replaceChildren(...voices.map((v) => { const o = el("option", "", `${v.name} (${v.lang})`); o.value = v.name; return o; }));
  if (voices.some((v) => v.name === saved)) select.value = saved;
  updateVoiceNote();
}
function currentVoice() { return voices.find((v) => v.name === $("#voice").value) || voices[0] || null; }
function updateVoiceNote() {
  const note = $("#voice-note");
  if (!synth) { note.textContent = t("noVoiceAtAll"); note.hidden = false; return; }
  const voice = currentVoice();
  note.textContent = voices.length ? t("noVoice") : t("noVoiceAtAll");
  note.hidden = Boolean(voice && voice.lang.toLowerCase().startsWith("mn"));
}
$("#voice").addEventListener("change", (e) => { writePref("voice", e.target.value); updateVoiceNote(); });
if (synth) {
  loadVoices();
  synth.addEventListener?.("voiceschanged", loadVoices);
} else {
  $("#btn-speak").disabled = true;
  $("#btn-read-text").disabled = true;
}

function speak(text, interrupt = false) {
  if (!synth || !text || !text.trim()) return;
  if (interrupt) synth.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  const voice = currentVoice();
  if (voice) utterance.voice = voice;
  utterance.lang = voice ? voice.lang : "mn-MN";
  utterance.rate = 0.95;
  synth.speak(utterance);
}

// ------------------------------------------------------------------ dictionary status

function renderDictionary(dict) {
  const pill = $("#st-dict");
  pill.textContent = dict.ready ? t("dictEntries")(dict.entries) : dict.busy ? t("dictBusy") : t("dictNone");
  pill.className = dict.ready ? "pill ok" : "pill warn";
  $("#dict-box").hidden = dict.ready && !dict.message;
  $("#dict-message").textContent = dict.message || (dict.ready ? "" : t("dictMissing"));
  $("#btn-dict").hidden = dict.ready || dict.busy;
}
$("#btn-dict").addEventListener("click", () => act("dictionary_update"));

// ------------------------------------------------------------------ teaching signs

let refLabel = null;

function renderTraining(state, prev, force) {
  const rec = state.record;
  const sessionInput = $("#session");
  if (document.activeElement !== sessionInput) sessionInput.value = rec.session;
  const select = $("#label");
  if (force || !prev || prev.record.vocabulary.join("\u0000") !== rec.vocabulary.join("\u0000")) {
    select.replaceChildren(...rec.vocabulary.map((word) => {
      const o = el("option", "", word === "background" ? t("background") : word);
      o.value = word;
      return o;
    }));
  }
  if (document.activeElement !== select) select.value = rec.label;
  if (rec.label !== refLabel && $("#train").open) showReference(rec.label);
  const ready = $("#ready");
  ready.textContent = state.ready ? t("ready") : t("notReady");
  ready.classList.toggle("on", state.ready);
  $("#record-message").textContent = rec.message;
  if (force || !prev || JSON.stringify(prev.record.counts) !== JSON.stringify(rec.counts) || prev.record.label !== rec.label || prev.record.vocabulary.length !== rec.vocabulary.length) {
    renderCounts(rec);
  }
  const model = $("#train-model");
  model.textContent = state.model.loaded ? t("model")(state.model.labels.length) : t("noModelPill");
  model.className = state.model.loaded ? "pill ok" : "pill";
  const button = $("#btn-train");
  button.disabled = state.train.busy;
  button.textContent = state.train.busy ? t("training") : t("train");
  $("#train-message").textContent = state.train.message;
}

function renderCounts(rec) {
  const sessions = Object.keys(rec.counts).sort();
  const head = el("tr");
  head.append(el("th", "", t("countsSign")), ...sessions.map((s) => el("th", "", s)));
  const rows = rec.vocabulary.map((word) => {
    const tr = el("tr", word === rec.label ? "selected" : "");
    tr.append(el("td", "", word === "background" ? t("background") : word));
    for (const s of sessions) {
      const n = rec.counts[s][word] || 0;
      tr.append(el("td", n < 5 ? "low" : "", String(n)));
    }
    return tr;
  });
  $("#counts").replaceChildren(head, ...rows);
  const holdout = $("#holdout");
  const chosen = holdout.value;
  const none = el("option", "", t("holdoutNone"));
  none.value = "";
  holdout.replaceChildren(none, ...sessions.map((s) => { const o = el("option", "", s); o.value = s; return o; }));
  if (sessions.includes(chosen)) holdout.value = chosen;
}

async function showReference(label) {
  refLabel = label;
  const ref = $("#ref-video");
  const caption = $("#ref-caption");
  if (label === "background") {
    ref.removeAttribute("src");
    caption.textContent = t("refBackground");
    return;
  }
  try {
    const { items } = await api("/api/search", { q: label });
    if (refLabel !== label) return;
    const match = items.find((i) => i.label === label.toLowerCase()) || items[0];
    if (match && safeUrl(match.video)) {
      ref.src = match.video;
      ref.play().catch(() => {});
      caption.textContent = match.title;
    } else {
      ref.removeAttribute("src");
      caption.textContent = t("refMissing");
    }
  } catch {
    ref.removeAttribute("src");
    caption.textContent = "";
  }
}

$("#train").addEventListener("toggle", () => { if ($("#train").open && lastState) { refLabel = null; renderTraining(lastState, null, true); } });
$("#session").addEventListener("change", (e) => act("select", { session: e.target.value.trim() }));
$("#label").addEventListener("change", (e) => act("select", { label: e.target.value }));

function record() {
  const button = $("#btn-record");
  button.classList.add("flash");
  setTimeout(() => button.classList.remove("flash"), 250);
  act("record", { session: $("#session").value.trim(), label: $("#label").value });
}
$("#btn-record").addEventListener("click", record);
$("#btn-train").addEventListener("click", () => act("train", { holdout: $("#holdout").value || null }));

document.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
  // e.code is the physical key, so R works on Mongolian and Russian layouts too.
  if (!typing && $("#train").open && e.code === "KeyR" && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    record();
  }
});

let searchTimer = null;
$("#add-text").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  const q = e.target.value.trim();
  if (q.length < 2) return;
  searchTimer = setTimeout(async () => {
    try {
      const { items } = await api("/api/search", { q });
      $("#add-list").replaceChildren(...items.map((i) => { const o = el("option"); o.value = i.label; return o; }));
    } catch { /* dictionary not ready */ }
  }, 180);
});
$("#add-word").addEventListener("submit", (e) => {
  e.preventDefault();
  const word = $("#add-text").value.trim();
  if (word) { act("add_word", { word }); $("#add-text").value = ""; }
});

// ------------------------------------------------------------------ start

setView(view);
updateCounter();
applyLang();
