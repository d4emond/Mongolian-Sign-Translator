"use strict";

const TOKEN = document.querySelector('meta[name="studio-token"]').content;
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];
const SOURCE = "https://mnsl.mn/";
const BACKGROUND = "background";

// ------------------------------------------------------------------ strings

const STR = {
  mn: {
    brand: "Дохио орчуулагч",
    placesLabel: "Хэсгүүд",
    tabRead: "Дохио → Монгол", tabShow: "Монгол → Дохио", tabBank: "Жишээний сан", tabSettings: "Тохиргоо",
    langMongolian: "Монгол хэл", langSign: "Монгол дохионы хэл", swap: "Чиглэл солих",
    connecting: "Камер холбогдож байна…", disconnected: "Холболт тасарсан", cameraWait: "Камер хүлээж байна",
    fps: (f) => `Камер ${f} кадр/с`, offlinePill: "Офлайн",
    templatesPill: (n, l) => `${l} дохио, ${n} жишээ`, templatesNone: "Жишээ алга",
    dictBusy: "Толь бичиг татаж байна…", dictEntries: (n) => `Толь бичиг: ${n}`, dictNone: "Толь бичиг алга",
    close: "Хаах", cancel: "Болих", clear: "Арилгах", undo: "Буцаах", copy: "Хуулах", copied: "Хуулсан",
    readAloud: "Чангаар унших",
    // sign -> text
    matchesTitle: "Хамгийн ойр дохио",
    capturing: "Дохио бичиж байна…",
    armedNow: "Бичихэд бэлэн: дохиогоо үзүүлнэ үү",
    how: "Дохиогоо үзүүлээд гараа буулгана уу.",
    resultAccepted: (w) => `«${w}» гэж таньсан.`,
    resultAdded: (w) => `«${w}» гэж таньж, текстэд нэмсэн.`,
    resultTie: "Хоёр дохио хэт ойрхон байна. Зөвийг нь сонгоно уу.",
    resultFar: "Босгод багтах жишээ олдсонгүй. Хамгийн ойрыг доор харуулав.",
    resultBackground: "Дохио биш хөдөлгөөн гэж үзлээ.",
    resultEmpty: "Энэ хүрээнд харьцуулах жишээ алга.",
    noTemplates: "Одоогоор жишээ бичээгүй тул ямар ч дохио танигдахгүй. Эхлээд «Жишээний сан» хэсэгт таних дохиогоо өөрөө үзүүлж бичнэ үү.",
    openBank: "Жишээний сан нээх",
    accepted: "багтсан", tooFar: "хэт хол",
    distance: (d) => `зай ${d}`, similarity: (p) => `төстэй байдал ${p}%`,
    pickHintAi: "Зөв бол дарж текстэд оруулна.", correctHintAi: "Зөв үсгийг хайж сонгоход текстэд орно.",
    resultAi: "Загвар эргэлзэж байна. Зөвийг нь сонгоно уу.", aiScore: (p) => `загварын оноо ${p}%`,
    pickHint: "Зөв бол дарж текстэд оруулна. Хөдөлгөөн тань жишээ болж хадгалагдана.",
    showSign: "Дохиог үзэх",
    correctTitle: "Өөр дохио байсан уу?",
    correctHint: "Зөв үгийг хайж сонгоход текстэд орж, хөдөлгөөн тань тэр үгийн жишээ болно.",
    correctWait: "Эхлээд нэг дохио үзүүлнэ үү.",
    correctSent: (w) => `«${w}» гэж зассан.`,
    searchPlaceholder: "Үг хайх", ownWord: "миний үг", addTyped: "толь бичигт байхгүй үг болгож нэмэх",
    wordsEmpty: "Танигдсан дохио энд монгол үг болж гарна",
    autoAdd: "Босгод багтсан дохиог шууд нэмэх", leftHanded: "Зүүн гараар дохиолно",
    scope: "Хайх хүрээ", scopeAll: "Бүх дохио", scopeWords: "Үгс", scopeNumbers: "Тоо", scopeLetters: "Хурууны үсэг",
    scopeMine: "Миний жишээтэй дохио", scopeTopics: "Сэдэв",
    // finger cards
    fingerLayouts: "Хурууны байрлал",
    geometryNote: "Хурууны нугаралтыг гарын хүрээ дүрснээс ойролцоогоор тооцно. Далдлагдсан хурууг харах боломжгүй.",
    noHands: "Гараа камерт харуулна уу. Хуруу бүрийн байрлал энд гарна.",
    fingerCount: (n) => `Харагдаж буй хуруу: ${n}`, observation: "Ажиглалтын чанар",
    coasting: "Гар түр алдагдсан: байрлалыг өмнөх хөдөлгөөнөөс нь тооцож байна.",
    headFrame: "Толгой ялгарахгүй байна. Нүүр, цээжээ кадарт багтаана уу.",
    fingers: { thumb: "Эрхий", index: "Долоовор", middle: "Дунд", ring: "Ядам", pinky: "Чигчий" },
    states: { extended: "тэнийсэн", half: "хагас", curled: "атгасан" },
    sides: { Left: "Зүүн гар", Right: "Баруун гар" },
    palms: { camera: "Алга камер руу", away: "Алга гадагш", side: "Алга хажуу тийш" },
    // text -> sign
    sayLabel: "Монгол өгүүлбэр", sayPlaceholder: "Монголоор бичнэ үү", showSigns: "Дохио болгох",
    playerEmpty: "Монголоор бичээд «Дохио болгох» дарахад дохио энд дарааллаар тоглоно.",
    glossLabel: "Дохионы дараалал", openSource: "mnsl.mn дээр нээх",
    prev: "Өмнөх", replay: "Дахин", next: "Дараах", speed: "Хурд", loop: "Давтах",
    ownExample: "Таны бичсэн жишээ",
    noVideoOffline: (w) => `«${w}»: офлайн горимд бичлэг нээгдэхгүй. Энэ үгэнд таны бичсэн жишээ алга.`,
    noVideoFailed: (w) => `«${w}»: бичлэг нээгдсэнгүй. Энэ үгэнд таны бичсэн жишээ алга.`,
    noVideo: (w) => `«${w}»: толь бичигт бичлэг алга.`,
    kinds: { word: "үг", approx: "ойролцоо", number: "тоо", spelled: "хурууны үсэг", particle: "нүүрний хувирлаар", missing: "бичлэг алга" },
    credit: "Дохионы бичлэг mnsl.mn толь бичгийнх. Энэ нь үг бүрийг тусад нь дохио болгодог бөгөөд дохионы хэлний дүрмийн орчуулга биш.",
    downloadDict: "Толь бичиг татах",
    dictMissing: "Бичвэрийг дохио болгохын тулд mnsl.mn толь бичгийн жагсаалтыг нэг удаа татна.",
    dictOffline: "Толь бичиг алга. Офлайн горимыг түр унтраагаад жагсаалтыг нэг удаа татна уу.",
    translateFailed: "Орчуулж чадсангүй. Толь бичиг татагдсан эсэхийг шалгана уу.",
    historyTitle: "Сүүлийн орчуулгууд", historyClear: "Түүх арилгах",
    // template manager
    bankIntro: "Таних дохио бүрээ өөрөө 5–10 удаа үзүүлж бичнэ. Орчуулагч шинэ хөдөлгөөнийг эдгээр жишээтэй хэмжилтээр харьцуулдаг. Жишээ нэмэх тусам харьцуулах сонголт олширно. Бүгд зөвхөн энэ компьютерт хадгалагдана.",
    recordTitle: "Жишээ бичих", record: "Бичих (R)", recordCancel: "Болих (R)",
    recordIdle: "Товчийг дараад дохиогоо нэг удаа үзүүлж, гараа буулгана уу.",
    recordArmed: "Дараагийн бүтэн хөдөлгөөн хадгалагдана.",
    chooseTitle: "Дохио сонгох", currentSign: "Сонгосон дохио:",
    findSign: "Толь бичгээс хайх, өөрийн үг нэмэх", mySigns: "Миний үгсийн сан",
    session: "Сесс", sessionHint: "Сессийн нэрэнд латин үсэг, тоо, «-», «_» ашиглана. Жишээ нь day1.",
    background: "дохио биш хөдөлгөөн",
    refVideo: "Толь бичгийн бичлэг:", refNone: "Энэ үгийн бичлэг толь бичигт алга.",
    refBackground: "Гараа сул хөдөлгөх, нүүрээ маажих, дохио хооронд шилжих хөдөлгөөнийг бичнэ. Ингэвэл энгийн хөдөлгөөнийг дохио гэж андуурах нь багасна.",
    guidedTitle: "Дараалуулан бичих",
    guidedIntro: "Сонгосон хүрээний дохиог нэг нэгээр нь харуулна. Бичлэгийг үзээд дохиог нэг удаа давтан үзүүлж, гараа буулгахад жишээ хадгалагдаад дараагийн дохио гарч ирнэ.",
    guidedScope: "Дохионы хүрээ", guidedStart: "Эхлэх", guidedStop: "Дуусгах", skip: "Алгасах",
    guidedPos: (i, n) => `${i} / ${n}`,
    examplesTitle: "Хадгалсан жишээ", onlySelected: "Зөвхөн сонгосон дохио",
    examplesEmpty: "Хадгалсан жишээ алга.", examplesMore: (n) => `Өөр ${n} жишээ бий. Дохиогоор шүүж харна уу.`,
    play: "Тоглуулах", remove: "Устгах", confirmDelete: "Бүрмөсөн устгах уу?",
    sources: { recorded: "бичсэн", correction: "зассан", guided: "дараалуулан бичсэн", practice: "дараалуулан бичсэн" },
    seconds: (s) => `${s} сек`,
    countsTitle: "Дохио тус бүрийн жишээ", colSign: "Дохио", colTotal: "Нийт",
    compareTitle: "Харьцуулах", compareIntro: "Сүүлийн хөдөлгөөнийг хадгалсан жишээ бүртэй харьцуулна. Зай бага байх тусам ойр гэсэн үг.",
    compareButton: "Сүүлийн хөдөлгөөнийг харьцуулах", compareNone: "Харьцуулах зүйл алга. Нэг дохио үзүүлээд дахин дарна уу.",
    compareDone: (n) => `${n} жишээтэй харьцууллаа.`,
    colSession: "Сесс", colDistance: "Зай", colSimilarity: "Төстэй байдал", colResult: "Босго",
    // settings
    settingsIntro: "Өөрчлөлт шууд үйлчилж, энэ компьютерт хадгалагдана.",
    previewTitle: "Камерын дүрс", showMask: "Гар гэж ялгасан хэсгийг харуулах",
    groupCamera: "Камер", camera: "Камер сонгох", refreshCameras: "Дахин хайх", mirror: "Толин тусгалаар харуулах",
    cameraN: (n) => `Камер ${n}`,
    groupDetect: "Гар илрүүлэх", mode: "Илрүүлэх арга", modeSkin: "Арьсны өнгө", modeGlove: "Өнгөт бээлий",
    sensitivity: "Мэдрэмж", sensitivityHint: "Гар тасархай харагдвал нэмнэ. Орчны зүйл гар болж харагдвал бууруулна.",
    minArea: "Гарын хамгийн бага хэмжээ", minAreaHint: "Үүнээс жижиг хэсгийг гар гэж үзэхгүй. Кадрын талбайн хувиар.",
    useBackground: "Хөдөлгөөнгүй дэвсгэрийг хасах",
    groupColour: "Өнгө тохируулах",
    calibIntro: "Товчийг дараад гараа дүрсний голын хүрээг дүүргэж барина. Гурван секундийн дараа өнгийг авна.",
    calibSkin: "Арьсны өнгө авах", calibLeft: "Зүүн бээлийний өнгө авах", calibRight: "Баруун бээлийний өнгө авах",
    resetBackground: "Дэвсгэрийг шинээр авах", resetBackgroundHint: "Дэвсгэрийг шинээр авахын өмнө гараа кадраас гаргана уу.",
    groupMatch: "Дохио таних",
    threshold: "Зайн босго", thresholdHint: "Бага бол зөвхөн маш ойр хөдөлгөөнийг хүлээн авна. Их бол андуурах нь нэмэгдэнэ.",
    margin: "Дараагийн дохионоос ялгарах харьцаа", marginHint: "Хоёр дахь дохионоос дор хаяж ийм харьцаагаар ойр байж гэмээнэ танина.",
    groupNetwork: "Интернэт", offline: "Офлайн горим", offlineHint: "Асаалттай үед mnsl.mn руу ямар ч хүсэлт илгээхгүй. Таних ажиллагаа интернэт огт ашигладаггүй.",
    groupSpeech: "Дуут гаралт", speechOn: "Шинэ үгийг чангаар унших", voice: "Хоолой",
    voiceNone: "Энэ төхөөрөмжид суулгасан хоолой алга тул дуут гаралт ажиллахгүй. Орчуулагч дуугүйгээр бүрэн ажиллана.",
    voiceForeign: "Монгол хоолой суулгаагүй байна. Сонгосон хоолой өөр хэлнийх тул монгол үгийг буруу дуудна.",
    voiceLocal: "Зөвхөн энэ төхөөрөмжид суулгасан хоолойг ашиглана.",
    reset: "Анхны тохиргоонд буцаах", resetConfirm: "Бүх тохиргоог буцаах уу?", resetYes: "Буцаах",
  },
  en: {
    brand: "Sign Translator",
    placesLabel: "Sections",
    tabRead: "Sign → Mongolian", tabShow: "Mongolian → Sign", tabBank: "Examples", tabSettings: "Settings",
    langMongolian: "Mongolian", langSign: "Mongolian Sign Language", swap: "Swap direction",
    connecting: "Connecting to the camera…", disconnected: "Disconnected", cameraWait: "Waiting for camera",
    fps: (f) => `Camera ${f} fps`, offlinePill: "Offline",
    templatesPill: (n, l) => `${l} signs, ${n} examples`, templatesNone: "No examples",
    dictBusy: "Downloading dictionary…", dictEntries: (n) => `Dictionary: ${n}`, dictNone: "No dictionary",
    close: "Close", cancel: "Cancel", clear: "Clear", undo: "Undo", copy: "Copy", copied: "Copied",
    readAloud: "Read aloud",
    matchesTitle: "Closest signs",
    capturing: "Capturing sign…",
    armedNow: "Ready to record: show your sign",
    how: "Make a sign, then lower your hands.",
    resultAccepted: (w) => `Recognized as “${w}”.`,
    resultAdded: (w) => `Recognized as “${w}” and added to the text.`,
    resultTie: "Two signs are too close to call. Pick the right one.",
    resultFar: "No example is within the threshold. The closest are listed below.",
    resultBackground: "Treated as movement that isn’t a sign.",
    resultEmpty: "There are no examples to compare with in this scope.",
    noTemplates: "Nothing can be recognized yet because no examples are recorded. First record the signs you want recognized under “Examples”.",
    openBank: "Open Examples",
    accepted: "within", tooFar: "too far",
    distance: (d) => `distance ${d}`, similarity: (p) => `similarity ${p}%`,
    pickHintAi: "If it’s right, click to add it to the text.", correctHintAi: "Search for the right letter. It goes into the text.",
    resultAi: "The network is unsure. Pick the right one.", aiScore: (p) => `network score ${p}%`,
    pickHint: "If it’s right, click to add it to the text. Your movement is saved as an example.",
    showSign: "Watch the sign",
    correctTitle: "Was it a different sign?",
    correctHint: "Search for the right word. It goes into the text and your movement is saved as its example.",
    correctWait: "Make a sign first.",
    correctSent: (w) => `Corrected to “${w}”.`,
    searchPlaceholder: "Search for a word", ownWord: "my word", addTyped: "add as a word that isn’t in the dictionary",
    wordsEmpty: "Recognized signs appear here as Mongolian words",
    autoAdd: "Add signs within the threshold automatically", leftHanded: "I sign left-handed",
    scope: "Search in", scopeAll: "All signs", scopeWords: "Words", scopeNumbers: "Numbers", scopeLetters: "Fingerspelling letters",
    scopeMine: "Signs with my examples", scopeTopics: "Topics",
    fingerLayouts: "Finger layout",
    geometryNote: "Finger bend is estimated from the outline of the hand. Hidden fingers can’t be seen.",
    noHands: "Show your hands to the camera. Each finger’s position appears here.",
    fingerCount: (n) => `Visible fingers: ${n}`, observation: "Observation quality",
    coasting: "Hand briefly lost: position is estimated from its last movement.",
    headFrame: "Your head isn’t visible as a separate shape. Keep your face and chest in view.",
    fingers: { thumb: "Thumb", index: "Index", middle: "Middle", ring: "Ring", pinky: "Pinky" },
    states: { extended: "extended", half: "half", curled: "curled" },
    sides: { Left: "Left hand", Right: "Right hand" },
    palms: { camera: "Palm to camera", away: "Palm away", side: "Palm sideways" },
    sayLabel: "Mongolian sentence", sayPlaceholder: "Type in Mongolian", showSigns: "Show signs",
    playerEmpty: "Type Mongolian and press Show signs to play the signs here in order.",
    glossLabel: "Sign sequence", openSource: "Open on mnsl.mn",
    prev: "Previous", replay: "Replay", next: "Next", speed: "Speed", loop: "Repeat",
    ownExample: "Your recorded example",
    noVideoOffline: (w) => `“${w}”: videos aren’t available offline, and you have no example of this word.`,
    noVideoFailed: (w) => `“${w}”: the video didn’t open, and you have no example of this word.`,
    noVideo: (w) => `“${w}”: the dictionary has no video.`,
    kinds: { word: "word", approx: "near match", number: "number", spelled: "fingerspelled", particle: "facial expression", missing: "no video" },
    credit: "Sign videos come from the mnsl.mn dictionary. Each word is shown separately; this is not a grammatical MSL translation.",
    downloadDict: "Download dictionary",
    dictMissing: "To turn text into signs, download the mnsl.mn dictionary listing once.",
    dictOffline: "There is no dictionary yet. Turn offline mode off and download the listing once.",
    translateFailed: "Couldn’t translate. Check that the dictionary is downloaded.",
    historyTitle: "Recent translations", historyClear: "Clear history",
    bankIntro: "Record each sign you want recognized 5–10 times yourself. New movements are compared with these examples by measurement, so more examples give more to compare with. Everything stays on this computer.",
    recordTitle: "Record an example", record: "Record (R)", recordCancel: "Cancel (R)",
    recordIdle: "Press the button, make the sign once, then lower your hands.",
    recordArmed: "The next complete movement is saved.",
    chooseTitle: "Choose a sign", currentSign: "Selected sign:",
    findSign: "Search the dictionary or add your own word", mySigns: "My vocabulary",
    session: "Session", sessionHint: "Session names use Latin letters, digits, “-” and “_”, for example day1.",
    background: "movement that isn’t a sign",
    refVideo: "Dictionary video:", refNone: "The dictionary has no video for this word.",
    refBackground: "Record resting hands, scratching and moving between signs. Ordinary movement is then less likely to be taken for a sign.",
    guidedTitle: "Guided recording",
    guidedIntro: "Shows the signs in the chosen scope one at a time. Watch the video, make the sign once and lower your hands. The example is saved and the next sign comes up.",
    guidedScope: "Signs", guidedStart: "Start", guidedStop: "Finish", skip: "Skip",
    guidedPos: (i, n) => `${i} of ${n}`,
    examplesTitle: "Saved examples", onlySelected: "Selected sign only",
    examplesEmpty: "No saved examples.", examplesMore: (n) => `${n} more. Filter by sign to see them.`,
    play: "Play", remove: "Delete", confirmDelete: "Delete permanently?",
    sources: { recorded: "recorded", correction: "corrected", guided: "guided", practice: "guided" },
    seconds: (s) => `${s} s`,
    countsTitle: "Examples per sign", colSign: "Sign", colTotal: "Total",
    compareTitle: "Compare", compareIntro: "Compares your last movement with every saved example. A smaller distance means closer.",
    compareButton: "Compare last movement", compareNone: "Nothing to compare yet. Make a sign, then press again.",
    compareDone: (n) => `Compared with ${n} examples.`,
    colSession: "Session", colDistance: "Distance", colSimilarity: "Similarity", colResult: "Threshold",
    settingsIntro: "Changes apply immediately and are saved on this computer.",
    previewTitle: "Camera view", showMask: "Show what is picked out as a hand",
    groupCamera: "Camera", camera: "Choose camera", refreshCameras: "Search again", mirror: "Mirror the picture",
    cameraN: (n) => `Camera ${n}`,
    groupDetect: "Hand detection", mode: "Method", modeSkin: "Skin colour", modeGlove: "Coloured gloves",
    sensitivity: "Sensitivity", sensitivityHint: "Raise it if your hand looks broken up. Lower it if other things show up as hands.",
    minArea: "Smallest hand size", minAreaHint: "Smaller areas are never treated as a hand. Percent of the picture.",
    useBackground: "Ignore the still background",
    groupColour: "Colour calibration",
    calibIntro: "Press a button, then fill the box in the middle of the picture with your hand. The colour is sampled after three seconds.",
    calibSkin: "Sample skin colour", calibLeft: "Sample left glove", calibRight: "Sample right glove",
    resetBackground: "Relearn background", resetBackgroundHint: "Take your hands out of the picture before relearning the background.",
    groupMatch: "Recognition",
    threshold: "Distance threshold", thresholdHint: "Low accepts only very close movements. High causes more mix-ups.",
    margin: "Lead over the next sign", marginHint: "A sign is recognized only if it is closer than the runner-up by at least this ratio.",
    groupNetwork: "Internet", offline: "Offline mode", offlineHint: "When on, nothing is requested from mnsl.mn. Recognition never uses the internet.",
    groupSpeech: "Speech output", speechOn: "Read new words aloud", voice: "Voice",
    voiceNone: "No voices are installed on this device, so speech output is unavailable. Everything else works without it.",
    voiceForeign: "No Mongolian voice is installed. The selected voice is for another language and will mispronounce Mongolian.",
    voiceLocal: "Only voices installed on this device are used.",
    reset: "Restore defaults", resetConfirm: "Restore all settings?", resetYes: "Restore",
  },
};
STR.en.resetBackground = "Capture background again";
STR.en.resetBackgroundHint = "Take your hands out of the picture before capturing the background.";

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
function button(cls, text, onClick, label) {
  const node = el("button", cls, text);
  node.type = "button";
  if (label) node.setAttribute("aria-label", label);
  node.addEventListener("click", onClick);
  return node;
}
function option(value, text) {
  const node = el("option", "", text);
  node.value = value;
  return node;
}
function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

// The page gets ~15 states a second: rebuild a part only when its own data changed.
const memo = new Map();
function changed(key, value) {
  const signature = JSON.stringify(value) ?? "";
  if (memo.get(key) === signature) return false;
  memo.set(key, signature);
  return true;
}

const signName = (label) => (label === BACKGROUND ? t("background") : label);
const percent = (v) => Math.round(Math.min(Math.max(Number(v) || 0, 0), 1) * 100);
const dist = (v) => (Number.isFinite(v) ? v.toFixed(2) : "–");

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
const isOffline = () => Boolean(lastState && lastState.offline);

/** Where a sign's video can be played from right now, or "" when it can't. */
function videoUrl(item) {
  if (item.local && item.id) return apiUrl(`/media/${item.id}.mp4`).toString();
  return isOffline() ? "" : safeUrl(item.video);
}

const searches = new Map();
async function searchWords(q) {
  if (searches.has(q)) return searches.get(q);
  const { items } = await api("/api/search", { q });
  if (searches.size > 200) searches.clear();
  searches.set(q, items);
  return items;
}

/** The dictionary entry for a label (and entry id, when known). */
async function dictionaryItem(label, id) {
  try {
    const items = await searchWords(label.toLowerCase());
    return items.find((i) => id && i.id === id) || items.find((i) => i.label === label.toLowerCase()) || null;
  } catch {
    return null;
  }
}

// ------------------------------------------------------------------ places

const PLACES = ["sign-to-text", "text-to-sign", "templates", "settings"];
const translator = $("#translator");
const fromHash = () => (PLACES.includes(location.hash.slice(1)) ? location.hash.slice(1) : null);
let place = fromHash() || readPref("place", "sign-to-text");
if (!PLACES.includes(place)) place = "sign-to-text";

function go(next, focusTab = false) {
  place = next;
  writePref("place", place);
  history.replaceState(null, "", `#${place}`);
  applyPlace();
  if (focusTab) $(`#tab-${place}`).focus();
}

function applyPlace() {
  const translating = place === "sign-to-text" || place === "text-to-sign";
  translator.hidden = !translating;
  if (translating) {
    translator.dataset.dir = place;
    translator.setAttribute("aria-labelledby", `tab-${place}`);
    const signFirst = place === "sign-to-text";
    $("#lang-from").textContent = signFirst ? t("langSign") : t("langMongolian");
    $("#lang-to").textContent = signFirst ? t("langMongolian") : t("langSign");
  }
  $$(".under").forEach((node) => { node.hidden = node.dataset.under !== place; });
  $("#place-templates").hidden = place !== "templates";
  $("#place-settings").hidden = place !== "settings";
  $$("#places [role=tab]").forEach((tab) => {
    const on = tab.dataset.place === place;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
  });
  if (place !== "text-to-sign") mainViewer.pause();
  if (place !== "sign-to-text") closePeek();
  if (place !== "templates") { refViewer.stop(); exampleViewer.stop(); $("#example-player").hidden = true; }
  memo.delete("reference");
  if (place === "settings" && !camerasLoaded) loadCameras();
  moveStage();
  if (lastState) render(lastState);
}

$$("#places [role=tab]").forEach((tab) => tab.addEventListener("click", () => go(tab.dataset.place)));
$("#places").addEventListener("keydown", (e) => {
  const at = PLACES.indexOf(place);
  const next = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: PLACES.length - 1 }[e.key];
  if (next === undefined) return;
  e.preventDefault();
  go(PLACES[(next + PLACES.length) % PLACES.length], true);
});
window.addEventListener("hashchange", () => { const next = fromHash(); if (next && next !== place) go(next); });
$("#swap").addEventListener("click", () => go(place === "sign-to-text" ? "text-to-sign" : "sign-to-text"));
$("#btn-open-bank").addEventListener("click", () => go("templates", true));

// ------------------------------------------------------------------ language

function applyLang() {
  document.documentElement.lang = lang;
  document.title = t("brand");
  $$("[data-i18n]").forEach((node) => {
    const value = t(node.dataset.i18n);
    if (typeof value === "string") node.textContent = value;
  });
  $$("[data-i18n-placeholder]").forEach((node) => { node.placeholder = t(node.dataset.i18nPlaceholder); });
  $$("[data-i18n-aria]").forEach((node) => node.setAttribute("aria-label", t(node.dataset.i18nAria)));
  $$("[data-i18n-label]").forEach((node) => {
    node.setAttribute("aria-label", t(node.dataset.i18nLabel));
    node.title = t(node.dataset.i18nLabel);
  });
  $$(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  $("#words").dataset.empty = t("wordsEmpty");
  handCards.length = 0;
  $("#hands").querySelectorAll(".hand").forEach((node) => node.remove());
  memo.clear();
  applyPlace();
  renderGloss();
  renderHistory();
  updateSpeech();
  if (camerasLoaded) renderCameras();
}

$$(".lang button").forEach((b) =>
  b.addEventListener("click", () => { lang = b.dataset.lang; writePref("lang", lang); applyLang(); })
);

// ------------------------------------------------------------------ camera view (one, shared by the places)

const stage = $("#stage");
const stream = $("#stream");
let streamOn = false;

function moveStage() {
  const slot = $(`[data-stage="${place}"]`);
  if (!slot) { disconnectStream(); return; }
  if (stage.parentElement !== slot) slot.append(stage);
  connectStream();
}
function connectStream() {
  if (streamOn) return;
  streamOn = true;
  stream.src = apiUrl("/stream.mjpg", { r: Date.now() }).toString();
}
function disconnectStream() {
  streamOn = false;
  stream.removeAttribute("src");
}
stream.addEventListener("error", () => { if (streamOn) setTimeout(() => { if (streamOn) { streamOn = false; connectStream(); } }, 2000); });

// ------------------------------------------------------------------ sign viewer: video, own example or a message

const COLORS = {};
const cssColor = (name) => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
["thumb", "index", "middle", "ring", "pinky", "palm", "knuckle"].forEach((n) => { COLORS[n] = cssColor(n); });

const FINGER_CHAINS = { thumb: [0, 1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], pinky: [17, 18, 19, 20] };
const PALM_LINKS = [[0, 5], [5, 9], [9, 13], [13, 17], [0, 17]];

/** Maps image coordinates to the canvas so the whole recorded movement stays in view. */
function fitTemplate(template, W, H) {
  const a = template.aspect || 16 / 9;
  const xs = [], ys = [];
  for (const frame of template.frames) {
    for (const hand of frame.hands || []) for (const [x, y] of hand || []) { xs.push(x * a); ys.push(y); }
    if (frame.head) {
      const [x, y, w] = frame.head;
      xs.push((x - w / 2) * a, (x + w / 2) * a);
      ys.push(y - w * a * 0.65, y + w * a * 0.65);
    }
  }
  if (!xs.length) return null;
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const scale = Math.min((W * 0.8) / Math.max(x1 - x0, 0.05), (H * 0.76) / Math.max(y1 - y0, 0.05));
  const point = (x, y) => [W / 2 + (x * a - (x0 + x1) / 2) * scale, H * 0.54 + (y - (y0 + y1) / 2) * scale];
  return { a, scale, point };
}

function drawTemplate(canvas, frame, fit) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!fit) return;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const line = (points) => { ctx.beginPath(); points.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke(); };
  if (frame.head) {
    const [cx, cy] = fit.point(frame.head[0], frame.head[1]);
    const rx = (frame.head[2] * fit.a * fit.scale) / 2;
    ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#8a92a0"; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.ellipse(cx, cy, rx, rx * 1.25, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
  for (const hand of frame.hands || []) {
    if (!hand) continue;
    const pts = hand.map(([x, y]) => fit.point(x, y));
    ctx.lineWidth = 9;
    ctx.strokeStyle = COLORS.palm;
    for (const [i, j] of PALM_LINKS) line([pts[i], pts[j]]);
    for (const [name, chain] of Object.entries(FINGER_CHAINS)) { ctx.strokeStyle = COLORS[name]; line(chain.map((k) => pts[k])); }
    ctx.fillStyle = COLORS.knuckle;
    for (const k of [0, 1, 5, 9, 13, 17]) { ctx.beginPath(); ctx.arc(...pts[k], 6, 0, Math.PI * 2); ctx.fill(); }
  }
}

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

class Viewer {
  constructor(root, { controls = false } = {}) {
    this.canvas = el("canvas");
    this.canvas.width = 960;
    this.canvas.height = 720;
    this.canvas.setAttribute("role", "img");
    this.video = el("video");
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.preload = "auto";
    this.controls = controls;
    this.note = el("p", "viewer-note");
    this.tag = el("span", "viewer-tag");
    root.append(this.canvas, this.video, this.note, this.tag);
    this.run = null;
    this.mode("note", "");
    this.video.addEventListener("timeupdate", () => {
      if (this.run && this.run.video && this.video.duration) this.run.onProgress?.(this.video.currentTime / this.video.duration);
    });
    this.video.addEventListener("ended", () => { if (this.run && this.run.video) this.finish(this.run); });
    this.video.addEventListener("error", () => { if (this.run && this.run.video) this.fallback(this.run, "failed"); });
  }

  mode(name, text = "") {
    this.canvas.hidden = name !== "canvas";
    this.video.hidden = name !== "video";
    this.tag.hidden = name !== "canvas";
    this.tag.textContent = t("ownExample");
    this.note.textContent = text;
    this.canvas.parentElement?.classList.toggle("video", name === "video");
  }

  stop() {
    const run = this.run;
    this.run = null;
    if (run) { clearTimeout(run.timer); cancelAnimationFrame(run.raf); }
    this.video.pause();
    if (this.video.hasAttribute("src")) { this.video.removeAttribute("src"); this.video.load(); }
  }

  /** Stop playing but keep the last picture, e.g. while another place is open. */
  pause() {
    const run = this.run;
    if (!run) return;
    this.run = null;
    clearTimeout(run.timer);
    cancelAnimationFrame(run.raf);
    this.video.pause();
  }

  message(text) { this.stop(); this.mode("note", text); }

  /** Play a dictionary sign: its video, else the signer's own example, else say why not. */
  show(item, options = {}) {
    this.stop();
    const run = { item, speed: 1, ...options };
    this.run = run;
    const url = videoUrl(item);
    if (!url) { this.fallback(run, isOffline() ? "offline" : "missing"); return; }
    run.video = true;
    this.mode("video");
    this.video.controls = this.controls && reducedMotion.matches;
    this.video.loop = Boolean(run.loop);
    this.video.src = url;
    this.speed(run.speed);
    if (!this.video.controls) this.video.play().catch(() => {});
    run.timer = setTimeout(() => { if (this.run === run && this.video.readyState < 2) this.fallback(run, "failed"); }, 9000);
  }

  async fallback(run, reason) {
    clearTimeout(run.timer);
    run.video = false;
    this.video.pause();
    const example = ownExample(run.item);
    const template = example ? await loadTemplate(example.id) : null;
    if (this.run !== run) return;
    if (template && template.frames && template.frames.length) { this.animate(run, template); return; }
    const key = { offline: "noVideoOffline", failed: "noVideoFailed", missing: "noVideo" }[reason];
    this.mode("note", t(key)(run.item.label));
    if (!run.loop) run.timer = setTimeout(() => this.finish(run), 2000 / run.speed);
  }

  async showTemplate(id, options = {}) {
    this.stop();
    const run = { item: null, speed: 1, ...options };
    this.run = run;
    const template = await loadTemplate(id);
    if (this.run !== run) return;
    if (template && template.frames && template.frames.length) this.animate(run, template);
    else this.mode("note", t("examplesEmpty"));
  }

  animate(run, template) {
    const { canvas } = this;
    this.mode("canvas");
    canvas.setAttribute("aria-label", `${t("ownExample")}: ${signName(template.label || "")}`);
    const fit = fitTemplate(template, canvas.width, canvas.height);
    const last = template.frames.length - 1;
    run.start = performance.now();
    const step = (now) => {
      if (this.run !== run) return;
      const pace = (template.fps || 25) * run.speed;
      // rAF timestamps can be a little earlier than the start time taken with performance.now().
      const index = Math.max(0, Math.floor(((now - run.start) / 1000) * pace));
      drawTemplate(canvas, template.frames[Math.min(index, last)], fit);
      run.onProgress?.(Math.min(1, index / Math.max(last, 1)));
      if (index > last && now - run.start > (last / pace) * 1000 + 280) { // a short pause marks the end of a sign
        if (!run.loop) { this.finish(run); return; }
        run.start = now;
      }
      run.raf = requestAnimationFrame(step);
    };
    run.raf = requestAnimationFrame(step);
  }

  speed(value) {
    this.video.defaultPlaybackRate = value;
    this.video.playbackRate = value;
    if (this.run) { this.run.speed = value; this.run.start = performance.now(); }
  }

  finish(run) {
    if (this.run !== run) return;
    run.onDone?.();
  }
}

const mainViewer = new Viewer($("#viewer-main"));
const peekViewer = new Viewer($("#viewer-peek"), { controls: true });
const refViewer = new Viewer($("#viewer-ref"), { controls: true });
const exampleViewer = new Viewer($("#viewer-example"));

// ------------------------------------------------------------------ saved examples (data)

let examples = [];
const templateCache = new Map();

async function refreshExamples() {
  try { examples = (await api("/api/templates")).templates || []; } catch { examples = []; }
  renderExamples();
}
function ownExample(item) {
  const label = String(item.label || "").toLowerCase();
  return examples.find((e) => item.id && e.entry_id === item.id) || examples.find((e) => e.label.toLowerCase() === label) || null;
}
function loadTemplate(id) {
  if (!templateCache.has(id)) templateCache.set(id, api("/api/template", { id }).catch(() => null));
  return templateCache.get(id);
}

// ------------------------------------------------------------------ live state

let lastState = null;
const events = new EventSource(apiUrl("/events"));
events.onmessage = (e) => { const state = JSON.parse(e.data); if (state && state.recognition) render(state); };
events.onerror = () => {
  const pill = $("#st-camera");
  pill.textContent = t("disconnected");
  pill.className = "pill warn";
};

function render(state) {
  const wasOffline = isOffline();
  lastState = state;
  const { recognition: rec, recorder } = state;
  const cam = $("#st-camera");
  setText(cam, state.fps > 0 ? t("fps")(Math.round(state.fps)) : t("cameraWait"));
  cam.className = state.fps > 0 ? "pill ok" : "pill";
  setText($("#st-templates"), rec.templates ? t("templatesPill")(rec.templates, rec.labels) : t("templatesNone"));
  $("#st-templates").className = rec.templates ? "pill ok" : "pill warn";
  $("#st-offline").hidden = !state.offline;
  if (wasOffline !== state.offline) memo.delete("reference");
  if (changed("templates", state.templates)) refreshExamples();

  $("#stage-empty").hidden = state.fps > 0;
  $("#capture").hidden = !(rec.capturing || recorder.armed);
  $("#capture").classList.toggle("armed", recorder.armed && !rec.capturing);
  setText($("#capture-text"), rec.capturing ? t("capturing") : t("armedNow"));
  $("#stage-note").hidden = state.head !== "frame" || !state.hands.length;
  setText($("#stage-note"), t("headFrame"));

  renderScopes(state);
  renderDictionary(state);
  renderWords(state);
  if (place === "sign-to-text") { renderHands(state.hands); renderMatches(rec); }
  if (place === "templates") renderRecorder(state);
  renderSettings(state);
}

// ------------------------------------------------------------------ text -> sign: input

const sayText = $("#say-text");
function updateCounter() {
  $("#counter").textContent = `${sayText.value.length} / 500`;
  $("#btn-clear-text").hidden = !sayText.value;
}
sayText.addEventListener("input", updateCounter);
sayText.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#say").requestSubmit(); }
});
$("#btn-clear-text").addEventListener("click", () => { sayText.value = ""; updateCounter(); sayText.focus(); });
$("#say").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = sayText.value.trim();
  if (text) translate(text);
});
$("#btn-read-text").addEventListener("click", () => speak(sayText.value, true));

// recent sentences, kept in this browser only
const HISTORY_MAX = 12;
function readHistory() {
  try {
    const rows = JSON.parse(readPref("history", "[]"));
    return Array.isArray(rows) ? rows.filter((r) => typeof r === "string").slice(0, HISTORY_MAX) : [];
  } catch { return []; }
}
function remember(text) {
  writePref("history", JSON.stringify([text, ...readHistory().filter((r) => r !== text)].slice(0, HISTORY_MAX)));
  renderHistory();
}
function renderHistory() {
  const rows = readHistory();
  $("#history-panel").hidden = !rows.length;
  $("#history").replaceChildren(...rows.map((text) => {
    const li = el("li");
    li.append(button("history-item", text, () => { sayText.value = text; updateCounter(); translate(text); }));
    return li;
  }));
}
$("#btn-history-clear").addEventListener("click", () => { writePref("history", "[]"); renderHistory(); sayText.focus(); });

// ------------------------------------------------------------------ text -> sign: playlist

let segments = [];
let playlist = []; // dictionary items + {seg, letter}
let current = -1;

async function translate(text) {
  const message = $("#say-message");
  message.textContent = "";
  try {
    segments = (await api("/api/translate", { text })).segments;
    remember(text);
  } catch {
    segments = [];
    message.textContent = t("translateFailed");
  }
  playlist = [];
  segments.forEach((seg, s) => seg.items.forEach((item, i) => playlist.push({ ...item, seg: s, letter: seg.kind === "spelled" ? i : -1 })));
  current = -1;
  $("#cap-word").textContent = "";
  $("#cap-link").hidden = true;
  setProgress(0);
  if (playlist.length) playAt(0);
  else mainViewer.message(t("playerEmpty"));
  renderGloss();
}

function renderGloss() {
  const kinds = t("kinds");
  $("#gloss").replaceChildren(...segments.map((seg, s) => {
    const chip = el("button", `chip ${seg.kind}`);
    chip.type = "button";
    chip.dataset.seg = s;
    chip.title = [kinds[seg.kind], seg.kind === "particle" ? "" : seg.note].filter(Boolean).join(": ");
    if (seg.kind === "spelled") {
      const letters = el("span", "letters");
      seg.items.forEach((item, i) => {
        const tile = el("span", "letter", item.label);
        tile.dataset.letter = i;
        letters.append(tile);
      });
      chip.append(letters);
      chip.setAttribute("aria-label", `${seg.text}, ${kinds.spelled}`);
    } else {
      chip.append(el("span", "", seg.kind === "approx" ? seg.items[0].label : seg.text));
      if (seg.kind === "approx") chip.append(el("span", "hint", seg.text));
      if (seg.kind === "number" && seg.items.length > 1) chip.append(el("span", "hint", seg.items.map((i) => i.label).join(" + ")));
      if (seg.kind === "particle" || seg.kind === "missing") chip.append(el("span", "hint", kinds[seg.kind]));
    }
    if (!seg.items.length) chip.disabled = true;
    else chip.addEventListener("click", () => playAt(playlist.findIndex((p) => p.seg === s)));
    return chip;
  }));
  if (current < 0 && !mainViewer.run) mainViewer.mode("note", t("playerEmpty"));
  highlight();
}

function highlight() {
  const item = playlist[current];
  $$("#gloss .chip").forEach((chip) => {
    const on = Boolean(item) && Number(chip.dataset.seg) === item.seg;
    chip.classList.toggle("current", on);
    if (on) chip.setAttribute("aria-current", "true"); else chip.removeAttribute("aria-current");
    chip.querySelectorAll(".letter").forEach((tile) => tile.classList.toggle("current", on && Number(tile.dataset.letter) === item.letter));
  });
  $("#btn-prev").disabled = current <= 0;
  $("#btn-next").disabled = current < 0 || current >= playlist.length - 1;
  $("#btn-play").disabled = !playlist.length;
}

const speed = () => Number($("#speed").value) || 1;

function playAt(index) {
  if (index < 0 || index >= playlist.length) return;
  current = index;
  const item = playlist[index];
  $("#cap-word").textContent = item.label;
  const page = isOffline() ? "" : safeUrl(encodeURI(item.page || ""));
  $("#cap-link").hidden = !page;
  if (page) $("#cap-link").href = page;
  highlight();
  mainViewer.show(item, { speed: speed(), onProgress: setProgress, onDone: finishItem });
}
function finishItem() {
  if (current < playlist.length - 1) playAt(current + 1);
  else if ($("#loop").checked) playAt(0);
}
function setProgress(fraction) {
  $("#progress").style.width = `${Math.min(100, ((Math.max(current, 0) + fraction) / Math.max(playlist.length, 1)) * 100)}%`;
}
$("#btn-prev").addEventListener("click", () => playAt(current - 1));
$("#btn-next").addEventListener("click", () => playAt(current + 1));
$("#btn-play").addEventListener("click", () => playAt(Math.max(current, 0)));
$("#speed").addEventListener("change", () => mainViewer.speed(speed()));

// ------------------------------------------------------------------ word search box

/** An input with a list of dictionary words, own words and, optionally, the typed word itself. */
function makeCombo(input, list, { onPick, allowNew }) {
  let items = [], active = -1, timer = null, request = 0;
  input.setAttribute("role", "combobox");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-controls", list.id);
  input.setAttribute("aria-expanded", "false");
  input.autocomplete = "off";
  list.setAttribute("role", "listbox");

  const close = () => {
    list.hidden = true;
    active = -1;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  };
  const choose = (i) => {
    const item = items[i];
    if (!item) return;
    input.value = "";
    request++;
    close();
    onPick(item);
  };
  const draw = () => {
    list.replaceChildren(...items.map((item, i) => {
      const li = el("li", i === active ? "active" : "");
      li.id = `${list.id}-${i}`;
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", String(i === active));
      li.append(el("span", "combo-word", item.label), el("span", "combo-title", item.hint));
      li.addEventListener("pointerdown", (e) => { e.preventDefault(); choose(i); });
      return li;
    }));
    list.hidden = !items.length;
    input.setAttribute("aria-expanded", String(items.length > 0));
    if (active >= 0) input.setAttribute("aria-activedescendant", `${list.id}-${active}`);
    else input.removeAttribute("aria-activedescendant");
    list.children[active]?.scrollIntoView({ block: "nearest" });
  };
  const search = async () => {
    const q = input.value.trim().toLowerCase().replace(/\s+/g, " ");
    const mine = ++request;
    if (!q) { items = []; close(); return; }
    let found = [];
    try { found = await searchWords(q); } catch { /* no dictionary yet: own words still work */ }
    if (mine !== request) return;
    items = found.slice(0, 8).map((i) => ({ ...i, hint: i.title }));
    for (const word of lastState ? lastState.recorder.vocabulary : []) {
      if (word !== BACKGROUND && word.startsWith(q) && !items.some((i) => i.label === word)) items.push({ label: word, id: null, hint: t("ownWord") });
    }
    if (allowNew && !items.some((i) => i.label === q)) items.push({ label: q, id: null, hint: t("addTyped") });
    active = items.length ? 0 : -1;
    draw();
  };
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(search, 160); });
  input.addEventListener("focus", () => { if (input.value.trim()) search(); });
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { close(); return; }
    if (e.key === "Enter") { e.preventDefault(); if (!list.hidden) choose(active); return; }
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && items.length) {
      e.preventDefault();
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      draw();
    }
  });
}

// ------------------------------------------------------------------ sign -> text: matches and correction

let correctedNote = "";

function renderMatches(rec) {
  const empty = !rec.templates && !rec.ai;
  $("#no-templates").hidden = !empty;
  const message = $("#recognition-message");
  setText(message, rec.message || "");
  const correct = $("#correct-input");
  correct.disabled = !rec.segment;
  setText($("#correct-hint"), !rec.segment ? t("correctWait") : correctedNote || t(rec.ai ? "correctHintAi" : "correctHint"));

  if (!changed("matches", [rec.segment, rec.matches, rec.accepted, rec.added, empty])) return;
  const best = rec.matches[0];
  let result = empty ? "" : t("how");
  if (rec.segment && !empty) {
    if (rec.accepted) result = t(rec.added ? "resultAdded" : "resultAccepted")(signName(rec.accepted));
    else if (!best) result = t("resultEmpty");
    else if (best.label === BACKGROUND && best.accepted) result = t("resultBackground");
    else result = rec.ai ? t("resultAi") : best.accepted ? t("resultTie") : t("resultFar");
  }
  $("#match-result").textContent = result;
  $("#match-result").classList.toggle("ok", Boolean(rec.accepted));

  $("#matches").replaceChildren(...rec.matches.map((m, i) => {
    const li = el("li", `match ${m.accepted ? "within" : "far"}`);
    const pick = el("button", "match-pick");
    pick.type = "button";
    const ai = m.session === "ai";  // read by the letter network: a score, and nothing is saved
    pick.title = t(ai ? "pickHintAi" : "pickHint");
    pick.disabled = m.label === BACKGROUND;
    const bar = el("span", "bar");
    const fill = el("span");
    fill.style.width = `${percent(m.similarity)}%`;
    bar.append(fill);
    const facts = el("span", "facts");
    facts.append(bar, el("span", "", t(ai ? "aiScore" : "similarity")(percent(m.similarity))));
    if (!ai) facts.append(el("span", "", t("distance")(dist(m.distance))));
    pick.append(el("span", "rank", String(i + 1)), el("span", "word", signName(m.label)), el("span", "badge", t(m.accepted ? "accepted" : "tooFar")), facts);
    pick.addEventListener("click", () => { correctedNote = ""; act("pick", { segment: rec.segment, index: i }); });
    li.append(pick);
    if (m.label !== BACKGROUND) li.append(button("icon-btn match-play", "▶", () => peek(m), `${t("showSign")}: ${m.label}`));
    return li;
  }));
}

async function peek(match) {
  $("#peek").hidden = false;
  $("#peek-label").textContent = match.label;
  const item = await dictionaryItem(match.label, match.entry_id);
  if ($("#peek").hidden || $("#peek-label").textContent !== match.label) return;
  peekViewer.show(item || { label: match.label, id: match.entry_id }, { loop: true });
}
function closePeek() { $("#peek").hidden = true; peekViewer.stop(); }
$("#btn-peek-close").addEventListener("click", closePeek);

makeCombo($("#correct-input"), $("#correct-list"), {
  allowNew: true,
  onPick: (item) => {
    if (!lastState || !lastState.recognition.segment) return;
    correctedNote = t("correctSent")(item.label);
    act("correct", { segment: lastState.recognition.segment, label: item.label, entry: item.id || null });
  },
});

// ------------------------------------------------------------------ search scope

let topics = null;
let topicsBusy = false;

function renderScopes(state) {
  if (topics === null && state.dictionary.ready && !topicsBusy) {
    topicsBusy = true;
    api("/api/topics").then((body) => { topics = body.topics || []; }).catch(() => { topics = null; }).finally(() => { topicsBusy = false; });
  }
  if (changed("scopes", topics)) {
    const base = [["all", "scopeAll"], ["words", "scopeWords"], ["numbers", "scopeNumbers"], ["letters", "scopeLetters"], ["mine", "scopeMine"]];
    $$("select[data-scope]").forEach((select) => {
      const options = base.map(([value, key]) => option(value, t(key)));
      if (topics && topics.length) {
        const group = el("optgroup");
        group.label = t("scopeTopics");
        group.append(...topics.map((topic) => option(`topic:${topic.name}`, `${topic.name} (${topic.count})`)));
        options.push(group);
      }
      select.replaceChildren(...options);
      select.value = state.recognition.scope;
    });
  }
  $$("select[data-scope]").forEach((select) => {
    if (document.activeElement !== select && select.value !== state.recognition.scope) select.value = state.recognition.scope;
  });
}
$$("select[data-scope]").forEach((select) => select.addEventListener("change", () => act("scope", { value: select.value })));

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
  const svg = svgEl("svg", { viewBox: "0 0 100 100", "aria-hidden": "true" });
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
  const count = el("p", "palm");
  const quality = el("p", "quality");
  const qualityBar = el("span", "bar");
  const qualityFill = el("span");
  const qualityText = el("span");
  qualityBar.append(qualityFill);
  quality.append(el("span", "", t("observation")), qualityBar, qualityText);
  const note = el("p", "coasting", t("coasting"));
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
  info.append(title, palm, count, list, quality, note);
  root.append(svg, info);
  return { root, lines, dots, title, palm, count, quality, qualityFill, qualityText, note, rows };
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
    setText(card.title, t("sides")[hand.handedness] || hand.handedness);
    setText(card.palm, t("palms")[hand.palm] || hand.palm);
    setText(card.count, t("fingerCount")(hand.count ?? hand.extended));
    card.quality.hidden = typeof hand.quality !== "number";
    card.qualityFill.style.width = `${percent(hand.quality)}%`;
    setText(card.qualityText, `${percent(hand.quality)}%`);
    card.note.hidden = !hand.coasting;
    card.root.classList.toggle("lost", Boolean(hand.coasting));
    for (const finger of hand.fingers) {
      const row = card.rows[finger.name];
      row.fill.style.width = `${Math.round((1 - finger.bend) * 100)}%`;
      setText(row.state, t("states")[finger.state] || finger.state);
      row.state.className = `state ${finger.state}`;
    }
  });
}

// ------------------------------------------------------------------ sign -> text: transcript

const spoken = { epoch: null, count: 0 };

function renderWords(state) {
  if (changed("words", [state.epoch, state.words])) {
    const before = spoken.epoch === state.epoch ? spoken.count : state.words.length;
    $("#words").replaceChildren(...state.words.flatMap((w, i) => {
      const span = el("span", i >= before ? "new" : "", w);
      return i ? [document.createTextNode(" "), span] : [span];
    }));
    $("#btn-undo").disabled = $("#btn-clear").disabled = $("#btn-copy").disabled = !state.words.length;
  }
  if (spoken.epoch !== state.epoch) { spoken.epoch = state.epoch; spoken.count = state.words.length; return; }
  if (state.words.length > spoken.count && $("#speech-on").checked) speak(state.words.slice(spoken.count).join(" "));
  spoken.count = state.words.length;
}

$("#btn-speak").addEventListener("click", () => lastState && speak(lastState.words.join(" "), true));
$("#btn-undo").addEventListener("click", () => act("undo"));
$("#btn-clear").addEventListener("click", () => act("clear"));
$("#btn-copy").addEventListener("click", async () => {
  if (!lastState) return;
  try {
    await navigator.clipboard.writeText(lastState.words.join(" "));
    $("#btn-copy").textContent = t("copied");
    setTimeout(() => { $("#btn-copy").textContent = t("copy"); }, 1500);
  } catch { /* clipboard blocked */ }
});

// ------------------------------------------------------------------ speech out: voices installed on this device only

const synth = window.speechSynthesis;
let voices = [];

function loadVoices() {
  const rank = (v) => (v.lang.toLowerCase().startsWith("mn") ? 0 : 1);
  voices = synth ? synth.getVoices().filter((v) => v.localService === true) : [];
  voices.sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name));
  const saved = readPref("voice", "");
  $("#voice").replaceChildren(...voices.map((v) => option(v.name, `${v.name} (${v.lang})`)));
  if (voices.some((v) => v.name === saved)) $("#voice").value = saved;
  updateSpeech();
}
const currentVoice = () => voices.find((v) => v.name === $("#voice").value) || null;

function updateSpeech() {
  const voice = currentVoice();
  $("#speech-controls").hidden = !voice;
  $("#speech-on").checked = Boolean(voice) && readPref("speech", "0") === "1";
  $$("[data-speech]").forEach((node) => { node.hidden = !$("#speech-on").checked; });
  const mongolian = voice && voice.lang.toLowerCase().startsWith("mn");
  $("#voice-note").textContent = !voice ? t("voiceNone") : mongolian ? t("voiceLocal") : `${t("voiceForeign")} ${t("voiceLocal")}`;
}
$("#speech-on").addEventListener("change", (e) => { writePref("speech", e.target.checked ? "1" : "0"); updateSpeech(); });
$("#voice").addEventListener("change", (e) => { writePref("voice", e.target.value); updateSpeech(); });
if (synth) synth.addEventListener?.("voiceschanged", loadVoices);

function speak(text, interrupt = false) {
  const voice = currentVoice();
  if (!voice || !text || !text.trim()) return;
  if (interrupt) synth.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.voice = voice;
  utterance.lang = voice.lang;
  utterance.rate = 0.95;
  synth.speak(utterance);
}

// ------------------------------------------------------------------ dictionary status

function renderDictionary(state) {
  const dict = state.dictionary;
  const pill = $("#st-dict");
  setText(pill, dict.ready ? t("dictEntries")(dict.entries) : dict.busy ? t("dictBusy") : t("dictNone"));
  pill.className = dict.ready ? "pill ok" : "pill warn";
  $("#dict-box").hidden = dict.ready && !dict.message;
  setText($("#dict-message"), dict.message || (dict.ready ? "" : t(state.offline ? "dictOffline" : "dictMissing")));
  $("#btn-dict").hidden = dict.ready || dict.busy || state.offline;
  if (changed("dictionary", [dict.ready, dict.fetched])) { searches.clear(); topics = null; }
}
$("#btn-dict").addEventListener("click", () => act("dictionary_update"));

// ------------------------------------------------------------------ template manager

function renderRecorder(state) {
  const rec = state.recorder;
  const session = $("#session");
  if (document.activeElement !== session && session.value !== rec.session) session.value = rec.session;
  const select = $("#label");
  if (changed("vocabulary", rec.vocabulary)) select.replaceChildren(...rec.vocabulary.map((word) => option(word, signName(word))));
  if (document.activeElement !== select && select.value !== rec.label) select.value = rec.label;
  const guided = rec.guided || {};
  setText($("#chosen-label"), signName(guided.active ? guided.label : rec.label) || "—");

  const record = $("#btn-record");
  record.setAttribute("aria-pressed", String(rec.armed));
  record.disabled = Boolean(guided.active);
  setText($("#record-text"), t(rec.armed ? "recordCancel" : "record"));
  setText($("#record-hint"), t(rec.armed ? "recordArmed" : "recordIdle"));
  setText($("#record-message"), rec.message || "");

  $("#guided").hidden = !guided.active;
  $("#btn-guided-start").disabled = Boolean(guided.active);
  setText($("#guided-message"), guided.message || "");
  if (guided.active) {
    setText($("#guided-pos"), t("guidedPos")(guided.index + 1, guided.total));
    setText($("#guided-label"), guided.label);
  }
  if (changed("reference", guided.active ? guided.id : rec.label)) showReference(guided.active ? guided : { label: rec.label });
  if (changed("counts", [rec.counts, rec.vocabulary, rec.label])) renderCounts(rec);
  if (changed("selected", rec.label) && $("#only-selected").checked) renderExamples();
}

async function showReference(target) {
  const title = $("#ref-title");
  title.textContent = "";
  if (!target.label || target.label === BACKGROUND) { refViewer.message(target.label ? t("refBackground") : ""); return; }
  const wanted = memo.get("reference");
  const item = await dictionaryItem(target.label, target.id);
  if (memo.get("reference") !== wanted || place !== "templates") return;
  const sign = item || (target.video ? target : null);
  if (!sign) { refViewer.message(t("refNone")); return; }
  title.textContent = sign.title || "";
  refViewer.show(sign, { loop: true });
}

function selectSign(label) {
  const known = lastState && lastState.recorder.vocabulary.includes(label);
  if (known) act("select", { label, session: $("#session").value.trim() });
  else act("add_word", { word: label });
}
makeCombo($("#sign-input"), $("#sign-list"), { allowNew: true, onPick: (item) => selectSign(item.label) });
$("#label").addEventListener("change", (e) => selectSign(e.target.value));
$("#session").addEventListener("change", (e) => { if (e.target.value.trim()) act("select", { session: e.target.value.trim() }); });

function record() {
  if (!lastState || $("#btn-record").disabled) return;
  act("record", { label: lastState.recorder.label, session: $("#session").value.trim() });
}
$("#btn-record").addEventListener("click", record);
document.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName) && document.activeElement.type !== "checkbox";
  // e.code is the physical key, so R works on Mongolian and Russian layouts too.
  if (!typing && place === "templates" && e.code === "KeyR" && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    record();
  }
});
["start", "next", "prev", "stop"].forEach((step) => $(`#btn-guided-${step}`).addEventListener("click", () => act(`guided_${step}`)));

function renderCounts(rec) {
  const sessions = Object.keys(rec.counts).sort();
  const head = el("tr");
  const th = (text) => { const node = el("th", "", text); node.scope = "col"; return node; };
  head.append(th(t("colSign")), ...sessions.map(th), th(t("colTotal")));
  const recorded = new Set(sessions.flatMap((s) => Object.keys(rec.counts[s])));
  const words = [...new Set([...rec.vocabulary, ...recorded])];
  const rows = words.map((word) => {
    const tr = el("tr", word === rec.label ? "selected" : "");
    const name = el("td");
    name.append(button("link", signName(word), () => selectSign(word)));
    const each = sessions.map((s) => rec.counts[s][word] || 0);
    const total = each.reduce((a, b) => a + b, 0);
    tr.append(name, ...each.map((n) => el("td", "", String(n))), el("td", total ? "total" : "total low", String(total)));
    return tr;
  });
  const thead = el("thead"), tbody = el("tbody");
  thead.append(head);
  tbody.append(...rows);
  $("#counts").replaceChildren(thead, tbody);
}

const EXAMPLES_SHOWN = 60;
function renderExamples() {
  const only = $("#only-selected").checked && lastState ? lastState.recorder.label : null;
  const rows = examples.filter((e) => !only || e.label === only);
  const when = (iso) => {
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? "" : date.toLocaleString(lang === "mn" ? "mn-MN" : "en-GB", { dateStyle: "medium", timeStyle: "short" });
  };
  $("#examples").replaceChildren(...rows.slice(0, EXAMPLES_SHOWN).map((e) => {
    const li = el("li", "example");
    const facts = [e.session, when(e.created), t("seconds")(Number(e.seconds || 0).toFixed(1)), t("sources")[e.source] || ""].filter(Boolean).join(" · ");
    const about = el("div", "example-about");
    about.append(el("strong", "", signName(e.label)), el("span", "foot-note", facts));
    const actions = el("div", "example-actions");
    const normal = () => {
      const remove = button("btn", t("remove"), () => ask(), `${t("remove")}: ${signName(e.label)}`);
      actions.replaceChildren(button("btn", t("play"), () => playExample(e), `${t("play")}: ${signName(e.label)}`), remove);
      return remove;
    };
    const ask = () => {
      const no = button("btn", t("cancel"), () => normal().focus());
      const yes = button("btn danger", t("remove"), () => { yes.disabled = no.disabled = true; act("delete_template", { id: e.id }); });
      actions.replaceChildren(el("span", "confirm-text", t("confirmDelete")), yes, no);
      no.focus();
    };
    actions.addEventListener("keydown", (event) => { if (event.key === "Escape" && actions.querySelector(".danger")) normal().focus(); });
    normal();
    li.append(about, actions);
    return li;
  }));
  const more = rows.length - EXAMPLES_SHOWN;
  $("#examples-note").textContent = !rows.length ? t("examplesEmpty") : more > 0 ? t("examplesMore")(more) : "";
}
$("#only-selected").addEventListener("change", renderExamples);

function playExample(example) {
  $("#example-player").hidden = false;
  $("#example-label").textContent = signName(example.label);
  exampleViewer.showTemplate(example.id, { loop: true });
}
$("#btn-example-close").addEventListener("click", () => { $("#example-player").hidden = true; exampleViewer.stop(); });

$("#btn-compare").addEventListener("click", async () => {
  const table = $("#compare"), message = $("#compare-message");
  let rows = [];
  try { rows = (await api("/api/compare")).rows || []; } catch { rows = []; }
  message.textContent = rows.length ? t("compareDone")(rows.length) : t("compareNone");
  if (!rows.length) { table.replaceChildren(); return; }
  const thead = el("thead"), tbody = el("tbody"), head = el("tr");
  for (const key of ["colSign", "colSession", "colDistance", "colSimilarity", "colResult"]) { const th = el("th", "", t(key)); th.scope = "col"; head.append(th); }
  thead.append(head);
  tbody.append(...rows.slice(0, 50).map((r) => {
    const tr = el("tr", r.accepted ? "within" : "far");
    tr.append(el("td", "", signName(r.label)), el("td", "", r.session), el("td", "", dist(r.distance)), el("td", "", `${percent(r.similarity)}%`), el("td", "", t(r.accepted ? "accepted" : "tooFar")));
    return tr;
  }));
  table.replaceChildren(thead, tbody);
});

// ------------------------------------------------------------------ settings

const sentAt = new Map(); // setting -> when it was changed here, so an older state can't undo it on screen
const OUTPUTS = {
  sensitivity: (v) => `${Math.round(v * 100)}%`,
  min_area: (v) => `${(v * 100).toFixed(1)}%`,
  threshold: (v) => v.toFixed(2),
  margin: (v) => `${v.toFixed(2)}×`,
};
function showOutput(key, value) {
  $$(`[data-output="${key}"]`).forEach((node) => setText(node, OUTPUTS[key](Number(value))));
}
const sending = new Map();
function sendSetting(key, value) {
  sentAt.set(key, Date.now());
  clearTimeout(sending.get(key)); // while a slider moves, send at most every 80 ms
  sending.set(key, setTimeout(() => act("setting", { key, value }), 80));
}
function valueOf(node) {
  if (node.type === "checkbox") return node.checked;
  return node.type === "range" ? Number(node.value) : node.value;
}
$$("[data-setting]").forEach((node) => node.addEventListener(node.type === "range" ? "input" : "change", () => {
  const key = node.dataset.setting, value = valueOf(node);
  if (OUTPUTS[key]) showOutput(key, value);
  sendSetting(key, value);
}));

function renderSettings(state) {
  const settings = state.settings || {};
  setText($("#settings-message"), state.settings_message || "");
  for (const node of $$("[data-setting]")) {
    const key = node.dataset.setting;
    if (!(key in settings) || Date.now() - (sentAt.get(key) || 0) < 1000) continue;
    if (node.type === "checkbox") node.checked = Boolean(settings[key]);
    else if (node.type === "radio") node.checked = node.value === settings[key];
    else if (Number(node.value) !== settings[key]) node.value = settings[key];
    if (OUTPUTS[key]) showOutput(key, settings[key]);
  }
  $$("[data-calibrate]").forEach((node) => { node.hidden = node.dataset.mode !== settings.mode; });
  const camera = $("#set-camera");
  if (document.activeElement !== camera && Date.now() - (sentAt.get("camera") || 0) > 1000) camera.value = String(settings.camera);
}

let camerasLoaded = false;
let cameras = [];
function renderCameras() {
  const current = lastState && lastState.settings ? lastState.settings.camera : 0;
  const list = cameras.some((c) => c.index === current) ? cameras : [{ index: current }, ...cameras];
  $("#set-camera").replaceChildren(...list.map((c) => option(String(c.index), lang === "mn" && c.label ? c.label : t("cameraN")(c.index))));
  $("#set-camera").value = String(current);
}
async function loadCameras() {
  camerasLoaded = true;
  $("#btn-cameras").disabled = true;
  try { cameras = (await api("/api/cameras")).cameras || []; } catch { cameras = []; }
  $("#btn-cameras").disabled = false;
  renderCameras();
}
$("#btn-cameras").addEventListener("click", loadCameras);
$("#set-camera").addEventListener("change", (e) => sendSetting("camera", Number(e.target.value)));

let countdown = null;
function calibrate(target) {
  clearInterval(countdown);
  let left = 3;
  const box = $("#calib-box"), text = $("#calib-count");
  const end = () => { clearInterval(countdown); box.hidden = true; };
  box.hidden = false;
  text.textContent = left;
  countdown = setInterval(() => {
    left -= 1;
    if (place !== "settings") { end(); return; }
    if (left > 0) { text.textContent = left; return; }
    end();
    act("calibrate", { target });
  }, 1000);
}
$$("[data-calibrate]").forEach((node) => node.addEventListener("click", () => calibrate(node.dataset.calibrate)));
$("#btn-reset-background").addEventListener("click", () => act("reset_background"));

function confirmReset(open) {
  $("#reset-confirm").hidden = !open;
  $("#btn-reset").hidden = open;
  $(open ? "#btn-reset-no" : "#btn-reset").focus();
}
$("#btn-reset").addEventListener("click", () => confirmReset(true));
$("#btn-reset-no").addEventListener("click", () => confirmReset(false));
$("#btn-reset-yes").addEventListener("click", () => { sentAt.clear(); act("reset_settings"); confirmReset(false); });

// ------------------------------------------------------------------ start

updateCounter();
loadVoices();
applyLang();
