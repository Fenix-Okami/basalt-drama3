"use strict";
/* The Voices page: type a text, with tags and a direction, and hear it in a saved voice. A voice is a recording and its words under a
   name. The top bar links the page when the state says `speech`. Saved voices live on the server (v1/audio/voices); what was spoken
   stays in the page until a reload.
   The browser turns any sound file it can read, or the microphone, into mono WAV before it is sent. */
(globalThis.BTViews ??= {}).voices = (() => {
const $ = s => document.getElementById("vo-" + s);
const t = (k, p) => BTI18N.t(k, p);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ROUTE = "v1/audio/voices", RATE = 44100, LONGEST = 60, FILE_MAX = 100 * 2 ** 20;
const svg = d => `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;
const ICON = { play: svg('<path d="M7 5l12 7-12 7z"/>'), pause: svg('<path d="M7 5h3v14H7zM14 5h3v14h-3z"/>'), stop: svg('<path d="M7 7h10v10H7z"/>'), del: svg('<path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/>'),
  close: svg('<path d="M6 6l12 12M18 6L6 18"/>'), down: svg('<path d="M12 4v11M7 11l5 5 5-5M5 20h14"/>') };
// what Fish documents for Drama 3; any other wording in brackets works as well
const SOUNDS = ["laughs", "sighs", "gasps", "clears throat", "pause"], WORDS = ["whisper", "soft", "emphasis", "slow", "fast"];
const CUE = /\[[^[\]\n]*\]|<\/?[a-z][\w-]*>|<\|[^|>\n]*\|>/gi;

let voices = null, picked = "", sure = "", live = null, problem = "";   // picked: "" is the model's own voice
let clip = null, mic = null, saving = false;                             // the new voice: its WAV, the running recording
const sample = new Audio();
let sampleOf = "", sampleUrl = "";

async function ask(path, options = {}) {
  const key = BTLock.key(), headers = key ? { Authorization: `Bearer ${key}` } : {};
  if (options.body) headers["Content-Type"] = "application/json";
  let r;
  try { r = await fetch(path, { cache: "no-store", ...options, headers }); } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error(t('voices.errOffline'));
  }
  if (r.status === 401) BTLock.show(!!key);
  if (!r.ok) { const body = await r.json().catch(() => ({})); throw new Error((body.error && body.error.message) || `HTTP ${r.status}`); }
  return r;
}
const path = name => `${ROUTE}/${encodeURIComponent(name)}`;
function note(el, text, bad) { el.textContent = text; el.classList.toggle("bad", !!bad); }

function orb(name) {
  let h = 0;
  for (const c of name.toLowerCase()) h = (h * 31 + c.codePointAt(0)) % 360;
  return `<span class="vo-orb${name ? "" : " own"}" style="--h:${h}" aria-hidden="true"></span>`;
}
const TABS = ["settings", "history", "guide"];
function tab(name) {
  for (const x of TABS) {
    $(x).hidden = x !== name;
    $(`tab-${x}`).setAttribute("aria-selected", x === name);
    $(`tab-${x}`).tabIndex = x === name ? 0 : -1;
  }
}

/* ---------- the saved voices ---------- */
async function load() {
  try { voices = (await (await ask(ROUTE)).json()).data; problem = ""; } catch (e) { problem = e.message; }
  if (voices && picked && !voices.some(v => v.name === picked)) picked = "";
  draw();
}
function draw() {
  const row = (name, title, meta, tools) => `<li class="vo-row${name === picked ? " on" : ""}"><button type="button" class="vo-pick" data-pick="${esc(name)}" aria-pressed="${name === picked}">${orb(name)}`
    + `<b dir="auto">${esc(title)}</b><span dir="auto">${esc(meta)}</span></button>${tools}</li>`;
  const tool = (act, name, icon, label, cls = "") => `<button type="button" class="vo-tool${cls}" data-${act}="${esc(name)}" title="${esc(label)}" aria-label="${esc(label)}">${icon}</button>`;
  const focus = $("list").contains(document.activeElement) ? Object.entries(document.activeElement.dataset)[0] : null;
  $("list").innerHTML = row("", t('voices.own'), t('voices.ownNote'), "")
    + (voices || []).map(v => row(v.name, v.name, `${t('voices.seconds', { n: BTI18N.num(v.seconds, 1) })} · ${v.text}`,
      tool("hear", v.name, sampleOf === v.name ? ICON.stop : ICON.play, t('voices.hear', { name: v.name }))
      + (sure === v.name ? `<button type="button" class="vo-sure" data-delete="${esc(v.name)}">${esc(t('voices.sure'))}</button>`
        : tool("delete", v.name, ICON.del, t('voices.delete', { name: v.name }))))).join("");
  if (focus) for (const b of $("list").querySelectorAll("button")) if (b.dataset[focus[0]] === focus[1]) b.focus();
  note($("list-note"), problem || (voices && !voices.length ? t('voices.empty') : ""), !!problem);
  $("as").innerHTML = `${orb(picked)}<b dir="auto">${esc(picked || t('voices.own'))}</b>`;
}
function silence() { sample.pause(); sampleOf = ""; if (sampleUrl) URL.revokeObjectURL(sampleUrl); sampleUrl = ""; }
async function hear(name) {
  const same = sampleOf === name;
  silence();
  if (!same) {
    if (sounding) sounding.pause();
    sampleOf = name;
    try {
      const url = URL.createObjectURL(await (await ask(`${path(name)}/sample`)).blob());
      if (sampleOf !== name) return URL.revokeObjectURL(url);
      sample.src = sampleUrl = url;
      await sample.play();
    } catch (e) { if (sampleOf === name && e.name !== "AbortError") { silence(); problem = e.message; } }
  }
  draw();
}
async function remove(name) {
  if (sure !== name) { sure = name; draw(); setTimeout(() => { if (sure === name) { sure = ""; draw(); } }, 4000); return; }
  sure = "";
  if (sampleOf === name) silence();
  try { await ask(path(name), { method: "DELETE" }); await load(); } catch (e) { problem = e.message; draw(); }
}
function onList(e) {
  const b = e.target.closest("button");
  if (!b) return;
  if ("pick" in b.dataset) { picked = b.dataset.pick; draw(); }
  else if ("hear" in b.dataset) hear(b.dataset.hear);
  else remove(b.dataset.delete);
}

/* ---------- a new voice ---------- */
// one channel at RATE as 16-bit WAV
function wav(samples) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const word = (at, s) => { for (let i = 0; i < 4; i++) out.setUint8(at + i, s.charCodeAt(i)); };
  word(0, "RIFF"); out.setUint32(4, 36 + samples.length * 2, true); word(8, "WAVE"); word(12, "fmt ");
  out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true); out.setUint32(24, RATE, true);
  out.setUint32(28, RATE * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true); word(36, "data");
  out.setUint32(40, samples.length * 2, true);
  samples.forEach((x, i) => out.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, x)) * 32767), true));
  return new Blob([out.buffer], { type: "audio/wav" });
}
async function take(blob) {
  dropClip();
  const status = $("new-note"), mine = clip = {};
  note(status, "");
  try {
    if (blob.size > FILE_MAX) throw new RangeError();
    let sound;
    try { sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer()); } catch (_) { throw new Error(t('voices.errRead')); }
    if (sound.duration > LONGEST) throw new RangeError();
    const mono = new Float32Array(sound.length);
    for (let c = 0; c < sound.numberOfChannels; c++) sound.getChannelData(c).forEach((x, i) => { mono[i] += x / sound.numberOfChannels; });
    if (clip !== mine) return;
    clip = { blob: wav(mono) };
    $("clip").src = clip.url = URL.createObjectURL(clip.blob);
    $("clip").hidden = false;
  } catch (e) {
    if (clip !== mine) return;
    clip = null;
    note(status, e instanceof RangeError ? t('voices.errLong', { n: LONGEST }) : e.message, true);
  }
}
function dropClip() {
  if (clip && clip.url) URL.revokeObjectURL(clip.url);
  clip = null;
  $("clip").pause(); $("clip").removeAttribute("src"); $("clip").hidden = true;
}
async function record() {
  if (mic) { if (mic.recorder) mic.recorder.stop(); return; }
  const mine = mic = {};
  let stream;
  try {
    // the browser's clean-up for calls changes how a voice sounds
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch (_) { mic = null; note($("new-note"), t('voices.errMic'), true); return; }
  if (mic !== mine) { stream.getTracks().forEach(x => x.stop()); return; }        // the form was closed meanwhile
  dropClip(); note($("new-note"), "");
  const parts = [], recorder = mine.recorder = new MediaRecorder(stream), since = Date.now();
  recorder.ondataavailable = e => parts.push(e.data);
  recorder.onstop = () => {
    clearInterval(mine.timer);
    stream.getTracks().forEach(x => x.stop());
    if (mic !== mine) return;
    mic = null; drawRecord();
    take(new Blob(parts, { type: recorder.mimeType }));
  };
  recorder.start();
  const tick = () => { mine.seconds = Math.floor((Date.now() - since) / 1000); drawRecord(); if (mine.seconds >= LONGEST - 1) recorder.stop(); };
  mine.timer = setInterval(tick, 250); tick();
}
function drawRecord() {
  $("record").textContent = mic ? t('voices.stop', { n: mic.seconds || 0 }) : t('voices.record');
  $("record").classList.toggle("rec", !!mic);
}
function form(open) {
  $("new").hidden = !open; $("add").hidden = open;
  if (open) return $("name").focus();
  const was = mic; mic = null;
  if (was && was.recorder && was.recorder.state !== "inactive") was.recorder.stop();
  dropClip(); drawRecord(); note($("new-note"), "");
  $("new").reset();
}
const base64 = blob => new Promise((ok, fail) => {
  const r = new FileReader();
  r.onload = () => ok(r.result.slice(r.result.indexOf(",") + 1)); r.onerror = () => fail(r.error); r.readAsDataURL(blob);
});
async function save(e) {
  e.preventDefault();
  if (saving) return;
  const name = $("name").value.trim(), text = $("words").value.trim(), status = $("new-note");
  if (!name || !text || !clip || !clip.blob) return note(status, t('voices.needAll'), true);
  saving = true; $("save").setAttribute("aria-disabled", "true"); note(status, t('voices.saving'));
  try {
    const saved = await (await ask(ROUTE, { method: "POST", body: JSON.stringify({ name, text, audio: await base64(clip.blob) }) })).json();
    form(false);
    picked = saved.name;
    await load();
  } catch (err) { note(status, err.message, true); }
  finally { saving = false; $("save").removeAttribute("aria-disabled"); }
}

/* ---------- the text ---------- */
function marked(text) {
  let html = "", from = 0;
  for (const m of text.matchAll(CUE)) { html += `${esc(text.slice(from, m.index))}<mark>${esc(m[0])}</mark>`; from = m.index + m[0].length; }
  return html + esc(text.slice(from));
}
function drawText() {
  const text = $("text").value;
  $("marks").innerHTML = `${marked(text)}\n`;
  $("marks").scrollTop = $("text").scrollTop;
  $("count").textContent = t('voices.chars', { n: BTI18N.num([...text].length) });
}
function drawTags() {
  $("tags").innerHTML = SOUNDS.map(x => `<button type="button" data-sound="${x}">[${x}]</button>`).join("")
    + WORDS.map(x => `<button type="button" data-words="${x}" title="${esc(t('voices.tagWords'))}">&lt;${x}&gt;</button>`).join("");
}
// over the selection; execCommand keeps the field's undo, which setting the value would clear
function put(text) {
  const box = $("text");
  box.focus();
  if (!document.execCommand("insertText", false, text)) { box.setRangeText(text, box.selectionStart, box.selectionEnd, "end"); drawText(); }
}
function addTag(e) {
  const b = e.target.closest("button"), box = $("text");
  if (!b) return;
  const { selectionStart: from, selectionEnd: to, value } = box, { sound, words } = b.dataset;
  const gap = from && !/\s/.test(value[from - 1]) ? " " : "", inside = value.slice(from, to);
  if (sound) { box.setSelectionRange(from, from); return put(`${gap}[${sound}]${/^\s/.test(value.slice(from)) ? "" : " "}`); }
  put(`${inside ? "" : gap}<${words}>${inside}</${words}>`);
  if (!inside) box.setSelectionRange(box.selectionEnd - words.length - 3, box.selectionEnd - words.length - 3);
}

/* ---------- the guide ---------- */
const examples = () => [
  ["Whole", t('voices.egWhole'), t('voices.egWholeHow')],
  ["Spot", t('voices.egSpot', { sighs: "[sighs]", laughs: "[laughs]" })],
  ["Words", t('voices.egWords', { from: "<whisper>", to: "</whisper>" })],
  ["Own", `[${t('voices.egOwnHow')}] ${t('voices.egOwn')}`]];
function drawGuide() {
  const tip = (title, text, rest = "") => `<section class="vo-tip"><h3>${esc(title)}</h3><p>${esc(text)}</p>${rest}</section>`;
  $("guide").innerHTML = examples().map(([name, text, how], i) => tip(t(`voices.on${name}`), t(`voices.on${name}Text`, { tag: "<whisper>" }),
    `<div class="vo-eg">${how ? `<small dir="auto">${esc(t('voices.onHow', { how }))}</small>` : ""}<span dir="auto">${marked(text)}</span>`
    + `<button type="button" class="btn q sm" data-example="${i}">${esc(t('voices.try'))}</button></div>`)).join("")
    + tip(t('voices.settings'), t('voices.onSettings')) + tip(t('voices.history'), t('voices.onHistory'));
}
function tryExample(e) {
  const b = e.target.closest("[data-example]");
  if (!b) return;
  const [, text, how] = examples()[b.dataset.example];
  $("text").select(); put(text);
  $("direction").value = how || "";
}

/* ---------- speaking ---------- */
let sounding = null;            // the take that plays
// the loudest sample of each of `n` parts, as bars of a mask
async function bars(blob, n = 64) {
  const sound = (await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer())).getChannelData(0);
  const peaks = Array.from({ length: n }, (_, i) => {
    let top = 0;
    for (let j = Math.floor(i * sound.length / n), end = Math.floor((i + 1) * sound.length / n); j < end; j++) top = Math.max(top, Math.abs(sound[j]));
    return top;
  });
  const most = Math.max(...peaks, .001);
  const path = peaks.map((p, i) => { const h = Math.max(2, 30 * p / most); return `M${i * 4} ${16 - h / 2}h2.4v${h}h-2.4z`; }).join("");
  return `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${n * 4 - 1.6} 32" preserveAspectRatio="none"><path d="${path}"/></svg>`)}")`;
}
function player(url, blob, file) {
  const row = document.createElement("div"), sound = new Audio(url);
  row.className = "vo-play";
  row.innerHTML = `<button type="button" class="vo-pp"></button><div class="vo-wave"><i></i><input type="range" min="0" max="1000" value="0" step="1" aria-label="${esc(t('voices.seek'))}"></div>`
    + `<a class="vo-tool" download="${esc(file)}" href="${url}" title="${esc(t('voices.download'))}" aria-label="${esc(t('voices.download'))}">${ICON.down}</a>`;
  const [button, wave] = row.children, [fill, slider] = wave.children;
  const at = () => { const x = sound.duration ? sound.currentTime / sound.duration : 0; fill.style.setProperty("--at", `${x * 100}%`); slider.value = x * 1000; slider.setAttribute("aria-valuetext", t('voices.seconds', { n: BTI18N.num(sound.currentTime, 1) })); };
  const label = () => { const k = sound.paused ? "play" : "pause"; button.innerHTML = ICON[k]; button.title = t(`voices.${k}`); button.setAttribute("aria-label", button.title); };
  const run = () => { at(); if (!sound.paused) requestAnimationFrame(run); };
  sound.onplay = () => { if (sounding && sounding !== sound) sounding.pause(); sounding = sound; if (sampleOf) { silence(); draw(); } label(); run(); };
  sound.onpause = () => { label(); at(); };
  button.onclick = () => { if (sound.paused) sound.play().catch(() => {}); else sound.pause(); };
  slider.oninput = () => { if (sound.duration) { sound.currentTime = slider.value / 1000 * sound.duration; at(); } };
  label();
  bars(blob).then(mask => fill.style.setProperty("--bars", mask)).catch(() => {});
  return { row, sound };
}
async function speak() {
  const text = $("text").value.trim(), fixed = $("seed").value.trim();
  const direction = $("direction").value.replace(/^[\s[]+|[\s\]]+$/g, "");        // the server writes the brackets
  if (!text) return $("text").focus();
  if (fixed && !/^\d{1,15}$/.test(fixed)) return $("seed").focus();
  const voice = picked, seed = fixed ? Number(fixed) : Math.floor(Math.random() * 1e6), stop = new AbortController(), since = Date.now();
  const li = document.createElement("li");
  li.className = "vo-take";
  li.innerHTML = `<div class="vo-th">${orb(voice)}<b dir="auto">${esc(voice || t('voices.own'))}</b><span class="grow"></span>`
    + `<button type="button" class="vo-tool" title="${esc(t('voices.remove'))}" aria-label="${esc(t('voices.remove'))}">${ICON.close}</button></div>`
    + `<p dir="auto">${esc(direction ? `[${direction}] ${text}` : text)}</p><span class="vo-st" role="status"></span>`;
  const status = li.querySelector(".vo-st");
  let url = "", play = null;
  const tick = () => { status.textContent = t('voices.speaking', { n: Math.floor((Date.now() - since) / 1000) }); };
  const timer = setInterval(tick, 500);
  li.querySelector("button").onclick = () => { stop.abort(); li.remove(); if (play) play.sound.pause(); if (url) URL.revokeObjectURL(url); none(); };
  tick();
  $("takes").prepend(li); none(); tab("history");
  li.scrollIntoView({ block: "nearest" });        // on a phone the history lies under the text
  try {
    const body = { input: text, response_format: "wav", seed, ...(voice ? { voice } : {}), ...(direction ? { instructions: direction } : {}) };
    const blob = await (await ask("v1/audio/speech", { method: "POST", body: JSON.stringify(body), signal: stop.signal })).blob();
    if (stop.signal.aborted) return;
    const took = (Date.now() - since) / 1000;
    url = URL.createObjectURL(blob);
    play = player(url, blob, `${voice || "speech"}-${seed}.wav`);
    play.sound.onloadedmetadata = () => {
      status.textContent = `${t('voices.done', { n: BTI18N.num(play.sound.duration, 1), took: BTI18N.num(took, 1) })} · ${t('voices.seedIs', { n: seed })}`;
    };
    li.append(play.row);
    if (!sounding || sounding.paused) play.sound.play().catch(() => {});      // a browser may want a tap first
  } catch (e) {
    if (!stop.signal.aborted) note(status, e.message, true);
  } finally { clearInterval(timer); }
}
function none() { $("none").hidden = !!$("takes").children.length; }

/* ---------- the view ---------- */
function foot() {
  const s = (live && live.slots) || {}, state = live && live.state;
  $("foot").textContent = !live ? t('ui.offline') : state === "loading" ? t('voices.modelLoading')
    : s.active || live.queued ? t('voices.busy', { active: s.active || 0, queued: live.queued || 0 }) : t('voices.ready');
}
let wired = false;
function wire() {
  wired = true;
  $("list").addEventListener("click", onList);
  $("add").onclick = () => form(true);
  $("cancel").onclick = () => form(false);
  $("new").onsubmit = save;
  $("file").onchange = () => { if ($("file").files[0]) take($("file").files[0]); };
  // a page over plain http from another computer gets no microphone from the browser
  $("record").hidden = !(navigator.mediaDevices && globalThis.MediaRecorder);
  $("record").onclick = record;
  $("speak").onclick = speak;
  $("text").oninput = drawText;
  $("text").onscroll = () => { $("marks").scrollTop = $("text").scrollTop; };
  $("tags").onclick = addTag;
  TABS.forEach((x, i) => {
    $(`tab-${x}`).onclick = () => tab(x);
    $(`tab-${x}`).onkeydown = e => {
      if (!/^Arrow(Left|Right)$/.test(e.key)) return;
      const next = (e.key === "ArrowRight") === (document.documentElement.dir !== "rtl") ? 1 : TABS.length - 1, y = TABS[(i + next) % TABS.length];
      tab(y); $(`tab-${y}`).focus();
    };
  });
  $("guide").onclick = tryExample;
  $("as").onclick = () => { tab("settings"); $("list").querySelector('[aria-pressed="true"]').focus(); };
  $("text").onkeydown = e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); speak(); } };
  $("direction").onkeydown = e => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); speak(); } };
  sample.onended = () => { silence(); draw(); };
  BTI18N.onChange(() => { draw(); drawRecord(); drawText(); drawTags(); drawGuide(); foot(); });
  tab("settings"); drawText(); drawTags(); drawGuide();
}
function start() { if (!wired) wire(); draw(); drawRecord(); none(); foot(); load(); }
function stop() { silence(); }
function state(data) {
  const was = live;
  live = data && data.live;
  foot();
  if (live && !was && problem) load();        // the server is back
}
return { start, stop, state, unlocked: load };
})();
