const $ = (s, el = document) => el.querySelector(s);
const main = $("#main");
let state, modelTimer, vid = localStorage.voice, cleanup = () => {};

// ---------- small helpers ----------
function el(html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
let sayTimer;
function say(text, bad = false) {
  const box = $("#say");
  box.textContent = text;
  box.classList.toggle("bad", bad);
  clearTimeout(sayTimer);
  if (text) sayTimer = setTimeout(() => (box.textContent = ""), bad ? 9000 : 4000);
}
async function api(path, method = "GET", body) {
  const wav = body instanceof Blob;
  const r = await fetch("/api" + path, {
    method, body: body === undefined ? undefined : wav ? body : JSON.stringify(body),
    headers: body === undefined || wav ? {} : { "Content-Type": "application/json" },
  }).catch(() => { throw Error("Heard isn't running. Start it again on this computer."); });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(typeof out.detail === "string" ? out.detail : "Something went wrong.");
  return out;
}
const tryTo = (fn) => async (...a) => { try { return await fn(...a); } catch (e) { say(e.message, true); } };
const voice = () => state.voices.find((v) => v.id === vid);
const speak = (text) => { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); };
const percent = (x) => Math.round(x * 100);

// ---------- sound ----------
function toWav(samples, rate) {
  const v = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const str = (at, s) => [...s].forEach((c, i) => v.setUint8(at + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 32767, true));
  return new Blob([v], { type: "audio/wav" });
}
async function fileToWav(file) {
  const ctx = new OfflineAudioContext(1, 16000, 16000);
  const buf = await ctx.decodeAudioData(await file.arrayBuffer()).catch(() => { throw Error("I couldn't read that file."); });
  const mix = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) buf.getChannelData(c).forEach((s, i) => (mix[i] += s / buf.numberOfChannels));
  return toWav(mix, buf.sampleRate);
}

/** One big button. Press to start, press to stop. With hands-free on, it stops by itself after a pause. */
function recorder(button, onClip, pause) {
  let ctx, stream, parts = [], live = false, heard = 0, quiet = 0, floor = 0.004, starting = false;
  const label = (t) => (button.textContent = t);
  async function start() {
    if (live || starting || button.disabled) return;
    starting = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
      ctx = new AudioContext();
      await ctx.audioWorklet.addModule("/static/mic.js");
    } catch {
      release(); starting = false;
      return say("I can't use the microphone. Allow it in the browser, then try again.", true);
    }
    parts = []; heard = quiet = 0; live = true; starting = false;
    const node = new AudioWorkletNode(ctx, "mic");
    node.port.onmessage = ({ data }) => {
      if (!live) return;
      parts.push(data);
      const level = Math.sqrt(data.reduce((a, s) => a + s * s, 0) / data.length), secs = data.length / ctx.sampleRate;
      button.style.setProperty("--level", Math.min(1, level * 9));
      floor = level < floor ? level : floor * 1.002;
      if (level > Math.max(0.01, floor * 3)) { heard += secs; quiet = 0; } else quiet += secs;
      const wait = pause();
      if ((wait && heard > 0.25 && quiet > wait) || parts.length * secs > 29) stop();
    };
    ctx.createMediaStreamSource(stream).connect(node);
    button.setAttribute("aria-pressed", "true"); label("Stop");
  }
  function release() {
    stream?.getTracks().forEach((t) => t.stop());
    if (ctx && ctx.state !== "closed") ctx.close();
    live = false; button.setAttribute("aria-pressed", "false"); button.style.setProperty("--level", 0);
  }
  function stop(keep = true) {
    if (!live) return;
    const rate = ctx.sampleRate, all = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of parts) { all.set(p, at); at += p.length; }
    release(); label("Record");
    if (keep) onClip(toWav(all, rate));
  }
  button.setAttribute("aria-pressed", "false");
  button.onclick = () => (live ? stop() : start());
  return { start, cancel: () => stop(false), get live() { return live; } };
}
function spaceBar(button) {
  const on = (e) => {
    if (e.code !== "Space" || e.repeat || /^(INPUT|TEXTAREA|SELECT|BUTTON|SUMMARY|A)$/.test(document.activeElement.tagName)) return;
    e.preventDefault(); button.click();
  };
  addEventListener("keydown", on);
  return () => removeEventListener("keydown", on);
}
const free = () => voice().settings.handsFree;
const handsFree = () => `
  <label class="opt"><input type="checkbox" id="free" ${free() ? "checked" : ""}> Hands-free: stop by itself when I pause for</label>
  <select id="pause" aria-label="Length of pause">${[1, 1.5, 2.5, 4, 6].map((s) => `<option ${voice().settings.pause === s ? "selected" : ""} value="${s}">${s} second${s === 1 ? "" : "s"}</option>`).join("")}</select>`;
const setting = tryTo(async (change) => { Object.assign(voice().settings, await api(`/voices/${vid}/settings`, "PATCH", change)); });
function wireFree(root) {
  $("#free", root).onchange = (e) => setting({ handsFree: e.target.checked });
  $("#pause", root).onchange = (e) => setting({ pause: +e.target.value });
  return () => (free() ? voice().settings.pause : 0);
}

// ---------- pages ----------
function welcome() {
  main.replaceChildren(el(`<section>
    <h1>Speech recognition that learns your voice.</h1>
    <p>Read sentences aloud. Heard learns how you say them, then types what you say or repeats it in a clear voice. Everything happens on this computer.</p>
    <form class="row"><label for="name">Whose voice is this?</label>
      <input type="text" id="name" maxlength="60" required autocomplete="off" style="max-width:20rem"><button class="main">Start</button></form>
  </section>`));
  $("form").onsubmit = tryTo(async (e) => {
    e.preventDefault();
    vid = localStorage.voice = (await api("/voices", "POST", { name: $("#name").value })).id;
    await refresh(); location.hash = "#teach"; route();
  });
}

async function teach() {
  const all = (await (await fetch("/static/sentences.txt")).text()).trim().split("\n");
  const mine = JSON.parse(localStorage["own-" + vid] || "[]");
  const done = new Set((await api(`/voices/${vid}/clips`)).map((c) => c.text));
  let queue = [...mine, ...all].filter((s) => !done.has(s));
  const page = el(`<section>
    <div class="row"><span class="soft" id="count"></span></div>
    <div class="bar"><i id="fill"></i></div>
    <p class="prompt" id="prompt"></p>
    <div class="mic"><button class="rec" id="rec">Record</button>
      <div><p>Read the sentence in your normal voice. Don't try to speak more clearly than usual.</p>
        <div class="row"><button id="skip">Skip</button><button id="hear">Hear it</button><button id="undo" disabled>Delete last</button></div></div></div>
    <div class="row">${handsFree()}</div>
    <details><summary>Add your own sentences</summary>
      <p>Names, places and things you say often help most. One sentence per line.</p>
      <textarea id="own" rows="4" aria-label="Your own sentences"></textarea><p></p><button id="addown">Add these</button></details>
    <details><summary>Use recordings you already have</summary>
      <p>Choose clips under 30 seconds with only this person speaking. Heard drafts the text, then you fix it on the Check page.</p>
      <input type="file" id="files" accept="audio/*" multiple></details>
  </section>`);
  main.replaceChildren(page);
  let last = null, busy = false;
  const show = () => {
    const v = voice(), need = state.need.teach + state.need.check;
    $("#count").textContent = `${v.teach + v.check} sentences recorded. ${v.ready ? "You can train now. More sentences usually help." : `At least ${need} are needed, and 100 or more is better.`}`;
    $("#fill").style.width = Math.min(100, v.teach + v.check) + "%";
    $("#prompt").textContent = queue[0] || "You've read them all. Add your own sentences below, or go to Train.";
    $("#rec").disabled = $("#skip").disabled = $("#hear").disabled = !queue.length;
  };
  const rec = recorder($("#rec"), tryTo(async (wav) => {
    if (busy) return;
    busy = true;
    try {
      last = (await api(`/voices/${vid}/clips?text=${encodeURIComponent(queue[0])}`, "POST", wav)).id;
      queue.shift(); await refresh(); $("#undo").disabled = false; show(); say("Saved.");
    } finally { busy = false; }
    if (free() && queue.length) timer = setTimeout(() => rec.start(), 1500);
  }), wireFree(page));
  let timer;
  $("#skip").onclick = () => { rec.cancel(); clearTimeout(timer); queue.push(queue.shift()); show(); };
  $("#hear").onclick = () => speak(queue[0]);
  $("#undo").onclick = tryTo(async () => { clearTimeout(timer); rec.cancel(); await api(`/voices/${vid}/clips/${last}`, "DELETE"); $("#undo").disabled = true; await refresh(); show(); say("Deleted."); });
  $("#addown").onclick = () => {
    const lines = $("#own").value.split("\n").map((s) => s.trim().slice(0, 300)).filter((s) => /[a-z0-9]/i.test(s));
    localStorage["own-" + vid] = JSON.stringify([...new Set([...mine, ...lines])]); mine.push(...lines);
    queue = [...lines, ...queue]; $("#own").value = ""; show(); say(`Added ${lines.length}.`);
  };
  $("#files").onchange = tryTo(async (e) => {
    let ok = 0; const bad = [];
    for (const f of e.target.files) {
      say(`Reading ${f.name}`);
      try {
        const wav = await fileToWav(f), { text } = await api(`/voices/${vid}/listen`, "POST", wav);
        await api(`/voices/${vid}/clips?checked=false&text=${encodeURIComponent(text)}`, "POST", wav); ok++;
      } catch (err) { bad.push(`${f.name}: ${err.message}`); }
    }
    await refresh(); show(); say([`${ok} added. Fix the text on the Check page.`, ...bad].join(" "), !!bad.length);
  });
  const off = spaceBar($("#rec"));
  cleanup = () => { clearTimeout(timer); rec.cancel(); off(); };
  show();
}

async function check() {
  const clips = (await api(`/voices/${vid}/clips`)).sort((a, b) => a.checked - b.checked || (a.id < b.id ? 1 : -1));
  const page = el(`<section><h1>Does the text match what was said?</h1>
    <p>Heard learns from this text, so mistakes here teach it the wrong thing. Highlighted clips aren't used until you confirm them.</p><div id="list"></div></section>`);
  if (!clips.length) $("#list", page).append(el(`<p class="soft">No recordings yet. Start on the Teach page.</p>`));
  const player = new Audio();
  for (const c of clips) {
    const row = el(`<div class="clip ${c.checked ? "" : "todo"}"><button aria-label="Play">Play</button>
      <input type="text" maxlength="500" aria-label="What was said" value="${esc(c.text)}">
      <div class="row"><button class="ok">${c.checked ? "Save" : "Correct"}</button><button class="quiet del">Delete</button></div></div>`);
    const [play, box, ok, del] = [$("button", row), $("input", row), $(".ok", row), $(".del", row)];
    ok.disabled = c.checked;
    box.oninput = () => (ok.disabled = false);
    play.onclick = () => { player.src = `/api/voices/${vid}/clips/${c.id}.wav`; player.play(); };
    const save = tryTo(async () => { await api(`/voices/${vid}/clips/${c.id}`, "PATCH", { text: box.value }); row.classList.remove("todo"); ok.textContent = "Save"; ok.disabled = true; await refresh(); say("Saved."); });
    ok.onclick = save;
    box.onkeydown = (e) => e.key === "Enter" && !ok.disabled && save();
    del.onclick = tryTo(async () => { await api(`/voices/${vid}/clips/${c.id}`, "DELETE"); row.remove(); await refresh(); say("Deleted."); });
    $("#list", page).append(row);
  }
  main.replaceChildren(page);
  cleanup = () => player.pause();
}

function progress(page) {
  const j = state.job, part = j.total ? j.done / j.total : 0;
  const left = part > 0.03 ? Math.ceil(((Date.now() / 1000 - (j.learning || j.began)) * (1 - part)) / part / 60) : 0;
  $("#step", page).textContent = j.step;
  $("#left", page).textContent = `${left && part < 1 ? `About ${left} minute${left > 1 ? "s" : ""} left. ` : ""}Keep this computer awake. You can leave this page.`;
  $(".bar", page).setAttribute("aria-valuenow", percent(part));
  $(".bar i", page).style.width = percent(part) + "%";
}

function train() {
  const v = voice(), j = state.job, mine = j.voice === vid, running = j.state === "running", r = v.result;
  const page = el(`<section></section>`);
  if (running && mine) {
    page.append(el(`<div><h1 id="step"></h1><p id="left"></p>
      <div class="bar" role="progressbar" aria-label="Training" aria-valuemin="0" aria-valuemax="100"><i></i></div><button id="stop">Stop</button></div>`));
    progress(page);
    $("#stop", page).onclick = tryTo(async () => { await api("/job/stop", "POST"); say("Stopping."); });
  } else {
    const more = Math.max(0, state.need.teach - v.teach), test = Math.max(0, state.need.check - v.check);
    page.append(el(`<div><h1>${r ? "Train again" : "Teach Heard your voice"}</h1>
      <p>${v.teach} recordings to learn from, ${v.check} kept aside as a fair test.${v.unchecked ? ` ${v.unchecked} still need checking.` : ""}
      ${v.ready ? "Your model is only used if it makes fewer mistakes on the test sentences." : `Record more sentences first: ${[more && `${more} to learn from`, test && `${test} for the test`].filter(Boolean).join(" and ")}. Heard sorts them for you.`}</p>
      <button class="main" id="go" ${v.ready && !running ? "" : "disabled"}>Start training</button></div>`));
    $("#go", page).onclick = tryTo(async () => { await api(`/voices/${vid}/train`, "POST"); await refresh(); route(); });
    if (mine && j.state === "failed") page.append(el(`<p role="alert"><b>${esc(j.error)}</b></p>`));
    if (mine && j.state === "stopped") page.append(el(`<p>Training was stopped. Nothing changed.</p>`));
  }
  if (r && !(running && mine)) {
    page.append(el(`<div style="margin-top:3rem"><h2>Last test, on ${r.rows.length} recordings it never learned from</h2>
      <div class="result"><div><div class="big">${percent(r.before)}%</div>of words wrong with the standard model</div>
        <div class="${r.better ? "won" : ""}"><div class="big">${percent(r.after)}%</div>of words wrong with your model</div></div>
      <p>${r.better ? "Your model did better, so Heard is using it." : "Your model didn't do better, so Heard is still using the standard one. More recordings may help."}
      ${r.rows.length < 30 ? "This is a small test, so treat the numbers as rough." : ""}</p>
      <details><summary>See every test sentence</summary><table><thead><tr><th>What was said</th><th>Standard model</th><th>Your model</th></tr></thead><tbody></tbody></table></details></div>`));
    const same = (a, b) => a.toLowerCase().replace(/[^a-z0-9 ]/g, "") === b.toLowerCase().replace(/[^a-z0-9 ]/g, "") ? "same" : "";
    $("tbody", page).append(...r.rows.map((x) => { const t = document.createElement("tr");
      t.innerHTML = `<td>${esc(x.said)}</td><td class="${same(x.said, x.before)}">${esc(x.before)}</td><td class="${same(x.said, x.after)}">${esc(x.after)}</td>`; return t; }));
  }
  page.append(el(`<details><summary>Delete this voice</summary><p>This removes every recording and the trained model for ${esc(v.name)}. It can't be undone.</p><button id="erase">Delete ${esc(v.name)}</button></details>`));
  $("#erase", page).onclick = tryTo(async () => {
    if (!confirm(`Delete every recording and the model for ${v.name}? This can't be undone.`)) return;
    await api(`/voices/${vid}`, "DELETE"); vid = undefined; localStorage.removeItem("voice"); await refresh(); route();
  });
  main.replaceChildren(page);
  if (!running) return;
  // Update in place, so keyboard focus and open sections stay put.
  let t;
  const poll = tryTo(async () => {
    await refresh();
    if (state.job.state !== "running" || state.job.voice !== j.voice) return route();
    if (mine) progress(page);
    t = setTimeout(poll, 2000);
  });
  t = setTimeout(poll, 2000);
  cleanup = () => clearTimeout(t);
}

const KINDS = { press: "Press a key", type: "Type some words", say: "Say something aloud", open: "Open an app", stop: "Stop listening" };
let choices;
async function commands() {
  choices ||= await api("/apps");
  let list = await api(`/voices/${vid}/commands`), target = null, busy = false, timer;
  const need = state.need.samples, few = (c) => c.samples.length < need;
  const page = el(`<section>
    <p class="soft" id="where"></p>
    <p class="prompt" id="prompt"></p>
    <div class="mic"><button class="rec" id="rec">Record</button>
      <div><p id="help"></p><div class="row"><button id="undo">Delete last recording</button><button id="tryall">Try my commands</button></div></div></div>
    <div class="row">${handsFree()}</div>
    <h2 class="gap">Your commands</h2><div id="list"></div>
    <details id="new"><summary>Add a command</summary><form>
      <label for="cname">Name</label><input type="text" id="cname" maxlength="60" required autocomplete="off" placeholder="Send">
      <label for="csaid">The word you say. Leave this empty if it's a sound</label><input type="text" id="csaid" maxlength="60" autocomplete="off" placeholder="send">
      <label for="cdoes">What it does</label><select id="cdoes">${Object.entries(KINDS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select>
      <div id="cvalue"></div><button class="main">Add</button></form></details>
  </section>`);
  main.replaceChildren(page);
  const appName = (id) => choices.open.find((a) => a.id === id)?.name || id;
  const does = (c) => ({ press: `Presses ${c.value}`, type: `Types “${c.value}”`, say: `Says “${c.value}”`, open: `Opens ${appName(c.value)}`, stop: "Stops listening" })[c.does];
  const ready = () => list.filter((c) => !few(c)).length >= state.need.commands;
  function show() {
    const now = list.find((c) => c.id === target);
    $("#where").textContent = now ? `Recording ${Math.min(need, now.samples.length + 1)} of ${need}${now.samples.length >= need ? " or more" : ""}` : `${list.length} command${list.length === 1 ? "" : "s"}`;
    $("#prompt").textContent = now ? now.name : ready() ? "Say any command to try it." : "Teach Heard your own commands.";
    $("#help").textContent = now ? "Say it the way you normally would. A few different tries teach Heard more than identical ones."
      : ready() ? "This only shows which command Heard picks. Nothing is pressed or typed."
      : `Add at least ${state.need.commands} commands and record each one ${need} times. Any word or sound works, as long as they sound different from each other.`;
    $("#rec").disabled = !now && !ready();
    $("#undo").disabled = !now?.samples.length; $("#tryall").disabled = !ready() || !now;
    $("#list").replaceChildren(...list.map((c) => {
      const row = el(`<div class="cmd ${few(c) ? "todo" : ""}"><b>${esc(c.name)}</b><span>${esc(does(c))}</span><span class="soft">${c.samples.length} recording${c.samples.length === 1 ? "" : "s"}</span>
        <div class="row"><button class="more">Record</button><button class="quiet del">Delete</button></div></div>`);
      $(".more", row).setAttribute("aria-label", `Record ${c.name}`); $(".del", row).setAttribute("aria-label", `Delete ${c.name}`);
      $(".more", row).onclick = () => { rec.cancel(); target = c.id; show(); $("#rec").focus(); };
      $(".del", row).onclick = tryTo(async () => {
        if (c.samples.length && !confirm(`Delete “${c.name}” and its recordings?`)) return;
        await api(`/voices/${vid}/commands/${c.id}`, "DELETE"); await load();
      });
      return row;
    }));
    if (!list.length) $("#new").open = true;
  }
  async function load() { list = await api(`/voices/${vid}/commands`); if (!list.some((c) => c.id === target)) target = null; show(); }
  // Take turns between commands, so the recordings of each one aren't all said in the same breath.
  const following = () => list.filter(few).sort((a, b) => a.samples.length - b.samples.length)[0]?.id ?? null;
  const rec = recorder($("#rec"), tryTo(async (wav) => {
    if (busy) return;
    busy = true;
    try {
      if (target) {
        const was = list.find((c) => c.id === target), enough = !few(was);
        await api(`/voices/${vid}/commands/${target}/samples`, "POST", wav);
        await load(); if (!enough) target = following(); show(); say("Saved.");
        if (free() && target && !enough) timer = setTimeout(() => rec.start(), 1200);
      } else {
        say("Listening back"); $("#rec").disabled = true;
        const got = await api(`/voices/${vid}/act`, "POST", wav);
        $("#prompt").textContent = got.command ? got.command.name : "Not one of your commands.";
        say(got.command ? `${does(got.command)}.` : got.text ? `Heard would type “${got.text}”` : "", false);
      }
    } finally { busy = false; $("#rec").disabled = false; }
  }), wireFree(page));
  $("#undo").onclick = tryTo(async () => {
    const c = list.find((c) => c.id === target);
    clearTimeout(timer); rec.cancel(); await api(`/voices/${vid}/commands/${c.id}/samples/${c.samples.at(-1)}`, "DELETE"); await load(); say("Deleted.");
  });
  $("#tryall").onclick = () => { clearTimeout(timer); rec.cancel(); target = null; show(); };
  const pick = () => {
    const k = $("#cdoes").value, opts = k === "press" ? choices.press.map((x) => [x, x]) : k === "open" ? choices.open.map((a) => [a.id, a.name]) : null;
    $("#cvalue").replaceChildren(...(k === "stop" ? [] : [el(`<label for="cv">${{ press: "Which key", type: "The words", say: "The words", open: "Which app" }[k]}</label>`),
      opts ? el(`<select id="cv">${opts.map(([v, n]) => `<option value="${esc(v)}">${esc(n)}</option>`).join("")}</select>`) : el(`<input type="text" id="cv" maxlength="500" required autocomplete="off">`)]));
  };
  $("#cdoes").onchange = pick; pick();
  $("form", page).onsubmit = tryTo(async (e) => {
    e.preventDefault();
    const c = await api(`/voices/${vid}/commands`, "POST", { name: $("#cname").value, said: $("#csaid").value, does: $("#cdoes").value, value: $("#cv")?.value || "" });
    e.target.reset(); pick(); target ??= c.id; await load(); say(`Added ${c.name}. Now record it.`);
  });
  const off = spaceBar($("#rec"));
  cleanup = () => { clearTimeout(timer); rec.cancel(); off(); };
  target = following(); show();
}

function use() {
  const v = voice(), page = el(`<section><h1>Say something.</h1>
    <p class="soft">${v.personal ? `Using ${esc(v.name)}'s model.` : "Using the standard model. Teach and train to make it yours."}</p>
    <div class="mic"><button class="rec" id="rec">Record</button><div class="row">${handsFree()}</div></div>
    <textarea class="out" id="out" aria-label="What Heard understood" placeholder="Your words appear here. You can fix them."></textarea>
    <div class="row"><button class="main" id="aloud">Say it clearly</button><button id="copy">Copy</button><button id="learn" disabled>This is right, learn from it</button>
      <label class="opt"><input type="checkbox" id="auto" ${localStorage.auto === "1" ? "checked" : ""}> Say it straight away</label></div>
    <div class="card"><h2>Type into any app</h2><p id="ktext"></p>
      <div class="row"><button class="main" id="kturn"></button>
        <label class="opt" for="only">What I say</label><select id="only"><option value="">types my words and runs my commands</option><option value="1" ${v.settings.only ? "selected" : ""}>only runs my commands</option></select></div>
      <ul id="ktodo"></ul></div></section>`);
  main.replaceChildren(page);
  let wav = null;
  const out = $("#out");
  const rec = recorder($("#rec"), tryTo(async (clip) => {
    wav = null; $("#learn").disabled = $("#rec").disabled = true; out.value = ""; say("Listening back");
    try {
      const { text } = await api(`/voices/${vid}/listen`, "POST", clip);
      out.value = text; wav = clip; $("#learn").disabled = false; say(text ? "" : "I didn't catch any words.");
      if (text && localStorage.auto === "1") speak(text);
    } finally { $("#rec").disabled = false; }
  }), wireFree(page));
  $("#auto").onchange = (e) => (localStorage.auto = e.target.checked ? "1" : "0");
  $("#aloud").onclick = () => out.value && speak(out.value);
  $("#copy").onclick = tryTo(async () => { await navigator.clipboard.writeText(out.value); say("Copied."); });
  $("#learn").onclick = tryTo(async () => {
    if (!wav || !out.value.trim()) return;
    await api(`/voices/${vid}/clips?text=${encodeURIComponent(out.value)}`, "POST", wav);
    wav = null; $("#learn").disabled = true; await refresh(); say("Saved. It will be used next time you train.");
  });
  let t, opening = false;
  const keys = () => {
    const k = state.keys, on = k.open && k.voice === vid;
    $("#kturn").textContent = opening ? "Opening" : on ? "Turn off" : "Turn on"; $("#kturn").disabled = opening;
    $("#ktext").textContent = on ? "A button now floats at the bottom of your screen. Click a text box in any app, press the button or Control-Option-Space, and talk."
      : "This opens a small button that stays on top of your other apps. Heard types where your cursor is. It never presses Return unless you give it a command for that, and it won't type into password boxes.";
    $("#ktodo").replaceChildren(...(on ? [!k.mic && "Allow the microphone: System Settings, Privacy & Security, Microphone, Heard Keys.",
      !k.typing && "Allow typing: System Settings, Privacy & Security, Accessibility, Heard Keys."].filter(Boolean).map((x) => el(`<li>${x}</li>`)) : []));
  };
  const watch = async () => { await tryTo(refresh)(); if (state.keys.open) opening = false; keys(); t = setTimeout(watch, 2000); };
  $("#kturn").onclick = tryTo(async () => {
    const on = state.keys.open && state.keys.voice === vid;
    opening = !on; keys();
    try { await api(on ? "/keys" : `/voices/${vid}/keys`, on ? "DELETE" : "POST"); } catch (e) { opening = false; keys(); throw e; }
    await refresh(); keys();
  });
  $("#only").onchange = (e) => setting({ only: !!e.target.value });
  keys(); t = setTimeout(watch, 2000);
  const off = spaceBar($("#rec"));
  cleanup = () => { clearTimeout(t); rec.cancel(); off(); speechSynthesis.cancel(); };
}

// ---------- running the page ----------
async function refresh() {
  state = await api("/state");
  if (!voice()) vid = state.voices[0]?.id;
  if (vid) localStorage.voice = vid;
  $("#model").hidden = !["getting", "failed"].includes(state.model);
  $("#model").textContent = state.model === "failed" ? "The speech model didn't download. Connect to the internet and restart Heard."
    : "Getting the speech model (1.6 GB, first time only). You can record sentences meanwhile.";
  clearTimeout(modelTimer);
  if (/ing$/.test(state.model)) modelTimer = setTimeout(tryTo(refresh), 3000);
  const names = state.voices.map((v) => `<option value="${v.id}" ${v.id === vid ? "selected" : ""}>${esc(v.name)}</option>`).join("") + `<option value="new">Add a voice</option>`;
  if ($("#voice").dataset.is !== names) $("#voice").innerHTML = $("#voice").dataset.is = names; // left alone while someone is choosing
}
let shown = "";
const route = tryTo(async () => {
  cleanup(); cleanup = () => {};
  const pages = { teach, check, train, commands, use }, name = location.hash.slice(1), here = pages[name] ? name : "teach";
  document.querySelectorAll("nav a").forEach((a) => a.hash === "#" + here ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  $("nav").hidden = $(".who").hidden = !vid;
  await (vid ? pages[here]() : welcome());
  if (shown !== here) { shown = here; main.focus({ preventScroll: true }); scrollTo(0, 0); }
});
$("#voice").onchange = (e) => {
  if (e.target.value === "new") { vid = undefined; welcome(); $("nav").hidden = true; $("#name").focus(); return; }
  vid = localStorage.voice = e.target.value; shown = ""; route();
};
addEventListener("hashchange", async () => { await tryTo(refresh)(); route(); });
await tryTo(refresh)();
if (state) route();
