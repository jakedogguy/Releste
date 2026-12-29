import { Chart } from "./chart.js";
import { Mountain } from "./mountain.js";
import { blob, el, smooth, wobble } from "./pencil.js";
import { Player } from "./player.js";
import * as words from "./words.js";

const POLL_MS = 3000;
const $ = (id) => document.getElementById(id);
const make = (tag, text, cls) => Object.assign(document.createElement(tag), { textContent: text ?? "", className: cls ?? "" });

const view = {
  runId: new URLSearchParams(location.search).get("run"),
  run: null,
  footage: true,
  level: null, // null follows the room being learnt
  replay: null, // null follows the latest record
  shown: null, // what the screen holds right now
};
let request = 0;

const mountain = new Mountain($("mountain"), (level) => selectLevel(level));
const chart = new Chart($("chart"), $("tip"));
const player = new Player(
  { game: $("game"), trails: $("trails"), play: $("play"), scrub: $("scrub"), clock: $("clock") },
  () => {
    // A newer record waits for the current one to finish instead of cutting it off.
    if (wantedKey() === view.shown) return false;
    showScreen();
    return true;
  },
);

const currentLevel = () => view.level ?? Math.min(29, view.run.frontier);
const currentRoom = () => words.roomOf(view.run, currentLevel());
function currentRecord() {
  const records = currentRoom()?.records ?? [];
  return records.find((r) => r.replay === view.replay) ?? records[0];
}
const wantedKey = () => [view.runId, currentLevel(), currentRecord()?.replay ?? "", currentRecord()?.attempt ?? ""].join("|");

function selectLevel(level) {
  view.level = level === view.run.frontier ? null : level;
  view.replay = null;
  renderClimb();
  showScreen();
}

// ---- Screen ----
async function bytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(res.status);
  return new Uint8Array(await res.arrayBuffer());
}
const pathCache = new Map();
async function getPath(replay) {
  const key = `${view.runId}|${replay.replay}|${replay.attempt}`;
  if (!pathCache.has(key)) {
    const res = await fetch(`/api/path?${new URLSearchParams({ run: view.runId, replay: replay.replay })}`);
    if (!res.ok) throw new Error(res.status);
    pathCache.set(key, await res.json());
  }
  return pathCache.get(key);
}

function screenNote(text) {
  $("screen-note").hidden = !text;
  $("screen-note").textContent = text ?? "";
}

async function showScreen() {
  const ticket = ++request;
  const level = currentLevel();
  const record = currentRecord();
  view.shown = wantedKey();
  $("controls").hidden = !record || !view.footage;
  $("game").setAttribute("aria-label", record
    ? `Grabación del intento ${record.attempt} en la ${words.roomName(level)}` : `La ${words.roomName(level)}`);
  if (!view.footage) {
    player.clear();
    screenNote("Para ver el juego aquí, compila el motor con python scripts/build_engine.py y vuelve a abrir el cuaderno.");
    return;
  }
  try {
    if (!record) {
      const still = await bytes(`/api/room?level=${level}`);
      if (ticket === request) { player.still(still); screenNote(); }
      return;
    }
    const url = `/api/frames?${new URLSearchParams({ run: view.runId, replay: record.replay })}`;
    const [frames, path] = await Promise.all([bytes(url), getPath(record)]);
    if (ticket !== request) return;
    screenNote();
    player.shownLevel = level;
    player.others = [];
    player.load(frames, path, level);
    // Failed attempts wander a lot: next to a cleared one they would only hide the way out.
    const rest = currentRoom().records.filter((r) => r !== record && r.cleared === record.cleared)
      .slice(0, record.cleared ? 4 : 2);
    const others = await Promise.all(rest.map(getPath));
    if (ticket === request) player.setOthers(others);
  } catch {
    if (ticket !== request) return;
    player.clear();
    $("controls").hidden = true;
    view.shown = null; // try again on the next refresh
    screenNote("No se ha podido cargar esta grabación.");
  }
}

// ---- Page ----
function renderHeights(room) {
  $("heights").style.visibility = room ? "visible" : "hidden";
  if (!room) return;
  const svg = $("heights-plot");
  const { width: W, height: H } = svg.getBoundingClientRect();
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const line = (y, seed) => el("path", { class: "line", d: smooth(wobble([[4, y], [W - 2, y]], seed, 0.7, 24)), "stroke-width": 1.3, style: "stroke:var(--faint)" });
  const dots = room.recent.map(([height, cleared], i) => {
    const x = 10 + (i / Math.max(1, room.recent.length - 1)) * (W - 20);
    const y = H - 5 - (height / 100) * (H - 10);
    const dot = el("path", { d: `${blob(x, y, cleared ? 3.6 : 2.9, i)}Z` });
    dot.style.fill = cleared ? "var(--red)" : "var(--blue)";
    return dot;
  });
  svg.replaceChildren(line(5, 1), line(H - 2, 2), ...dots);
  const n = room.recent.length;
  const label = n === 1 ? "hasta dónde llegó el último intento" : `hasta dónde llegaron los últimos ${n}`;
  $("heights-caption").textContent = label;
  svg.setAttribute("aria-label", `${label}: ${room.recent.filter((r) => r[1]).length} superaron la sala`);
}

function renderRecords(records) {
  $("records").hidden = !records.length;
  const chosen = currentRecord()?.replay;
  const signature = JSON.stringify([view.runId, records.map((r) => r.replay)]);
  const list = $("record-list");
  if (list.dataset.signature !== signature) {
    const focused = list.contains(document.activeElement) ? document.activeElement.value : null;
    list.dataset.signature = signature;
    list.replaceChildren(...records.map((rec) => {
      const label = document.createElement("label");
      const input = Object.assign(document.createElement("input"), { type: "radio", name: "record", value: rec.replay });
      input.addEventListener("change", () => {
        view.replay = rec.replay === currentRoom().records[0].replay ? null : rec.replay;
        showScreen();
      });
      const [result, time, attempt] = words.recordLine(rec);
      label.append(input, make("b", result), make("span", time), make("span", attempt));
      return label;
    }));
    if (focused) list.querySelector(`[value="${focused}"]`)?.focus();
  }
  for (const input of list.querySelectorAll("input")) input.checked = input.value === chosen;
}

function drawLens() {
  const host = $("climb").getBoundingClientRect();
  const from = mountain.position(currentLevel());
  const to = $("screen").getBoundingClientRect();
  const [x, y] = [from.left + from.width / 2 - host.left, from.top + from.height / 2 - host.top];
  const [left, top, bottom] = [to.left - host.left - 5, to.top - host.top, to.bottom - host.top];
  $("lens").replaceChildren(...[top, bottom].map((yy, i) => {
    const len = Math.hypot(left - x, yy - y);
    const start = [x + ((left - x) * 16) / len, y + ((yy - y) * 16) / len];
    return el("path", { d: smooth(wobble([start, [left, yy]], 200 + i, 1.4, 30)) });
  }));
}

function renderClimb() {
  const { run } = view;
  const level = currentLevel();
  const room = currentRoom();
  mountain.update(run, level);
  const name = words.roomName(level);
  $("room-title").textContent = name[0].toUpperCase() + name.slice(1);
  $("room-text").textContent = words.roomText(room);
  $("follow").hidden = view.level === null;
  $("follow").textContent = `Volver a la ${words.roomName(Math.min(29, run.frontier))}`;
  renderRecords(room?.records ?? []);
  renderHeights(room);
  drawLens();
}

function renderNotes(run) {
  const items = run.notes.map((n) => {
    const [text, big] = words.note(n);
    const li = make("li", "", big ? "big" : "");
    li.append(make("time", n.wall < 60 ? `${Math.round(n.wall)} s` : words.duration(n.wall)), make("span", text));
    return li;
  });
  if (!items.length) items.push(make("li", "Aquí quedarán apuntadas las salas que supere y los récords que baje."));
  $("notes").replaceChildren(...items);
}

function renderTable(run) {
  $("table").replaceChildren(...[...run.rooms].reverse().map((r) => {
    const tr = document.createElement("tr");
    const th = make("th", words.metres((r.level + 1) * 100));
    th.scope = "row";
    tr.append(th, make("td", words.int(r.attempts)), make("td", words.int(r.clears)),
      make("td", r.bestTime == null ? "sin tiempo" : `${words.num(r.bestTime)} s`));
    return tr;
  }));
}

function renderRunPicker(runs, current) {
  $("run-picker").hidden = runs.length < 2;
  const select = $("runs");
  const signature = JSON.stringify(runs);
  if (select.dataset.signature !== signature) {
    select.dataset.signature = signature;
    select.replaceChildren(...runs.map((r) => new Option(r.name, r.id)));
  }
  select.value = current;
}

let lastRevision = "";
function render(data) {
  $("empty").hidden = Boolean(data.run);
  $("notebook").hidden = !data.run;
  if (!data.run) { $("status").textContent = ""; $("run-picker").hidden = true; return; }
  const first = view.run === null;
  view.run = data.run;
  view.footage = data.footage;
  view.runId = data.current;
  renderRunPicker(data.runs, data.current);
  $("status").textContent = words.status(data.run);

  const revision = `${data.current}|${data.run.attempts}`;
  if (revision !== lastRevision) {
    lastRevision = revision;
    $("headline").textContent = words.headline(data.run);
    $("lede").textContent = words.lede(data.run);
    renderClimb();
    chart.set(data.run);
    renderNotes(data.run);
    renderTable(data.run);
  }
  if (first || (!player.playing && !player.count) || (!player.playing && player.wants)) {
    if (view.shown !== wantedKey()) showScreen();
  }
}

let timer;
async function poll() {
  clearTimeout(timer);
  const asked = view.runId;
  try {
    const res = await fetch(`/api/state?${new URLSearchParams(asked ? { run: asked } : {})}`);
    const data = await res.json();
    if (asked && !data.run && data.runs.length) { view.runId = null; return poll(); }
    if (view.runId === asked) render(data);
  } catch (err) {
    if (err instanceof TypeError) $("status").textContent = "Cuaderno cerrado. Vuelve a abrirlo con releste-watch";
    else throw err;
  } finally {
    clearTimeout(timer);
    timer = setTimeout(poll, POLL_MS);
  }
}

$("follow").addEventListener("click", () => selectLevel(view.run.frontier));
$("runs").addEventListener("change", (e) => {
  Object.assign(view, { runId: e.target.value, run: null, level: null, replay: null, shown: null });
  history.replaceState(null, "", `?${new URLSearchParams({ run: view.runId })}`);
  player.clear();
  poll();
});
for (const input of document.querySelectorAll('[name="metric"]')) {
  input.addEventListener("change", () => {
    $("chart-text").textContent = words.chartText[input.value];
    chart.leave();
    chart.set(view.run, input.value);
  });
}
$("chart-text").textContent = words.chartText.height;
document.querySelector('[name="metric"][value="height"]').checked = true;
new ResizeObserver(() => { if (view.run) { renderHeights(currentRoom()); drawLens(); } }).observe($("climb"));
document.fonts.ready.then(() => view.run && drawLens());
poll();
