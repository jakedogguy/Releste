import { Chart } from "./chart.js";
import { el, fillStats, int, metres, percent, roomName, roomOf, seconds, status } from "./format.js";
import { Player } from "./player.js";
import { Route } from "./route.js";

const POLL_MS = 3000;
const SETTLE_MS = 160;
const $ = (id) => document.getElementById(id);

const view = {
  runId: new URLSearchParams(location.search).get("run"),
  run: null,
  footage: true,
  level: null, // null follows the room being learnt
  replay: null, // null follows the latest record
  shown: null, // what the screen holds right now
};
let request = 0;
let settle;

const route = new Route($("route"), {
  onSelect: selectLevel,
  onSettle: () => { if (view.run && view.shown !== wantedKey()) showScreen(); },
});
const chart = new Chart($("chart"), $("readout"));
const player = new Player(
  { game: $("game"), trails: $("trails"), play: $("play"), scrub: $("scrub"), clock: $("clock") },
  () => {
    // A newer record waits for the current one to finish instead of cutting it off.
    if (wantedKey() === view.shown) return false;
    showScreen();
    return true;
  },
);

const frontier = () => Math.min(29, view.run.frontier);
const currentLevel = () => view.level ?? frontier();
const currentRoom = () => roomOf(view.run, currentLevel());
function currentRecord() {
  const records = currentRoom()?.records ?? [];
  return records.find((r) => r.replay === view.replay) ?? records[0];
}
const wantedKey = () => [view.runId, currentLevel(), currentRecord()?.replay ?? "", currentRecord()?.attempt ?? ""].join("|");

/** The room changes at once; its recording loads when the pointer or the keys come to rest. */
function selectLevel(level) {
  view.level = level === frontier() ? null : level;
  view.replay = null;
  renderRoom();
  showStill(level);
  clearTimeout(settle);
  settle = setTimeout(() => { if (view.shown !== wantedKey()) showScreen(); }, SETTLE_MS);
}

// ---- Screen ----
async function bytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(res.status);
  return new Uint8Array(await res.arrayBuffer());
}
const cache = new Map();
/** Remember what a request returned, unless it failed. */
function once(key, load) {
  if (!cache.has(key)) cache.set(key, load().catch((err) => { cache.delete(key); throw err; }));
  return cache.get(key);
}
const getStill = (level) => once(`room|${level}`, () => bytes(`/api/room?level=${level}`));
const getPath = (replay) => once(`${view.runId}|${replay.replay}|${replay.attempt}`, async () => {
  const res = await fetch(`/api/path?${new URLSearchParams({ run: view.runId, replay: replay.replay })}`);
  if (!res.ok) throw new Error(res.status);
  return res.json();
});

function screenNote(text) {
  $("screen-note").hidden = !text;
  $("screen-note").textContent = text ?? "";
}

async function showStill(level) {
  if (!view.footage) return;
  const ticket = ++request;
  view.shown = null;
  try {
    const still = await getStill(level);
    if (ticket === request) { player.still(still); screenNote(); }
  } catch { /* the recording reports its own failure */ }
}

async function showScreen() {
  clearTimeout(settle);
  const ticket = ++request;
  const level = currentLevel();
  const record = currentRecord();
  view.shown = wantedKey();
  $("controls").classList.toggle("off", !record || !view.footage);
  $("game").setAttribute("aria-label", record ? `Attempt ${record.attempt}, room ${roomName(level)}` : `Room ${roomName(level)}`);
  if (!view.footage) {
    player.clear();
    screenNote("Run scripts/build_engine.py to see the game");
    return;
  }
  try {
    if (!record) {
      const still = await getStill(level);
      if (ticket === request) { player.still(still); screenNote(); }
      return;
    }
    const url = `/api/frames?${new URLSearchParams({ run: view.runId, replay: record.replay })}`;
    const [frames, path] = await Promise.all([bytes(url), getPath(record)]);
    if (ticket !== request) return;
    screenNote();
    player.load(frames, path, level);
    // Failed attempts wander a lot: next to a cleared one they would only hide the way out.
    const rest = currentRoom().records.filter((r) => r !== record && r.cleared === record.cleared)
      .slice(0, record.cleared ? 4 : 2);
    const others = await Promise.all(rest.map(getPath));
    if (ticket === request) player.setOthers(others);
  } catch {
    if (ticket !== request) return;
    player.clear();
    $("controls").classList.add("off");
    view.shown = null; // try again on the next refresh
    screenNote("Recording unavailable");
  }
}

// ---- Page ----
/** The latest attempts, drawn at the height of the screen they reached. */
function renderRecent(room) {
  const svg = $("recent");
  const { width: W, height: H } = svg.getBoundingClientRect();
  const recent = room?.recent ?? [];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren(...recent.map(([height, cleared], i) => el("circle", {
    class: cleared ? "cleared" : "",
    cx: 10 + (i / Math.max(1, recent.length - 1)) * (W - 20),
    cy: H - 10 - (height / 100) * (H - 20),
    r: 2.5,
  })));
  $("recent-label").textContent = recent.length ? `Last ${recent.length}` : "";
  svg.setAttribute("aria-label", `Last ${recent.length} attempts, ${recent.filter((r) => r[1]).length} cleared`);
}

function renderGoal(room) {
  const { curriculum: cur } = view.run;
  const level = currentLevel();
  const next = cur && level === view.run.frontier && level < 29;
  const goal = next ? Math.ceil(cur.threshold * cur.window - 1e-9) : room?.window ?? 0;
  const done = room?.windowClears ?? 0;
  $("goal").classList.toggle("off", !goal);
  $("goal-label").textContent = next ? `Clears to unlock ${roomName(level + 1)}` : "Recent clears";
  $("goal-value").textContent = `${int(done)} / ${int(goal)}`;
  $("goal-fill").style.transform = `scaleX(${goal ? Math.min(1, done / goal) : 0})`;
}

function renderRecords(records) {
  $("records").classList.toggle("off", !records.length);
  const chosen = currentRecord()?.replay;
  const signature = JSON.stringify([view.runId, records.map((r) => [r.replay, r.attempt])]);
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
      const cells = [metres(rec.altitude), seconds(rec.time), int(rec.attempt)]
        .map((text) => Object.assign(document.createElement("span"), { textContent: text }));
      if (rec.cleared) label.className = "cleared";
      label.append(input, ...cells);
      return label;
    }));
    if (focused) list.querySelector(`[value="${focused}"]`)?.focus();
  }
  for (const input of list.querySelectorAll("input")) input.checked = input.value === chosen;
}

function renderRoom() {
  const { run } = view;
  const level = currentLevel();
  const room = currentRoom();
  route.update(run, level);
  $("room-title").textContent = roomName(level);
  $("follow").hidden = view.level === null;
  $("follow").textContent = `Back to ${roomName(frontier())}`;
  const best = !room ? "–" : room.bestTime == null ? percent(room.bestHeight) : seconds(room.bestTime);
  fillStats($("room-stats"), [["Attempts", int(room?.attempts ?? 0)], ["Cleared", int(room?.clears ?? 0)],
    [room?.bestTime == null ? "Best height" : "Best time", best]]);
  renderGoal(room);
  renderRecords(room?.records ?? []);
  renderRecent(room);
}

function renderRunPicker(runs, current) {
  const select = $("runs");
  select.hidden = !runs.length;
  const signature = JSON.stringify(runs);
  if (select.dataset.signature !== signature) {
    select.dataset.signature = signature;
    select.replaceChildren(...runs.map((r) => new Option(r.name, r.id)));
  }
  select.value = current;
}

function setStatus(text, live = false) {
  if ($("status").textContent !== text) $("status").textContent = text;
  $("status").classList.toggle("live", live);
}

let lastRevision = "";
function render(data) {
  $("empty").hidden = Boolean(data.run);
  $("view").hidden = !data.run;
  if (!data.run) { setStatus(""); $("runs").hidden = true; return; }
  const first = view.run === null;
  view.run = data.run;
  view.footage = data.footage;
  view.runId = data.current;
  renderRunPicker(data.runs, data.current);
  setStatus(status(data.run), data.run.status === "live");

  const revision = `${data.current}|${data.run.attempts}`;
  if (revision !== lastRevision) {
    lastRevision = revision;
    renderRoom();
    chart.set(data.run);
  }
  const idle = !player.playing && (!player.count || player.wants);
  if ((first || idle) && !route.dragging && view.shown !== wantedKey()) showScreen();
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
    if (err instanceof TypeError) setStatus("Offline");
    else throw err;
  } finally {
    clearTimeout(timer);
    timer = setTimeout(poll, POLL_MS);
  }
}

$("follow").addEventListener("click", () => {
  selectLevel(frontier());
  $("route").focus({ preventScroll: true }); // the button is about to disappear
});
$("runs").addEventListener("change", (e) => {
  clearTimeout(settle);
  request++;
  Object.assign(view, { runId: e.target.value, run: null, level: null, replay: null, shown: null });
  history.replaceState(null, "", `?${new URLSearchParams({ run: view.runId })}`);
  player.clear();
  poll();
});
for (const input of document.querySelectorAll('[name="metric"]')) {
  input.addEventListener("change", () => view.run && chart.set(view.run, input.value));
}
document.querySelector('[name="metric"][value="height"]').checked = true;
new ResizeObserver(() => view.run && renderRecent(currentRoom())).observe($("recent"));
poll();
