import { roomName, roomOf } from "./format.js";

const ROOMS = 30;

/** The climb as 30 rising bars. Press or drag anywhere on it to change room. */
export class Route {
  constructor(box, { onSelect, onSettle }) {
    this.box = box;
    this.onSelect = onSelect;
    this.bars = Array.from({ length: ROOMS }, (_, i) => {
      const bar = document.createElement("span");
      bar.className = "step";
      bar.style.setProperty("--h", `${16 + 84 * ((i + 1) / ROOMS) ** 1.2}%`);
      bar.append(document.createElement("i"));
      return bar;
    });
    const label = (cls, text) => Object.assign(document.createElement("b"), { className: cls, textContent: text });
    this.start = label("end start", roomName(0));
    this.finish = label("end finish", roomName(ROOMS - 1));
    this.here = label("here", "");
    box.append(...this.bars, this.start, this.finish, this.here);

    box.addEventListener("pointerdown", (e) => {
      if (e.button) return;
      box.setPointerCapture(e.pointerId);
      this.dragging = true;
      this.pick(this.levelAt(e.clientX));
    });
    box.addEventListener("pointermove", (e) => this.dragging && this.pick(this.levelAt(e.clientX)));
    box.addEventListener("lostpointercapture", () => { this.dragging = false; onSettle(); });
    box.addEventListener("keydown", (e) => {
      const next = {
        ArrowUp: this.level + 1, ArrowRight: this.level + 1, ArrowDown: this.level - 1, ArrowLeft: this.level - 1,
        PageUp: this.level + 5, PageDown: this.level - 5, Home: 0, End: ROOMS - 1,
      }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      this.pick(next);
    });
  }

  levelAt(x) {
    const r = this.box.getBoundingClientRect();
    return Math.floor(((x - r.left) / r.width) * ROOMS);
  }

  pick(level) {
    const next = Math.min(ROOMS - 1, Math.max(0, level));
    if (next !== this.level) this.onSelect(next);
  }

  update(run, level) {
    this.level = level;
    this.bars.forEach((bar, i) => {
      const room = roomOf(run, i);
      bar.classList.toggle("cleared", Boolean(room?.clears));
      bar.classList.toggle("selected", i === level);
      bar.firstChild.style.transform = `scaleY(${!room ? 0 : room.clears ? 1 : room.bestHeight / 100})`;
    });
    this.here.textContent = roomName(level);
    this.here.style.left = `${((level + 0.5) / ROOMS) * 100}%`;
    // The end labels step aside when the selected one gets close.
    this.start.classList.toggle("away", level < 6);
    this.finish.classList.toggle("away", level > ROOMS - 8);
    const room = roomOf(run, level);
    this.box.setAttribute("aria-valuenow", level + 1);
    this.box.setAttribute("aria-valuetext", `${roomName(level)}, ${!room ? "not reached" : room.clears ? "cleared" : "not cleared"}`);
  }
}
