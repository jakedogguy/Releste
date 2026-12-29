import { el, seconds } from "./format.js";

const FPS = 30;
const FRAME = 8192; // 128 x 128 pixels, two per byte
const PICO8 = ["000000", "1d2b53", "7e2553", "008751", "ab5236", "5f574f", "c2c3c7", "fff1e8",
  "ff004d", "ffa300", "ffec27", "00e436", "29adff", "83769c", "ff77a8", "ffccaa"]
  .map((h) => (0xff000000 | (parseInt(h.slice(4), 16) << 16) | (parseInt(h.slice(2, 4), 16) << 8) | parseInt(h.slice(0, 2), 16)) >>> 0);

/** Plays an attempt on the canvas and draws where it, and the other records, went. */
export class Player {
  constructor(ui, onLoop) {
    this.ui = ui;
    this.onLoop = onLoop;
    this.ctx = ui.game.getContext("2d");
    this.image = this.ctx.createImageData(128, 128);
    this.pixels = new Uint32Array(this.image.data.buffer);
    this.wants = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.clear();
    ui.play.addEventListener("click", () => {
      this.wants = !this.playing;
      if (this.wants && this.frame >= this.count - 1) this.seek(0);
      this.setPlaying(this.wants);
    });
    ui.scrub.addEventListener("input", () => {
      this.wants = false;
      this.setPlaying(false);
      this.seek(Number(ui.scrub.value));
    });
  }

  clear() {
    this.data = null;
    this.path = null;
    this.others = [];
    this.count = 0;
    this.frame = 0;
    this.setPlaying(false);
    this.ui.trails.replaceChildren();
    this.ui.clock.textContent = "";
    this.pixels.fill(0xff000000);
    this.ctx.putImageData(this.image, 0, 0);
  }

  still(bytes) {
    this.clear();
    this.data = bytes;
    this.paint(0);
  }

  load(bytes, path, level) {
    this.data = bytes;
    this.path = path;
    this.level = this.shownLevel = level;
    this.others = [];
    this.count = path.length;
    this.ui.scrub.max = this.count - 1;
    this.drawTrails();
    this.seek(0);
    this.setPlaying(this.wants);
  }

  setOthers(paths) {
    this.others = paths;
    this.drawTrails();
  }

  setPlaying(on) {
    this.playing = on;
    this.ui.play.classList.toggle("playing", on);
    this.ui.play.setAttribute("aria-label", on ? "Pause" : "Play");
    cancelAnimationFrame(this.raf);
    if (!on) return;
    let last = performance.now();
    let hold = 0;
    const tick = (now) => {
      const steps = Math.floor(((now - last) * FPS) / 1000);
      if (steps > 0) {
        last += (steps * 1000) / FPS;
        if (this.frame < this.count - 1) this.seek(Math.min(this.count - 1, this.frame + Math.min(steps, 5)));
        else if ((hold += steps) > FPS) {
          hold = 0;
          if (this.onLoop()) return;
          this.seek(0);
        }
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  seek(frame) {
    this.frame = frame;
    this.paint(frame);
    this.ui.scrub.value = frame;
    this.ui.scrub.style.setProperty("--at", `${(frame / Math.max(1, this.count - 1)) * 100}%`);
    this.ui.clock.textContent = seconds(frame / FPS);
    if (this.path && this.current) {
      const level = this.path[frame]?.[0] ?? this.shownLevel ?? this.level;
      if (level !== this.shownLevel) { this.shownLevel = level; this.drawTrails(); }
      this.current.setAttribute("d", trail(this.path, level, frame));
    }
  }

  paint(frame) {
    const start = frame * FRAME;
    for (let i = 0; i < FRAME; i++) {
      const byte = this.data[start + i];
      this.pixels[i * 2] = PICO8[byte >> 4];
      this.pixels[i * 2 + 1] = PICO8[byte & 15];
    }
    this.ctx.putImageData(this.image, 0, 0);
  }

  drawTrails() {
    const level = this.shownLevel ?? this.level;
    this.current = el("path", { class: "current" });
    this.ui.trails.replaceChildren(...this.others.map((p) => el("path", { d: trail(p, level) })), this.current);
  }
}

function trail(path, level, until = path.length - 1) {
  let d = "";
  let pen = "M";
  for (let i = 0; i <= until; i++) {
    const p = path[i];
    if (!p || p[0] !== level) { pen = "M"; continue; }
    d += `${pen}${p[1]} ${p[2]}`;
    pen = "L";
  }
  return d;
}
