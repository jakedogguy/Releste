import { el, resample, smooth, stroke, wobble } from "./pencil.js";
import { int, metres, num, roomName } from "./words.js";

const niceStep = (span, count) => {
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
};
const range = (lo, hi, step) => {
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(v);
  return out;
};

export class Chart {
  constructor(box, tip) {
    this.box = box;
    this.tip = tip;
    this.metric = "height";
    box.addEventListener("pointermove", (e) => this.hover(e.clientX, e.clientY));
    box.addEventListener("pointerleave", () => this.leave());
    box.addEventListener("blur", () => this.leave());
    box.addEventListener("keydown", (e) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!move || !this.targets?.length) return;
      e.preventDefault();
      const i = this.active ?? (move > 0 ? -1 : this.targets.length);
      this.show(Math.min(this.targets.length - 1, Math.max(0, i + move)));
    });
    new ResizeObserver(() => this.draw()).observe(box);
  }

  set(run, metric = this.metric) {
    this.run = run;
    this.metric = metric;
    this.draw();
  }

  /** Average the coarse buckets a little more, so the trend is a line and not noise. */
  trend(column) {
    const s = this.run.series;
    const n = Math.max(1, Math.round(s.length / 24));
    return s.map((row, i) => {
      const part = s.slice(Math.max(0, i - n + 1), i + 1);
      return [row[0], part.reduce((sum, r) => sum + r[column], 0) / part.length];
    });
  }

  draw() {
    const { run, metric, box } = this;
    if (!run?.attempts || !box.clientWidth) return;
    const W = box.clientWidth, H = box.clientHeight;
    const narrow = W < 560;
    const m = { l: 54, r: narrow ? 12 : 132, t: 22, b: 34 };
    const cfg = {
      height: { trend: this.trend(1), dots: 1, unit: " m", lo: 0, hi: Math.max(1, Math.ceil(run.record / 100)) * 100 },
      clears: { trend: this.trend(3).map(([x, y]) => [x, y * 100]), dots: null, unit: " %", lo: 0, hi: 100 },
      reward: { trend: this.trend(4), dots: 2, unit: "", lo: Math.min(0, ...run.points.map((p) => p[2])), hi: Math.max(1, ...run.points.map((p) => p[2])) },
    }[metric];
    const X = (v) => m.l + ((v - 1) / Math.max(1, run.attempts - 1)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - ((v - cfg.lo) / (cfg.hi - cfg.lo)) * (H - m.t - m.b);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
    const text = (x, y, str, anchor = "start", cls = "") => el("text", { x, y, "text-anchor": anchor, class: cls }, str);

    for (const v of range(cfg.lo, cfg.hi, niceStep(cfg.hi - cfg.lo, 4))) {
      svg.append(el("path", { class: "line axis", d: smooth(wobble([[m.l, Y(v)], [W - m.r, Y(v)]], v * 3 + 1, 0.8, 40)) }),
        text(m.l - 9, Y(v) + 5, int(v) + (v ? cfg.unit : ""), "end"));
    }
    if (run.attempts > 1) {
      for (const v of range(1, run.attempts, niceStep(run.attempts, narrow ? 3 : 6)))
        svg.append(text(X(v), H - 8, int(v), "middle"));
    }

    this.targets = [];
    if (cfg.dots) {
      const dots = el("g", { class: "dots" });
      for (const p of run.points) {
        const [x, y] = [X(p[0]), Y(p[cfg.dots])];
        dots.append(el("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 2.3 }));
        const result = p[3] ? `superada en ${num(p[5])} s` : `llegó a ${metres(p[1])}`;
        const title = metric === "reward" ? `Recompensa ${num(p[2])}` : metres(p[1]);
        this.targets.push({ x, y, title, text: `Intento ${int(p[0])}, ${roomName(p[4])}, ${result}` });
      }
      svg.append(dots);
    } else {
      cfg.trend.forEach(([n, v]) => this.targets.push({
        x: X(n), y: Y(v), title: `${int(v)} %`, text: `de salas superadas hacia el intento ${int(n)}`,
      }));
    }

    const ends = [];
    if (metric === "height") {
      const steps = [];
      let prev = 0;
      for (const [n, , record] of run.series) {
        if (record !== prev) steps.push([X(n), Y(prev)]);
        steps.push([X(n), Y(record)]);
        prev = record;
      }
      svg.append(el("path", { class: "line record", d: `M${steps.map((p) => p.map((v) => v.toFixed(1)).join(" ")).join("L")}` }));
      ends.push([Y(run.record), `récord, ${metres(run.record)}`]);
    }
    const line = cfg.trend.map(([n, v]) => [X(n), Y(v)]);
    if (line.length > 1) svg.append(stroke(resample(line, 6), 5, { cls: "line mean", width: 2.6, amount: 0.5 }));
    const lastValue = cfg.trend.at(-1)[1];
    ends.push([line.at(-1)[1], `media, ${metric === "reward" ? num(lastValue) : int(lastValue) + cfg.unit}`]);
    if (ends.length === 2 && ends[1][0] - ends[0][0] < 20) ends[1][0] = ends[0][0] + 20;
    if (!narrow) for (const [y, str] of ends) svg.append(text(W - m.r + 10, y + 5, str, "start", "strong"));

    this.cursor = el("circle", { class: "cursor", r: 5.5, visibility: "hidden" });
    svg.append(this.cursor);
    box.replaceChildren(svg);
    box.setAttribute("aria-label", `Evolución a lo largo de ${int(run.attempts)} intentos: ${ends.map((e) => e[1]).join("; ")}. Usa las flechas para recorrerlos.`);
    if (this.active != null) this.show(Math.min(this.active, this.targets.length - 1));
  }

  hover(cx, cy) {
    if (!this.targets?.length) return;
    const r = this.box.getBoundingClientRect();
    const [px, py] = [cx - r.left, cy - r.top];
    const flat = this.metric === "clears" ? 0 : 1;
    let best = 0, dist = Infinity;
    this.targets.forEach((t, i) => {
      const d = (t.x - px) ** 2 + flat * (t.y - py) ** 2;
      if (d < dist) [best, dist] = [i, d];
    });
    this.show(best);
  }

  show(i) {
    this.active = i;
    const t = this.targets[i];
    this.cursor.setAttribute("cx", t.x);
    this.cursor.setAttribute("cy", t.y);
    this.cursor.setAttribute("visibility", "visible");
    const strong = document.createElement("b");
    strong.textContent = t.title;
    this.tip.replaceChildren(strong, t.text);
    this.tip.hidden = false;
    const x = Math.min(Math.max(0, t.x - this.tip.offsetWidth / 2), this.box.clientWidth - this.tip.offsetWidth);
    let y = this.box.offsetTop + t.y - this.tip.offsetHeight - 14;
    if (t.y < this.tip.offsetHeight) y = this.box.offsetTop + t.y + 16;
    this.tip.style.transform = `translate(${x + this.box.offsetLeft}px, ${y}px)`;
  }

  leave() {
    this.active = null;
    this.tip.hidden = true;
    this.cursor?.setAttribute("visibility", "hidden");
  }
}
