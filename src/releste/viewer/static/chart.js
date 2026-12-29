import { duration, el, fillStats, int, metres, num, percent, roomName, seconds } from "./format.js";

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
const line = (points) => `M${points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}`;

/** Every attempt. The figures above it show the whole run, or the attempt under the pointer. */
export class Chart {
  constructor(box, readout) {
    this.box = box;
    this.readout = readout;
    this.metric = "height";
    this.active = null;
    box.addEventListener("pointerdown", (e) => this.hover(e));
    box.addEventListener("pointermove", (e) => this.hover(e));
    for (const type of ["pointerleave", "pointercancel", "blur"]) box.addEventListener(type, () => this.leave());
    box.addEventListener("keydown", (e) => {
      const last = (this.targets?.length ?? 0) - 1;
      if (last < 0) return;
      const i = this.active;
      const next = {
        ArrowRight: i === null ? 0 : i + 1, ArrowUp: i === null ? 0 : i + 1,
        ArrowLeft: i === null ? last : i - 1, ArrowDown: i === null ? last : i - 1, Home: 0, End: last,
      }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      this.show(Math.min(last, Math.max(0, next)));
    });
    new ResizeObserver(() => this.draw()).observe(box);
  }

  set(run, metric = this.metric) {
    if (metric !== this.metric) this.active = null;
    this.run = run;
    this.metric = metric;
    this.draw();
  }

  /** Average the coarse buckets a little more, so the trend is a line and not noise. */
  trend(column, scale = 1) {
    const s = this.run.series;
    const n = Math.max(1, Math.round(s.length / 24));
    return s.map((row, i) => {
      // Weighted by attempts: the last bucket is usually still filling up.
      let sum = 0, count = 0;
      for (let k = Math.max(0, i - n + 1); k <= i; k++) {
        const size = s[k][0] - (s[k - 1]?.[0] ?? 0);
        sum += s[k][column] * size;
        count += size;
      }
      return [row[0], (sum / count) * scale];
    });
  }

  draw() {
    const { run, metric, box } = this;
    if (!run || !box.clientWidth) return;
    if (!run.attempts) {
      this.targets = [];
      box.replaceChildren();
      this.leave();
      return;
    }
    const W = box.clientWidth, H = box.clientHeight;
    const m = { l: 4, r: 52, t: 24, b: 28 };
    const rewards = run.points.map((p) => p[2]);
    const cfg = {
      height: { trend: this.trend(1), dots: 1, label: metres, lo: 0, hi: Math.max(1, Math.ceil(run.record / 100)) * 100 },
      clears: { trend: this.trend(3, 100), label: percent, lo: 0, hi: 100 },
      reward: { trend: this.trend(4), dots: 2, label: int, lo: Math.min(0, ...rewards), hi: Math.max(1, ...rewards) },
    }[metric];
    const X = (v) => m.l + ((v - 1) / Math.max(1, run.attempts - 1)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - ((v - cfg.lo) / (cfg.hi - cfg.lo)) * (H - m.t - m.b);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
    const text = (x, y, str, anchor) => el("text", { x, y, "text-anchor": anchor }, str);

    for (const v of range(cfg.lo, cfg.hi, niceStep(cfg.hi - cfg.lo, 4)))
      svg.append(el("path", { class: "axis", d: `M${m.l} ${Y(v)}H${W - m.r}` }), text(W, Y(v) + 4, cfg.label(v), "end"));
    if (run.attempts > 1) {
      for (const v of range(1, run.attempts, niceStep(run.attempts, W < 560 ? 3 : 6))) svg.append(text(X(v), H - 6, int(v), "middle"));
    }
    // Where each new room opened: the reason averages drop.
    let free = -Infinity;
    for (const [attempt, level] of run.opened) {
      const x = X(attempt);
      svg.append(el("path", { class: "opened", d: `M${x} ${m.t - 6}V${H - m.b}` }));
      if (x < free || x > W - m.r) continue;
      svg.append(text(x, 11, roomName(level), "middle"));
      free = x + 56;
    }

    this.targets = [];
    if (cfg.dots) {
      // Clears go last so that they are never buried under failed attempts.
      const [failed, cleared] = [el("g", { class: "dots" }), el("g", { class: "dots cleared" })];
      for (const p of run.points) {
        const [x, y] = [X(p[0]), Y(p[cfg.dots])];
        (p[3] ? cleared : failed).append(el("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 2 }));
        this.targets.push({ x, y, stats: [
          metric === "height" ? ["Height", metres(p[1])] : ["Reward", num(p[2])],
          ["Room", roomName(p[4])], ["Attempt", int(p[0])], ["Time", seconds(p[5])],
        ] });
      }
      svg.append(failed, cleared);
    }
    const trend = cfg.trend.map(([n, v]) => [X(n), Y(v)]);
    if (metric === "height") {
      let prev = 0;
      const steps = run.series.flatMap(([n, , record]) => {
        const out = [[X(n), Y(prev)], [X(n), Y(record)]];
        prev = record;
        return out;
      });
      svg.append(el("path", { class: "record", d: line(steps.slice(1)) }));
    }
    if (metric === "clears") {
      svg.append(el("path", { class: "area", d: `${line(trend)}V${Y(0)}H${trend[0][0]}Z` }));
      cfg.trend.forEach(([n, v], i) => this.targets.push({
        x: trend[i][0], y: trend[i][1], stats: [["Clear rate", percent(v)], ["Attempt", int(n)]],
      }));
    }
    svg.append(el("path", { class: `mean ${metric}`, d: line(trend) }));

    const mean = cfg.trend.at(-1)[1];
    const total = [["Attempts", int(run.attempts)], ["Elapsed", duration(run.wall)]];
    this.summary = {
      height: [["Record", metres(run.record), "k-record"], ["Average", metres(mean), "k-mean"], ...total],
      clears: [["Clear rate", percent(mean)], ["Clears", int(run.rooms.reduce((sum, r) => sum + r.clears, 0))], ...total],
      reward: [["Best", num(Math.max(...rewards))], ["Average", num(mean), "k-mean"], ...total],
    }[metric];

    this.cursor = el("g", { class: "cursor", visibility: "hidden" }, el("path", { d: `M0 ${m.t}V${H - m.b}` }), el("circle", { r: 4.5 }));
    svg.append(this.cursor);
    box.replaceChildren(svg);
    box.setAttribute("aria-valuemin", 1);
    box.setAttribute("aria-valuemax", this.targets.length);
    if (this.active === null) this.leave();
    else this.show(Math.min(this.active, this.targets.length - 1));
  }

  hover(e) {
    if (!this.targets?.length) return;
    const r = this.box.getBoundingClientRect();
    const [px, py] = [e.clientX - r.left, e.clientY - r.top];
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
    const { x, y, stats } = this.targets[i];
    this.cursor.firstChild.setAttribute("transform", `translate(${x} 0)`);
    this.cursor.lastChild.setAttribute("transform", `translate(${x} ${y})`);
    this.cursor.setAttribute("visibility", "visible");
    this.report(stats, i);
  }

  leave() {
    this.active = null;
    this.cursor?.setAttribute("visibility", "hidden");
    this.report(this.summary ?? [], this.targets.length - 1);
  }

  report(stats, i) {
    fillStats(this.readout, stats);
    this.box.setAttribute("aria-valuenow", i + 1);
    this.box.setAttribute("aria-valuetext", stats.map(([label, value]) => `${label} ${value}`).join(", ") || "No attempts");
  }
}
