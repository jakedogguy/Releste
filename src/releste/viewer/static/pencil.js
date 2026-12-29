// Freehand drawing: every line wavers a little, but always the same way for the same seed,
// so the page does not tremble when the data refreshes.

const NS = "http://www.w3.org/2000/svg";

export function el(name, attrs = {}, ...children) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

export function random(seed) {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Cut a polyline into short, even steps. */
export function resample(points, step) {
  const out = [points[0]];
  let left = step;
  for (let i = 1; i < points.length; i++) {
    let [x0, y0] = points[i - 1];
    const [x1, y1] = points[i];
    let len = Math.hypot(x1 - x0, y1 - y0);
    while (len >= left) {
      const t = left / len;
      x0 += (x1 - x0) * t;
      y0 += (y1 - y0) * t;
      out.push([x0, y0]);
      len -= left;
      left = step;
    }
    left -= len;
  }
  out.push(points.at(-1));
  return out;
}

/** Catmull-Rom through the control points, for the route. */
export function curve(points, per = 16) {
  const out = [];
  for (let i = 0; i < points.length - 1; i++) {
    const p = [points[i - 1] ?? points[i], points[i], points[i + 1], points[i + 2] ?? points[i + 1]];
    for (let s = 0; s < per; s++) {
      const t = s / per;
      out.push([0, 1].map((k) => 0.5 * (2 * p[1][k] + (p[2][k] - p[0][k]) * t
        + (2 * p[0][k] - 5 * p[1][k] + 4 * p[2][k] - p[3][k]) * t * t
        + (3 * p[1][k] - p[0][k] - 3 * p[2][k] + p[3][k]) * t * t * t)));
    }
  }
  out.push(points.at(-1));
  return out;
}

export function smooth(points) {
  if (points.length < 2) return "";
  const f = (n) => n.toFixed(1);
  let d = `M${f(points[0][0])} ${f(points[0][1])}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [x, y] = points[i];
    d += `Q${f(x)} ${f(y)} ${f((x + points[i + 1][0]) / 2)} ${f((y + points[i + 1][1]) / 2)}`;
  }
  return `${d}L${f(points.at(-1)[0])} ${f(points.at(-1)[1])}`;
}

export function wobble(points, seed, amount = 1.6, step = 15) {
  const rnd = random(seed);
  return resample(points, step).map(([x, y]) => [
    x + (rnd() - 0.5) * 2 * amount,
    y + (rnd() - 0.5) * 2 * amount,
  ]);
}

/** A pencil line: two passes that do not quite match. */
export function stroke(points, seed, { width = 2, amount = 1.6, cls = "line", color } = {}) {
  const g = el("g");
  for (const [k, w, o] of [[0, width, 0.95], [1, width * 0.6, 0.5]]) {
    const path = el("path", {
      class: cls, d: smooth(wobble(points, seed + k * 97, amount)), "stroke-width": w, opacity: o,
    });
    if (color) path.style.stroke = color;
    g.append(path);
  }
  return g;
}

export function blob(x, y, r, seed) {
  const rnd = random(seed);
  const pts = Array.from({ length: 10 }, (_, i) => {
    const a = (i / 9) * Math.PI * 2 + 0.4;
    const rr = r * (0.9 + rnd() * 0.2);
    return [x + Math.cos(a) * rr, y + Math.sin(a) * rr];
  });
  return smooth(pts);
}
