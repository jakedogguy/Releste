import { blob, curve, el, random, resample, smooth, stroke, wobble } from "./pencil.js";

const RIDGE = [[22, 718], [58, 668], [92, 606], [128, 560], [148, 492], [184, 442], [206, 398], [228, 332],
  [240, 262], [272, 226], [296, 178], [330, 128], [346, 88], [374, 56], [394, 92], [424, 122], [448, 176],
  [468, 238], [494, 292], [508, 352], [536, 414], [556, 486], [584, 566], [600, 640], [624, 718]];
const FAR_LEFT = [[-20, 640], [30, 560], [70, 520], [104, 470], [140, 520], [190, 600], [220, 718], [-20, 718]];
const FAR_RIGHT = [[480, 718], [520, 480], [560, 420], [590, 380], [622, 430], [660, 500], [660, 718]];
const ROUTE = [[112, 690], [232, 644], [334, 660], [434, 604], [396, 540], [272, 546], [204, 494], [290, 434],
  [402, 452], [462, 396], [392, 346], [300, 352], [272, 292], [346, 250], [408, 262], [424, 206], [354, 176],
  [342, 128], [373, 76]];

const route = resample(curve(ROUTE), 3);
/** Index in `route` for an altitude between 0 and 3000 m. */
const at = (metres) => Math.round((Math.min(3000, Math.max(0, metres)) / 3000) * (route.length - 1));
export const pointAt = (metres) => route[at(metres)];

/** Put a label beside a mark, on whichever side leaves the route clearest. */
function labelSpot([x, y], width, size) {
  const [w, h] = [width / 2, size / 2];
  let best = null;
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [0.8, 1], [-0.8, 1], [0.8, -1], [-0.8, -1]]) {
    const [cx, cy] = [x + dx * (w + 15), y + dy * (h + 13)];
    const room = Math.min(...route.map(([rx, ry]) =>
      Math.hypot(Math.max(0, Math.abs(rx - cx) - w), Math.max(0, Math.abs(ry - cy) - h))));
    if (!best || room > best.room + 0.5) best = { x: cx, y: cy + size * 0.33, room };
  }
  return best;
}

const fill = (points, color, seed, dx = 0, dy = 0) => {
  const path = el("path", { d: `${smooth(wobble(points, seed, 2))}Z`, transform: `translate(${dx} ${dy})` });
  path.style.fill = color;
  return path;
};

function pine(x, y, h, seed) {
  const rnd = random(seed);
  const pts = [[x, y - h]];
  for (let i = 1; i <= 4; i++) {
    const w = (h * 0.32 * i) / 4;
    const yy = y - h + (h * 0.86 * i) / 4;
    pts.push([x - w - rnd() * 2, yy], [x + w + rnd() * 2, yy - 2]);
  }
  return el("g", {},
    stroke([[x, y - h * 0.2], [x + 1, y + 4]], seed, { width: 2, amount: 0.4 }),
    (() => { const p = el("path", { class: "line", d: smooth(pts), "stroke-width": 2 }); p.style.stroke = "var(--pine)"; return p; })());
}

function scenery() {
  const g = el("g", { "aria-hidden": "true" });
  g.append(fill(FAR_LEFT, "var(--far)", 3), fill(FAR_RIGHT, "var(--far)", 5));
  g.append(stroke(FAR_LEFT.slice(0, 7), 6, { width: 1.3, color: "var(--faint)" }));
  g.append(stroke(FAR_RIGHT.slice(1, 6), 8, { width: 1.3, color: "var(--faint)" }));
  // The wash is laid down slightly off the outline, as with a loose brush.
  g.append(fill(RIDGE, "var(--rock)", 11, 7, 6));

  const snow = RIDGE.filter(([, y]) => y < 240);
  const [last, first] = [snow.at(-1), snow[0]];
  const edge = [last, [446, 232], [430, 262], [408, 228], [388, 252], [366, 216], [346, 244], [322, 212], [300, 250], [282, 222], first];
  g.append(fill([...snow, ...edge], "var(--snow)", 13));
  g.append(stroke(edge, 14, { width: 1.3, color: "var(--faint)" }));

  // Shaded side: hatching that follows the right-hand slope.
  const rnd = random(21);
  let hatch = "";
  for (let y = 268; y < 708; y += 11) {
    const i = RIDGE.findIndex((p, k) => k > 13 && p[1] > y);
    const [a, b] = [RIDGE[i - 1], RIDGE[i]];
    const x = a[0] + ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1]) - 5;
    const len = 20 + rnd() * 34 + (y - 260) * 0.05;
    hatch += `M${x.toFixed(1)} ${y}l${(-len).toFixed(1)} ${(len * 0.42 + rnd() * 5).toFixed(1)}`;
  }
  g.append(el("path", { class: "line", d: hatch, "stroke-width": 1.2, opacity: 0.42 }));

  g.append(stroke(RIDGE, 31, { width: 2.7, amount: 2 }));
  for (const [i, pts] of [
    [[184, 442], [214, 452], [232, 440]], [[240, 262], [256, 300], [250, 330]], [[448, 176], [440, 196], [446, 214]],
    [[300, 600], [330, 590], [352, 604]], [[498, 560], [520, 552], [538, 566]], [[330, 400], [352, 392], [366, 402]],
    [[150, 600], [170, 588], [186, 598]], [[470, 500], [486, 492], [500, 502]], [[320, 305], [336, 298], [350, 308]],
  ].entries()) g.append(stroke(pts, 40 + i, { width: 1.5 }));

  g.append(stroke([[-8, 720], [150, 716], [330, 722], [500, 715], [648, 721]], 60, { width: 2 }));
  for (const [i, [x, y, h]] of [[20, 712, 46], [46, 716, 34], [560, 712, 52], [592, 716, 66], [622, 714, 40], [446, 716, 30], [470, 714, 42]].entries())
    g.append(pine(x, y, h, 70 + i));
  // Base camp.
  const tent = [[74, 714], [96, 680], [122, 713]];
  g.append(fill([...tent, tent[0]], "var(--snow)", 80), stroke([...tent, tent[0]], 81, { width: 2, amount: 0.8 }),
    stroke([[96, 682], [92, 713]], 82, { width: 1.4, amount: 0.6 }));
  // Two clouds.
  for (const [i, [x, y]] of [[92, 236], [548, 150]].entries())
    g.append(stroke(curve([[x - 50, y + 14], [x - 36, y - 4], [x - 14, y - 2], [x + 2, y - 20], [x + 26, y - 6], [x + 44, y - 4], [x + 54, y + 14]], 6),
      90 + i, { width: 1.6, amount: 0.9, color: "var(--faint)" }));
  return g;
}

export class Mountain {
  constructor(svg, onSelect) {
    this.svg = svg;
    this.onSelect = onSelect;
    this.progress = el("g", { "aria-hidden": "true" });
    this.labels = el("g", { "aria-hidden": "true" });
    svg.append(scenery(), this.progress, this.labels);
    this.marks = Array.from({ length: 30 }, (_, level) => {
      const [x, y] = pointAt((level + 1) * 100);
      const mark = el("g", { class: "mark", role: "button", tabindex: -1 },
        el("circle", { class: "hit", cx: x, cy: y, r: 20 }),
        el("path", { class: "ring", d: blob(x, y, 12, level + 7) }),
        el("path", { class: "dot", d: `${blob(x, y, 5.2, level)}Z` }));
      mark.addEventListener("click", () => onSelect(level));
      mark.addEventListener("keydown", (e) => {
        const move = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key];
        if (e.key === "Enter" || e.key === " ") onSelect(level);
        else if (move && this.marks[level + move]) {
          onSelect(level + move);
          this.marks[level + move].focus();
        } else return;
        e.preventDefault();
      });
      svg.append(mark);
      return mark;
    });
  }

  update(run, selected) {
    const top = at(run.record);
    const done = el("path", { class: "line", d: smooth(route.slice(0, top + 1)), "stroke-width": 3.6 });
    done.style.stroke = "var(--red)";
    const todo = el("path", { class: "line", d: smooth(route.slice(top)), "stroke-width": 2, "stroke-dasharray": "2 9" });
    todo.style.stroke = "var(--soft)";
    const [fx, fy] = pointAt(3000);
    this.progress.replaceChildren(todo, done, stroke([[fx, fy], [fx + 1, fy - 44]], 100, { width: 2.2, amount: 0.6 }),
      fill([[fx + 1, fy - 44], [fx + 30, fy - 36], [fx + 2, fy - 25]], run.record >= 3000 ? "var(--red)" : "var(--faint)", 101));

    const rooms = new Map(run.rooms.map((r) => [r.level, r]));
    this.marks.forEach((mark, level) => {
      const room = rooms.get(level);
      mark.classList.toggle("tried", Boolean(room));
      mark.classList.toggle("passed", Boolean(room?.clears));
      mark.classList.toggle("selected", level === selected);
      mark.setAttribute("tabindex", level === selected ? 0 : -1);
      mark.setAttribute("aria-pressed", level === selected);
      const what = !room ? "sin explorar" : room.clears ? "superada" : "aún sin superar";
      mark.setAttribute("aria-label", `Sala de ${(level + 1) * 100} metros, ${what}`);
    });

    const text = (x, y, str, cls = "", anchor = "middle") => el("text", { x, y, class: cls, "text-anchor": anchor }, str);
    const notes = [text(98, 742, "campamento"), text(420, 44, "3000 m", "", "start")];
    for (const m of [500, 1000, 1500, 2000, 2500]) {
      if (Math.abs(m / 100 - 1 - selected) < 2) continue;
      const spot = labelSpot(pointAt(m), m < 1000 ? 30 : 40, 17);
      notes.push(text(spot.x, spot.y, String(m)));
    }
    const spot = labelSpot(pointAt((selected + 1) * 100), selected < 9 ? 58 : 70, 24);
    notes.push(text(spot.x, spot.y, `${(selected + 1) * 100} m`, "here"));
    this.labels.replaceChildren(...notes);
  }

  /** Centre of a mark in page pixels, for the lens lines. */
  position(level) {
    return this.marks[level].querySelector(".hit").getBoundingClientRect();
  }
}
