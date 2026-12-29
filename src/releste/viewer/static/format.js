// Numbers, units and the few words the page needs.

const fmt = (digits) => new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const [f0, f1] = [fmt(0), fmt(1)];
export const int = (n) => f0.format(Math.round(n) || 0);
export const num = (n) => f1.format(n);
export const metres = (n) => `${int(n)}\u00a0m`;
export const seconds = (n) => `${num(n)}\u00a0s`;
export const percent = (n) => `${int(n)}%`;
export const roomName = (level) => (level >= 30 ? "Summit" : metres((level + 1) * 100));
export const roomOf = (run, level) => run.rooms.find((r) => r.level === level);

export function duration(s) {
  if (s < 60) return `${Math.round(s)}s`;
  const min = Math.round(s / 60);
  if (min < 60) return `${min}m`;
  const h = Math.floor(min / 60);
  if (h < 24) return min % 60 ? `${h}h ${min % 60}m` : `${h}h`;
  return h % 24 ? `${Math.floor(h / 24)}d ${h % 24}h` : `${h / 24}d`;
}

export function status(run) {
  if (run.status === "live") return run.secondsLeft == null ? "Live" : `Live · ${duration(run.secondsLeft)} left`;
  return { finished: "Finished", stopped: "Stopped", waiting: "Starting" }[run.status] ?? "Saved";
}

/** Fill a <dl> with label/value pairs, reusing its nodes so nothing reflows. */
export function fillStats(dl, pairs) {
  while (dl.children.length < pairs.length) {
    const item = document.createElement("div");
    item.append(document.createElement("dt"), document.createElement("dd"));
    dl.append(item);
  }
  [...dl.children].forEach((item, i) => {
    const [label, value, key] = pairs[i] ?? ["", ""];
    item.firstChild.textContent = label;
    item.firstChild.className = key ? `key ${key}` : "";
    item.lastChild.textContent = value;
  });
}

const NS = "http://www.w3.org/2000/svg";
export function el(name, attrs = {}, ...children) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}
