// Everything the page says about a run, in plain Spanish.

const fmt = (digits) => new Intl.NumberFormat("es-ES", { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: "min2" });
const [f0, f1] = [fmt(0), fmt(1)];
export const int = (n) => f0.format(Math.round(n));
export const num = (n) => f1.format(n);
export const metres = (n) => `${int(n)}\u00a0m`;
export const roomName = (level) => (level >= 30 ? "cima" : `sala de ${(level + 1) * 100}\u00a0m`);
const plural = (n, one, many) => `${int(n)} ${n === 1 ? one : many}`;

export function duration(s) {
  if (s < 60) return "menos de un minuto";
  const min = Math.round(s / 60);
  if (min < 60) return `${min} min`;
  const h = Math.floor(min / 60);
  if (h < 48) return min % 60 ? `${h} h ${min % 60} min` : `${h} h`;
  return `${Math.round(h / 24)} días`;
}

export function status(run) {
  if (run.status === "live") {
    const left = run.secondsLeft != null ? `, quedan unos ${duration(run.secondsLeft)}`.replace("unos menos", "menos") : "";
    return `Entrenando ahora${left}`;
  }
  if (run.status === "finished") return `Terminado hace ${duration(run.idle)}`;
  if (run.status === "stopped") return `Sin intentos nuevos desde hace ${duration(run.idle)}`;
  return "Resultados guardados";
}

export const roomOf = (run, level) => run.rooms.find((r) => r.level === level);

export function headline(run) {
  if (!run.attempts) return "Preparando la mochila";
  if (run.record >= 3000) return "Ha llegado a la cima";
  const room = roomOf(run, run.frontier);
  const name = roomName(run.frontier);
  if (!room) return `Acaba de abrir la ${name}`;
  if (!room.clears) return `Aún no ha superado la ${name}`;
  if (room.windowClears / room.window < 0.35) return `Ya ha superado la ${name}, pero le cuesta`;
  return `Le va cogiendo el truco a la ${name}`;
}

export function lede(run) {
  if (!run.attempts) return "Todavía no ha acabado el primer intento. Suele tardar unos segundos.";
  const parts = [`Lleva ${plural(run.attempts, "intento", "intentos")} en ${duration(run.wall)}.`];
  if (run.record < 3000) parts.push(`Su techo, por ahora, son ${metres(run.record)}.`);
  const cur = run.curriculum;
  if (cur && run.frontier < 29) {
    const need = Math.ceil(cur.threshold * cur.window - 1e-9);
    const room = roomOf(run, run.frontier);
    const now = room ? `; ahora va por ${room.windowClears}` : "";
    parts.push(`Pasará a la ${roomName(run.frontier + 1)} cuando supere esta unas ${need} de cada ${cur.window} veces${now}.`);
  }
  return parts.join(" ");
}

export function roomText(room) {
  if (!room) return "Nadie ha pisado esta sala todavía.";
  const tries = plural(room.attempts, "intento", "intentos");
  if (!room.clears) return `Ningún acierto en ${tries}. El mejor subió un ${int(room.bestHeight)}\u00a0% de la sala.`;
  const recent = room.window > 1 ? ` y ${int(room.windowClears)} de los últimos ${int(room.window)}` : "";
  return `Superada en ${int(room.clears)} de ${tries}${recent}. Su mejor tiempo es de ${num(room.bestTime)}\u00a0s.`;
}

export const chartText = {
  height: "Cada punto es un intento y la altura a la que llegó. La media baja cuando repasa salas anteriores.",
  clears: "De cada cien intentos, en cuántos supera la sala que le toca. Al abrir una sala nueva es normal que caiga.",
  reward: "La recompensa que recibe por intento. Es lo que de verdad intenta mejorar el algoritmo.",
};

export function note(n) {
  const name = roomName(n.level);
  switch (n.kind) {
    case "first_clear": return [`Supera la ${name} por primera vez, en ${num(n.time)}\u00a0s, al ${n.tries === 1 ? "primer intento" : `cabo de ${int(n.tries)} intentos`}.`, true];
    case "opened": return [`Domina lo anterior y se le abre la ${name}.`, true];
    case "faster": return [`Baja de ${num(n.before)} a ${num(n.time)}\u00a0s en la ${name}.`];
    case "higher": return [`Llega a ${metres(n.altitude)} en la ${name}.`];
    default: return ["Se retoma el entrenamiento."];
  }
}

export function recordLine(rec) {
  return [rec.cleared ? "Superada" : metres(rec.altitude), `${num(rec.time)}\u00a0s`, `intento ${int(rec.attempt)}`];
}
