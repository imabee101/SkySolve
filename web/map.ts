type LL = [number, number];
const canvas = document.querySelector<HTMLCanvasElement>("#map")!,
  ctx = canvas.getContext("2d")!;
const lands: number[][][] = JSON.parse(document.getElementById("land")!.textContent!);
let center: LL = [8, 0],
  z = 1,
  fix: LL | null = null,
  coarse = false,
  sigmaM = 0,
  headingDeg: number | null = null;
let ways: { nodes: LL[]; name: string; type: string }[] = [];
const names: [string, number, number][] = [
  ["NORTH AMERICA", 49, -106],
  ["SOUTH AMERICA", -13, -58],
  ["EUROPE", 52, 17],
  ["AFRICA", 8, 19],
  ["ASIA", 47, 90],
  ["AUSTRALIA", -25, 134],
  ["PACIFIC OCEAN", 4, -133],
  ["INDIAN OCEAN", -20, 78],
  ["ATLANTIC OCEAN", 19, -37],
];
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const merc = (lat: number) => (Math.asinh(Math.tan((clamp(lat, -85, 85) * Math.PI) / 180)) * 180) / Math.PI;
const inv = (y: number) => (Math.atan(Math.sinh((y * Math.PI) / 180)) * 180) / Math.PI;
const scale = () => Math.max(innerWidth / 360, innerHeight / 306) * 2 ** (z - 1);
const cy = () => (innerWidth < 740 ? innerHeight * 0.385 : innerHeight * 0.48);
function xy([lat, lon]: LL): LL {
  return [innerWidth / 2 + (lon - center[1]) * scale(), cy() + (merc(center[0]) - merc(lat)) * scale()];
}
export function redraw() {
  const d = Math.min(2, devicePixelRatio);
  canvas.width = innerWidth * d;
  canvas.height = innerHeight * d;
  ctx.scale(d, d);
  const g = ctx.createLinearGradient(0, 0, 0, innerHeight);
  g.addColorStop(0, "#b4dbf1");
  g.addColorStop(1, "#94d0e9");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, innerWidth, innerHeight);
  ctx.fillStyle = "#e9efdd";
  ctx.strokeStyle = "#a8c9b9";
  ctx.lineWidth = 0.7;
  for (const land of lands) {
    ctx.beginPath();
    land.forEach(([lon, lat], i) => {
      const [x, y] = xy([lat, lon]);
      if (!i) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  ctx.textAlign = "center";
  if (z <= 4) {
    for (const [name, lat, lon] of names) {
      const [x, y] = xy([lat, lon]);
      const sea = name.includes("OCEAN");
      ctx.fillStyle = sea ? "#4186a9" : "#617764";
      ctx.font = (sea ? "italic 500 " : "600 ") + (innerWidth < 620 ? 9 : 12) + "px sans-serif";
      ctx.fillText(name, x, y);
    }
  }
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (z >= 9) {
    const marks: number[][] = [];
    for (const pass of [0, 1, 2])
      for (const w of ways) {
        const pixels = w.nodes.map(xy);
        if (
          !pixels.length ||
          pixels.every((p) => p[0] < -200) ||
          pixels.every((p) => p[0] > innerWidth + 200) ||
          pixels.every((p) => p[1] < -200) ||
          pixels.every((p) => p[1] > innerHeight + 200)
        )
          continue;
        const road = !["building", "park", "water"].includes(w.type),
          thick = clamp(2 ** (z - 14), 2, 16);
        if ((!pass && !road) || (pass && road)) {
          const [x, y] = pixels[Math.floor(pixels.length / 2)];
          ctx.beginPath();
          pixels.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)));
          if (!road) {
            ctx.fillStyle = w.type === "park" ? "#ade0ac" : w.type === "water" ? "#98d4f0" : "#d6d4cb";
            ctx.fill();
          } else {
            ctx.strokeStyle =
              pass === 1
                ? "#c5c8bf"
                : ["primary", "secondary", "trunk"].includes(w.type)
                  ? "#ffda88"
                  : "white";
            ctx.lineWidth = thick + (pass === 1 ? 2 : 0);
            ctx.stroke();
          }
          if (
            pass === 2 &&
            w.name &&
            z > 12 &&
            !marks.some(([a, b]) => Math.abs(a - x) < 120 && Math.abs(b - y) < 29)
          ) {
            ctx.font = "12px sans-serif";
            ctx.strokeStyle = "white";
            ctx.lineWidth = 3;
            ctx.strokeText(w.name, x, y);
            ctx.fillStyle = "#485760";
            ctx.fillText(w.name, x, y);
            marks.push([x, y]);
          }
        }
      }
  }
  if (fix) {
    const [x, y] = xy(fix);
    const metersPerPx = (111319.49 * Math.cos((clamp(fix[0], -82, 82) * Math.PI) / 180)) / scale();
    const metricRadiusPx = sigmaM > 0 ? clamp(sigmaM / Math.max(0.01, metersPerPx), 18, 220) : coarse ? 42 : 26;

    ctx.fillStyle = coarse ? "#d88a2525" : "#1678ff28";
    ctx.beginPath();
    ctx.arc(x, y, metricRadiusPx, 0, 2 * Math.PI);
    ctx.fill();

    if (headingDeg !== null && Number.isFinite(headingDeg)) {
      const rad = ((headingDeg - 90) * Math.PI) / 180;
      ctx.fillStyle = "#1676fa44";
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.arc(x, y, Math.max(26, Math.min(52, metricRadiusPx)), rad - 0.34, rad + 0.34);
      ctx.closePath();
      ctx.fill();
    }

    ctx.strokeStyle = coarse ? "#b36614" : "white";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(x, y, coarse ? 14 : 9, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.fillStyle = coarse ? "#d88a25" : "#1676fa";
    ctx.fill();
  }
  if (z >= 7) {
    const m = (111319.49 * Math.cos((center[0] * Math.PI) / 180)) / scale();
    const v = Math.pow(10, Math.floor(Math.log10(130 * m)));
    const x = 26,
      y = 91;
    ctx.strokeStyle = "#476781";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + v / m, y);
    ctx.stroke();
    ctx.textAlign = "left";
    ctx.fillStyle = "#36526c";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText(v >= 1000 ? v / 1000 + " km" : v + " m", x, y + 16);
  }
}
export function setFix(p: LL | null, rough = false, stdMeters = 0, heading: number | null = null, recenter = true) {
  fix = p;
  coarse = rough;
  sigmaM = stdMeters;
  headingDeg = heading;
  if (p && recenter) {
    center = p;
    if (stdMeters > 25000) z = 6;
    else if (stdMeters > 2500) z = 10;
    else if (stdMeters > 250) z = 13;
    else z = rough ? 8 : 17;
  }
  redraw();
}
export function loadOsm(xml: string) {
  const doc = new DOMParser().parseFromString(xml, "application/xml");
  if (!doc.querySelector("osm") || doc.querySelector("parsererror"))
    throw Error("Choose an OSM XML extract.");
  const nodes = new Map<string, LL>();
  for (const n of doc.querySelectorAll("node")) {
    const lat = Number(n.getAttribute("lat")),
      lon = Number(n.getAttribute("lon"));
    if (Math.abs(lat) <= 85 && Math.abs(lon) <= 180) nodes.set(n.getAttribute("id")!, [lat, lon]);
  }
  const parsed: typeof ways = [];
  for (const w of doc.querySelectorAll("way")) {
    const tags = Object.fromEntries(
      [...w.querySelectorAll("tag")].map((t) => [t.getAttribute("k")!, t.getAttribute("v")!]),
    );
    const type =
      tags.highway ||
      (tags.building
        ? "building"
        : tags.leisure === "park"
          ? "park"
          : tags.natural === "water"
            ? "water"
            : "");
    if (!type) continue;
    const path = [...w.querySelectorAll("nd")].map((v) => nodes.get(v.getAttribute("ref")!)!).filter(Boolean);
    if (path.length >= 2) parsed.push({ nodes: path, name: tags.name || "", type });
  }
  if (!parsed.length) throw Error("No supported street or polygon geometry.");
  ways = parsed;
  if (!fix) {
    center = ways[0].nodes[0];
    z = 15;
  }
  redraw();
  return ways.length;
}
function zoom(by: number) {
  z = clamp(z + by, 1, 21);
  redraw();
}
const onClick = (id: string, fn: () => void) => document.getElementById(id)!.addEventListener("click", fn);
onClick("plus", () => zoom(1));
onClick("minus", () => zoom(-1));
onClick("north", () => {
  center = [8, 0];
  z = 1;
  redraw();
});
onClick("follow", () => {
  if (fix) setFix(fix, coarse, sigmaM, headingDeg, true);
  else document.getElementById("scan")!.click();
});
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoom(-Math.sign(e.deltaY) * 0.25);
  },
  { passive: false },
);
const pt = new Map<number, LL>();
const gap = () => {
  const [a, b] = [...pt.values()];
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
};
canvas.addEventListener("pointerdown", (e) => {
  pt.set(e.pointerId, [e.clientX, e.clientY]);
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  const p = pt.get(e.pointerId);
  if (!p) return;
  const g = pt.size === 2 ? gap() : 0;
  pt.set(e.pointerId, [e.clientX, e.clientY]);
  if (g > 0) {
    zoom(Math.log2(Math.max(1, gap()) / g));
    return;
  }
  center = [
    clamp(inv(merc(center[0]) + (e.clientY - p[1]) / scale()), -82, 82),
    clamp(center[1] - (e.clientX - p[0]) / scale(), -180, 180),
  ];
  redraw();
});
const releasePtr = (e: PointerEvent) => {
  pt.delete(e.pointerId);
};
canvas.addEventListener("pointerup", releasePtr);
canvas.addEventListener("pointercancel", releasePtr);
window.addEventListener("resize", redraw);
redraw();
