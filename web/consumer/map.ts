export type LatLon = [number, number];

export interface StreetWay {
  nodes: LatLon[];
  name: string;
  type: string;
}

const canvas = document.querySelector<HTMLCanvasElement>("#map")!;
const ctx = canvas.getContext("2d")!;
const lands: number[][][] = JSON.parse(
  document.getElementById("land")!.textContent!,
);

let center: LatLon = [20, 0];
let z = 1.45;
let fix: LatLon | null = null;
let coarse = false;
let sigmaM = 0;
let headingDeg: number | null = null;
let ways: StreetWay[] = [];
let panListeners: Array<(center: LatLon) => void> = [];

const worldLabels: [string, number, number][] = [
  ["NORTH AMERICA", 47, -104],
  ["SOUTH AMERICA", -14, -58],
  ["EUROPE", 51, 15],
  ["AFRICA", 7, 20],
  ["ASIA", 46, 88],
  ["AUSTRALIA", -25, 134],
  ["PACIFIC OCEAN", 5, -138],
  ["ATLANTIC OCEAN", 22, -38],
  ["INDIAN OCEAN", -20, 78],
];

const majorPlaces: Array<[string, number, number, number]> = [
  ["new york", 40.7128, -74.006, 12],
  ["san francisco", 37.7749, -122.4194, 12],
  ["los angeles", 34.0522, -118.2437, 11],
  ["chicago", 41.8781, -87.6298, 12],
  ["seattle", 47.6062, -122.3321, 12],
  ["london", 51.5072, -0.1276, 12],
  ["paris", 48.8566, 2.3522, 12],
  ["berlin", 52.52, 13.405, 12],
  ["tokyo", 35.6762, 139.6503, 12],
  ["sydney", -33.8688, 151.2093, 12],
  ["toronto", 43.6532, -79.3832, 12],
  ["sao paulo", -23.5505, -46.6333, 12],
  ["buenos aires", -34.6037, -58.3816, 12],
  ["singapore", 1.3521, 103.8198, 12],
];

const clamp = (v: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, v));
const merc = (lat: number) =>
  (Math.asinh(Math.tan((clamp(lat, -85, 85) * Math.PI) / 180)) * 180) / Math.PI;
const inv = (y: number) =>
  (Math.atan(Math.sinh((y * Math.PI) / 180)) * 180) / Math.PI;
const scale = () =>
  Math.max(innerWidth / 360, innerHeight / 306) * 2 ** (z - 1);
const cy = () => (innerWidth < 740 ? innerHeight * 0.43 : innerHeight * 0.5);
const cx = () => (innerWidth >= 960 ? innerWidth * 0.55 : innerWidth * 0.5);

function xy([lat, lon]: LatLon): LatLon {
  return [
    cx() + (lon - center[1]) * scale(),
    cy() + (merc(center[0]) - merc(lat)) * scale(),
  ];
}

export function getMapCenter(): LatLon {
  return center;
}

export function onMapMoved(cb: (center: LatLon) => void): void {
  panListeners.push(cb);
}

export function setStreetWays(nextWays: StreetWay[]): void {
  ways = nextWays;
  redraw();
}

export function flyTo(lat: number, lon: number, targetZoom?: number): void {
  center = [clamp(lat, -82, 82), clamp(lon, -180, 180)];
  if (typeof targetZoom === "number") {
    z = clamp(targetZoom, 1, 21);
  }
  redraw();
}

export function searchAndJump(rawQuery: string): boolean {
  const q = rawQuery.trim();
  if (!q) return false;

  // 1. Coordinate pair: "37.7749, -122.4194"
  const m = q.match(/^\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (m) {
    const lat = Number(m[1]);
    const lon = Number(m[2]);
    if (Math.abs(lat) <= 85 && Math.abs(lon) <= 180) {
      flyTo(lat, lon, 14);
      return true;
    }
  }

  const lower = q.toLowerCase();

  // 2. Match synced regional street / landmark names
  for (const w of ways) {
    if (w.name && w.name.toLowerCase().includes(lower) && w.nodes.length > 0) {
      const mid = w.nodes[Math.floor(w.nodes.length / 2)];
      flyTo(mid[0], mid[1], 16);
      return true;
    }
  }

  // 3. Match built-in major cities
  for (const [name, lat, lon, zoom] of majorPlaces) {
    if (name.includes(lower) || lower.includes(name)) {
      flyTo(lat, lon, zoom);
      return true;
    }
  }

  return false;
}

export function redraw(): void {
  const d = Math.min(2, devicePixelRatio || 1);
  canvas.width = innerWidth * d;
  canvas.height = innerHeight * d;
  ctx.setTransform(d, 0, 0, d, 0, 0);

  ctx.fillStyle = "#aad3df";
  ctx.fillRect(0, 0, innerWidth, innerHeight);

  const gridStep = z < 3 ? 30 : z < 5 ? 15 : z < 8 ? 5 : 1;
  if (z <= 10) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.24)";
    ctx.lineWidth = 0.8;
    for (let lon = -180; lon <= 180; lon += gridStep) {
      const [gx] = xy([0, lon]);
      if (gx < -10 || gx > innerWidth + 10) continue;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, innerHeight);
      ctx.stroke();
    }
    for (let lat = -75; lat <= 75; lat += gridStep) {
      const [, gy] = xy([lat, 0]);
      if (gy < -10 || gy > innerHeight + 10) continue;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(innerWidth, gy);
      ctx.stroke();
    }
  }

  // Landmasses
  ctx.fillStyle = "#f2efe9";
  ctx.strokeStyle = "#9ab8c4";
  ctx.lineWidth = 0.85;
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
  if (z <= 4.2) {
    for (const [name, lat, lon] of worldLabels) {
      const [x, y] = xy([lat, lon]);
      const sea = name.includes("OCEAN");
      ctx.fillStyle = sea ? "#487c94" : "#6c756b";
      ctx.font =
        (sea ? "italic 500 " : "600 ") +
        (innerWidth < 620 ? 9.5 : 11.5) +
        "px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      ctx.fillText(name, x, y);
    }
  }

  // Silently Synced Street, Park, Water & Building Vector Geometry
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (z >= 9 && ways.length > 0) {
    const marks: number[][] = [];
    for (const pass of [0, 1, 2]) {
      for (const w of ways) {
        const pixels = w.nodes.map(xy);
        if (
          !pixels.length ||
          pixels.every((p) => p[0] < -200) ||
          pixels.every((p) => p[0] > innerWidth + 200) ||
          pixels.every((p) => p[1] < -200) ||
          pixels.every((p) => p[1] > innerHeight + 200)
        ) {
          continue;
        }
        const road = !["building", "park", "water"].includes(w.type);
        const thick = clamp(2 ** (z - 14), 2, 16);
        if ((!pass && !road) || (pass && road)) {
          const [x, y] = pixels[Math.floor(pixels.length / 2)];
          ctx.beginPath();
          pixels.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)));
          if (!road) {
            ctx.fillStyle =
              w.type === "park"
                ? "#c8e6c9"
                : w.type === "water"
                  ? "#aad3df"
                  : "#e0dcd3";
            ctx.fill();
          } else {
            ctx.strokeStyle =
              pass === 1
                ? "#d1ccc2"
                : ["primary", "secondary", "trunk", "motorway"].includes(w.type)
                  ? "#fde293"
                  : "#ffffff";
            ctx.lineWidth = thick + (pass === 1 ? 2 : 0);
            ctx.stroke();
          }
          if (
            pass === 2 &&
            w.name &&
            z > 12 &&
            !marks.some(([a, b]) => Math.abs(a - x) < 120 && Math.abs(b - y) < 29)
          ) {
            ctx.font = "500 11.5px -apple-system, BlinkMacSystemFont, sans-serif";
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 3;
            ctx.strokeText(w.name, x, y);
            ctx.fillStyle = "#3c4043";
            ctx.fillText(w.name, x, y);
            marks.push([x, y]);
          }
        }
      }
    }
  }

  // Live Blue-Dot Fix, Heading Cone & 1-Sigma Accuracy Halo
  if (fix) {
    const [x, y] = xy(fix);
    const metersPerPx =
      (111319.49 * Math.cos((clamp(fix[0], -82, 82) * Math.PI) / 180)) /
      scale();
    const radiusPx =
      sigmaM > 0
        ? clamp(sigmaM / Math.max(0.01, metersPerPx), 18, 220)
        : coarse
          ? 42
          : 26;

    ctx.fillStyle = coarse
      ? "rgba(242, 153, 0, 0.16)"
      : "rgba(26, 115, 232, 0.15)";
    ctx.strokeStyle = coarse
      ? "rgba(242, 153, 0, 0.45)"
      : "rgba(26, 115, 232, 0.35)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(x, y, radiusPx, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();

    if (headingDeg !== null && Number.isFinite(headingDeg)) {
      const rad = ((headingDeg - 90) * Math.PI) / 180;
      ctx.fillStyle = "rgba(26, 115, 232, 0.28)";
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.arc(
        x,
        y,
        Math.max(28, Math.min(54, radiusPx)),
        rad - 0.35,
        rad + 0.35,
      );
      ctx.closePath();
      ctx.fill();
    }

    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(x, y, coarse ? 10 : 8.5, 0, 2 * Math.PI);
    ctx.fillStyle = coarse ? "#f29900" : "#1a73e8";
    ctx.fill();
    ctx.stroke();
  }

  // Metric Scale Bar
  const mPerPx =
    (111319.49 * Math.cos((center[0] * Math.PI) / 180)) / scale();
  const targetMeters = Math.pow(
    10,
    Math.floor(Math.log10(Math.max(1, 90 * mPerPx))),
  );
  const barW = clamp(targetMeters / Math.max(1e-4, mPerPx), 28, 140);
  const bx = innerWidth - 72 - barW;
  const by = innerHeight - 20;
  ctx.strokeStyle = "#3c4043";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(bx, by - 4);
  ctx.lineTo(bx, by);
  ctx.lineTo(bx + barW, by);
  ctx.lineTo(bx + barW, by - 4);
  ctx.stroke();
  ctx.textAlign = "right";
  ctx.fillStyle = "#3c4043";
  ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
  const label =
    targetMeters >= 1000
      ? `${targetMeters / 1000} km`
      : `${Math.round(targetMeters)} m`;
  ctx.fillText(label, bx + barW, by - 6);
}

export function setFix(
  p: LatLon | null,
  rough = false,
  stdMeters = 0,
  heading: number | null = null,
  recenter = true,
): void {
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

function zoom(by: number): void {
  z = clamp(z + by, 1, 21);
  redraw();
}

const onClick = (id: string, fn: () => void) =>
  document.getElementById(id)?.addEventListener("click", fn);

onClick("plus", () => zoom(1));
onClick("minus", () => zoom(-1));
onClick("north", () => {
  center = [20, 0];
  z = 1.45;
  redraw();
});
onClick("follow", () => {
  if (fix) setFix(fix, coarse, sigmaM, headingDeg, true);
  else document.getElementById("openVisorBtn")?.click();
});

canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoom(-Math.sign(e.deltaY) * 0.25);
  },
  { passive: false },
);

const pt = new Map<number, LatLon>();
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
  if (pt.delete(e.pointerId) && pt.size === 0) {
    for (const cb of panListeners) cb(center);
  }
};

canvas.addEventListener("pointerup", releasePtr);
canvas.addEventListener("pointercancel", releasePtr);
window.addEventListener("resize", redraw);
redraw();
