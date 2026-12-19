function prepareHiDpi(
  canvas: HTMLCanvasElement,
  targetH = 220,
): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.round(rect.width || 420));
  const h = targetH;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function plasmaSkyColor(v: number): string {
  const t = Math.max(0, Math.min(1, v));
  if (t < 0.35) {
    const k = t / 0.35;
    return `rgb(${Math.round(14 + 22 * k)}, ${Math.round(34 + 74 * k)}, ${Math.round(68 + 98 * k)})`;
  }
  if (t < 0.74) {
    const k = (t - 0.35) / 0.39;
    return `rgb(${Math.round(36 + 38 * k)}, ${Math.round(108 + 108 * k)}, ${Math.round(166 + 74 * k)})`;
  }
  const k = (t - 0.74) / 0.26;
  return `rgb(${Math.round(74 + 178 * k)}, ${Math.round(216 + 32 * k)}, ${Math.round(240 - 130 * k)})`;
}

export function regimeColor(tag: string): string {
  switch (tag) {
    case "clear_day":
      return "#38bdf8";
    case "thin_cloud":
      return "#60a5fa";
    case "heavy_overcast":
      return "#94a3b8";
    case "twilight":
      return "#a78bfa";
    case "night_sky":
      return "#34d399";
    case "indoor_walk":
      return "#fbbf24";
    default:
      return "#22d3ee";
  }
}

export function formatRegimeLabel(tag: string): string {
  switch (tag) {
    case "heavy_overcast":
      return "Heavy Overcast";
    case "thin_cloud":
      return "Broken Cloud";
    case "clear_day":
      return "Clear Sky";
    case "twilight":
      return "Twilight";
    case "night_sky":
      return "Night Sky";
    case "indoor_walk":
      return "Urban / VIO";
    default:
      return tag.replace(/_/g, " ");
  }
}

/**
 * Canvas 1: Hemispherical Polar Sky-Dome Radiance & Solar Vector Inspection
 */
export function drawPolarSkyDome(
  canvas: HTMLCanvasElement,
  inspection: Record<string, any> | null,
): void {
  const { ctx, w, h } = prepareHiDpi(canvas, 224);
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.31;
  const cy = h * 0.52;
  const rMax = Math.min(w * 0.24, h * 0.39);
  const dome: number[] = Array.isArray(inspection?.polar_dome)
    ? inspection!.polar_dome
    : [];

  for (let ring = 0; ring < 6; ring++) {
    const rOuter = rMax * ((6 - ring) / 6);
    const rInner = rMax * ((5 - ring) / 6);
    for (let sec = 0; sec < 16; sec++) {
      const val = dome[ring * 16 + sec] ?? -1;
      const a0 = ((sec * 22.5 - 90) * Math.PI) / 180;
      const a1 = (((sec + 1) * 22.5 - 90) * Math.PI) / 180;
      ctx.beginPath();
      ctx.arc(cx, cy, rOuter, a0, a1);
      ctx.arc(cx, cy, rInner, a1, a0, true);
      ctx.closePath();
      ctx.fillStyle = val >= 0 ? plasmaSkyColor(val) : "#131c2e";
      ctx.fill();
    }
  }

  ctx.strokeStyle = "rgba(148, 163, 184, 0.26)";
  ctx.lineWidth = 1;
  for (const f of [1 / 3, 2 / 3, 1]) {
    ctx.beginPath();
    ctx.arc(cx, cy, rMax * f, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(cx - rMax, cy);
  ctx.lineTo(cx + rMax, cy);
  ctx.moveTo(cx, cy - rMax);
  ctx.lineTo(cx, cy + rMax);
  ctx.stroke();

  ctx.fillStyle = "#94a3b8";
  ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("N 0°", cx, cy - rMax - 6);
  ctx.fillText("S 180°", cx, cy + rMax + 13);
  ctx.fillText("E", cx + rMax + 10, cy + 4);
  ctx.fillText("W", cx - rMax - 11, cy + 4);

  if (typeof inspection?.true_sun_az_deg === "number") {
    const el = Math.max(0, Math.min(90, Number(inspection.true_sun_el_deg ?? 45)));
    const rr = rMax * (1 - el / 90);
    const ang = ((inspection.true_sun_az_deg - 90) * Math.PI) / 180;
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(cx + Math.cos(ang) * rr, cy + Math.sin(ang) * rr, 7, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (typeof inspection?.measured_sun_az_deg === "number") {
    const el = Math.max(
      4,
      Math.min(88, Number(inspection.measured_sun_el_deg ?? 42)),
    );
    const rr = rMax * (1 - el / 90);
    const ang = ((inspection.measured_sun_az_deg - 90) * Math.PI) / 180;
    const mx = cx + Math.cos(ang) * rr;
    const my = cy + Math.sin(ang) * rr;
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(mx, my);
    ctx.stroke();
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  const lx = w * 0.59;
  ctx.textAlign = "left";
  const rows: Array<[string, string, string]> = inspection
    ? [
        [
          "RAYLEIGH B/R",
          Number(inspection.rayleigh_b_r ?? 1).toFixed(3),
          "#38bdf8",
        ],
        [
          "DYNAMIC RANGE",
          `${Number(inspection.dynamic_range_db ?? 0).toFixed(1)} dB`,
          "#e2e8f0",
        ],
        [
          "SOLAR AZIMUTH",
          typeof inspection.measured_sun_az_deg === "number"
            ? `${inspection.measured_sun_az_deg.toFixed(1)}°${
                typeof inspection.sun_az_error_deg === "number"
                  ? ` (Δ${inspection.sun_az_error_deg.toFixed(1)}°)`
                  : ""
              }`
            : "—",
          "#facc15",
        ],
        [
          "IMU / GYRO RMS",
          `${Number(inspection.imu_rate_hz ?? 0).toFixed(0)} Hz · ${Number(
            inspection.gyro_rms_rad_s ?? 0,
          ).toFixed(2)} rad/s`,
          "#34d399",
        ],
      ]
    : [["STATUS", "Awaiting capture", "#94a3b8"]];

  let y = 38;
  for (const [label, val, color] of rows) {
    ctx.fillStyle = "#64748b";
    ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(label, lx, y);
    ctx.fillStyle = color;
    ctx.font = "600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(val, lx, y + 16);
    y += 46;
  }
}

/**
 * Canvas 2: 16-Bit Linear RGB Spectral Photon Distribution
 */
export function drawLinearRgbSpectrum(
  canvas: HTMLCanvasElement,
  inspection: Record<string, any> | null,
): void {
  const { ctx, w, h } = prepareHiDpi(canvas, 224);
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, 0, w, h);

  const padL = 28;
  const padR = 16;
  const padT = 26;
  const padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const gy = padT + (ph * g) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + pw, gy);
    ctx.stroke();
  }

  const hist: number[][] = Array.isArray(inspection?.rgb_hist)
    ? inspection!.rgb_hist
    : [[], [], []];
  const channels: Array<[number[], string, string]> = [
    [hist[0] || [], "#fb7185", "rgba(251, 113, 133, 0.14)"],
    [hist[1] || [], "#34d399", "rgba(52, 211, 153, 0.14)"],
    [hist[2] || [], "#38bdf8", "rgba(56, 189, 248, 0.18)"],
  ];

  let hasData = false;
  for (const [arr, stroke, fill] of channels) {
    if (!arr.length) continue;
    hasData = true;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = padL + (i / Math.max(1, arr.length - 1)) * pw;
      const y =
        padT + ph - Math.max(0, Math.min(1, Number(arr[i] || 0))) * (ph - 6);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2.1;
    ctx.stroke();

    ctx.lineTo(padL + pw, padT + ph);
    ctx.lineTo(padL, padT + ph);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
  }

  ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "left";
  ctx.fillText(
    hasData
      ? `Sky coverage ${(Number(inspection?.sky_coverage ?? 0) * 100).toFixed(0)}% · ${
          inspection?.point_sources ?? 0
        } point sources`
      : "No radiometric histogram selected",
    padL,
    17,
  );
  ctx.textAlign = "right";
  ctx.fillStyle = "#38bdf8";
  ctx.fillText(
    inspection ? `${inspection.bit_depth || 16}-bit Linear` : "—",
    w - padR,
    17,
  );

  ctx.fillStyle = "#64748b";
  ctx.textAlign = "left";
  ctx.fillText("Shadow photons", padL, h - 8);
  ctx.textAlign = "right";
  ctx.fillText("Highlight photons (R / G / B)", w - padR, h - 8);
}

/**
 * Canvas 3: Log-Scale PNT Convergence & 1-Sigma EKF Covariance Timeline
 */
export function drawConvergenceTimeline(
  canvas: HTMLCanvasElement,
  dataset: Record<string, any> | null,
): void {
  const { ctx, w, h } = prepareHiDpi(canvas, 224);
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, 0, w, h);

  const padL = 48;
  const padR = 16;
  const padT = 24;
  const padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const mapLogM = (meters: number) => {
    const clamped = Math.max(10, Math.min(200_000, meters));
    const t = (Math.log10(clamped) - 1) / (Math.log10(200_000) - 1);
    return padT + ph - t * ph;
  };

  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  for (const [m, lbl] of [
    [10, "10m"],
    [100, "100m"],
    [1000, "1km"],
    [10000, "10km"],
    [100000, "100km"],
  ] as const) {
    const y = mapLogM(m);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.fillStyle = "#64748b";
    ctx.fillText(lbl, padL - 6, y + 3);
  }

  const series: Array<Record<string, any>> = (dataset?.series || []).filter(
    (s: any) => typeof s.err_m === "number" || typeof s.std_m === "number",
  );

  if (series.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "center";
    ctx.font = "500 12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(
      "Ingest .skypack packets to plot blind PNT error vs 1σ EKF covariance",
      padL + pw / 2,
      padT + ph / 2,
    );
    return;
  }

  // 1-Sigma EKF Uncertainty Band
  ctx.fillStyle = "rgba(99, 102, 241, 0.20)";
  ctx.beginPath();
  series.forEach((pt, i) => {
    const x =
      padL + (series.length === 1 ? pw * 0.5 : (i / (series.length - 1)) * pw);
    const y = mapLogM(Number(pt.std_m || pt.err_m || 1000));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(
    padL + (series.length === 1 ? pw * 0.5 : pw),
    padT + ph,
  );
  ctx.lineTo(padL + (series.length === 1 ? pw * 0.5 : 0), padT + ph);
  ctx.closePath();
  ctx.fill();

  // Blind Horizontal Error Polyline
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  let started = false;
  series.forEach((pt, i) => {
    if (typeof pt.err_m !== "number") return;
    const x =
      padL + (series.length === 1 ? pw * 0.5 : (i / (series.length - 1)) * pw);
    const y = mapLogM(pt.err_m);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();

  series.forEach((pt, i) => {
    const val = typeof pt.err_m === "number" ? pt.err_m : pt.std_m;
    if (typeof val !== "number") return;
    const x =
      padL + (series.length === 1 ? pw * 0.5 : (i / (series.length - 1)) * pw);
    const y = mapLogM(val);
    ctx.fillStyle = regimeColor(String(pt.regime || ""));
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.textAlign = "left";
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#22d3ee";
  ctx.fillText("— Blind Error (m)", padL + 4, 15);
  ctx.fillStyle = "#818cf8";
  ctx.fillText("■ 1σ EKF Bound", padL + 128, 15);
}

/**
 * Canvas 4: Geospatial Blind Fix vs. Ground-Truth Residual Map
 */
export function drawGeospatialResidualMap(
  canvas: HTMLCanvasElement,
  lands: number[][][],
  captures: Array<Record<string, any>>,
  selectedFile: string,
): void {
  const { ctx, w, h } = prepareHiDpi(canvas, 224);
  ctx.fillStyle = "#0b1624";
  ctx.fillRect(0, 0, w, h);

  const pts: Array<{
    file: string;
    fix: [number, number] | null;
    ref: [number, number] | null;
    selected: boolean;
  }> = [];

  let minLat = 90;
  let maxLat = -90;
  let minLon = 180;
  let maxLon = -180;
  let coordCount = 0;

  for (const c of captures) {
    const ev = c.blind_eval || {};
    const insp = c.inspection || {};
    const fix: [number, number] | null =
      typeof ev.lat === "number" && typeof ev.lon === "number"
        ? [ev.lat, ev.lon]
        : null;
    const ref: [number, number] | null =
      typeof insp.ref_lat === "number" && typeof insp.ref_lon === "number"
        ? [insp.ref_lat, insp.ref_lon]
        : null;
    if (fix || ref) {
      pts.push({
        file: String(c.file),
        fix,
        ref,
        selected: String(c.file) === selectedFile,
      });
    }
    for (const p of [fix, ref]) {
      if (!p) continue;
      coordCount++;
      if (p[0] < minLat) minLat = p[0];
      if (p[0] > maxLat) maxLat = p[0];
      if (p[1] < minLon) minLon = p[1];
      if (p[1] > maxLon) maxLon = p[1];
    }
  }

  let cLat = 22;
  let cLon = 0;
  let zoom = 1.05;

  if (coordCount > 0) {
    cLat = 0.5 * (minLat + maxLat);
    cLon = 0.5 * (minLon + maxLon);
    const span = Math.max(0.04, maxLat - minLat, maxLon - minLon);
    zoom = Math.max(1.1, Math.min(13.5, Math.log2(180 / span)));
  }

  const clamp = (v: number, lo: number, hi: number) =>
    Math.max(lo, Math.min(hi, v));
  const merc = (lat: number) =>
    (Math.asinh(Math.tan((clamp(lat, -84, 84) * Math.PI) / 180)) * 180) /
    Math.PI;
  const sc = Math.max(w / 360, h / 220) * 2 ** (zoom - 1);
  const project = ([lat, lon]: [number, number]): [number, number] => [
    w * 0.5 + (lon - cLon) * sc,
    h * 0.52 + (merc(cLat) - merc(lat)) * sc,
  ];

  // World coastline context
  ctx.fillStyle = "#162436";
  ctx.strokeStyle = "#263c57";
  ctx.lineWidth = 0.8;
  for (const poly of lands) {
    ctx.beginPath();
    poly.forEach(([lon, lat], i) => {
      const [px, py] = project([lat, lon]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Residual vectors & markers
  for (const m of pts) {
    const fPt = m.fix ? project(m.fix) : null;
    const rPt = m.ref ? project(m.ref) : null;
    if (fPt && rPt) {
      ctx.strokeStyle = m.selected ? "#f43f5e" : "rgba(56, 189, 248, 0.5)";
      ctx.lineWidth = m.selected ? 2.2 : 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(rPt[0], rPt[1]);
      ctx.lineTo(fPt[0], fPt[1]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (rPt) {
      ctx.fillStyle = "#34d399";
      ctx.beginPath();
      ctx.arc(rPt[0], rPt[1], m.selected ? 5.5 : 4, 0, Math.PI * 2);
      ctx.fill();
    }
    if (fPt) {
      ctx.fillStyle = m.selected ? "#facc15" : "#38bdf8";
      ctx.strokeStyle = "#0b1624";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(fPt[0], fPt[1], m.selected ? 6.5 : 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillStyle = "#38bdf8";
  ctx.fillText("● Blind Fix", 12, 16);
  ctx.fillStyle = "#34d399";
  ctx.fillText("● EVALTRTH Reference", 92, 16);
}
