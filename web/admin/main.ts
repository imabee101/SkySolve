import {
  fetchSessionUser,
  installDialogLightDismissFallback,
  SessionUser,
  signInWithCredentials,
  signOutSession,
} from "../shared/auth";
import {
  activateAdminModel,
  AdminAuthError,
  deleteAdminCapture,
  deleteAdminLayer,
  downloadAdminModel,
  fetchAdminOverview,
  fetchAdminUsers,
  rotateAdminJwks,
  setAdminUserStatus,
  subscribeAdminEvents,
  triggerAdminRetrain,
  uploadAdminCapture,
  uploadAdminLayer,
  upsertAdminUser,
} from "./api";
import {
  drawConvergenceTimeline,
  drawGeospatialResidualMap,
  drawLinearRgbSpectrum,
  drawPolarSkyDome,
  formatRegimeLabel,
} from "./charts";

const byId = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;

const lands: number[][][] = JSON.parse(byId("land").textContent || "[]");

const SECTION_TITLES: Record<string, string> = {
  analytics: "Analytics Observatory",
  captures: "Captures & Radiometry",
  models: "Models & CUDA Training",
  layers: "Map Coverage",
  identity: "Identity & Security",
};

const SECTION_PATHS: Record<string, string> = {
  analytics: "/admin",
  captures: "/admin/captures",
  models: "/admin/models",
  layers: "/admin/layers",
  identity: "/admin/identity",
};

let activeSection = "analytics";
let overviewData: Record<string, any> | null = null;
let selectedCaptureFile = "";
let unsubscribeEvents: (() => void) | null = null;
let confirmAction: (() => Promise<void>) | null = null;
let toastTimer = 0;

function showToast(msg: string): void {
  const el = byId("globalToast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    el.hidden = true;
  }, 4200);
}

function formatDistance(meters: number | null | undefined): string {
  if (typeof meters !== "number" || !Number.isFinite(meters)) return "—";
  if (meters >= 1000) return `${(meters / 1000).toFixed(2)} km`;
  return `${Math.round(meters)} m`;
}

function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes)) return "0 B";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function askConfirmation(
  title: string,
  body: string,
  onConfirm: () => Promise<void>,
): void {
  const dlg = byId<HTMLDialogElement>("confirmDialog");
  byId("confirmTitle").textContent = title;
  byId("confirmBody").textContent = body;
  confirmAction = onConfirm;
  if (!dlg.open) dlg.showModal();
}

function showGate(mode: "signin" | "forbidden" | "shell", user?: SessionUser): void {
  byId("adminSignInGate").hidden = mode !== "signin";
  byId("adminForbiddenGate").hidden = mode !== "forbidden";
  byId("adminShell").hidden = mode !== "shell";

  if (mode === "shell" && user) {
    byId("adminActorLabel").textContent = `${user.username} (${user.role})`;
  } else if (unsubscribeEvents) {
    unsubscribeEvents();
    unsubscribeEvents = null;
  }
}

function switchSection(sec: string, pushHistory = true): void {
  const target = sec in SECTION_TITLES ? sec : "analytics";
  activeSection = target;
  byId("sectionTitle").textContent = SECTION_TITLES[target];

  for (const btn of document.querySelectorAll<HTMLButtonElement>(".nav-item")) {
    btn.classList.toggle("active", btn.dataset.sec === target);
  }
  for (const panel of document.querySelectorAll<HTMLElement>(".sec-panel")) {
    panel.hidden = panel.id !== `sec-${target}`;
  }

  if (pushHistory) {
    const urlPath = SECTION_PATHS[target] || "/admin";
    if (location.pathname !== urlPath) {
      history.pushState(null, "", urlPath);
    }
  }

  if (overviewData) {
    if (target === "analytics") renderAnalyticsSection(overviewData);
    if (target === "identity") loadAndRenderUsers();
  }
}

function renderEmptyRow(tbody: HTMLElement, colSpan: number, text: string): void {
  tbody.replaceChildren();
  const tr = document.createElement("tr");
  const td = document.createElement("td");
  td.colSpan = colSpan;
  td.style.color = "#94a3b8";
  td.textContent = text;
  tr.appendChild(td);
  tbody.appendChild(tr);
}

function getSelectedCapture(captures: Array<Record<string, any>>): Record<string, any> | null {
  if (!captures.length) return null;
  if (!selectedCaptureFile || !captures.some((c) => String(c.file) === selectedCaptureFile)) {
    selectedCaptureFile = String(captures[0].file);
  }
  return captures.find((c) => String(c.file) === selectedCaptureFile) || captures[0];
}

function renderAnalyticsSection(data: Record<string, any>): void {
  const ds = data.dataset || {};
  const captures: Array<Record<string, any>> = data.captures || [];
  const selected = getSelectedCapture(captures);

  byId("kpiTotal").textContent = String(ds.total_captures ?? 0);
  byId("kpiFixRate").textContent =
    typeof ds.global_fix_rate === "number"
      ? `${Math.round(ds.global_fix_rate * 100)}%`
      : "—";
  byId("kpiCep50").textContent = formatDistance(ds.cep50_m);
  byId("kpiCep90").textContent = formatDistance(ds.cep90_m);
  byId("kpiUtcErr").textContent =
    typeof ds.utc_median_err_s === "number"
      ? `±${ds.utc_median_err_s.toFixed(1)} s`
      : "—";
  byId("kpiBytes").textContent = formatBytes(data.storage_bytes);

  const insp = selected?.inspection || null;
  byId("chart1Meta").textContent = selected ? String(selected.file) : "No packet";
  drawPolarSkyDome(byId<HTMLCanvasElement>("domeCanvas"), insp);
  drawLinearRgbSpectrum(byId<HTMLCanvasElement>("rgbCanvas"), insp);
  drawConvergenceTimeline(byId<HTMLCanvasElement>("convCanvas"), ds);
  drawGeospatialResidualMap(
    byId<HTMLCanvasElement>("geoCanvas"),
    lands,
    captures,
    selectedCaptureFile,
  );

  const regBody = byId("regimeTableBody");
  const regimes: Array<Record<string, any>> = ds.regimes || [];
  if (regimes.length === 0) {
    renderEmptyRow(regBody, 5, "No operating regime telemetry ingested yet.");
    return;
  }
  regBody.replaceChildren();
  for (const r of regimes) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = formatRegimeLabel(String(r.regime));

    const tdCount = document.createElement("td");
    tdCount.textContent = String(r.count ?? 0);

    const tdFix = document.createElement("td");
    tdFix.textContent = `${Math.round(Number(r.fix_rate || 0) * 100)}%`;

    const td50 = document.createElement("td");
    td50.textContent = formatDistance(r.cep50_m);

    const td90 = document.createElement("td");
    td90.textContent = formatDistance(r.cep90_m);

    tr.append(th, tdCount, tdFix, td50, td90);
    regBody.appendChild(tr);
  }
}

function renderCapturesSection(data: Record<string, any>): void {
  const allCaptures: Array<Record<string, any>> = data.captures || [];
  const q = byId<HTMLInputElement>("captureSearch").value.trim().toLowerCase();
  const regFilter = byId<HTMLSelectElement>("captureRegimeFilter").value;

  const filtered = allCaptures.filter((c) => {
    const reg = String(c.inspection?.auto_regime || c.weather || "");
    if (regFilter !== "all" && reg !== regFilter) return false;
    if (!q) return true;
    return (
      String(c.file || "").toLowerCase().includes(q) ||
      String(c.device || "").toLowerCase().includes(q) ||
      String(c.uploaded_by || "").toLowerCase().includes(q)
    );
  });

  byId("capturesCountMeta").textContent = `${filtered.length} / ${allCaptures.length} records`;

  const tbody = byId("capturesTableBody");
  if (filtered.length === 0) {
    renderEmptyRow(tbody, 6, "No matching captures.");
    renderCaptureInspector(null);
    return;
  }

  const selected = getSelectedCapture(filtered);
  tbody.replaceChildren();

  for (const c of filtered) {
    const fileId = String(c.file);
    const ev = c.blind_eval || {};
    const insp = c.inspection || {};

    const tr = document.createElement("tr");
    if (fileId === selectedCaptureFile) tr.classList.add("selected");

    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = fileId;

    const tdReg = document.createElement("td");
    tdReg.textContent = formatRegimeLabel(String(insp.auto_regime || c.weather || "unknown"));

    const tdSens = document.createElement("td");
    tdSens.textContent = `${c.frames || 1}f · ${c.imu_samples || 0} IMU · ${formatBytes(c.bytes)}`;

    const tdFix = document.createElement("td");
    tdFix.textContent =
      typeof ev.lat === "number" && typeof ev.lon === "number"
        ? `${ev.lat.toFixed(4)}°, ${ev.lon.toFixed(4)}°`
        : "Local / VIO";

    const tdRes = document.createElement("td");
    const badge = document.createElement("span");
    if (typeof ev.eval_error_m === "number") {
      badge.className = "badge ok";
      badge.textContent = `Δ ${formatDistance(ev.eval_error_m)}`;
    } else if (ev.has_global_fix) {
      badge.className = "badge warn";
      badge.textContent = `±${formatDistance(ev.horiz_std_m)}`;
    } else {
      badge.className = "badge muted";
      badge.textContent = c.kind === "dng" ? "RAW DNG" : "No Ref";
    }
    tdRes.appendChild(badge);

    const tdAct = document.createElement("td");
    const inspectBtn = document.createElement("button");
    inspectBtn.type = "button";
    inspectBtn.className = "btn-outline sm";
    inspectBtn.textContent = "Inspect";
    inspectBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      selectedCaptureFile = fileId;
      renderCapturesSection(data);
      renderAnalyticsSection(data);
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn-danger sm";
    delBtn.style.marginLeft = "6px";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      askConfirmation(
        "Delete capture packet?",
        `Permanently delete '${fileId}' and its evaluation metadata from disk?`,
        async () => {
          await deleteAdminCapture(fileId);
          if (selectedCaptureFile === fileId) selectedCaptureFile = "";
          showToast(`Deleted ${fileId}`);
          await refreshAll();
        },
      );
    });

    tdAct.append(inspectBtn, delBtn);
    tr.append(th, tdReg, tdSens, tdFix, tdRes, tdAct);
    tr.addEventListener("click", () => {
      selectedCaptureFile = fileId;
      renderCapturesSection(data);
      renderAnalyticsSection(data);
    });
    tbody.appendChild(tr);
  }

  renderCaptureInspector(selected);
}

function renderCaptureInspector(c: Record<string, any> | null): void {
  const dl = byId("inspMetrics");
  dl.replaceChildren();
  if (!c) {
    byId("inspTitle").textContent = "Packet Inspector";
    byId("inspSub").textContent = "No packet selected";
    byId("inspNmea").textContent = "No NMEA-0183 sentences available.";
    return;
  }

  const insp = c.inspection || {};
  const ev = c.blind_eval || {};
  byId("inspTitle").textContent = String(c.file);
  byId("inspSub").textContent = `${c.device || "Sensor client"} · uploaded by ${
    c.uploaded_by || "operator"
  }`;

  const pairs: Array<[string, string]> = [
    ["Resolution", insp.width ? `${insp.width}×${insp.height} (${insp.bit_depth}b)` : "—"],
    ["Focal Length", insp.focal_px ? `${insp.focal_px} px` : "—"],
    ["Rayleigh B/R", typeof insp.rayleigh_b_r === "number" ? insp.rayleigh_b_r.toFixed(3) : "—"],
    ["Dynamic Range", typeof insp.dynamic_range_db === "number" ? `${insp.dynamic_range_db} dB` : "—"],
    ["IMU Rate", typeof insp.imu_rate_hz === "number" ? `${insp.imu_rate_hz} Hz` : "—"],
    ["Barometer", typeof insp.pressure_hpa === "number" ? `${insp.pressure_hpa.toFixed(1)} hPa` : "—"],
    ["Blind Residual", formatDistance(ev.eval_error_m)],
    [
      "UTC Residual",
      typeof insp.utc_error_s === "number" ? `±${insp.utc_error_s.toFixed(2)} s` : "—",
    ],
  ];

  for (const [k, v] of pairs) {
    const wrap = document.createElement("div");
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    wrap.append(dt, dd);
    dl.appendChild(wrap);
  }

  const nmea = ev.nmea || insp.pnt?.nmea;
  byId("inspNmea").textContent = nmea
    ? [nmea.gga, nmea.rmc, nmea.zda, nmea.gst].filter(Boolean).join("\n")
    : "No NMEA-0183 fix emitted on this capture.";
}

function renderModelsSection(data: Record<string, any>): void {
  const gpu = data.gpu || {};
  byId("gpuQuickPill").textContent = gpu.available
    ? `GPU: ${gpu.name} (${gpu.utilization_pct ?? 0}%)`
    : "GPU: CPU Mode";
  byId("gpuPstateBadge").textContent = gpu.available ? gpu.pstate || "Active" : "Offline";
  byId("gpuModelTitle").textContent = gpu.available
    ? `${gpu.name} · Driver ${gpu.driver_version}`
    : "No CUDA GPU detected (CPU fallback)";
  byId("gpuMetricsLine").textContent = gpu.available
    ? `${gpu.utilization_pct ?? 0}% compute · ${gpu.memory_used_mib ?? 0} / ${
        gpu.memory_total_mib ?? 0
      } MiB VRAM · ${gpu.temp_c ?? "—"}°C · ${gpu.power_w ?? "—"} W`
    : "CUDA Driver API unavailable on host.";

  const vramPct =
    gpu.available && gpu.memory_total_mib
      ? Math.min(100, Math.round((gpu.memory_used_mib / gpu.memory_total_mib) * 100))
      : 0;
  byId("gpuVramBar").style.width = `${vramPct}%`;

  const active = data.active_model;
  const activeSha = String(active?.sha256 || "");
  if (active) {
    const m = active.inspection?.metrics;
    byId("activeModelSha").textContent = `${activeSha.slice(0, 24)}… (${formatBytes(active.bytes)})`;
    byId("activeModelMetrics").textContent = m
      ? `SkyDomeNet P95: ${Number(m.skydome_hybrid_p95_deg).toFixed(1)}° (static ${Number(
          m.skydome_static_p95_deg,
        ).toFixed(1)}°) · StarPatchNet F1: ${Number(m.starpatch_f1).toFixed(
          3,
        )} · ImuMotionNet RMSE: ${Number(m.imu_vel_rmse_mps).toFixed(2)} m/s`
      : "Physics-gated quantized perception weights active.";
  } else {
    byId("activeModelSha").textContent = "Embedded baseline weights";
    byId("activeModelMetrics").textContent = "—";
  }

  const retrainBtn = byId<HTMLButtonElement>("triggerRetrainBtn");
  retrainBtn.disabled = Boolean(data.training_active);
  retrainBtn.textContent = data.training_active
    ? "CUDA Fine-Tuning Running…"
    : "Run CUDA Fine-Tuning on Captures";

  const jobs: Array<Record<string, any>> = data.jobs || [];
  const latest = jobs[0];
  byId("latestJobStatus").textContent = latest
    ? `${latest.job_id} · ${String(latest.status).toUpperCase()}`
    : "Idle";
  byId("trainingJobLog").textContent = latest
    ? `[${String(latest.status).toUpperCase()}] ${latest.job_id} · Triggered by ${
        latest.triggered_by
      } at ${latest.started_at}\n\n${latest.summary || ""}`
    : "No GPU training jobs executed yet.";

  const modelsBody = byId("modelsTableBody");
  const models: Array<Record<string, any>> = data.models || [];
  if (models.length === 0) {
    renderEmptyRow(modelsBody, 5, "No model artifacts found.");
    return;
  }
  modelsBody.replaceChildren();
  for (const m of models) {
    const sha = String(m.sha256);
    const isCurrent = sha === activeSha;
    const tr = document.createElement("tr");

    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = `${sha.slice(0, 20)}…`;

    const tdBytes = document.createElement("td");
    tdBytes.textContent = formatBytes(m.bytes);

    const tdUp = document.createElement("td");
    tdUp.textContent = m.updated_at ? new Date(m.updated_at).toLocaleString() : "—";

    const tdSt = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = isCurrent ? "badge ok" : "badge muted";
    badge.textContent = isCurrent ? "Active (Served to Clients)" : "Archived";
    tdSt.appendChild(badge);

    const tdAct = document.createElement("td");
    if (!isCurrent) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-outline sm";
      btn.textContent = "Activate";
      btn.addEventListener("click", async () => {
        try {
          await activateAdminModel(sha);
          showToast(`Activated model ${sha.slice(0, 12)}…`);
          await refreshAll();
        } catch (e: any) {
          showToast(e?.message ?? String(e));
        }
      });
      tdAct.appendChild(btn);
    } else {
      tdAct.textContent = "—";
    }

    tr.append(th, tdBytes, tdUp, tdSt, tdAct);
    modelsBody.appendChild(tr);
  }
}

function renderLayersSection(data: Record<string, any>): void {
  const tileInfo = data.tiles || {};
  const s3 = tileInfo.s3 || {};
  const manifest = tileInfo.manifest || {};
  const cache = tileInfo.cache || {};
  const gaz = tileInfo.gazetteer || {};

  byId("tileS3Status").textContent = s3.configured
    ? s3.healthy
      ? `Online (${s3.latency_ms ?? 0} ms)`
      : "Degraded"
    : "Local Cache";

  const sync = manifest.planet_sync;
  if (manifest.planet_vector_key) {
    byId("tilePlanetStatus").textContent = "Planet v4 (z0–z15)";
  } else if (sync?.status === "syncing" && sync?.total_bytes) {
    const pct = Math.round(((sync.uploaded_bytes || 0) / sync.total_bytes) * 100);
    byId("tilePlanetStatus").textContent = `Base z7 + Sync ${pct}%`;
  } else if (manifest.base_vector_key) {
    byId("tilePlanetStatus").textContent = "Base z7 + Read-Through";
  } else {
    byId("tilePlanetStatus").textContent = tileInfo.upstream_readthrough
      ? "Read-Through Active"
      : "Offline Earth";
  }

  byId("tileTerrainStatus").textContent = manifest.base_terrain_key
    ? "Mapterhorn 512px"
    : tileInfo.upstream_readthrough
      ? "Mapterhorn Live"
      : "Flat Fallback";

  const totalCacheBytes = Number(cache.l1_bytes || 0) + Number(cache.l2_bytes || 0);
  byId("tileCacheBytes").textContent = formatBytes(totalCacheBytes);

  const hits =
    Number(cache.hits_l1 || 0) +
    Number(cache.hits_l2 || 0) +
    Number(cache.hits_s3_pmtiles || 0) +
    Number(cache.hits_s3_cache || 0);
  const totalReqs = hits + Number(cache.fills_upstream || 0);
  byId("tileCacheHitRate").textContent =
    totalReqs > 0 ? `${Math.round((hits / totalReqs) * 100)}% (${totalReqs})` : "Ready";

  byId("tileGazetteerCount").textContent =
    typeof gaz.indexed_places === "number"
      ? `${gaz.indexed_places.toLocaleString()} places`
      : "—";

  const pmtilesRegions: Array<Record<string, any>> = Array.isArray(manifest.regions)
    ? manifest.regions.map((r: any) => ({
        id: r.id,
        kind: "pmtiles",
        name: r.name,
        bytes: r.bytes,
        min_zoom: r.min_zoom,
        max_zoom: r.max_zoom,
        // RegionalPackMeta bbox is [minLon, minLat, maxLon, maxLat]; normalize display to [minLat, minLon, maxLat, maxLon]
        bbox: Array.isArray(r.bbox) ? [r.bbox[1], r.bbox[0], r.bbox[3], r.bbox[2]] : null,
        uploaded_at: r.uploaded_at,
        uploaded_by: r.uploaded_by,
      }))
    : [];

  const layers: Array<Record<string, any>> = [
    ...pmtilesRegions,
    ...(data.layers || []),
  ];
  const tbody = byId("layersTableBody");
  if (layers.length === 0) {
    renderEmptyRow(
      tbody,
      6,
      "No regional PMTiles archives, street extracts, or 3D scene atlases published yet.",
    );
    return;
  }
  tbody.replaceChildren();
  for (const l of layers) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = String(l.name);

    const tdKind = document.createElement("td");
    const badge = document.createElement("span");
    badge.className =
      l.kind === "pmtiles" ? "badge ok" : l.kind === "osm" ? "badge ok" : "badge warn";
    badge.textContent =
      l.kind === "pmtiles"
        ? "PMTiles v4 (S3)"
        : l.kind === "osm"
          ? "Vector Streets (.osm)"
          : "3D Scene (.atlas)";
    tdKind.appendChild(badge);

    const tdCount = document.createElement("td");
    tdCount.textContent =
      l.kind === "pmtiles"
        ? `z${l.min_zoom ?? 0}–z${l.max_zoom ?? 15} (${formatBytes(l.bytes)})`
        : l.kind === "osm"
          ? `${l.feature_count} ways (${formatBytes(l.bytes)})`
          : `${l.feature_count} views (${formatBytes(l.bytes)})`;

    const tdBbox = document.createElement("td");
    tdBbox.textContent = Array.isArray(l.bbox)
      ? `${Number(l.bbox[0]).toFixed(3)}°, ${Number(l.bbox[1]).toFixed(3)}° → ${Number(
          l.bbox[2],
        ).toFixed(3)}°, ${Number(l.bbox[3]).toFixed(3)}°`
      : "Local ENU";

    const tdUp = document.createElement("td");
    tdUp.textContent = l.uploaded_at
      ? `${new Date(l.uploaded_at).toLocaleDateString()} · ${l.uploaded_by}`
      : "—";

    const tdAct = document.createElement("td");
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn-danger sm";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", () => {
      askConfirmation(
        "Remove published coverage layer?",
        `Unpublish '${l.name}' from automatic consumer distribution?`,
        async () => {
          await deleteAdminLayer(String(l.id));
          showToast(`Removed coverage layer '${l.name}'.`);
          await refreshAll();
        },
      );
    });
    tdAct.appendChild(delBtn);

    tr.append(th, tdKind, tdCount, tdBbox, tdUp, tdAct);
    tbody.appendChild(tr);
  }
}

async function loadAndRenderUsers(): Promise<void> {
  try {
    const adm = await fetchAdminUsers();
    byId("activeKidInfo").textContent = `Active RS256 JWKS kid: ${adm.active_kid} (${
      adm.jwks_count ?? 1
    } key(s) in ring)`;
    const tbody = byId("usersTableBody");
    const users: Array<Record<string, any>> = adm.users || [];
    if (users.length === 0) {
      renderEmptyRow(tbody, 5, "No accounts provisioned.");
      return;
    }
    tbody.replaceChildren();
    for (const u of users) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = String(u.username);

      const tdRole = document.createElement("td");
      const rb = document.createElement("span");
      rb.className = u.role === "admin" ? "badge warn" : "badge muted";
      rb.textContent = u.role === "admin" ? "Administrator" : "Contributor";
      tdRole.appendChild(rb);

      const tdStat = document.createElement("td");
      const sb = document.createElement("span");
      sb.className = u.disabled ? "badge muted" : "badge ok";
      sb.textContent = u.disabled ? "Disabled" : "Active";
      tdStat.appendChild(sb);

      const tdCreated = document.createElement("td");
      tdCreated.textContent = u.createdAt
        ? new Date(Number(u.createdAt) * 1000).toLocaleDateString()
        : "—";

      const tdAct = document.createElement("td");
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "btn-outline sm";
      toggleBtn.textContent = u.disabled ? "Enable" : "Disable";
      toggleBtn.addEventListener("click", async () => {
        try {
          await setAdminUserStatus(String(u.username), !u.disabled);
          showToast(
            `${u.disabled ? "Enabled" : "Disabled"} account '${u.username}'.`,
          );
          await loadAndRenderUsers();
        } catch (e: any) {
          showToast(e?.message ?? String(e));
        }
      });
      tdAct.appendChild(toggleBtn);

      tr.append(th, tdRole, tdStat, tdCreated, tdAct);
      tbody.appendChild(tr);
    }
  } catch (e: any) {
    if (e instanceof AdminAuthError) {
      handleAuthFailure(e);
    }
  }
}

function handleAuthFailure(e: AdminAuthError): void {
  if (e.status === 403) {
    byId("forbiddenMsg").textContent = e.message;
    showGate("forbidden");
  } else {
    showGate("signin");
  }
}

async function refreshAll(): Promise<void> {
  try {
    const data = await fetchAdminOverview();
    overviewData = data;
    renderAnalyticsSection(data);
    renderCapturesSection(data);
    renderModelsSection(data);
    renderLayersSection(data);
    if (activeSection === "identity") {
      await loadAndRenderUsers();
    }
  } catch (e: any) {
    if (e instanceof AdminAuthError) {
      handleAuthFailure(e);
    } else {
      showToast(e?.message ?? String(e));
    }
  }
}

async function enterAuthenticatedConsole(user: SessionUser): Promise<void> {
  if (user.role !== "admin") {
    showGate("forbidden");
    return;
  }
  showGate("shell", user);
  await refreshAll();
  await loadAndRenderUsers();

  if (unsubscribeEvents) unsubscribeEvents();
  unsubscribeEvents = subscribeAdminEvents(
    () => refreshAll(),
    (live) => {
      const b = byId("sseStatusBadge");
      b.textContent = live ? "Live Stream" : "Reconnecting…";
      b.classList.toggle("live", live);
    },
  );
}

function routePathToSection(): void {
  const p = location.pathname.replace(/\/+$/, "") || "/admin";
  for (const [sec, route] of Object.entries(SECTION_PATHS)) {
    if (p === route) {
      switchSection(sec, false);
      return;
    }
  }
  switchSection("analytics", false);
}

async function initAdminConsole(): Promise<void> {
  installDialogLightDismissFallback();

  // Sign-In Form
  const loginForm = byId<HTMLFormElement>("adminLoginForm");
  const userIn = byId<HTMLInputElement>("adminUsername");
  const pwIn = byId<HTMLInputElement>("adminPassword");
  const togglePw = byId<HTMLButtonElement>("adminTogglePw");
  const loginBtn = byId<HTMLButtonElement>("adminLoginBtn");
  const gateErr = byId("gateError");

  togglePw.addEventListener("click", () => {
    const show = pwIn.type === "password";
    pwIn.type = show ? "text" : "password";
    togglePw.setAttribute("aria-pressed", String(show));
    togglePw.textContent = show ? "Hide" : "Show";
  });

  loginForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    gateErr.hidden = true;
    loginBtn.disabled = true;
    loginBtn.textContent = "Signing in…";
    try {
      const user = await signInWithCredentials(userIn.value, pwIn.value);
      pwIn.value = "";
      await enterAuthenticatedConsole(user);
    } catch (e: any) {
      gateErr.textContent = e?.message ?? String(e);
      gateErr.hidden = false;
      pwIn.select();
    } finally {
      loginBtn.disabled = false;
      loginBtn.textContent = "Sign In";
    }
  });

  byId("forbiddenSwitchBtn").addEventListener("click", async () => {
    await signOutSession();
    showGate("signin");
  });

  byId("adminSignOutBtn").addEventListener("click", async () => {
    await signOutSession();
    overviewData = null;
    showGate("signin");
  });

  byId("refreshBtn").addEventListener("click", () => refreshAll());

  // Sidebar Section Navigation
  for (const btn of document.querySelectorAll<HTMLButtonElement>(".nav-item")) {
    btn.addEventListener("click", () => switchSection(btn.dataset.sec || "analytics", true));
  }
  window.addEventListener("popstate", routePathToSection);

  // Confirmation Dialog
  const confirmDlg = byId<HTMLDialogElement>("confirmDialog");
  byId("confirmCancelBtn").addEventListener("click", () => confirmDlg.close());
  byId("confirmAcceptBtn").addEventListener("click", async () => {
    const act = confirmAction;
    confirmAction = null;
    confirmDlg.close();
    if (act) {
      try {
        await act();
      } catch (e: any) {
        showToast(e?.message ?? String(e));
      }
    }
  });

  // Captures Filtering, Upload & NMEA Copy
  byId("captureSearch").addEventListener("input", () => {
    if (overviewData) renderCapturesSection(overviewData);
  });
  byId("captureRegimeFilter").addEventListener("change", () => {
    if (overviewData) renderCapturesSection(overviewData);
  });

  const capInput = byId<HTMLInputElement>("adminCaptureFileInput");
  byId("adminUploadCaptureBtn").addEventListener("click", () => {
    capInput.value = "";
    capInput.click();
  });
  capInput.addEventListener("change", async () => {
    const f = capInput.files?.[0];
    if (!f) return;
    showToast(`Ingesting ${f.name}…`);
    try {
      const bytes = new Uint8Array(await f.arrayBuffer());
      const out = await uploadAdminCapture(
        bytes,
        f.name.toLowerCase().endsWith(".dng"),
      );
      selectedCaptureFile = String(out.saved_file || "");
      showToast(`Ingested ${out.saved_file}`);
      await refreshAll();
    } catch (e: any) {
      showToast(`Ingestion failed: ${e?.message ?? String(e)}`);
    }
  });

  byId("copyAdminNmeaBtn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(byId("inspNmea").textContent || "");
      showToast("Copied NMEA-0183 sentences to clipboard.");
    } catch {}
  });

  // Models & CUDA Training
  byId("triggerRetrainBtn").addEventListener("click", async () => {
    try {
      const job = await triggerAdminRetrain();
      showToast(`Started CUDA training job ${job.job_id}`);
      await refreshAll();
    } catch (e: any) {
      showToast(e?.message ?? String(e));
    }
  });
  byId("downloadActiveModelBtn").addEventListener("click", () => {
    downloadAdminModel().catch((e) => showToast(e?.message ?? String(e)));
  });

  // Map Coverage (.pmtiles, .osm & .atlas)
  const pmtilesInput = byId<HTMLInputElement>("pmtilesFileInput");
  byId("uploadPmtilesBtn").addEventListener("click", () => {
    pmtilesInput.value = "";
    pmtilesInput.click();
  });
  pmtilesInput.addEventListener("change", async () => {
    const f = pmtilesInput.files?.[0];
    if (!f) return;
    const label =
      byId<HTMLInputElement>("pmtilesLayerName").value.trim() ||
      f.name.replace(/\.pmtiles$/i, "");
    showToast(`Uploading PMTiles archive ${f.name} to S3 tile cascade…`);
    try {
      const bytes = new Uint8Array(await f.arrayBuffer());
      const out = await uploadAdminLayer("pmtiles", label, bytes);
      byId<HTMLInputElement>("pmtilesLayerName").value = "";
      showToast(
        `Published PMTiles pack '${out.pack.name}' (z${out.pack.min_zoom}–z${out.pack.max_zoom}).`,
      );
      await refreshAll();
    } catch (e: any) {
      showToast(e?.message ?? String(e));
    }
  });

  const osmInput = byId<HTMLInputElement>("osmFileInput");
  byId("uploadOsmBtn").addEventListener("click", () => {
    osmInput.value = "";
    osmInput.click();
  });
  osmInput.addEventListener("change", async () => {
    const f = osmInput.files?.[0];
    if (!f) return;
    const label =
      byId<HTMLInputElement>("osmLayerName").value.trim() ||
      f.name.replace(/\.(osm|xml)$/i, "");
    showToast(`Indexing OpenStreetMap geometry from ${f.name}…`);
    try {
      const bytes = new Uint8Array(await f.arrayBuffer());
      const out = await uploadAdminLayer("osm", label, bytes);
      byId<HTMLInputElement>("osmLayerName").value = "";
      showToast(
        `Published '${out.layer.name}' (${out.layer.feature_count} street/building ways).`,
      );
      await refreshAll();
    } catch (e: any) {
      showToast(e?.message ?? String(e));
    }
  });

  const atlasInput = byId<HTMLInputElement>("atlasFileInput");
  byId("uploadAtlasBtn").addEventListener("click", () => {
    atlasInput.value = "";
    atlasInput.click();
  });
  atlasInput.addEventListener("change", async () => {
    const f = atlasInput.files?.[0];
    if (!f) return;
    const label =
      byId<HTMLInputElement>("atlasLayerName").value.trim() ||
      f.name.replace(/\.(atlas|json)$/i, "");
    showToast(`Validating 3D scene atlas ${f.name}…`);
    try {
      const bytes = new Uint8Array(await f.arrayBuffer());
      const out = await uploadAdminLayer("atlas", label, bytes);
      byId<HTMLInputElement>("atlasLayerName").value = "";
      showToast(`Published 3D atlas '${out.layer.name}' (${out.layer.feature_count} views).`);
      await refreshAll();
    } catch (e: any) {
      showToast(e?.message ?? String(e));
    }
  });

  // Identity & Signing Keys
  byId<HTMLFormElement>("upsertUserForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const u = byId<HTMLInputElement>("newAccountUser").value.trim();
    const p = byId<HTMLInputElement>("newAccountPass").value;
    const r = byId<HTMLSelectElement>("newAccountRole").value as
      | "admin"
      | "contributor";
    try {
      await upsertAdminUser(u, p, r);
      byId<HTMLInputElement>("newAccountUser").value = "";
      byId<HTMLInputElement>("newAccountPass").value = "";
      showToast(`Saved account '${u}' (${r}).`);
      await loadAndRenderUsers();
    } catch (e: any) {
      showToast(e?.message ?? String(e));
    }
  });

  byId("rotateJwksBtn").addEventListener("click", async () => {
    try {
      const kid = await rotateAdminJwks();
      showToast(`Rotated RS256 signing key. Active kid: ${kid}`);
      await loadAndRenderUsers();
    } catch (e: any) {
      showToast(e?.message ?? String(e));
    }
  });

  window.addEventListener("resize", () => {
    if (overviewData && activeSection === "analytics") {
      renderAnalyticsSection(overviewData);
    }
  });

  routePathToSection();

  const user = await fetchSessionUser();
  if (!user) {
    showGate("signin");
  } else {
    await enterAuthenticatedConsole(user);
  }
}

initAdminConsole();
