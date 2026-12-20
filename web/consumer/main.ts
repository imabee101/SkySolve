import {
  fetchSessionUser,
  installDialogLightDismissFallback,
  SessionUser,
  signInWithCredentials,
  signOutSession,
} from "../shared/auth";
import { engine } from "../shared/engine";
import { decodeBase64Bytes } from "../shared/http";
import {
  fetchReversePlaceContext,
  flyTo,
  onMapMoved,
  type PlaceSuggestion,
  queryPlaceSuggestions,
  searchAndJump,
  setFix,
} from "./map";
import {
  enqueueOrSyncTelemetry,
  flushQueuedTelemetry,
  startSilentAssetSync,
  syncCoverageForCenter,
} from "./silent-sync";

const el = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;
const say = (id: string, text: string) => {
  const node = document.getElementById(id);
  if (node) node.textContent = text;
};

const native = (window as any).webkit?.messageHandlers?.optics;
const sendNative = async (action: string, params: object = {}) => {
  const x = await native.postMessage({ action, ...params });
  return typeof x === "string" && x.startsWith("{") ? JSON.parse(x) : x;
};

const mono = () => performance.now() / 1000;

interface ImuSample {
  mono: number;
  accel: [number, number, number];
  gyro: [number, number, number];
  mag_ut: [number, number, number] | null;
  compass_deg: [number, number] | null;
  pressure_hpa: number | null;
  temp_c: number | null;
}

const visorDialog = el<HTMLDialogElement>("visorDialog");
const nerdDialog = el<HTMLDialogElement>("nerdDialog");
const authDialog = el<HTMLDialogElement>("authDialog");
const video = el<HTMLVideoElement>("video");
const canvas = el<HTMLCanvasElement>("view");
const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
const hudCanvas = el<HTMLCanvasElement>("hudOverlay");
const hudCtx = hudCanvas.getContext("2d")!;

let run: ReturnType<typeof engine>;
let currentUser: SessionUser | null = null;
let stream: MediaStream | undefined;
let inferredHfovDeg = 72.0;

let generation = 0;
let visorActive = false;
let voTimer = 0;
let autoSkyTimer = 0;
let skySolveInflight = false;
let hasCenteredGlobal = false;
let resolvedPlaceLabel = "";

let gravity: [number, number, number] | null = null;
let gravAt = 0;
let latestCompass: [number, number] | null = null;
const imuPending: ImuSample[] = [];
const recentImuRing: ImuSample[] = [];
let totalImuCount = 0;
let latestTrackCount = 0;

function joinChunks(chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function setStatus(headline: string, detail: string): void {
  say("status", headline);
  say("msg", detail);
}

function renderPnt(pnt: any, forceRecenter = false): void {
  if (!pnt) return;

  say("nerdSource", String(pnt.last_source || "Standby"));
  say("nerdTracks", `${latestTrackCount} pts`);
  say("nerdImu", `${totalImuCount} samples`);
  say(
    "nerdCompass",
    latestCompass ? `${latestCompass[0].toFixed(0)}° (±${latestCompass[1].toFixed(0)}°)` : "—",
  );

  if (pnt.has_global_fix && pnt.lat !== null && pnt.lon !== null) {
    const stdM = Number(pnt.horiz_std_m || 0);
    const rough = stdM > 500;
    const recenter = forceRecenter || !hasCenteredGlobal;
    hasCenteredGlobal = true;
    setFix([pnt.lat, pnt.lon], rough, stdM, pnt.heading_deg ?? null, recenter);

    el("telemetry").hidden = false;
    const accStr =
      stdM >= 1000 ? `±${(stdM / 1000).toFixed(1)} km` : `±${Math.round(stdM)} m`;
    say("telAcc", accStr);
    say("nerdSigma", accStr);
    say(
      "telKin",
      `${Number(pnt.speed_mps || 0).toFixed(1)} m/s · ${Math.round(pnt.heading_deg || 0)}°`,
    );
    say("telAlt", `Alt ${Math.round(pnt.alt_m || 0)} m`);
    const lockKind = rough ? "Sky position locked" : "Position locked";
    setStatus(
      `${pnt.lat.toFixed(5)}°, ${pnt.lon.toFixed(5)}°`,
      resolvedPlaceLabel ? `${resolvedPlaceLabel} · ${lockKind}` : lockKind,
    );
    fetchReversePlaceContext(pnt.lat, pnt.lon)
      .then((place) => {
        if (place && place !== resolvedPlaceLabel) {
          resolvedPlaceLabel = place;
          say("msg", `${place} · ${lockKind}`);
        }
      })
      .catch(() => {});
  } else if (pnt.has_local_fix) {
    el("telemetry").hidden = false;
    const [ex, ny] = pnt.local_enu_m || [0, 0, 0];
    say("telAcc", "Motion lock");
    say("nerdSigma", "Local ENU");
    say(
      "telKin",
      `${Number(pnt.speed_mps || 0).toFixed(1)} m/s · ${Math.round(pnt.heading_deg || 0)}°`,
    );
    say("telAlt", `${Math.hypot(ex, ny).toFixed(1)} m`);
    setStatus("Tracking motion", "Scanning sky automatically for global coordinates…");
  }
}

function flushImu(): void {
  if (!run || imuPending.length === 0) return;
  const batch = imuPending.splice(0, imuPending.length);
  try {
    run({ op: "imu", samples: batch });
  } catch {}
}

function inferTrackHfov(mediaStream: MediaStream): number {
  const track = mediaStream.getVideoTracks()[0];
  if (!track) return 72.0;
  const label = (track.label || "").toLowerCase();
  if (label.includes("ultra") || label.includes("0.5x") || label.includes("wide angle")) {
    return 104.0;
  }
  const settings: any = track.getSettings ? track.getSettings() : {};
  if (typeof settings.zoom === "number" && settings.zoom < 0.75) {
    return 104.0;
  }
  if (/iPhone|Android/i.test(navigator.userAgent)) return 71.5;
  return 66.0;
}

function cameraIntrinsics(w: number, h: number) {
  return {
    w,
    h,
    cx: (w - 1) / 2,
    cy: (h - 1) / 2,
    f: w / (2 * Math.tan((inferredHfovDeg * Math.PI) / 360)),
  };
}

function sampleGrayFrame(maxDim: number) {
  let w = video.videoWidth;
  let h = video.videoHeight;
  if (!w || !h) throw new Error("Starting camera…");
  const factor = maxDim / Math.max(w, h);
  w = canvas.width = Math.round(w * factor);
  h = canvas.height = Math.round(h * factor);
  ctx.drawImage(video, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const frame = new Uint8Array(w * h);
  for (let i = 0; i < frame.length; i++) {
    frame[i] = (rgba[4 * i] * 77 + rgba[4 * i + 1] * 150 + rgba[4 * i + 2] * 29) >> 8;
  }
  return { cam: cameraIntrinsics(w, h), frame };
}

function sampleRgbaFrame(maxDim: number) {
  let w = video.videoWidth;
  let h = video.videoHeight;
  if (!w || !h) throw new Error("Starting camera…");
  const factor = maxDim / Math.max(w, h);
  w = canvas.width = Math.round(w * factor);
  h = canvas.height = Math.round(h * factor);
  ctx.drawImage(video, 0, 0, w, h);
  const rgba = new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer.slice(0));
  return { cam: cameraIntrinsics(w, h), rgba };
}

function drawVisorHudOverlay(): void {
  const w = (hudCanvas.width = 640);
  const h = (hudCanvas.height = 480);
  hudCtx.clearRect(0, 0, w, h);

  const pitchOffset = gravity ? Math.max(-120, Math.min(120, gravity[2] * 130)) : 0;
  const hy = h * 0.5 + pitchOffset;
  const level = gravity ? Math.abs(gravity[0]) < 0.15 : true;

  hudCtx.strokeStyle = level
    ? "rgba(52, 211, 153, 0.72)"
    : "rgba(56, 189, 248, 0.45)";
  hudCtx.lineWidth = 1.6;
  hudCtx.setLineDash([8, 6]);
  hudCtx.beginPath();
  hudCtx.moveTo(44, hy);
  hudCtx.lineTo(w - 44, hy);
  hudCtx.stroke();
  hudCtx.setLineDash([]);

  const cx = w * 0.5;
  const cy = h * 0.5;
  hudCtx.strokeStyle =
    latestTrackCount > 12 ? "rgba(56, 189, 248, 0.85)" : "rgba(255, 255, 255, 0.35)";
  hudCtx.lineWidth = 2;
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, 34, 0, Math.PI * 2);
  hudCtx.stroke();
}

function previewNativeGray(gray: Uint8Array, cam: { w: number; h: number }): void {
  canvas.hidden = false;
  canvas.width = cam.w;
  canvas.height = cam.h;
  const img = ctx.createImageData(cam.w, cam.h);
  for (let i = 0; i < gray.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = gray[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

window.addEventListener("deviceorientation", (e: any) => {
  if (typeof e.webkitCompassHeading === "number" && e.webkitCompassHeading >= 0) {
    const acc =
      typeof e.webkitCompassAccuracy === "number" && e.webkitCompassAccuracy > 0
        ? e.webkitCompassAccuracy
        : 12;
    latestCompass = [e.webkitCompassHeading, acc];
  } else if (e.absolute && typeof e.alpha === "number") {
    latestCompass = [(360 - e.alpha) % 360, 15];
  }
});

window.addEventListener("devicemotion", (e) => {
  const g = e.accelerationIncludingGravity;
  if (g && g.x !== null && g.y !== null && g.z !== null) {
    const t = mono();
    const n = Math.hypot(g.x, g.y, g.z);
    if (n > 8.5 && n < 11.2) {
      gravity = [g.x / n, g.y / n, g.z / n];
      gravAt = t;
    }
    const rr = e.rotationRate;
    const deg2rad = Math.PI / 180;
    const gyro: [number, number, number] = rr
      ? [
          (rr.alpha || 0) * deg2rad,
          (rr.beta || 0) * deg2rad,
          (rr.gamma || 0) * deg2rad,
        ]
      : [0, 0, 0];
    const sample: ImuSample = {
      mono: t,
      accel: [g.x, g.y, g.z],
      gyro,
      mag_ut: null,
      compass_deg: latestCompass,
      pressure_hpa: null,
      temp_c: null,
    };
    totalImuCount++;
    imuPending.push(sample);
    if (imuPending.length > 160) imuPending.shift();
    recentImuRing.push(sample);
    if (recentImuRing.length > 140) recentImuRing.shift();
  }
});

async function requestMotionPermissions(): Promise<void> {
  const dm = (window as any).DeviceMotionEvent;
  if (typeof dm?.requestPermission === "function") {
    try {
      await dm.requestPermission();
    } catch {}
  }
  const doEvt = (window as any).DeviceOrientationEvent;
  if (typeof doEvt?.requestPermission === "function") {
    try {
      await doEvt.requestPermission();
    } catch {}
  }
}

function stopVisor(): void {
  generation++;
  visorActive = false;
  latestTrackCount = 0;
  clearTimeout(voTimer);
  clearTimeout(autoSkyTimer);
  stream?.getTracks().forEach((t) => t.stop());
  stream = undefined;
  video.srcObject = null;
}

async function stepVisualTracking(gen: number): Promise<void> {
  if (gen !== generation || !visorActive) return;
  flushImu();
  try {
    const snap = native ? await sendNative("frame") : sampleGrayFrame(640);
    if (gen !== generation || !visorActive) return;
    if (native && Array.isArray(snap.imu) && snap.imu.length > 0) {
      totalImuCount += snap.imu.length;
      run({ op: "imu", samples: snap.imu });
    }
    const frame = native ? decodeBase64Bytes(snap.frame) : snap.frame;
    if (native) previewNativeGray(frame, snap.cam);
    const out = run({ op: "vo_frame", cam: snap.cam, mono: mono() }, frame);
    latestTrackCount = Number(out.vo_tracks || 0);
    renderPnt(out.pnt, false);
    drawVisorHudOverlay();

    if (out.atlas_fix) {
      say("visorBadge", `Locked · ±${out.atlas_fix.spread.toFixed(1)} m`);
    } else if (latestTrackCount > 0) {
      say("visorBadge", `Tracking · ${latestTrackCount} landmarks`);
    } else {
      say("visorBadge", "Scanning surroundings…");
    }
  } catch {}

  if (gen === generation && visorActive) {
    voTimer = window.setTimeout(() => stepVisualTracking(gen), 160);
  }
}

async function runAutomaticSkySolve(): Promise<any> {
  if (skySolveInflight || !run) return null;
  skySolveInflight = true;
  try {
    flushImu();

    if (native) {
      const raw = await sendNative("captureRawBurst", { count: 4 });
      if (Array.isArray(raw.imu) && raw.imu.length > 0) {
        totalImuCount += raw.imu.length;
        run({ op: "imu", samples: raw.imu });
      }
      const tLast = raw.frame_times[raw.frame_times.length - 1] ?? raw.now_mono;
      const out = run(
        {
          op: "raw_sky",
          cam: raw.cam,
          format: raw.format,
          bit_depth: raw.bit_depth,
          black_level: raw.black_level,
          frame_times: raw.frame_times,
          up: raw.up,
          mag_ut: raw.mag_ut ?? null,
          compass_mag_az_deg: raw.compass_deg ?? null,
          pressure_hpa: raw.pressure_hpa ?? null,
          utc_hint: typeof raw.utc_hint === "number" ? raw.utc_hint : Date.now() / 1000,
          iso: raw.iso ?? null,
          exposure_s: raw.exposure_s ?? null,
          ev100: raw.ev100 ?? null,
          day: null,
          mode: "hybrid",
          mono: tLast,
        },
        decodeBase64Bytes(raw.raw_b64),
      );
      renderPnt(out.pnt, false);
      tick();
      return out.pnt;
    }

    if (!visorActive || !video.videoWidth) return null;
    const frames: Uint8Array[] = [];
    const frameTimes: number[] = [];
    let cam: any = null;
    for (let i = 0; i < 6; i++) {
      const snap = sampleRgbaFrame(720);
      cam = snap.cam;
      frames.push(snap.rgba);
      frameTimes.push(mono());
      if (i < 5) await new Promise((r) => setTimeout(r, 60));
    }
    flushImu();
    const combined = joinChunks(frames);

    if (currentUser && cam) {
      try {
        const packed = run(
          {
            op: "pack_field",
            header: {
              device: navigator.userAgent.slice(0, 96),
              lens_preset: "web_auto",
              weather_tag: "auto",
              cam,
              format: "srgb_rgba8",
              bit_depth: 8,
              black_level: 0,
              frame_times: frameTimes,
              imu: recentImuRing.slice(-80),
              capture_utc_s: Date.now() / 1000,
            },
            eval_truth: null,
          },
          combined,
        );
        enqueueOrSyncTelemetry(packed.skypack_b64, {
          collection_mode: "web_auto",
          hfov_deg: inferredHfovDeg,
        });
      } catch {}
    }

    if (!gravity || mono() - gravAt > 2.5) return null;

    const tNow = frameTimes[frameTimes.length - 1];
    const out = run(
      {
        op: "raw_sky",
        cam,
        format: "srgb_rgba8",
        bit_depth: 8,
        frame_times: frameTimes,
        up: gravity,
        compass_mag_az_deg: latestCompass,
        utc_hint: Date.now() / 1000,
        day: null,
        mode: "hybrid",
        mono: tNow,
      },
      combined,
    );
    renderPnt(out.pnt, false);
    tick();
    say(
      "visorResult",
      `Locked automatically · ±${(out.fix.horiz_std_m / 1000).toFixed(1)} km`,
    );
    return out.pnt;
  } catch {
    return null;
  } finally {
    skySolveInflight = false;
  }
}

function scheduleAutoWebSkyLoop(gen: number): void {
  if (gen !== generation || !visorActive) return;
  autoSkyTimer = window.setTimeout(async () => {
    if (gen !== generation || !visorActive) return;
    await runAutomaticSkySolve();
    scheduleAutoWebSkyLoop(gen);
  }, 2600);
}

async function openLiveVisor(): Promise<void> {
  if (native) {
    try {
      const delegated = await sendNative("openVisor");
      if (delegated && delegated.ok) return;
    } catch {}
  }

  stopVisor();
  const gen = generation;
  visorActive = true;
  video.hidden = true;
  canvas.hidden = true;
  say("visorBadge", "Starting camera…");
  say(
    "visorResult",
    "Point naturally at your surroundings or the sky — positioning locks automatically.",
  );

  if (!visorDialog.open) visorDialog.showModal();

  try {
    await requestMotionPermissions();
    const s = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1440 },
      },
      audio: false,
    });
    if (gen !== generation) {
      s.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = s;
    inferredHfovDeg = inferTrackHfov(s);
    video.srcObject = s;
    video.hidden = false;
    await video.play();

    if (gen !== generation) return;
    drawVisorHudOverlay();
    stepVisualTracking(gen);
    scheduleAutoWebSkyLoop(gen);
  } catch (e: any) {
    say("visorBadge", "Camera unavailable");
    say("visorResult", e?.message ?? String(e));
  }
}

function syncAccountBar(): void {
  const signInBtn = el<HTMLButtonElement>("accountSignInBtn");
  const userWrap = el("accountUserWrap");
  const adminLink = el<HTMLAnchorElement>("adminConsoleLink");

  if (currentUser) {
    signInBtn.hidden = true;
    userWrap.hidden = false;
    say("accountUsername", currentUser.username);
    adminLink.hidden = currentUser.role !== "admin";
  } else {
    signInBtn.hidden = false;
    userWrap.hidden = true;
    say("accountUsername", "");
    adminLink.hidden = true;
  }
}

function bindAuthUi(isNativeIos: boolean): void {
  if (isNativeIos) {
    el("topBarAccount").hidden = true;
    el("nerdStatsBtn").hidden = true;
    say("msg", "Positioning automatically in the background…");
    return;
  }

  const form = el<HTMLFormElement>("loginForm");
  const userIn = el<HTMLInputElement>("username");
  const pwIn = el<HTMLInputElement>("current-password");
  const togglePw = el<HTMLButtonElement>("togglePasswordBtn");
  const submitBtn = el<HTMLButtonElement>("loginSubmitBtn");
  const errBox = el("loginError");

  el("accountSignInBtn").addEventListener("click", () => {
    errBox.hidden = true;
    pwIn.value = "";
    if (!authDialog.open) authDialog.showModal();
    userIn.focus();
  });

  el("authCloseBtn").addEventListener("click", () => authDialog.close());

  el("accountSignOutBtn").addEventListener("click", async () => {
    await signOutSession();
    currentUser = null;
    syncAccountBar();
  });

  togglePw.addEventListener("click", () => {
    const show = pwIn.type === "password";
    pwIn.type = show ? "text" : "password";
    togglePw.setAttribute("aria-pressed", String(show));
    togglePw.textContent = show ? "Hide" : "Show";
  });

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    errBox.hidden = true;
    submitBtn.disabled = true;
    submitBtn.textContent = "Signing in…";
    try {
      currentUser = await signInWithCredentials(userIn.value, pwIn.value);
      pwIn.value = "";
      authDialog.close();
      syncAccountBar();
      flushQueuedTelemetry();
    } catch (e: any) {
      errBox.textContent = e?.message ?? String(e);
      errBox.hidden = false;
      pwIn.select();
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Sign In";
    }
  });
}

let lastMono = mono();
function tick(): void {
  const now = mono();
  if (now < lastMono) {
    run({ op: "reset" });
    hasCenteredGlobal = false;
    setFix(null);
  }
  lastMono = now;
  flushImu();

  let wallMs = Date.now();
  try {
    const c = run({ op: "time", mono: now });
    wallMs = c.utc * 1000;
    const label = `Verified Sky UTC · ±${Math.ceil(c.sensitivity)} s`;
    say("source", label);
    say("nerdClock", label);
  } catch {
    say("source", "UTC");
    say("nerdClock", "Device UTC");
  }
  say("clock", new Date(wallMs).toISOString().slice(11, 19));

  try {
    const pnt = run({ op: "pnt", mono: now });
    if (pnt.has_global_fix || pnt.has_local_fix) {
      renderPnt(pnt, false);
    }
  } catch {}
}

async function init(): Promise<void> {
  installDialogLightDismissFallback();

  const wasmBytes = decodeBase64Bytes(el("wasm").textContent!);
  const wasm = await WebAssembly.instantiate(wasmBytes.buffer as ArrayBuffer, {});
  run = engine(wasm.instance.exports);

  el("openVisorBtn").addEventListener("click", () => openLiveVisor());
  el("visorCloseBtn").addEventListener("click", () => visorDialog.close());
  visorDialog.addEventListener("close", stopVisor);

  el("nerdStatsBtn").addEventListener("click", () => {
    if (!nerdDialog.open) nerdDialog.showModal();
  });
  el("nerdCloseBtn").addEventListener("click", () => nerdDialog.close());

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && !native) {
      stopVisor();
      if (visorDialog.open) visorDialog.close();
    }
  });

  const searchForm = el<HTMLFormElement>("searchForm");
  const searchInput = el<HTMLInputElement>("searchInput");
  const searchList = el<HTMLUListElement>("searchSuggestions");
  let activeSuggestions: PlaceSuggestion[] = [];
  let activeSugIndex = -1;
  let searchDebounce = 0;
  let searchAbort: AbortController | null = null;

  const hideSuggestions = () => {
    searchList.hidden = true;
    searchList.replaceChildren();
    activeSuggestions = [];
    activeSugIndex = -1;
  };

  const selectSuggestion = (s: PlaceSuggestion) => {
    searchInput.value = s.name;
    hideSuggestions();
    searchInput.blur();
    flyTo(s.lat, s.lon, s.zoom);
    syncCoverageForCenter(run, false);
  };

  const renderSuggestions = (items: PlaceSuggestion[]) => {
    activeSuggestions = items;
    activeSugIndex = -1;
    searchList.replaceChildren();
    if (items.length === 0) {
      searchList.hidden = true;
      return;
    }
    items.forEach((item, idx) => {
      const li = document.createElement("li");
      li.setAttribute("role", "option");
      li.dataset.idx = String(idx);

      const mainDiv = document.createElement("div");
      mainDiv.className = "sug-main";
      const title = document.createElement("strong");
      title.textContent = item.name;
      const sub = document.createElement("small");
      sub.textContent = item.subtitle;
      mainDiv.append(title, sub);

      const tag = document.createElement("span");
      tag.className = "sug-tag";
      tag.textContent =
        item.kind === "coordinates"
          ? "GPS"
          : item.kind === "airport"
            ? "AIR"
            : item.kind;

      li.append(mainDiv, tag);
      li.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        selectSuggestion(item);
      });
      searchList.appendChild(li);
    });
    searchList.hidden = false;
  };

  searchInput.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    searchAbort?.abort();
    const q = searchInput.value.trim();
    if (!q) {
      hideSuggestions();
      return;
    }
    searchDebounce = window.setTimeout(async () => {
      const ctrl = new AbortController();
      searchAbort = ctrl;
      const items = await queryPlaceSuggestions(q, ctrl.signal);
      if (!ctrl.signal.aborted && document.activeElement === searchInput) {
        renderSuggestions(items);
      }
    }, 110);
  });

  searchInput.addEventListener("keydown", (ev) => {
    if (searchList.hidden || activeSuggestions.length === 0) return;
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      activeSugIndex = (activeSugIndex + 1) % activeSuggestions.length;
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      activeSugIndex =
        (activeSugIndex - 1 + activeSuggestions.length) % activeSuggestions.length;
    } else if (ev.key === "Escape") {
      hideSuggestions();
      return;
    } else {
      return;
    }
    for (const child of searchList.querySelectorAll("li")) {
      child.classList.toggle(
        "active",
        Number(child.dataset.idx) === activeSugIndex,
      );
    }
  });

  document.addEventListener("pointerdown", (ev) => {
    if (
      !searchList.hidden &&
      !searchForm.contains(ev.target as Node) &&
      !searchList.contains(ev.target as Node)
    ) {
      hideSuggestions();
    }
  });

  searchForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    clearTimeout(searchDebounce);
    searchAbort?.abort();
    if (activeSugIndex >= 0 && activeSuggestions[activeSugIndex]) {
      selectSuggestion(activeSuggestions[activeSugIndex]);
      return;
    }
    if (activeSuggestions.length > 0) {
      selectSuggestion(activeSuggestions[0]);
      return;
    }
    hideSuggestions();
    if (searchAndJump(searchInput.value)) {
      searchInput.blur();
      syncCoverageForCenter(run, false);
    }
  });

  const isNativeIos = Boolean(native);
  const isFileProtocol = location.protocol === "file:";

  bindAuthUi(isNativeIos);
  tick();
  setInterval(tick, 500);

  startSilentAssetSync(run, isFileProtocol);
  onMapMoved(() => {
    syncCoverageForCenter(run, false);
  });
  window.addEventListener("online", () => {
    flushQueuedTelemetry();
    startSilentAssetSync(run, isFileProtocol);
  });

  if (!isNativeIos && !isFileProtocol) {
    currentUser = await fetchSessionUser();
    syncAccountBar();
    if (currentUser) flushQueuedTelemetry();
  }

  // Native iOS continuous silent auto-positioning hooks
  (window as any).__skysolveAutoStep = async () => {
    try {
      const snap = await sendNative("frame");
      if (Array.isArray(snap.imu) && snap.imu.length > 0) {
        totalImuCount += snap.imu.length;
        run({ op: "imu", samples: snap.imu });
      }
      const frame = decodeBase64Bytes(snap.frame);
      const out = run({ op: "vo_frame", cam: snap.cam, mono: mono() }, frame);
      latestTrackCount = Number(out.vo_tracks || 0);
      renderPnt(out.pnt, false);
      return JSON.stringify(out.pnt);
    } catch {
      return "{}";
    }
  };

  (window as any).__skysolveAutoSky = async () => {
    const pnt = await runAutomaticSkySolve();
    return JSON.stringify(pnt || {});
  };

  if (!isNativeIos && !isFileProtocol && "serviceWorker" in navigator) {
    navigator.serviceWorker.addEventListener("message", (ev) => {
      if (ev.data?.type === "SKYSOLVE_SW_UPDATED") location.reload();
    });
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
  }
}

init().catch((e) => setStatus("Offline engine error", e?.message ?? String(e)));
