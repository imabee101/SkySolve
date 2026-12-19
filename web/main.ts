import { engine } from "./engine";
import { setFix, loadOsm } from "./map";
import {
  initScienceObservatory,
  isWebSignedIn,
  uploadAutoSkyPackFromBrowser,
} from "./science";

const el = (id: string) => document.getElementById(id)!;
const input = (id: string) => el(id) as HTMLInputElement;
const select = (id: string) => el(id) as HTMLSelectElement;
const btn = (id: string) => el(id) as HTMLButtonElement;
const say = (id: string, s: string) => (el(id).textContent = s);
const err = (e: any) => e?.message ?? String(e);
const native = (window as any).webkit?.messageHandlers?.optics;
const send = async (action: string, params: object = {}) => {
  const x = await native.postMessage({ action, ...params });
  return typeof x === "string" && x.startsWith("{") ? JSON.parse(x) : x;
};
const bytes = (s: string) => Uint8Array.from(atob(s), (x) => x.charCodeAt(0));
const encode = (s: string) => new TextEncoder().encode(s);
const mono = () => performance.now() / 1000;

const modal = el("modal") as HTMLDialogElement;
const video = el("video") as HTMLVideoElement;
const canvas = el("view") as HTMLCanvasElement;
const ctx = canvas.getContext("2d", { willReadFrequently: true })!;

const LENS_HFOV: Record<string, number> = {
  iphone15pro_1x: 68.8,
  "iphone15pro_0.5x": 108.6,
  iphone15pro_2x: 37.6,
  iphone15pro_3x: 26.4,
};

interface ImuSample {
  mono: number;
  accel: [number, number, number];
  gyro: [number, number, number];
  mag_ut: [number, number, number] | null;
  compass_deg: [number, number] | null;
  pressure_hpa: number | null;
  temp_c: number | null;
}

let run: ReturnType<typeof engine>,
  atlas = false,
  record: any = null,
  packedFieldB64: string | null = null,
  packedFieldName = "capture.skypack",
  views: any[] = [],
  stream: MediaStream | undefined;

let generation = 0,
  gravity: [number, number, number] | null = null,
  gravAt = 0,
  latestCompass: [number, number] | null = null,
  imuPending: ImuSample[] = [],
  fieldImuLog: ImuSample[] = [],
  recordingFieldImu = false,
  active = "",
  started = false,
  timer = 0,
  walking = 0,
  hasCenteredGlobal = false;

const joinAll = (chunks: Uint8Array[]) => {
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
};

select("lensPreset").addEventListener("change", () => {
  const p = select("lensPreset").value;
  if (p in LENS_HFOV) input("fov").value = String(LENS_HFOV[p]);
});
input("fov").addEventListener("input", () => {
  select("lensPreset").value = "custom";
});

function tab(id: string) {
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-tab]")) {
    const k = b.dataset.tab!;
    el(k).hidden = k !== id;
    b.classList.toggle("on", k === id);
  }
}
for (const b of document.querySelectorAll<HTMLButtonElement>("[data-tab]")) {
  b.addEventListener("click", () => tab(b.dataset.tab!));
}

function message(title: string, body: string) {
  say("status", title);
  say("msg", body);
}

function forgetFix() {
  hasCenteredGlobal = false;
  el("telemetry").hidden = true;
  setFix(null);
  message(
    "No fix",
    atlas
      ? "Point the camera at a mapped surface or observe the sky."
      : "Import a scene atlas or observe the sky (day, overcast, twilight, or night) under Time.",
  );
}

function renderPnt(pnt: any, forceRecenter = false) {
  if (!pnt) return;
  if (pnt.nmea) {
    say("nmeaOut", `${pnt.nmea.gga}\n${pnt.nmea.rmc}\n${pnt.nmea.zda}\n${pnt.nmea.gst}`);
  }
  if (pnt.has_global_fix && pnt.lat !== null && pnt.lon !== null) {
    const stdM = Number(pnt.horiz_std_m || 0);
    const rough = stdM > 500;
    const recenter = forceRecenter || !hasCenteredGlobal;
    hasCenteredGlobal = true;
    setFix([pnt.lat, pnt.lon], rough, stdM, pnt.heading_deg ?? null, recenter);
    el("telemetry").hidden = false;
    say("telAcc", stdM >= 1000 ? `±${(stdM / 1000).toFixed(1)} km` : `±${Math.round(stdM)} m`);
    say("telKin", `${Number(pnt.speed_mps || 0).toFixed(1)} m/s · ${Math.round(pnt.heading_deg || 0)}°`);
    say("telAlt", `Alt ${Math.round(pnt.alt_m || 0)} m · ${pnt.motion_regime || "imu"}`);
    message(
      rough ? "Sky / EKF fix" : "Precision PNT fix",
      `${pnt.lat.toFixed(5)}°, ${pnt.lon.toFixed(5)}° · ${pnt.last_source}`,
    );
  } else if (pnt.has_local_fix) {
    el("telemetry").hidden = false;
    const [ex, ny, uz] = pnt.local_enu_m || [0, 0, 0];
    say("telAcc", `Local EKF`);
    say("telKin", `${Number(pnt.speed_mps || 0).toFixed(1)} m/s · ${Math.round(pnt.heading_deg || 0)}°`);
    say("telAlt", `ENU ${ex.toFixed(1)}, ${ny.toFixed(1)}, ${uz.toFixed(1)} m`);
    message("Local VIO / IMU fix", `Tracking local metric trajectory (${pnt.last_source}). Observe the sky for global WGS84 coordinates.`);
  }
}

function flushImu() {
  if (!run || !imuPending.length) return;
  const batch = imuPending.splice(0, imuPending.length);
  try {
    run({ op: "imu", samples: batch });
  } catch {}
}

function panel(title: string, guide: string) {
  el("result").textContent = "";
  say("title", title);
  say("guide", guide);
  el("opticsBox").hidden = true;
  for (const id of ["shoot", "view", "video", "save"]) el(id).hidden = true;
  if (!modal.open) modal.showModal();
}

function stop() {
  generation++;
  active = "";
  started = false;
  recordingFieldImu = false;
  clearTimeout(timer);
  clearTimeout(walking);
  stream?.getTracks().forEach((t) => t.stop());
  stream = undefined;
  video.srcObject = null;
  if (native) send("stop").catch(() => {});
}
modal.addEventListener("close", stop);
btn("close").addEventListener("click", () => modal.close());

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stop();
    modal.close();
  }
});

async function db(key: string, value?: string | null): Promise<string | undefined> {
  return new Promise((res, rej) => {
    const req = indexedDB.open("SkySolve2", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("assets");
    req.onerror = () => rej(req.error);
    req.onsuccess = () => {
      const store = req.result
        .transaction("assets", value === undefined ? "readonly" : "readwrite")
        .objectStore("assets");
      const op =
        value === undefined
          ? store.get(key)
          : value === null
            ? store.delete(key)
            : store.put(value, key);
      op.onerror = () => rej(op.error);
      op.onsuccess = () => res(op.result as string);
      store.transaction.oncomplete = () => req.result.close();
    };
  });
}

function mount(s: string) {
  const m = run({ op: "atlas" }, encode(s));
  atlas = true;
  say("atlas", m.name + " · " + m.total + " views · " + (m.global ? "Registered" : "Local only"));
  forgetFix();
}

function file(kind: string) {
  const f = input("file");
  f.value = "";
  f.accept = kind === "atlas" ? ".atlas,.json" : kind === "osm" ? ".osm,.xml" : ".json";
  f.onchange = async () => {
    const selected = f.files?.[0];
    if (!selected) return;
    try {
      if (selected.size > (kind === "plate" ? 65536 : 12e6)) throw Error("File too large");
      const s = await selected.text();
      if (kind === "plate") {
        const a = run({ op: "inspect", plate: JSON.parse(s) }).estimate;
        panel(
          "Recorded observation",
          new Date(a.utc * 1000).toISOString() +
            " · " +
            a.lat.toFixed(3) +
            "°, " +
            a.lon.toFixed(3) +
            "°. File result only. Live time and location are unchanged.",
        );
        return;
      }
      if (kind === "atlas") mount(s);
      else say("streets", loadOsm(s) + " map features · © OpenStreetMap contributors");
      try {
        await db(kind, s);
      } catch {
        panel("Session only", "Loaded in memory. Local storage is unavailable.");
      }
    } catch (e) {
      panel("Import failed", err(e));
    }
  };
  f.click();
}
btn("load").addEventListener("click", () => file("atlas"));
btn("osm").addEventListener("click", () => file("osm"));
btn("inspect").addEventListener("click", () => file("plate"));
btn("clear").addEventListener("click", async () => {
  try {
    await db("atlas", null);
    await db("osm", null);
    location.reload();
  } catch {
    panel("Storage unavailable", "Reload to remove in-memory data.");
  }
});

btn("copyNmea").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(el("nmeaOut").textContent || "");
    say("copyNmea", "Copied NMEA-0183");
    setTimeout(() => say("copyNmea", "Copy NMEA sentences"), 1600);
  } catch {}
});

function saveBlob(name: string, blob: Blob) {
  const fileObj = new File([blob], name, { type: blob.type || "application/octet-stream" });
  const navAny = navigator as any;
  if (navAny.canShare && navAny.canShare({ files: [fileObj] })) {
    navAny.share({ files: [fileObj], title: name }).catch(() => {});
    return;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2500);
}

function saveJson(name: string, object: unknown) {
  saveBlob(name, new Blob([JSON.stringify(object)], { type: "application/json" }));
}

function currentCamera(w: number, h: number) {
  const angle = Number(input("fov").value);
  if (!(angle >= 18 && angle <= 125)) throw Error("Enter calibrated horizontal field of view.");
  return {
    w,
    h,
    cx: (w - 1) / 2,
    cy: (h - 1) / 2,
    f: w / (2 * Math.tan((angle * Math.PI) / 360)),
  };
}

function sampleGray(max: number) {
  let w = video.videoWidth,
    h = video.videoHeight;
  if (!w || !h) throw Error("Camera warming up.");
  const factor = max / Math.max(w, h);
  w = canvas.width = Math.round(w * factor);
  h = canvas.height = Math.round(h * factor);
  ctx.drawImage(video, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data,
    frame = new Uint8Array(w * h);
  for (let i = 0; i < frame.length; i++)
    frame[i] = (rgba[4 * i] * 77 + rgba[4 * i + 1] * 150 + rgba[4 * i + 2] * 29) >> 8;
  return { cam: currentCamera(w, h), frame };
}

function sampleRgba(max: number) {
  let w = video.videoWidth,
    h = video.videoHeight;
  if (!w || !h) throw Error("Camera warming up.");
  const factor = max / Math.max(w, h);
  w = canvas.width = Math.round(w * factor);
  h = canvas.height = Math.round(h * factor);
  ctx.drawImage(video, 0, 0, w, h);
  const rgba = new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer.slice(0));
  return { cam: currentCamera(w, h), rgba };
}

function preview(a: Uint8Array, cam: any) {
  canvas.hidden = false;
  canvas.width = cam.w;
  canvas.height = cam.h;
  const img = ctx.createImageData(cam.w, cam.h);
  for (let i = 0; i < a.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = a[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

window.addEventListener("deviceorientation", (e: any) => {
  if (typeof e.webkitCompassHeading === "number" && e.webkitCompassHeading >= 0) {
    const acc = typeof e.webkitCompassAccuracy === "number" && e.webkitCompassAccuracy > 0 ? e.webkitCompassAccuracy : 12;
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
      ? [(rr.alpha || 0) * deg2rad, (rr.beta || 0) * deg2rad, (rr.gamma || 0) * deg2rad]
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
    imuPending.push(sample);
    if (imuPending.length > 160) imuPending.shift();
    if (recordingFieldImu) fieldImuLog.push(sample);
  }
});

async function requestMotionPermissions() {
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

async function openMode(mode: string) {
  if (mode === "loc" && !atlas) {
    panel(
      "Visual coverage",
      "There is no scene atlas installed. Import a registered survey under Data for sub-decimetre atlas fixes, or observe the sky under Time for global coordinates and continuous EKF + VIO tracking.",
    );
    return;
  }
  stop();
  const gen = generation;
  active = mode;
  views = [];
  record = null;
  packedFieldB64 = null;

  const sky = mode === "utc",
    survey = mode === "survey",
    field = mode === "field";
  panel(
    sky
      ? "All-weather sky observation"
      : field
        ? "Silent Auto-Walk Telemetry"
        : survey
          ? "Collect survey"
          : "Continuous visual & VIO tracking",
    sky
      ? "Point at the sky (night stars/Moon, twilight, daytime Sun+Moon, or overcast sky dome). Captures a silent gyro-stabilized linear burst."
      : field
        ? "Walk naturally—continuously samples silent video frames + IMU with automatic physics regime classification (zero shutter sounds, zero manual labels)."
        : survey
          ? native
            ? "Move slowly. Keep overlapping textured surfaces in view. Save the scan before closing."
            : "Save overlapping frames for offline reconstruction. Web capture has no LiDAR depth."
          : "Keep textured details in view. Fuses scene atlas relocalization with continuous Visual-Inertial Odometry.",
  );

  const shoot = btn("shoot");
  shoot.hidden = false;
  shoot.disabled = true;
  shoot.textContent = sky
    ? "Measure sky burst"
    : field
      ? "Start silent auto-stream"
      : survey
        ? native
          ? "Start automatic scan"
          : "Save image"
        : "Start live PNT tracking";

  try {
    if (native && !field) {
      await send("begin", { survey });
      if (gen !== generation) return;
    } else {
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
      video.srcObject = s;
      video.hidden = false;
      el("opticsBox").hidden = false;
      await video.play();
    }
    if (gen !== generation) return;
    shoot.disabled = false;
    if (native && !field) {
      const loop = async () => {
        if (gen !== generation || started) return;
        try {
          const f = await send("frame");
          if (gen === generation) preview(bytes(f.frame), f.cam);
        } catch {}
        if (gen === generation && !started) timer = window.setTimeout(loop, 180);
      };
      loop();
    }
  } catch (e) {
    say("result", "Camera unavailable. " + err(e));
  }
}

btn("scan").addEventListener("click", () => openMode("loc"));
btn("sky").addEventListener("click", () => openMode("utc"));
btn("collect").addEventListener("click", () => openMode("survey"));
btn("fieldRec").addEventListener("click", () => openMode("field"));

async function walk(gen: number) {
  if (gen !== generation || !started) return;
  const survey = active === "survey";
  flushImu();
  try {
    const a = native ? await send("frame", { save: survey }) : sampleGray(640);
    if (gen !== generation || !started) return;
    if (native && Array.isArray(a.imu) && a.imu.length) {
      try {
        run({ op: "imu", samples: a.imu });
      } catch {}
    }
    const frame = native ? bytes(a.frame) : a.frame;
    if (native) preview(frame, a.cam);
    if (survey) {
      const view = run(
        {
          op: "survey",
          cam: a.cam,
          center: a.record.center,
          rotation: a.record.camera_to_enu,
        },
        joinAll([frame, bytes(a.depth)]),
      );
      views.push(view);
      say("result", views.length + " accepted views · " + a.folder);
      btn("save").hidden = views.length < 2;
      say("save", "Finish and save atlas");
      if (views.length >= 90 || a.views >= 100) {
        started = false;
        btn("shoot").hidden = true;
        return;
      }
    } else {
      const out = run({ op: "vo_frame", cam: a.cam, mono: mono() }, frame);
      renderPnt(out.pnt);
      if (out.atlas_fix) {
        const fx = out.atlas_fix;
        say(
          "result",
          `${fx.matched_views} atlas views · ${fx.inliers} landmarks · ±${fx.spread.toFixed(2)} m`,
        );
      } else {
        say(
          "result",
          `Live VIO + IMU EKF · ${out.vo_tracks} feature tracks${out.vo_stationary ? " (ZUPT stationary)" : ""}`,
        );
      }
    }
  } catch (e) {
    if (gen !== generation) return;
    say("result", err(e));
  }
  if (gen === generation && started)
    walking = window.setTimeout(() => walk(gen), survey ? 340 : 140);
}

async function captureWebBurst(nFrames: number, maxDim: number, intervalMs: number) {
  const frames: Uint8Array[] = [];
  const frameTimes: number[] = [];
  let cam: any = null;
  for (let i = 0; i < nFrames; i++) {
    const snap = sampleRgba(maxDim);
    cam = snap.cam;
    frames.push(snap.rgba);
    frameTimes.push(mono());
    if (i + 1 < nFrames) await new Promise((r) => setTimeout(r, intervalMs));
  }
  return { cam, frames, frameTimes };
}

async function skyMeasure(gen: number) {
  flushImu();
  const day = input("useDay").checked ? Math.floor(input("day").valueAsNumber / 86400000) : null;
  if (day !== null && !Number.isFinite(day)) throw Error("Check UTC day.");

  if (native) {
    say("result", "Capturing 4× 14-bit Bayer RAW frames + 100 Hz CoreMotion IMU/Mag/Baro…");
    const raw = await send("captureRawBurst", { count: 4 });
    if (gen !== generation) return;
    if (Array.isArray(raw.imu) && raw.imu.length) {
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
        pressure_hpa: raw.pressure_hpa ?? null,
        day,
        mode: "hybrid",
        mono: tLast,
      },
      bytes(raw.raw_b64),
    );
    const fx = out.fix;
    renderPnt(out.pnt, true);
    record = {
      day,
      focal: raw.cam.f,
      center: [raw.cam.cx, raw.cam.cy],
      up: raw.up,
      stars: [],
      moon: out.lunar_limb ? out.lunar_limb.center_xy : null,
      fix: fx,
    };
    const domeInfo = out.sky_dome ? ` · ${out.sky_dome.regime}` : "";
    say(
      "result",
      `${out.stacked_frames}× 14-bit Bayer RAW · ${fx.source}${domeInfo} · ${new Date(1000 * fx.utc).toISOString()} · ±${Math.ceil(fx.time_std_s)} s · ±${(fx.horiz_std_m / 1000).toFixed(1)} km`,
    );
    say("save", "Save observation");
    btn("save").hidden = false;
    tick();
    return;
  }

  if (!gravity || mono() - gravAt > 1.5)
    throw Error("Need motion/gravity access. Hold phone steady toward the sky.");

  say("result", "Stacking 12 linear sky frames + IMU gyro trace…");
  const burst = await captureWebBurst(12, 960, 65);
  if (gen !== generation) return;
  flushImu();

  const tNow = burst.frameTimes[burst.frameTimes.length - 1];
  const out = run(
    {
      op: "raw_sky",
      cam: burst.cam,
      format: "srgb_rgba8",
      bit_depth: 8,
      frame_times: burst.frameTimes,
      up: gravity,
      compass_mag_az_deg: latestCompass,
      day,
      mode: "hybrid",
      mono: tNow,
    },
    joinAll(burst.frames),
  );

  const fx = out.fix;
  renderPnt(out.pnt, true);
  const domeInfo = out.sky_dome ? ` · ${out.sky_dome.regime}` : "";
  say(
    "result",
    `${out.stacked_frames} frames stacked · ${fx.source}${domeInfo} · ${new Date(1000 * fx.utc).toISOString()} · ±${Math.ceil(fx.time_std_s)} s · ±${(fx.horiz_std_m / 1000).toFixed(1)} km`,
  );
  record = {
    day,
    focal: burst.cam.f,
    center: [burst.cam.cx, burst.cam.cy],
    up: gravity,
    stars: [],
    moon: out.lunar_limb ? out.lunar_limb.center_xy : null,
    fix: fx,
  };
  say("save", "Save observation");
  btn("save").hidden = false;
  tick();
}

async function recordFieldPack(gen: number) {
  fieldImuLog = [];
  recordingFieldImu = true;
  say("result", "Sampling silent video stream + IMU (auto-detecting sky regime)…");
  await new Promise((r) => setTimeout(r, 150));
  const burst = await captureWebBurst(6, 512, 70);
  await new Promise((r) => setTimeout(r, 100));
  recordingFieldImu = false;
  if (gen !== generation) return;

  const preset = select("lensPreset").value;
  const header = {
    device: navigator.userAgent.slice(0, 96),
    lens_preset: preset,
    weather_tag: "auto",
    cam: burst.cam,
    format: "srgb_rgba8",
    bit_depth: 8,
    black_level: 0,
    frame_times: burst.frameTimes,
    imu: fieldImuLog,
  };

  const packed = run({ op: "pack_field", header, eval_truth: null }, joinAll(burst.frames));
  packedFieldB64 = packed.skypack_b64;
  packedFieldName = `skysolve-auto-${Math.floor(mono())}.skypack`;

  if (isWebSignedIn()) {
    const uploadedLabel = await uploadAutoSkyPackFromBrowser(bytes(packed.skypack_b64), {
      collection_mode: "web_auto_silent",
      dual_cam_active: false,
      active_sky_camera: preset,
    });
    if (uploadedLabel) {
      say("result", `Streamed ${uploadedLabel} (${burst.frames.length} silent frames, ${fieldImuLog.length} IMU).`);
      return;
    }
  }

  say(
    "result",
    `Captured ${(packed.bytes / (1024 * 1024)).toFixed(2)} MB silently (${burst.frames.length} frames, ${fieldImuLog.length} IMU). Sign in to auto-upload or Save below.`,
  );
  say("save", "Save .skypack");
  btn("save").hidden = false;
}

async function autoFieldLoop(gen: number) {
  while (gen === generation && started && active === "field") {
    try {
      await recordFieldPack(gen);
    } catch (e) {
      if (gen !== generation) return;
      say("result", err(e));
    }
    if (!started || gen !== generation) break;
    await new Promise((r) => setTimeout(r, 4500));
  }
}

btn("shoot").addEventListener("click", async () => {
  if (active === "utc") {
    started = true;
    btn("shoot").disabled = true;
    say("result", "Measuring…");
    try {
      await skyMeasure(generation);
    } catch (e) {
      say("result", err(e));
    } finally {
      btn("shoot").disabled = false;
    }
    return;
  }
  if (active === "field") {
    started = !started;
    if (started) {
      say("shoot", "Pause silent auto-stream");
      autoFieldLoop(generation);
    } else {
      say("shoot", "Resume silent auto-stream");
    }
    return;
  }
  if (active === "survey" && !native) {
    try {
      const a = sampleGray(640);
      saveJson("capture.json", { camera: a.cam, gray: Array.from(a.frame) });
    } catch (e) {
      say("result", err(e));
    }
    return;
  }
  started = !started;
  if (started) {
    say("shoot", "Pause tracking");
    walk(generation);
  } else {
    clearTimeout(walking);
    say("shoot", "Resume tracking");
  }
});

btn("save").addEventListener("click", async () => {
  try {
    if (active === "field" && packedFieldB64) {
      saveBlob(packedFieldName, new Blob([bytes(packedFieldB64)], { type: "application/octet-stream" }));
      say("result", `Exported ${packedFieldName}.`);
      return;
    }
    if (active === "utc" && record) {
      if (native) await send("savePlate", { value: JSON.stringify(record) });
      else saveJson("sky.json", record);
      say("result", "Observation saved.");
      return;
    }
    if (active === "survey" && views.length >= 2) {
      started = false;
      clearTimeout(walking);
      const s = JSON.stringify({
        name: "Local LiDAR scan",
        origin: null,
        survey_error_m: null,
        format: "SkySolve-2",
        views,
      });
      const name = await send("saveAtlas", { value: s });
      say("result", "Saved " + name + " in Files. Import it to match locally.");
      btn("save").hidden = true;
      btn("shoot").hidden = true;
    }
  } catch (e) {
    say("result", err(e));
  }
});

let last = mono(),
  wall = Date.now();
function tick() {
  const now = mono(),
    date = Date.now();
  if (now < last) {
    run({ op: "reset" });
    forgetFix();
  }
  last = now;
  wall = date;
  flushImu();

  let time = date;
  try {
    const c = run({ op: "time", mono: now });
    time = c.utc * 1000;
    const driftStr = typeof c.drift_ppm === "number" ? ` · ${c.drift_ppm.toFixed(1)} ppm` : "";
    say("source", `Sky UTC · ±${Math.ceil(c.sensitivity)} s`);
    say(
      "accuracy",
      `${new Date(time).toISOString().slice(0, 10)} UTC · ${c.count} observations · ${Math.floor(c.age)} s holdover${driftStr}. Disciplined oscillator active.`,
    );
  } catch {
    say("source", "Device UTC · Unverified");
    say(
      "accuracy",
      "A live multi-frame sky burst (stars, Moon, daytime Sun, or overcast sky dome) estimates UTC and position. No independent time yet.",
    );
  }
  say("clock", new Date(time).toISOString().slice(11, 19));

  try {
    const pnt = run({ op: "pnt", mono: now });
    if (pnt.has_global_fix || pnt.has_local_fix) renderPnt(pnt, false);
    else if (pnt.nmea) say("nmeaOut", `${pnt.nmea.gga}\n${pnt.nmea.rmc}\n${pnt.nmea.zda}\n${pnt.nmea.gst}`);
  } catch {}
  void wall;
}

btn("reset").addEventListener("click", () => {
  run({ op: "reset" });
  forgetFix();
  tick();
});

async function init() {
  const wasm = await WebAssembly.instantiate(bytes(el("wasm").textContent!), {});
  run = engine(wasm.instance.exports);
  input("day").value = new Date().toISOString().slice(0, 10);
  forgetFix();
  tick();
  setInterval(tick, 500);
  try {
    const a = await db("atlas");
    if (a) mount(a);
    const o = await db("osm");
    if (o) say("streets", loadOsm(o) + " map features · © OpenStreetMap contributors");
  } catch {}
  if (!native && location.protocol !== "file:" && "serviceWorker" in navigator) {
    navigator.serviceWorker.addEventListener("message", (ev) => {
      if (ev.data?.type === "SKYSOLVE_SW_UPDATED") {
        location.reload();
      }
    });
    navigator.serviceWorker
      .register("./sw.js")
      .catch(() => say("msg", "Offline installation unavailable on this origin."));
  }
  await initScienceObservatory(Boolean(native));
}
init().catch((e) => message("Engine failed", err(e)));
