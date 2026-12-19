import {
  existsSync,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
} from "node:fs";
import { join } from "node:path";
import { CAPTURES_DIR } from "../config";
import {
  atomicWriteBytes,
  atomicWriteJson,
  sanitizeTag,
  sha256Hex,
} from "../http/response";
import { CanonicalPackInspection, inspectSkyPackWithRust } from "./engine";
import { publishServerEvent } from "./events";
import { currentModelMetadata } from "./training";

export interface CaptureSummaryStats {
  count: number;
  totalBytes: number;
  recent: string[];
}

export function getCaptureStats(): CaptureSummaryStats {
  try {
    const names = readdirSync(CAPTURES_DIR)
      .filter((f) => f.endsWith(".skypack") || f.endsWith(".dng"))
      .sort();
    let totalBytes = 0;
    for (const f of names) {
      try {
        totalBytes += statSync(join(CAPTURES_DIR, f)).size;
      } catch {}
    }
    return { count: names.length, totalBytes, recent: names.slice(-10) };
  } catch {
    return { count: 0, totalBytes: 0, recent: [] };
  }
}

export function listCaptureRecords(limit = 100): Array<Record<string, any>> {
  try {
    const entries = readdirSync(CAPTURES_DIR);
    const metaFiles = entries.filter((f) => f.endsWith(".meta.json"));
    const covered = new Set<string>();
    const records: Array<Record<string, any>> = [];

    for (const mf of metaFiles) {
      try {
        const raw = JSON.parse(readFileSync(join(CAPTURES_DIR, mf), "utf8"));
        const base = mf.slice(0, -".meta.json".length);
        const packFile = `${base}.skypack`;
        covered.add(packFile);
        if (typeof raw?.dng_file === "string") covered.add(raw.dng_file);

        records.push({
          file: packFile,
          kind: "skypack",
          sha256: raw.sha256 ?? null,
          bytes: raw.bytes ?? 0,
          dng_file: raw.dng_file ?? null,
          weather: raw.weather ?? "heavy_overcast",
          device: raw.device ?? "unknown",
          lens: raw.lens ?? "auto",
          frames: raw.frames ?? 1,
          imu_samples: raw.imu_samples ?? 0,
          uploaded_by: raw.uploaded_by ?? "operator",
          uploaded_at: raw.uploaded_at ?? null,
          blind_eval: raw.blind_eval ?? null,
          inspection: raw.inspection ?? null,
          client_telemetry: raw.client_telemetry ?? null,
        });
      } catch {}
    }

    for (const f of entries) {
      if ((!f.endsWith(".skypack") && !f.endsWith(".dng")) || covered.has(f)) continue;
      try {
        const st = statSync(join(CAPTURES_DIR, f));
        const kind = f.endsWith(".dng") ? "dng" : "skypack";
        const dash = f.indexOf("-");
        records.push({
          file: f,
          kind,
          sha256: null,
          bytes: st.size,
          dng_file: kind === "dng" ? f : null,
          weather: dash > 0 ? f.slice(0, dash) : kind,
          device: kind === "dng" ? "RAW DNG" : "unknown",
          lens: kind === "dng" ? "bayer_raw" : "auto",
          frames: 1,
          imu_samples: 0,
          uploaded_by: "operator",
          uploaded_at: st.mtime.toISOString(),
          blind_eval: null,
          inspection: null,
          client_telemetry: null,
        });
      } catch {}
    }

    records.sort((a, b) =>
      String(b.uploaded_at || "").localeCompare(String(a.uploaded_at || "")),
    );
    return records.slice(0, limit);
  } catch {
    return [];
  }
}

function quantile(sorted: number[], q: number): number | null {
  if (sorted.length === 0) return null;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  const val =
    sorted[base + 1] !== undefined
      ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
      : sorted[base];
  return Number(val.toFixed(1));
}

export function computeDatasetMetrics(captures: Array<Record<string, any>>) {
  const errorsM: number[] = [];
  const utcErrorsS: number[] = [];
  const neesRatios: number[] = [];
  let fixCount = 0;

  const byRegime = new Map<
    string,
    { regime: string; count: number; fixes: number; errors: number[] }
  >();

  const chronological = [...captures].sort((a, b) =>
    String(a.uploaded_at || "").localeCompare(String(b.uploaded_at || "")),
  );
  const series: Array<{
    file: string;
    ts: string | null;
    regime: string;
    has_fix: boolean;
    err_m: number | null;
    std_m: number | null;
    utc_err_s: number | null;
    lat: number | null;
    lon: number | null;
    ref_lat: number | null;
    ref_lon: number | null;
  }> = [];

  for (const c of chronological) {
    const ev = c.blind_eval || {};
    const insp: Partial<CanonicalPackInspection> = c.inspection || {};
    const regime = String(insp.auto_regime || c.weather || "unknown");

    if (ev.has_global_fix) fixCount++;
    const errM =
      typeof ev.eval_error_m === "number" && Number.isFinite(ev.eval_error_m)
        ? ev.eval_error_m
        : null;
    const stdM =
      typeof ev.horiz_std_m === "number" && Number.isFinite(ev.horiz_std_m)
        ? ev.horiz_std_m
        : null;
    const utcErr =
      typeof insp.utc_error_s === "number" && Number.isFinite(insp.utc_error_s)
        ? insp.utc_error_s
        : null;

    if (errM !== null) errorsM.push(errM);
    if (utcErr !== null) utcErrorsS.push(utcErr);
    if (typeof insp.ekf_nees_ratio === "number" && Number.isFinite(insp.ekf_nees_ratio)) {
      neesRatios.push(insp.ekf_nees_ratio);
    }

    const bucket = byRegime.get(regime) || { regime, count: 0, fixes: 0, errors: [] };
    bucket.count++;
    if (ev.has_global_fix) bucket.fixes++;
    if (errM !== null) bucket.errors.push(errM);
    byRegime.set(regime, bucket);

    series.push({
      file: String(c.file),
      ts: c.uploaded_at ?? null,
      regime,
      has_fix: Boolean(ev.has_global_fix),
      err_m: errM,
      std_m: stdM,
      utc_err_s: utcErr,
      lat: typeof ev.lat === "number" ? ev.lat : null,
      lon: typeof ev.lon === "number" ? ev.lon : null,
      ref_lat: typeof insp.ref_lat === "number" ? insp.ref_lat : null,
      ref_lon: typeof insp.ref_lon === "number" ? insp.ref_lon : null,
    });
  }

  errorsM.sort((a, b) => a - b);
  utcErrorsS.sort((a, b) => a - b);
  neesRatios.sort((a, b) => a - b);

  return {
    total_captures: captures.length,
    evaluated_count: errorsM.length,
    global_fix_rate:
      captures.length > 0 ? Number((fixCount / captures.length).toFixed(3)) : null,
    cep50_m: quantile(errorsM, 0.5),
    cep90_m: quantile(errorsM, 0.9),
    utc_median_err_s: quantile(utcErrorsS, 0.5),
    ekf_nees_median: quantile(neesRatios, 0.5),
    regimes: [...byRegime.values()].map((b) => {
      b.errors.sort((x, y) => x - y);
      return {
        regime: b.regime,
        count: b.count,
        fix_rate: Number((b.fixes / Math.max(1, b.count)).toFixed(3)),
        cep50_m: quantile(b.errors, 0.5),
        cep90_m: quantile(b.errors, 0.9),
      };
    }),
    series: series.slice(-120),
  };
}

export async function ingestSkyPackPayload(opts: {
  skypackBytes: Uint8Array;
  dngBytes: Uint8Array | null;
  expectedSha?: string;
  weatherHint?: string;
  clientTelemetry: Record<string, any> | null;
  username: string;
  subject: string;
  issuer: string;
}): Promise<
  | { ok: true; status: 200; body: Record<string, any> }
  | { ok: false; status: number; error: string; error_description: string }
> {
  if (opts.skypackBytes.length < 28) {
    return {
      ok: false,
      status: 400,
      error: "invalid_skypack",
      error_description: "SKYPACK1 payload truncated (< 28 bytes)",
    };
  }
  const magic = new TextDecoder().decode(opts.skypackBytes.subarray(0, 8));
  if (magic !== "SKYPACK1") {
    return {
      ok: false,
      status: 400,
      error: "invalid_skypack",
      error_description: "Missing SKYPACK1 header magic",
    };
  }

  const actualSha = sha256Hex(opts.skypackBytes);
  if (opts.expectedSha && opts.expectedSha !== actualSha) {
    return {
      ok: false,
      status: 422,
      error: "integrity_mismatch",
      error_description: "SHA-256 checksum mismatch",
    };
  }

  const contentId = actualSha.slice(0, 24);
  const stagingPath = join(CAPTURES_DIR, `.staging-${contentId}.skypack`);
  atomicWriteBytes(stagingPath, opts.skypackBytes, 0o600);

  // Canonical validation, radiometry & zero-trust blind PNT evaluation in Rust
  const activeModel = currentModelMetadata();
  const inspected = await inspectSkyPackWithRust(stagingPath, activeModel?.path);
  if (!inspected.ok) {
    try {
      unlinkSync(stagingPath);
    } catch {}
    return {
      ok: false,
      status: 400,
      error: "invalid_skypack",
      error_description: inspected.error,
    };
  }

  const rep = inspected.report;
  const rawHint = (opts.weatherHint || "").trim();
  const resolvedRegime = sanitizeTag(
    rawHint && rawHint !== "auto" && rawHint !== "field"
      ? rawHint
      : String(opts.clientTelemetry?.auto_regime || rep.auto_regime || "heavy_overcast"),
    "heavy_overcast",
  );

  const baseName = `${resolvedRegime}-${contentId}`;
  const packPath = join(CAPTURES_DIR, `${baseName}.skypack`);
  const deduplicated = existsSync(packPath);

  if (deduplicated) {
    try {
      unlinkSync(stagingPath);
    } catch {}
  } else {
    renameSync(stagingPath, packPath);
  }

  let dngFile: string | null = null;
  if (opts.dngBytes && opts.dngBytes.length >= 16) {
    const mark = new TextDecoder("latin1").decode(opts.dngBytes.subarray(0, 2));
    if (mark !== "II" && mark !== "MM") {
      if (!deduplicated) {
        try {
          unlinkSync(packPath);
        } catch {}
      }
      return {
        ok: false,
        status: 400,
        error: "invalid_dng",
        error_description: "Invalid TIFF/DNG byte-order mark",
      };
    }
    dngFile = `${baseName}.dng`;
    const dngPath = join(CAPTURES_DIR, dngFile);
    if (!existsSync(dngPath)) {
      atomicWriteBytes(dngPath, opts.dngBytes, 0o600);
    }
  }

  const blindEval = {
    ok: true,
    has_global_fix: Boolean(rep.pnt?.has_global_fix),
    lat: rep.pnt?.lat ?? null,
    lon: rep.pnt?.lon ?? null,
    utc: rep.pnt?.utc ?? null,
    horiz_std_m: rep.pnt?.horiz_std_m ?? null,
    time_std_s: rep.pnt?.time_std_s ?? null,
    source: rep.pnt?.last_source ?? null,
    eval_error_m: rep.eval_error_m,
    nmea: rep.pnt?.nmea ?? null,
  };

  const uploadedAt = new Date().toISOString();
  const metaRecord = {
    sha256: actualSha,
    bytes: opts.skypackBytes.length,
    dng_file: dngFile,
    weather: resolvedRegime,
    device: rep.device,
    lens: opts.clientTelemetry?.active_sky_camera || rep.lens_preset,
    frames: rep.frames,
    imu_samples: rep.imu_samples,
    uploaded_by: opts.username,
    subject: opts.subject,
    issuer: opts.issuer,
    uploaded_at: uploadedAt,
    blind_eval: blindEval,
    inspection: rep,
    client_telemetry: opts.clientTelemetry,
  };

  atomicWriteJson(join(CAPTURES_DIR, `${baseName}.meta.json`), metaRecord);
  const stats = getCaptureStats();

  publishServerEvent("capture_ingested", {
    file: `${baseName}.skypack`,
    weather: resolvedRegime,
    captures_count: stats.count,
    eval_error_m: blindEval.eval_error_m,
    has_global_fix: blindEval.has_global_fix,
  });

  return {
    ok: true,
    status: 200,
    body: {
      ok: true,
      sha256: actualSha,
      deduplicated,
      saved_file: `${baseName}.skypack`,
      dng_file: dngFile,
      bytes: opts.skypackBytes.length,
      captures_count: stats.count,
      auto_regime: resolvedRegime,
      blind_eval: blindEval,
    },
  };
}

export function ingestRawDngPayload(opts: {
  dngBytes: Uint8Array;
  expectedSha?: string;
  weatherHint?: string;
}):
  | { ok: true; body: Record<string, any> }
  | { ok: false; status: number; error: string } {
  if (opts.dngBytes.length < 16) {
    return { ok: false, status: 400, error: "DNG payload too small" };
  }
  const tag = new TextDecoder("latin1").decode(opts.dngBytes.subarray(0, 2));
  if (tag !== "II" && tag !== "MM") {
    return { ok: false, status: 400, error: "Expected TIFF/DNG byte-order mark" };
  }
  const actualSha = sha256Hex(opts.dngBytes);
  if (opts.expectedSha && opts.expectedSha !== actualSha) {
    return { ok: false, status: 422, error: "integrity_mismatch" };
  }
  const weather = sanitizeTag(opts.weatherHint || "raw_dng", "raw_dng");
  const fileName = `${weather}-${actualSha.slice(0, 24)}.dng`;
  const fullPath = join(CAPTURES_DIR, fileName);
  if (!existsSync(fullPath)) {
    atomicWriteBytes(fullPath, opts.dngBytes, 0o600);
  }
  const stats = getCaptureStats();
  publishServerEvent("capture_ingested", {
    file: fileName,
    weather,
    captures_count: stats.count,
  });
  return {
    ok: true,
    body: {
      ok: true,
      sha256: actualSha,
      saved_file: fileName,
      bytes: opts.dngBytes.length,
      captures_count: stats.count,
    },
  };
}

export function isValidCaptureFileName(fileName: string): boolean {
  return (
    /^[a-zA-Z0-9._-]{3,120}\.(skypack|dng)$/.test(fileName) &&
    !fileName.includes("..") &&
    !fileName.startsWith(".")
  );
}

export function getCaptureRecordByFile(
  fileName: string,
): Record<string, any> | null {
  if (!isValidCaptureFileName(fileName)) return null;
  const all = listCaptureRecords(500);
  return all.find((c) => c.file === fileName) ?? null;
}

export function deleteCaptureRecordByFile(fileName: string): boolean {
  if (!isValidCaptureFileName(fileName)) return false;
  const targetPath = join(CAPTURES_DIR, fileName);
  const base = fileName.replace(/\.(skypack|dng)$/, "");
  const metaPath = join(CAPTURES_DIR, `${base}.meta.json`);

  let existed = false;
  if (existsSync(metaPath)) {
    try {
      const meta = JSON.parse(readFileSync(metaPath, "utf8"));
      if (
        typeof meta?.dng_file === "string" &&
        isValidCaptureFileName(meta.dng_file)
      ) {
        const dngPath = join(CAPTURES_DIR, meta.dng_file);
        if (existsSync(dngPath)) unlinkSync(dngPath);
      }
    } catch {}
    try {
      unlinkSync(metaPath);
      existed = true;
    } catch {}
  }
  if (existsSync(targetPath)) {
    try {
      unlinkSync(targetPath);
      existed = true;
    } catch {}
  }
  if (existed) {
    publishServerEvent("capture_ingested", {
      deleted: fileName,
      captures_count: getCaptureStats().count,
    });
  }
  return existed;
}
