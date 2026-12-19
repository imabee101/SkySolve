import { existsSync } from "node:fs";
import { PNT_BIN } from "../config";

export interface GpuHardwareStatus {
  available: boolean;
  name: string | null;
  driver_version: string | null;
  temp_c: number | null;
  utilization_pct: number | null;
  memory_used_mib: number | null;
  memory_total_mib: number | null;
  power_w: number | null;
  pstate: string | null;
}

export interface CanonicalModelInspection {
  valid: boolean;
  bytes: number;
  flags: number;
  has_skydome_net: boolean;
  has_starpatch_net: boolean;
  has_imu_net: boolean;
  metrics: {
    skydome_hybrid_p95_deg: number;
    skydome_static_p95_deg: number;
    starpatch_f1: number;
    starpatch_static_f1: number;
    imu_vel_rmse_mps: number;
    imu_static_rmse_mps: number;
  };
}

export interface CanonicalPackInspection {
  device: string;
  lens_preset: string;
  weather_tag: string;
  auto_regime: string;
  width: number;
  height: number;
  focal_px: number;
  bit_depth: number;
  frames: number;
  imu_samples: number;
  imu_rate_hz: number;
  gyro_rms_rad_s: number;
  mag_norm_ut: number | null;
  pressure_hpa: number | null;
  point_sources: number;
  lunar_limb_detected: boolean;
  sky_coverage: number;
  rayleigh_b_r: number;
  dynamic_range_db: number;
  rgb_hist: [number[], number[], number[]];
  polar_dome: number[];
  measured_sun_az_deg: number | null;
  measured_sun_el_deg: number | null;
  true_sun_az_deg: number | null;
  true_sun_el_deg: number | null;
  sun_az_error_deg: number | null;
  pnt: Record<string, any>;
  ref_lat: number | null;
  ref_lon: number | null;
  eval_error_m: number | null;
  utc_error_s: number | null;
  ekf_nees_ratio: number | null;
}

export async function inspectSkyPackWithRust(
  skypackPath: string,
  modelPath?: string,
): Promise<{ ok: true; report: CanonicalPackInspection } | { ok: false; error: string }> {
  if (!existsSync(PNT_BIN)) {
    return { ok: false, error: `Solver binary missing at ${PNT_BIN}` };
  }
  const args = [PNT_BIN, "inspect", skypackPath];
  if (modelPath && existsSync(modelPath)) {
    args.push("--model", modelPath);
  }
  try {
    const proc = Bun.spawn(args, { stdout: "pipe", stderr: "pipe" });
    const [stdout, stderr, code] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);
    if (code !== 0) {
      return { ok: false, error: stderr.trim() || `skysolve_pnt exited with ${code}` };
    }
    const report = JSON.parse(stdout) as CanonicalPackInspection;
    return { ok: true, report };
  } catch (e: any) {
    return { ok: false, error: String(e?.message ?? e) };
  }
}

export async function inspectModelWithRust(
  modelPath?: string,
): Promise<CanonicalModelInspection | null> {
  if (!existsSync(PNT_BIN)) return null;
  const args = [PNT_BIN, "model-info"];
  if (modelPath && existsSync(modelPath)) args.push(modelPath);
  try {
    const proc = Bun.spawn(args, { stdout: "pipe", stderr: "pipe" });
    const [stdout, code] = await Promise.all([
      new Response(proc.stdout).text(),
      proc.exited,
    ]);
    if (code !== 0) return null;
    return JSON.parse(stdout) as CanonicalModelInspection;
  } catch {
    return null;
  }
}

let cachedGpu: { atMs: number; status: GpuHardwareStatus } | null = null;

export async function queryGpuHardware(): Promise<GpuHardwareStatus> {
  if (cachedGpu && Date.now() - cachedGpu.atMs < 4000) {
    return cachedGpu.status;
  }
  try {
    const proc = Bun.spawn(
      [
        "nvidia-smi",
        "--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,pstate",
        "--format=csv,noheader,nounits",
      ],
      { stdout: "pipe", stderr: "pipe" },
    );
    const [out, code] = await Promise.all([
      new Response(proc.stdout).text(),
      proc.exited,
    ]);
    if (code === 0 && out.trim()) {
      const parts = out
        .trim()
        .split(/\r?\n/)[0]
        .split(",")
        .map((s) => s.trim());
      const num = (v?: string) => {
        const n = Number(v);
        return Number.isFinite(n) ? n : null;
      };
      const status: GpuHardwareStatus = {
        available: true,
        name: parts[0] || null,
        driver_version: parts[1] || null,
        temp_c: num(parts[2]),
        utilization_pct: num(parts[3]),
        memory_used_mib: num(parts[4]),
        memory_total_mib: num(parts[5]),
        power_w: num(parts[6]),
        pstate: parts[7] || null,
      };
      cachedGpu = { atMs: Date.now(), status };
      return status;
    }
  } catch {}
  const fallback: GpuHardwareStatus = {
    available: false,
    name: null,
    driver_version: null,
    temp_c: null,
    utilization_pct: null,
    memory_used_mib: null,
    memory_total_mib: null,
    power_w: null,
    pstate: null,
  };
  cachedGpu = { atMs: Date.now(), status: fallback };
  return fallback;
}
