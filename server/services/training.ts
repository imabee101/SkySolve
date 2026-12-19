import {
  copyFileSync,
  existsSync,
  readdirSync,
  readFileSync,
  statSync,
} from "node:fs";
import { join } from "node:path";
import { randomBytes } from "node:crypto";
import {
  CAPTURES_DIR,
  DEFAULT_MODEL_PATH,
  JOBS_DIR,
  MODELS_DIR,
  TRAIN_BIN,
} from "../config";
import { atomicWriteJson, logEvent, sha256Hex } from "../http/response";
import { getCaptureStats } from "./captures";
import { publishServerEvent } from "./events";

export interface TrainingJobRecord {
  job_id: string;
  status: "running" | "succeeded" | "failed";
  triggered_by: string;
  subject: string;
  started_at: string;
  finished_at: string | null;
  exit_code: number | null;
  captures_ingested: number;
  model_sha256: string | null;
  summary: string;
}

export interface ModelArtifactInfo {
  path: string;
  sha256: string;
  bytes: number;
  updated_at: string;
  job_id?: string;
}

let activeJobId: string | null = null;

export function getActiveJobId(): string | null {
  return activeJobId;
}

export function listJobs(limit = 25): TrainingJobRecord[] {
  try {
    const files = readdirSync(JOBS_DIR)
      .filter((f) => f.endsWith(".json"))
      .sort()
      .reverse()
      .slice(0, limit);
    const out: TrainingJobRecord[] = [];
    for (const f of files) {
      try {
        out.push(JSON.parse(readFileSync(join(JOBS_DIR, f), "utf8")));
      } catch {}
    }
    return out;
  } catch {
    return [];
  }
}

export function readLatestJob(): TrainingJobRecord | null {
  return listJobs(1)[0] ?? null;
}

export function readJobById(jobId: string): TrainingJobRecord | null {
  if (!/^job_[a-zA-Z0-9_-]{4,48}$/.test(jobId)) return null;
  const p = join(JOBS_DIR, `${jobId}.json`);
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, "utf8")) as TrainingJobRecord;
  } catch {
    return null;
  }
}

export function currentModelMetadata(): ModelArtifactInfo | null {
  const latestMetaPath = join(MODELS_DIR, "latest.json");
  if (existsSync(latestMetaPath)) {
    try {
      const m = JSON.parse(readFileSync(latestMetaPath, "utf8"));
      if (typeof m?.path === "string" && existsSync(m.path)) {
        return m as ModelArtifactInfo;
      }
    } catch {}
  }
  if (existsSync(DEFAULT_MODEL_PATH)) {
    const buf = readFileSync(DEFAULT_MODEL_PATH);
    const st = statSync(DEFAULT_MODEL_PATH);
    return {
      path: DEFAULT_MODEL_PATH,
      sha256: sha256Hex(buf),
      bytes: buf.length,
      updated_at: st.mtime.toISOString(),
    };
  }
  return null;
}

export function listModelArtifacts(): ModelArtifactInfo[] {
  const items: ModelArtifactInfo[] = [];
  const seenShas = new Set<string>();
  const cur = currentModelMetadata();
  if (cur) {
    items.push(cur);
    seenShas.add(cur.sha256);
  }
  try {
    const files = readdirSync(MODELS_DIR)
      .filter((f) => f.endsWith(".bin"))
      .sort()
      .reverse();
    for (const f of files) {
      const p = join(MODELS_DIR, f);
      try {
        const buf = readFileSync(p);
        const sha = sha256Hex(buf);
        if (seenShas.has(sha)) continue;
        seenShas.add(sha);
        const st = statSync(p);
        items.push({
          path: p,
          sha256: sha,
          bytes: buf.length,
          updated_at: st.mtime.toISOString(),
        });
      } catch {}
    }
  } catch {}
  if (existsSync(DEFAULT_MODEL_PATH)) {
    try {
      const buf = readFileSync(DEFAULT_MODEL_PATH);
      const sha = sha256Hex(buf);
      if (!seenShas.has(sha)) {
        const st = statSync(DEFAULT_MODEL_PATH);
        items.push({
          path: DEFAULT_MODEL_PATH,
          sha256: sha,
          bytes: buf.length,
          updated_at: st.mtime.toISOString(),
        });
      }
    } catch {}
  }
  return items;
}

export function activateModelBySha(sha256: string): ModelArtifactInfo | null {
  const clean = sha256.trim().toLowerCase();
  if (!/^[a-f0-9]{12,64}$/.test(clean)) return null;
  const match = listModelArtifacts().find((m) => m.sha256.startsWith(clean));
  if (!match || !existsSync(match.path)) return null;
  const active: ModelArtifactInfo = {
    path: match.path,
    sha256: match.sha256,
    bytes: match.bytes,
    updated_at: new Date().toISOString(),
  };
  atomicWriteJson(join(MODELS_DIR, "latest.json"), active);
  publishServerEvent("model_updated", active);
  return active;
}

export function startRetrainJob(
  triggeredBy: string,
  subject: string,
): TrainingJobRecord {
  const jobId = `job_${Date.now()}_${randomBytes(4).toString("hex")}`;
  const stats = getCaptureStats();
  const record: TrainingJobRecord = {
    job_id: jobId,
    status: "running",
    triggered_by: triggeredBy,
    subject,
    started_at: new Date().toISOString(),
    finished_at: null,
    exit_code: null,
    captures_ingested: stats.count,
    model_sha256: null,
    summary: "Running CUDA PTX fine-tuning on ingested captures…",
  };
  const jobPath = join(JOBS_DIR, `${jobId}.json`);
  atomicWriteJson(jobPath, record);
  activeJobId = jobId;
  publishServerEvent("training_job_updated", record);

  (async () => {
    try {
      if (!existsSync(TRAIN_BIN)) {
        throw new Error(`Pre-compiled trainer binary missing at ${TRAIN_BIN}`);
      }
      const proc = Bun.spawn([TRAIN_BIN, "--ingest", CAPTURES_DIR], {
        stdout: "pipe",
        stderr: "pipe",
      });
      const [out, err, code] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);

      record.exit_code = code;
      record.finished_at = new Date().toISOString();
      record.summary = `${out}\n${err}`.trim().slice(-4000);

      if (code === 0 && existsSync(DEFAULT_MODEL_PATH)) {
        const modelBuf = readFileSync(DEFAULT_MODEL_PATH);
        const digest = sha256Hex(modelBuf);
        const versionedPath = join(
          MODELS_DIR,
          `perception-${digest.slice(0, 16)}.bin`,
        );
        copyFileSync(DEFAULT_MODEL_PATH, versionedPath);
        atomicWriteJson(join(MODELS_DIR, "latest.json"), {
          path: versionedPath,
          sha256: digest,
          bytes: modelBuf.length,
          job_id: jobId,
          updated_at: record.finished_at,
        });
        record.status = "succeeded";
        record.model_sha256 = digest;
        logEvent("info", "training_job_succeeded", {
          job_id: jobId,
          model_sha256: digest,
        });
      } else {
        record.status = "failed";
        logEvent("error", "training_job_failed", { job_id: jobId, exit_code: code });
      }
    } catch (e: any) {
      record.status = "failed";
      record.exit_code = -1;
      record.finished_at = new Date().toISOString();
      record.summary = String(e?.message ?? e);
      logEvent("error", "training_job_exception", {
        job_id: jobId,
        error: record.summary,
      });
    } finally {
      atomicWriteJson(jobPath, record);
      activeJobId = null;
      publishServerEvent("training_job_updated", record);
    }
  })();

  return record;
}
