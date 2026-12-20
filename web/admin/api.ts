import { sha256Hex } from "../shared/http";

export class AdminAuthError extends Error {
  public readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function adminFetch(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const res = await fetch(path, {
    ...init,
    credentials: "same-origin",
  });
  if (res.status === 401 || res.status === 403) {
    const body = await res.json().catch(() => ({}));
    throw new AdminAuthError(
      res.status,
      body?.error_description ||
        (res.status === 403
          ? "Administrator privileges required."
          : "Authentication required."),
    );
  }
  return res;
}

export async function fetchAdminOverview(): Promise<Record<string, any>> {
  const res = await adminFetch("/api/admin/overview", {
    headers: { Accept: "application/json" },
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
  return data;
}

export async function uploadAdminCapture(
  bytes: Uint8Array,
  isDng: boolean,
): Promise<Record<string, any>> {
  const digest = await sha256Hex(bytes);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const endpoint = isDng
    ? "/api/admin/captures/dng"
    : "/api/admin/captures/skypack";
  const res = await adminFetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-SkySolve-Content-SHA256": digest,
      "Idempotency-Key": digest,
      "X-SkySolve-Weather": "auto",
    },
    body: copy.buffer,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
  return data;
}

export async function deleteAdminCapture(fileName: string): Promise<void> {
  const res = await adminFetch(
    `/api/admin/captures/${encodeURIComponent(fileName)}`,
    { method: "DELETE" },
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
}

export async function triggerAdminRetrain(): Promise<Record<string, any>> {
  const res = await adminFetch("/api/admin/training/retrain", {
    method: "POST",
  });
  const data = await res.json();
  if (!res.ok && res.status !== 202) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
  return data;
}

export async function activateAdminModel(sha256: string): Promise<void> {
  const res = await adminFetch("/api/admin/models/activate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sha256 }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
}

export async function downloadAdminModel(): Promise<void> {
  const res = await adminFetch("/api/admin/models/download");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "perception.bin";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2500);
}

export async function uploadAdminLayer(
  kind: "osm" | "atlas" | "pmtiles",
  name: string,
  bytes: Uint8Array,
): Promise<Record<string, any>> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const endpoint =
    kind === "osm"
      ? "/api/admin/layers/osm"
      : kind === "pmtiles"
        ? "/api/admin/layers/pmtiles"
        : "/api/admin/layers/atlas";
  const res = await adminFetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-SkySolve-Layer-Name": name,
    },
    body: copy.buffer,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
  return data;
}

export async function deleteAdminLayer(layerId: string): Promise<void> {
  const res = await adminFetch(
    `/api/admin/layers/${encodeURIComponent(layerId)}`,
    { method: "DELETE" },
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
}

export async function fetchAdminUsers(): Promise<Record<string, any>> {
  const res = await adminFetch("/api/admin/users", {
    headers: { Accept: "application/json" },
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
  return data;
}

export async function upsertAdminUser(
  username: string,
  password: string,
  role: "admin" | "contributor",
): Promise<void> {
  const res = await adminFetch("/api/admin/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password, role }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
}

export async function setAdminUserStatus(
  username: string,
  disabled: boolean,
): Promise<void> {
  const res = await adminFetch("/api/admin/users/status", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, disabled }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
}

export async function rotateAdminJwks(): Promise<string> {
  const res = await adminFetch("/api/admin/keys/rotate", { method: "POST" });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error_description || data?.error || `HTTP ${res.status}`);
  }
  return String(data.active_kid || "");
}

export function subscribeAdminEvents(
  onUpdate: () => void,
  onStateChange?: (connected: boolean) => void,
): () => void {
  const es = new EventSource("/api/admin/events", { withCredentials: true });
  es.addEventListener("ready", () => onStateChange?.(true));
  es.addEventListener("open", () => onStateChange?.(true));
  es.addEventListener("error", () => onStateChange?.(false));
  for (const evt of [
    "capture_ingested",
    "training_job_updated",
    "model_updated",
    "coverage_updated",
  ]) {
    es.addEventListener(evt, () => onUpdate());
  }
  return () => es.close();
}
