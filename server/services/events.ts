type Listener = (chunk: Uint8Array) => void;

const listeners = new Set<Listener>();
const enc = new TextEncoder();

export function publishServerEvent(event: string, data: unknown): void {
  if (listeners.size === 0) return;
  const msg = enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  for (const fn of listeners) {
    try {
      fn(msg);
    } catch {}
  }
}

export function openSseStream(
  req: Request,
  isHttps: boolean,
  cors: Record<string, string>,
): Response {
  let listener: Listener | null = null;
  let pingTimer: ReturnType<typeof setInterval> | null = null;

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(enc.encode(`event: ready\ndata: {"ok":true}\n\n`));
      listener = (chunk) => controller.enqueue(chunk);
      listeners.add(listener);
      pingTimer = setInterval(() => {
        try {
          controller.enqueue(enc.encode(`: keepalive\n\n`));
        } catch {}
      }, 20_000);

      req.signal.addEventListener("abort", () => {
        if (listener) listeners.delete(listener);
        if (pingTimer) clearInterval(pingTimer);
        try {
          controller.close();
        } catch {}
      });
    },
    cancel() {
      if (listener) listeners.delete(listener);
      if (pingTimer) clearInterval(pingTimer);
    },
  });

  const headers: Record<string, string> = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Content-Type-Options": "nosniff",
    ...cors,
  };
  if (isHttps) {
    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains";
  }
  return new Response(stream, { status: 200, headers });
}
