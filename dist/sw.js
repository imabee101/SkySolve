const version = "sky-338c15thirirg";
const shellAssets = ["./", "./index.html", "./manifest.webmanifest", "./icon.svg"];
const spaPaths = new Set(["/", "/index.html", "/dashboard", "/login", "/oauth/callback"]);

self.addEventListener("install", (e) =>
  e.waitUntil(
    caches
      .open(version)
      .then((c) => c.addAll(shellAssets))
      .then(() => self.skipWaiting()),
  ),
);

self.addEventListener("activate", (e) =>
  e.waitUntil(
    caches
      .keys()
      .then(async (keys) => {
        const stale = keys.filter((k) => k.startsWith("sky-") && k !== version);
        await Promise.all(stale.map((k) => caches.delete(k)));
        await self.clients.claim();
        if (stale.length > 0) {
          const wins = await self.clients.matchAll({ type: "window" });
          for (const w of wins) {
            w.postMessage({ type: "SKYSOLVE_SW_UPDATED" });
          }
        }
      }),
  ),
);

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const u = new URL(req.url);
  if (u.origin !== self.location.origin) return;
  if (
    u.pathname.startsWith("/api/") ||
    u.pathname.startsWith("/oauth/") ||
    u.pathname.startsWith("/.well-known/") ||
    u.pathname === "/healthz" ||
    u.pathname === "/ca.mobileconfig"
  ) {
    if (u.pathname === "/oauth/callback") {
      // SPA callback route falls through below
    } else {
      return;
    }
  }

  if (spaPaths.has(u.pathname)) {
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok && (u.pathname === "/" || u.pathname === "/index.html")) {
            const copy = res.clone();
            caches.open(version).then((c) => c.put("./index.html", copy)).catch(() => {});
          }
          return res;
        })
        .catch(() =>
          caches
            .open(version)
            .then((c) => c.match("./index.html"))
            .then((r) => r || new Response("Offline", { status: 503 })),
        ),
    );
    return;
  }

  if (u.pathname === "/manifest.webmanifest" || u.pathname === "/icon.svg") {
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(version).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() =>
          caches
            .open(version)
            .then((c) => c.match(req))
            .then((r) => r || new Response("Offline", { status: 503 })),
        ),
    );
  }
});
