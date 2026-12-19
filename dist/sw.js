const version = "sky-15qktk237rtbv";
const shellAssets = ["/", "/index.html", "/manifest.webmanifest", "/icon.svg"];
const consumerPaths = new Set(["/", "/index.html", "/oauth/callback"]);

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
    caches.keys().then(async (keys) => {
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

  // Never cache Admin Console, API, OIDC, or PKI routes in the consumer Service Worker
  if (
    u.pathname === "/admin" ||
    u.pathname.startsWith("/admin/") ||
    u.pathname.startsWith("/api/") ||
    (u.pathname.startsWith("/oauth/") && u.pathname !== "/oauth/callback") ||
    u.pathname.startsWith("/.well-known/") ||
    u.pathname === "/healthz" ||
    u.pathname === "/ca.mobileconfig"
  ) {
    return;
  }

  if (consumerPaths.has(u.pathname)) {
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok && (u.pathname === "/" || u.pathname === "/index.html")) {
            const copy = res.clone();
            caches
              .open(version)
              .then((c) => c.put("/index.html", copy))
              .catch(() => {});
          }
          return res;
        })
        .catch(() =>
          caches
            .open(version)
            .then((c) => c.match("/index.html"))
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
            caches
              .open(version)
              .then((c) => c.put(req, copy))
              .catch(() => {});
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
