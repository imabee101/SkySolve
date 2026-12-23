const version = "sky-d7tqrhq00c1l";
const tileCacheName = "sky-tiles-v1";
const MAX_CACHED_TILES = 1000;

const shellAssets = [
  "/",
  "/index.html",
  "/maplibre-worker.js",
  "/rtl-text.js",
  "/manifest.webmanifest",
  "/icon.svg",
];
const consumerPaths = new Set(["/", "/index.html", "/oauth/callback"]);
const staticAssetPaths = new Set([
  "/maplibre-worker.js",
  "/rtl-text.js",
  "/manifest.webmanifest",
  "/icon.svg",
]);

async function trimTileCache(cache) {
  try {
    const keys = await cache.keys();
    if (keys.length > MAX_CACHED_TILES) {
      const dropCount = keys.length - MAX_CACHED_TILES + 64;
      await Promise.all(keys.slice(0, dropCount).map((k) => cache.delete(k)));
    }
  } catch {}
}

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
      const stale = keys.filter(
        (k) => k.startsWith("sky-") && k !== version && k !== tileCacheName,
      );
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

  // Offline-capable public vector tiles, Mapterhorn terrain DEM, SDF fonts & retina sprites
  if (u.pathname.startsWith("/api/public/tiles/")) {
    const isImmutableAsset =
      u.pathname.includes("/fonts/") || u.pathname.includes("/sprites/");
    if (isImmutableAsset) {
      e.respondWith(
        caches.open(tileCacheName).then(async (cache) => {
          const hit = await cache.match(req);
          if (hit) return hit;
          try {
            const res = await fetch(req);
            if (res.status === 200) {
              cache.put(req, res.clone()).then(() => trimTileCache(cache));
            }
            return res;
          } catch {
            return new Response("", { status: 200 });
          }
        }),
      );
      return;
    }

    // Vector MVT & Terrain WebP: serve cached immediately offline or revalidate online
    e.respondWith(
      caches.open(tileCacheName).then(async (cache) => {
        try {
          const res = await fetch(req);
          if (res.status === 200) {
            cache.put(req, res.clone()).then(() => trimTileCache(cache));
          }
          return res;
        } catch {
          const hit = await cache.match(req);
          return hit || new Response(null, { status: 204 });
        }
      }),
    );
    return;
  }

  // Never cache Admin Console, authenticated API, OIDC, or PKI routes in the consumer Service Worker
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

  if (staticAssetPaths.has(u.pathname)) {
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
