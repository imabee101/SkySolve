import CryptoKit
import Foundation
import WebKit

/// Cancellation-safe `WKURLSchemeHandler` serving `skysolve-map://app/*`:
/// 1. Serves bundled offline app shell (`index.html`, `maplibre-worker.js`, `rtl-text.js`) from `Bundle.main`.
/// 2. Proxies `/api/public/*` (vector MVT tiles, Mapterhorn 512px WebP terrain, SDF glyphs, @2x sprites,
///    forward/reverse FTS5 geocode, regional `.osm`/`.atlas` coverage, and `perception.bin` weights)
///    through `SkySolveTlsSession.shared` (pinned `appsynergy-root-ca.cer` trust anchor).
/// 3. Persists every fetched map asset & tile atomically in `Application Support/OfflineMapCache/`
///    (bounded 512 MiB LRU) so viewed cities, 3D buildings, terrain, and global basemaps render 100% offline.
final class MapAssetSchemeHandler: NSObject, WKURLSchemeHandler {
    private struct CacheMeta: Codable {
        let statusCode: Int
        let contentType: String
        let etag: String?
        let updatedAt: TimeInterval
    }

    /// Non-optional dictionary value wrapper so `activeTasks[key] = TaskEntry()` always inserts into `Dictionary`.
    private struct TaskEntry {
        var networkTask: URLSessionDataTask?
    }

    private static let maxDiskCacheBytes: Int64 = 512 * 1024 * 1024

    /// Valid 1x1 transparent RGBA PNG (67 bytes) so offline uncached sprite loads never fail `createImageBitmap`.
    private static let transparent1x1Png = Data([
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
        0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
        0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
        0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
        0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
        0x42, 0x60, 0x82,
    ])

    private let lock = NSLock()
    private var activeTasks: [ObjectIdentifier: TaskEntry] = [:]

    private let cacheDir: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("OfflineMapCache", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    private let pruneQueue = DispatchQueue(label: "app.skysolve.mapcache.prune", qos: .utility)
    private var writesSincePrune = 0

    private let serverOrigin: String = {
        let raw = (Bundle.main.object(forInfoDictionaryKey: "SkySolveDefaultDomain") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "https://skysolve.imabee.com"
        return (try? OidcAuthManager.normalizeDomainOrigin(raw.isEmpty ? "https://skysolve.imabee.com" : raw))
            ?? "https://skysolve.imabee.com"
    }()

    func webView(_ webView: WKWebView, start urlSchemeTask: WKURLSchemeTask) {
        let taskKey = ObjectIdentifier(urlSchemeTask)
        lock.lock()
        activeTasks[taskKey] = TaskEntry(networkTask: nil)
        lock.unlock()

        guard let reqUrl = urlSchemeTask.request.url else {
            finishWithErrorOnMain(urlSchemeTask, key: taskKey, code: 400, message: "Missing URL")
            return
        }

        let rawPath = reqUrl.path.isEmpty ? "/index.html" : reqUrl.path

        // 1. Static Bundled App Shell & Worker Scripts
        if let bundled = resolveBundledResource(path: rawPath) {
            guard let data = try? Data(contentsOf: bundled.url) else {
                finishWithErrorOnMain(urlSchemeTask, key: taskKey, code: 404, message: "Missing bundled resource")
                return
            }
            deliverOnMain(
                task: urlSchemeTask,
                key: taskKey,
                url: reqUrl,
                statusCode: 200,
                contentType: bundled.mimeType,
                data: data
            )
            return
        }

        if rawPath == "/manifest.webmanifest" {
            deliverOnMain(
                task: urlSchemeTask,
                key: taskKey,
                url: reqUrl,
                statusCode: 200,
                contentType: "application/manifest+json; charset=utf-8",
                data: Data("{\"name\":\"SkySolve\"}".utf8)
            )
            return
        }

        // 2. Public Map Tiles, Glyphs, Sprites, Gazetteer, Coverage & Perception Weights
        if rawPath.hasPrefix("/api/public/") {
            servePublicEndpoint(task: urlSchemeTask, key: taskKey, reqUrl: reqUrl, path: rawPath)
            return
        }

        // Clean empty JSON for any non-applicable web-only endpoints (e.g. /api/auth/session)
        deliverOnMain(
            task: urlSchemeTask,
            key: taskKey,
            url: reqUrl,
            statusCode: 200,
            contentType: "application/json; charset=utf-8",
            data: Data("{\"authenticated\":false}".utf8)
        )
    }

    func webView(_ webView: WKWebView, stop urlSchemeTask: WKURLSchemeTask) {
        let taskKey = ObjectIdentifier(urlSchemeTask)
        lock.lock()
        let entry = activeTasks.removeValue(forKey: taskKey)
        lock.unlock()
        entry?.networkTask?.cancel()
    }

    private func isActive(_ key: ObjectIdentifier) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeTasks[key] != nil
    }

    private func setNetworkTask(_ netTask: URLSessionDataTask, for key: ObjectIdentifier) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard activeTasks[key] != nil else { return false }
        activeTasks[key] = TaskEntry(networkTask: netTask)
        return true
    }

    private func clearActive(_ key: ObjectIdentifier) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeTasks.removeValue(forKey: key) != nil
    }

    private func resolveBundledResource(path: String) -> (url: URL, mimeType: String)? {
        let clean = (path == "/" || path == "/index.html") ? "index.html" : String(path.dropFirst())
        switch clean {
        case "index.html":
            guard let u = Bundle.main.url(forResource: "index", withExtension: "html") else { return nil }
            return (u, "text/html; charset=utf-8")
        case "maplibre-worker.js":
            guard let u = Bundle.main.url(forResource: "maplibre-worker", withExtension: "js") else { return nil }
            return (u, "application/javascript; charset=utf-8")
        case "rtl-text.js":
            guard let u = Bundle.main.url(forResource: "rtl-text", withExtension: "js") else { return nil }
            return (u, "application/javascript; charset=utf-8")
        case "icon.svg":
            guard let u = Bundle.main.url(forResource: "icon", withExtension: "svg") else { return nil }
            return (u, "image/svg+xml")
        default:
            return nil
        }
    }

    private func cacheFilePair(for cacheKey: String) -> (dataUrl: URL, metaUrl: URL) {
        let digest = SHA256.hash(data: Data(cacheKey.utf8)).map { String(format: "%02x", $0) }.joined()
        return (
            cacheDir.appendingPathComponent("\(digest).bin"),
            cacheDir.appendingPathComponent("\(digest).json")
        )
    }

    private func readDiskCache(for cacheKey: String) -> (data: Data, meta: CacheMeta)? {
        let (dataUrl, metaUrl) = cacheFilePair(for: cacheKey)
        guard let rawMeta = try? Data(contentsOf: metaUrl),
              let meta = try? JSONDecoder().decode(CacheMeta.self, from: rawMeta),
              let payload = try? Data(contentsOf: dataUrl) else {
            return nil
        }
        return (payload, meta)
    }

    private func writeDiskCache(for cacheKey: String, data: Data, meta: CacheMeta) {
        let (dataUrl, metaUrl) = cacheFilePair(for: cacheKey)
        guard let rawMeta = try? JSONEncoder().encode(meta) else { return }
        try? data.write(to: dataUrl, options: .atomic)
        try? rawMeta.write(to: metaUrl, options: .atomic)

        lock.lock()
        writesSincePrune += 1
        let shouldPrune = writesSincePrune >= 48
        if shouldPrune { writesSincePrune = 0 }
        lock.unlock()

        if shouldPrune {
            pruneQueue.async { [cacheDir] in
                Self.pruneDiskCacheIfNeeded(in: cacheDir)
            }
        }
    }

    private static func pruneDiskCacheIfNeeded(in dir: URL) {
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return }

        var binEntries: [(url: URL, mod: Date, size: Int64)] = []
        var totalBytes: Int64 = 0
        for u in urls where u.pathExtension == "bin" {
            let vals = try? u.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
            let sz = Int64(vals?.fileSize ?? 0)
            let mod = vals?.contentModificationDate ?? .distantPast
            totalBytes += sz
            binEntries.append((u, mod, sz))
        }

        guard totalBytes > maxDiskCacheBytes else { return }
        let target = Int64(Double(maxDiskCacheBytes) * 0.85)
        binEntries.sort { $0.mod < $1.mod }

        for item in binEntries {
            if totalBytes <= target { break }
            let metaUrl = item.url.deletingPathExtension().appendingPathExtension("json")
            try? FileManager.default.removeItem(at: item.url)
            try? FileManager.default.removeItem(at: metaUrl)
            totalBytes -= item.size
        }
    }

    private func servePublicEndpoint(
        task: WKURLSchemeTask,
        key: ObjectIdentifier,
        reqUrl: URL,
        path: String
    ) {
        let querySuffix = reqUrl.query.map { "?\($0)" } ?? ""
        let cacheKey = path + querySuffix
        let cached = readDiskCache(for: cacheKey)

        // Immutable glyphs & sprites: Cache-First (< 0.5 ms instant return)
        let isImmutableAsset = path.contains("/tiles/fonts/") || path.contains("/tiles/sprites/")
        if isImmutableAsset, let cached, cached.meta.statusCode == 200, !cached.data.isEmpty {
            deliverOnMain(
                task: task,
                key: key,
                url: reqUrl,
                statusCode: 200,
                contentType: cached.meta.contentType,
                data: cached.data
            )
            return
        }

        // Fresh vector/terrain tiles (< 24h old): return cached immediately
        let isMapTile = path.contains("/tiles/vector/") || path.contains("/tiles/terrain/")
        if isMapTile, let cached, (Date().timeIntervalSince1970 - cached.meta.updatedAt) < 86_400 {
            deliverOnMain(
                task: task,
                key: key,
                url: reqUrl,
                statusCode: cached.meta.statusCode,
                contentType: cached.meta.contentType,
                data: cached.data
            )
            return
        }

        guard let upstreamUrl = URL(string: serverOrigin + cacheKey) else {
            if let cached {
                deliverOnMain(
                    task: task,
                    key: key,
                    url: reqUrl,
                    statusCode: cached.meta.statusCode,
                    contentType: cached.meta.contentType,
                    data: cached.data
                )
            } else {
                finishWithErrorOnMain(task, key: key, code: 400, message: "Malformed upstream URL")
            }
            return
        }

        var netReq = URLRequest(url: upstreamUrl)
        netReq.httpMethod = "GET"
        netReq.timeoutInterval = 8
        if let etag = cached?.meta.etag, !etag.isEmpty {
            netReq.setValue(etag, forHTTPHeaderField: "If-None-Match")
        }

        let netTask = SkySolveTlsSession.shared.dataTask(with: netReq) { [weak self] data, resp, err in
            guard let self, self.isActive(key) else { return }

            if let http = resp as? HTTPURLResponse {
                if http.statusCode == 304, let cached {
                    self.deliverOnMain(
                        task: task,
                        key: key,
                        url: reqUrl,
                        statusCode: cached.meta.statusCode,
                        contentType: cached.meta.contentType,
                        data: cached.data
                    )
                    return
                }

                if http.statusCode == 200 || http.statusCode == 204 {
                    let body = data ?? Data()
                    let ct = http.value(forHTTPHeaderField: "Content-Type") ?? "application/octet-stream"
                    let etag = http.value(forHTTPHeaderField: "ETag")
                    if http.statusCode == 200 && !body.isEmpty {
                        self.writeDiskCache(
                            for: cacheKey,
                            data: body,
                            meta: CacheMeta(
                                statusCode: 200,
                                contentType: ct,
                                etag: etag,
                                updatedAt: Date().timeIntervalSince1970
                            )
                        )
                    }
                    self.deliverOnMain(
                        task: task,
                        key: key,
                        url: reqUrl,
                        statusCode: http.statusCode,
                        contentType: ct,
                        data: body
                    )
                    return
                }
            }

            // Offline / unreachable server fallback: serve persisted on-device cache or clean fallback
            if let cached {
                self.deliverOnMain(
                    task: task,
                    key: key,
                    url: reqUrl,
                    statusCode: cached.meta.statusCode,
                    contentType: cached.meta.contentType,
                    data: cached.data
                )
            } else if isMapTile {
                self.deliverOnMain(
                    task: task,
                    key: key,
                    url: reqUrl,
                    statusCode: 204,
                    contentType: "application/octet-stream",
                    data: Data()
                )
            } else if isImmutableAsset {
                if path.hasSuffix(".png") {
                    self.deliverOnMain(
                        task: task,
                        key: key,
                        url: reqUrl,
                        statusCode: 200,
                        contentType: "image/png",
                        data: Self.transparent1x1Png
                    )
                } else {
                    let fallbackBody = path.hasSuffix(".json") ? Data("{}".utf8) : Data()
                    let fallbackCt = path.hasSuffix(".json") ? "application/json" : "application/x-protobuf"
                    self.deliverOnMain(
                        task: task,
                        key: key,
                        url: reqUrl,
                        statusCode: 200,
                        contentType: fallbackCt,
                        data: fallbackBody
                    )
                }
            } else {
                self.finishWithErrorOnMain(
                    task,
                    key: key,
                    code: 503,
                    message: err?.localizedDescription ?? "Offline"
                )
            }
        }

        if setNetworkTask(netTask, for: key) {
            netTask.resume()
        }
    }

    private func deliverOnMain(
        task: WKURLSchemeTask,
        key: ObjectIdentifier,
        url: URL,
        statusCode: Int,
        contentType: String,
        data: Data
    ) {
        let block = { [weak self] in
            guard let self, self.clearActive(key) else { return }
            let headers: [String: String] = [
                "Content-Type": contentType,
                "Content-Length": "\(data.count)",
                "Access-Control-Allow-Origin": "*",
                "Cache-Control": "no-store",
            ]
            guard let resp = HTTPURLResponse(
                url: url,
                statusCode: statusCode,
                httpVersion: "HTTP/1.1",
                headerFields: headers
            ) else { return }
            task.didReceive(resp)
            if !data.isEmpty {
                task.didReceive(data)
            }
            task.didFinish()
        }
        if Thread.isMainThread {
            block()
        } else {
            DispatchQueue.main.async(execute: block)
        }
    }

    private func finishWithErrorOnMain(
        _ task: WKURLSchemeTask,
        key: ObjectIdentifier,
        code: Int,
        message: String
    ) {
        let block = { [weak self] in
            guard let self, self.clearActive(key) else { return }
            task.didFailWithError(
                NSError(domain: "SkySolveMapScheme", code: code, userInfo: [NSLocalizedDescriptionKey: message])
            )
        }
        if Thread.isMainThread {
            block()
        } else {
            DispatchQueue.main.async(execute: block)
        }
    }
}
