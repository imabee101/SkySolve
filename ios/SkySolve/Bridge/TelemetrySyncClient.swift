import CryptoKit
import Foundation
import Network

/// Silent background HTTPS synchronization client for SkySolve on iOS:
/// - Connects automatically to `SkySolveDefaultDomain` (`https://skysolve.imabee.com`)
/// - Authenticates via `OidcAuthManager` (Authorization Code + S256 PKCE + Keychain + single-flight refresh)
/// - Queues offline packets in `Application Support/PendingTelemetry/` and flushes automatically via `NWPathMonitor`.
@MainActor
final class TelemetrySyncClient: ObservableObject {
    struct ServerStatus: Codable {
        let ok: Bool
        let authenticated_user: String?
        let role: String?
    }

    let oidc = OidcAuthManager()
    let domain: String

    @Published private(set) var connected = false
    @Published private(set) var authenticatedUser: String?
    @Published private(set) var isSyncing = false

    private let monitor = NWPathMonitor()
    private let monitorQueue = DispatchQueue(label: "app.skysolve.netmonitor", qos: .utility)

    private let pendingDir: URL = {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = appSupport.appendingPathComponent("PendingTelemetry", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    init() {
        let configured = (Bundle.main.object(forInfoDictionaryKey: "SkySolveDefaultDomain") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "https://skysolve.imabee.com"
        self.domain = configured.isEmpty ? "https://skysolve.imabee.com" : configured
        oidc.loadSavedSession(for: self.domain)
        self.authenticatedUser = oidc.signedInUsername

        monitor.pathUpdateHandler = { [weak self] path in
            guard path.status == .satisfied else { return }
            Task { @MainActor [weak self] in
                guard let self, self.oidc.isSignedIn else { return }
                await self.flushPendingQueue()
            }
        }
        monitor.start(queue: monitorQueue)
    }

    deinit {
        monitor.cancel()
    }

    private func endpoint(_ path: String) throws -> URL {
        let origin = try OidcAuthManager.normalizeDomainOrigin(domain)
        guard let url = URL(string: origin + path) else {
            throw NSError(domain: "SkySolveSync", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid endpoint URL"])
        }
        return url
    }

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func performAuthenticated(_ buildRequest: () throws -> URLRequest) async throws -> (Data, HTTPURLResponse) {
        var token = try await oidc.validAccessToken(for: domain, forceRefresh: false)
        var req = try buildRequest()
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")

        let (data1, resp1) = try await SkySolveTlsSession.shared.data(for: req)
        guard let http1 = resp1 as? HTTPURLResponse else {
            throw NSError(domain: "SkySolveSync", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid server response"])
        }
        if http1.statusCode != 401 {
            return (data1, http1)
        }

        token = try await oidc.validAccessToken(for: domain, forceRefresh: true)
        var retryReq = try buildRequest()
        retryReq.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let (data2, resp2) = try await SkySolveTlsSession.shared.data(for: retryReq)
        guard let http2 = resp2 as? HTTPURLResponse else {
            throw NSError(domain: "SkySolveSync", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid server response"])
        }
        return (data2, http2)
    }

    func signIn(username: String, password: String) async throws {
        try await oidc.signInWithPassword(domain: domain, username: username, password: password)
        authenticatedUser = oidc.signedInUsername
        await refreshStatus()
        await flushPendingQueue()
    }

    func signOut() async {
        await oidc.signOut(domain: domain)
        connected = false
        authenticatedUser = nil
    }

    func refreshStatus() async {
        guard oidc.isSignedIn else {
            connected = false
            authenticatedUser = nil
            return
        }
        do {
            let (data, http) = try await performAuthenticated {
                var req = URLRequest(url: try endpoint("/api/status"))
                req.timeoutInterval = 8
                return req
            }
            guard http.statusCode == 200 else {
                connected = false
                return
            }
            let st = try JSONDecoder().decode(ServerStatus.self, from: data)
            connected = st.ok
            authenticatedUser = st.authenticated_user ?? oidc.signedInUsername
        } catch {
            connected = false
            authenticatedUser = oidc.signedInUsername
        }
    }

    func syncSkyPackSilently(
        skypack: Data,
        weatherTag: String,
        telemetry: OpticsCaptureEngine.LiveScienceTelemetry?
    ) async {
        guard oidc.isSignedIn, !isSyncing else { return }
        isSyncing = true
        defer { isSyncing = false }

        let digest = Self.sha256Hex(skypack)
        let resolvedTag = telemetry?.auto_regime ?? weatherTag
        let fileName = "\(resolvedTag)-\(digest.prefix(20)).skypack"

        let telB64Url: String? = {
            guard let telemetry, let raw = try? JSONEncoder().encode(telemetry) else { return nil }
            return raw.base64EncodedString()
                .replacingOccurrences(of: "+", with: "-")
                .replacingOccurrences(of: "/", with: "_")
                .replacingOccurrences(of: "=", with: "")
        }()

        do {
            let (_, http) = try await performAuthenticated {
                var req = URLRequest(url: try endpoint("/api/telemetry/skypack"))
                req.httpMethod = "POST"
                req.timeoutInterval = 35
                req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
                req.setValue(resolvedTag, forHTTPHeaderField: "X-SkySolve-Weather")
                req.setValue(digest, forHTTPHeaderField: "X-SkySolve-Content-SHA256")
                req.setValue(digest, forHTTPHeaderField: "Idempotency-Key")
                if let telB64Url {
                    req.setValue(telB64Url, forHTTPHeaderField: "X-SkySolve-Telemetry")
                }
                req.httpBody = skypack
                return req
            }
            if http.statusCode == 200 {
                connected = true
            } else {
                enqueueOffline(data: skypack, fileName: fileName)
            }
        } catch {
            enqueueOffline(data: skypack, fileName: fileName)
        }
    }

    private func enqueueOffline(data: Data, fileName: String) {
        let existing = ((try? FileManager.default.contentsOfDirectory(at: pendingDir, includingPropertiesForKeys: [.creationDateKey])) ?? [])
            .filter { $0.pathExtension == "skypack" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if existing.count >= 24, let oldest = existing.first {
            try? FileManager.default.removeItem(at: oldest)
        }
        try? data.write(to: pendingDir.appendingPathComponent(fileName), options: .atomic)
    }

    func flushPendingQueue() async {
        guard oidc.isSignedIn, !isSyncing else { return }
        let files = ((try? FileManager.default.contentsOfDirectory(at: pendingDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "skypack" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { return }

        isSyncing = true
        defer { isSyncing = false }

        for fileUrl in files {
            guard let bytes = try? Data(contentsOf: fileUrl) else { continue }
            let digest = Self.sha256Hex(bytes)
            let tag = fileUrl.deletingPathExtension().lastPathComponent.components(separatedBy: "-").first ?? "auto"
            do {
                let (_, http) = try await performAuthenticated {
                    var req = URLRequest(url: try endpoint("/api/telemetry/skypack"))
                    req.httpMethod = "POST"
                    req.timeoutInterval = 35
                    req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
                    req.setValue(tag, forHTTPHeaderField: "X-SkySolve-Weather")
                    req.setValue(digest, forHTTPHeaderField: "X-SkySolve-Content-SHA256")
                    req.setValue(digest, forHTTPHeaderField: "Idempotency-Key")
                    req.httpBody = bytes
                    return req
                }
                if http.statusCode == 200 {
                    connected = true
                    try? FileManager.default.removeItem(at: fileUrl)
                } else if http.statusCode == 401 || http.statusCode == 403 {
                    break
                }
            } catch {
                break
            }
        }
    }
}
