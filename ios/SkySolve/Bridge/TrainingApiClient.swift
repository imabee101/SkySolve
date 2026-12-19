import CryptoKit
import Foundation

/// Production HTTPS Domain Client for SkySolve Training Ingestion & GPU Retraining:
/// - Authenticates every request via `OidcAuthManager` (Authorization Code + PKCE + Keychain + single-flight refresh)
/// - Attaches cryptographic `X-SkySolve-Content-SHA256` and `Idempotency-Key` headers on every RAW upload
/// - Persists offline field captures in `Documents/PendingTraining/` for automatic resynchronization.
@MainActor
final class TrainingApiClient: ObservableObject {
    struct LatestModelInfo: Codable {
        let sha256: String
        let bytes: Int
        let updated_at: String
    }

    struct TrainingJobInfo: Codable {
        let job_id: String
        let status: String
        let started_at: String
        let finished_at: String?
        let exit_code: Int?
        let model_sha256: String?
        let summary: String?
    }

    struct ServerStatus: Codable {
        let ok: Bool
        let server: String?
        let version: String?
        let oidc_issuer: String?
        let authenticated_user: String?
        let scopes: [String]?
        let captures_count: Int?
        let total_bytes: Int?
        let training_active: Bool?
        let active_job_id: String?
        let latest_job: TrainingJobInfo?
        let last_train_summary: String?
        let latest_model: LatestModelInfo?
    }

    struct BlindEval: Codable {
        let ok: Bool?
        let has_global_fix: Bool?
        let lat: Double?
        let lon: Double?
        let horiz_std_m: Double?
        let source: String?
        let eval_error_m: Double?
        let notes: String?
    }

    struct UploadResponse: Codable {
        let ok: Bool
        let sha256: String?
        let deduplicated: Bool?
        let saved_file: String?
        let bytes: Int?
        let captures_count: Int?
        let auto_regime: String?
        let blind_eval: BlindEval?
        let error: String?
        let error_description: String?
    }

    struct RetrainResponse: Codable {
        let ok: Bool
        let job_id: String?
        let status: String?
        let error: String?
    }

    let oidc = OidcAuthManager()

    @Published var domain: String {
        didSet {
            UserDefaults.standard.set(domain, forKey: "skysolve_domain")
            oidc.loadSavedSession(for: domain)
        }
    }

    @Published var connected = false
    @Published var authenticatedUser: String?
    @Published var oidcIssuer: String?
    @Published var canRetrain = false
    @Published var serverCapturesCount = 0
    @Published var serverTrainingActive = false
    @Published var pendingQueueCount = 0
    @Published var isUploading = false
    @Published var lastFeedback = "Tap Sign In to start silent dual-camera auto-collection"
    @Published var lastTrainLog: String?
    @Published var latestModelSha256: String?
    @Published var lastBlindErrorM: Double?
    @Published var errorHistoryM: [Double] = []
    @Published var lastAutoRegime: String = "heavy_overcast"

    private let pendingDir: URL = {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("PendingTraining", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    init() {
        let plistDefault = (Bundle.main.object(forInfoDictionaryKey: "SkySolveDefaultDomain") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let saved = UserDefaults.standard.string(forKey: "skysolve_domain") ?? plistDefault
        self.domain = saved
        oidc.loadSavedSession(for: saved)
        self.authenticatedUser = oidc.signedInUsername
        refreshPendingCount()
    }

    private func endpoint(_ path: String) throws -> URL {
        let origin = try OidcAuthManager.normalizeDomainOrigin(domain)
        guard let url = URL(string: origin + path) else {
            throw NSError(domain: "SkySolveAPI", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid endpoint URL"])
        }
        return url
    }

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Executes an OIDC-authenticated HTTP request, transparently performing a single token refresh on HTTP 401.
    private func performAuthenticated(_ buildRequest: () throws -> URLRequest) async throws -> (Data, HTTPURLResponse) {
        var token = try await oidc.validAccessToken(for: domain, forceRefresh: false)
        var req = try buildRequest()
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")

        let (data1, resp1) = try await SkySolveTlsSession.shared.data(for: req)
        guard let http1 = resp1 as? HTTPURLResponse else {
            throw NSError(domain: "SkySolveAPI", code: 2, userInfo: [NSLocalizedDescriptionKey: "Non-HTTP response"])
        }
        if http1.statusCode != 401 {
            return (data1, http1)
        }

        // Access token rejected or rotated — force one coalesced OAuth2 refresh_token exchange and retry
        token = try await oidc.validAccessToken(for: domain, forceRefresh: true)
        var retryReq = try buildRequest()
        retryReq.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let (data2, resp2) = try await SkySolveTlsSession.shared.data(for: retryReq)
        guard let http2 = resp2 as? HTTPURLResponse else {
            throw NSError(domain: "SkySolveAPI", code: 2, userInfo: [NSLocalizedDescriptionKey: "Non-HTTP response"])
        }
        return (data2, http2)
    }

    func signInWithOidc() async {
        do {
            try await oidc.signIn(domain: domain)
            authenticatedUser = oidc.signedInUsername
            await checkStatus()
            if pendingQueueCount > 0 {
                await flushPendingQueue()
            }
        } catch {
            connected = false
            authenticatedUser = oidc.signedInUsername
            lastFeedback = error.localizedDescription
        }
    }

    func signOut() async {
        await oidc.signOut(domain: domain)
        connected = false
        authenticatedUser = nil
        oidcIssuer = nil
        canRetrain = false
        lastFeedback = "Signed out"
    }

    func refreshPendingCount() {
        let files = (try? FileManager.default.contentsOfDirectory(at: pendingDir, includingPropertiesForKeys: nil)) ?? []
        pendingQueueCount = files.filter { $0.pathExtension == "skypack" }.count
    }

    func checkStatus() async {
        guard !domain.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            connected = false
            authenticatedUser = nil
            lastFeedback = "Enter your SkySolve domain to connect"
            return
        }
        guard oidc.isSignedIn else {
            connected = false
            authenticatedUser = nil
            lastFeedback = "OIDC sign-in required"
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
                lastFeedback = "API returned HTTP \(http.statusCode)"
                return
            }
            let st = try JSONDecoder().decode(ServerStatus.self, from: data)
            connected = st.ok
            authenticatedUser = st.authenticated_user ?? oidc.signedInUsername
            oidcIssuer = st.oidc_issuer
            let scopes = Set(st.scopes ?? [])
            canRetrain = scopes.contains("training:retrain")
            serverCapturesCount = st.captures_count ?? 0
            serverTrainingActive = st.training_active ?? false
            lastTrainLog = st.latest_job?.summary ?? st.last_train_summary
            latestModelSha256 = st.latest_model?.sha256
            lastFeedback = st.training_active == true
                ? "GPU fine-tuning job running (\(st.active_job_id ?? "active"))…"
                : "Authenticated as \(authenticatedUser ?? "user") · \(serverCapturesCount) captures"
        } catch {
            connected = false
            authenticatedUser = oidc.signedInUsername
            lastFeedback = error.localizedDescription
        }
    }

    func uploadSkyPack(
        skypack: Data,
        dng: Data? = nil,
        weatherTag: String = "auto",
        telemetry: OpticsCaptureEngine.LiveScienceTelemetry? = nil
    ) async {
        isUploading = true
        defer { isUploading = false }

        let digest = Self.sha256Hex(skypack)
        let resolvedTag = telemetry?.auto_regime ?? weatherTag
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let archiveName = "\(resolvedTag)-\(digest.prefix(20)).skypack"
        try? skypack.write(to: docs.appendingPathComponent(archiveName), options: .atomic)

        let telB64Url: String? = {
            guard let telemetry, let raw = try? JSONEncoder().encode(telemetry) else { return nil }
            return raw.base64EncodedString()
                .replacingOccurrences(of: "+", with: "-")
                .replacingOccurrences(of: "/", with: "_")
                .replacingOccurrences(of: "=", with: "")
        }()

        do {
            let (data, http) = try await performAuthenticated {
                var req = URLRequest(url: try endpoint("/api/training/skypack"))
                req.httpMethod = "POST"
                req.timeoutInterval = 45
                req.setValue(resolvedTag, forHTTPHeaderField: "X-SkySolve-Weather")
                req.setValue(digest, forHTTPHeaderField: "X-SkySolve-Content-SHA256")
                req.setValue(digest, forHTTPHeaderField: "Idempotency-Key")
                if let telB64Url {
                    req.setValue(telB64Url, forHTTPHeaderField: "X-SkySolve-Telemetry")
                }

                if let dng {
                    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    let body: [String: Any] = [
                        "weather": resolvedTag,
                        "skypack_b64": skypack.base64EncodedString(),
                        "dng_b64": dng.base64EncodedString(),
                    ]
                    req.httpBody = try JSONSerialization.data(withJSONObject: body)
                } else {
                    req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
                    req.httpBody = skypack
                }
                return req
            }

            guard http.statusCode == 200 else {
                let errMsg = (try? JSONDecoder().decode(UploadResponse.self, from: data))?.error_description
                    ?? "HTTP \(http.statusCode)"
                throw NSError(domain: "SkySolveAPI", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: errMsg])
            }
            let up = try JSONDecoder().decode(UploadResponse.self, from: data)
            connected = up.ok
            serverCapturesCount = up.captures_count ?? (serverCapturesCount + 1)
            if let reg = up.auto_regime {
                lastAutoRegime = reg
            } else if let reg = telemetry?.auto_regime {
                lastAutoRegime = reg
            }

            if let ev = up.blind_eval, let errM = ev.eval_error_m {
                lastBlindErrorM = errM
                errorHistoryM.append(errM)
                if errorHistoryM.count > 24 {
                    errorHistoryM.removeFirst(errorHistoryM.count - 24)
                }
                let errTxt = errM >= 1000 ? String(format: "%.2f km", errM / 1000.0) : String(format: "%.0f m", errM)
                lastFeedback = "#\(serverCapturesCount) · \(OpticsCaptureEngine.friendlyRegimeTitle(lastAutoRegime)) · Δ \(errTxt)"
            } else if let ev = up.blind_eval, ev.has_global_fix == true {
                lastFeedback = "#\(serverCapturesCount) · Blind fix (\(ev.source ?? "sky"))"
            } else {
                lastFeedback = "#\(serverCapturesCount) streamed silently (\(skypack.count / 1024) KB)"
            }
        } catch {
            let qFile = pendingDir.appendingPathComponent(archiveName)
            try? skypack.write(to: qFile, options: .atomic)
            refreshPendingCount()
            lastFeedback = "Queued offline (\(pendingQueueCount) pending)"
        }
    }

    func flushPendingQueue() async {
        let files = ((try? FileManager.default.contentsOfDirectory(at: pendingDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "skypack" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { return }
        isUploading = true
        defer {
            isUploading = false
            refreshPendingCount()
        }

        var sent = 0
        for fileUrl in files {
            guard let bytes = try? Data(contentsOf: fileUrl) else { continue }
            let digest = Self.sha256Hex(bytes)
            let tag = fileUrl.deletingPathExtension().lastPathComponent.components(separatedBy: "-").first ?? "field"
            do {
                let (_, http) = try await performAuthenticated {
                    var req = URLRequest(url: try endpoint("/api/training/skypack"))
                    req.httpMethod = "POST"
                    req.timeoutInterval = 45
                    req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
                    req.setValue(tag, forHTTPHeaderField: "X-SkySolve-Weather")
                    req.setValue(digest, forHTTPHeaderField: "X-SkySolve-Content-SHA256")
                    req.setValue(digest, forHTTPHeaderField: "Idempotency-Key")
                    req.httpBody = bytes
                    return req
                }
                if http.statusCode == 200 {
                    try? FileManager.default.removeItem(at: fileUrl)
                    sent += 1
                } else if http.statusCode == 401 || http.statusCode == 403 {
                    break
                }
            } catch {
                break
            }
        }
        await checkStatus()
        if sent > 0 {
            lastFeedback = "Synchronized \(sent) queued capture(s)"
        }
    }

    func triggerRetrain() async {
        do {
            let (data, http) = try await performAuthenticated {
                var req = URLRequest(url: try endpoint("/api/training/retrain"))
                req.httpMethod = "POST"
                req.timeoutInterval = 15
                return req
            }
            if http.statusCode == 202 || http.statusCode == 200 {
                let res = try? JSONDecoder().decode(RetrainResponse.self, from: data)
                serverTrainingActive = true
                lastFeedback = "Started GPU job \(res?.job_id ?? "")"
            } else if http.statusCode == 409 {
                serverTrainingActive = true
                lastFeedback = "A GPU fine-tuning job is already running"
            } else if http.statusCode == 403 {
                lastFeedback = "Insufficient OIDC scope (requires training:retrain)"
            } else {
                lastFeedback = "Retrain failed (HTTP \(http.statusCode))"
            }
        } catch {
            lastFeedback = error.localizedDescription
        }
    }
}
