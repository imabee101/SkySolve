import AuthenticationServices
import CryptoKit
import Foundation
import Security
import UIKit

/// Production OpenID Connect 1.0 + OAuth 2.0 Authorization Code with PKCE (`S256`) Manager:
/// - Domain-first auto-discovery (`/api/auth/config` -> `/.well-known/openid-configuration` -> `jwks_uri`)
/// - Strict HTTPS enforcement (TLS 1.2+ / ATS)
/// - Native `ASWebAuthenticationSession` with Passkey / SSO / iCloud Keychain support
/// - Hardware-backed cryptographic `id_token` verification (`RS256` RSA & `ES256` P-256 via `SecKeyVerifySignature` + `nonce` + `at_hash`)
/// - Device-only iOS Keychain storage (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`)
/// - Single-flight concurrency-coalesced `refresh_token` rotation.
/// URLSession configured to merge the bundled public `appsynergy-root-ca.cer` anchor
/// with iOS's system root trust store (`SecTrustSetAnchorCertificatesOnly(_, false)`),
/// performing full cryptographic chain, SAN hostname, and expiration validation (`SecTrustEvaluateWithError`).
final class SkySolveTlsDelegate: NSObject, URLSessionDelegate {
    private let extraAnchors: [SecCertificate] = {
        guard let url = Bundle.main.url(forResource: "appsynergy-root-ca", withExtension: "cer"),
              let data = try? Data(contentsOf: url),
              let cert = SecCertificateCreateWithData(nil, data as CFData) else {
            return []
        }
        return [cert]
    }()

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let trust = challenge.protectionSpace.serverTrust,
              !extraAnchors.isEmpty else {
            completionHandler(.performDefaultHandling, nil)
            return
        }

        SecTrustSetAnchorCertificates(trust, extraAnchors as CFArray)
        SecTrustSetAnchorCertificatesOnly(trust, false)

        let policy = SecPolicyCreateSSL(true, challenge.protectionSpace.host as CFString)
        SecTrustSetPolicies(trust, policy)

        var cfError: CFError?
        if SecTrustEvaluateWithError(trust, &cfError) {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }
}

enum SkySolveTlsSession {
    private static let delegate = SkySolveTlsDelegate()
    static let shared: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.waitsForConnectivity = false
        return URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
    }()
}

@MainActor
final class OidcAuthManager: NSObject, ObservableObject {
    struct AuthBootstrap: Codable {
        let mode: String?
        let issuer: String
        let discovery_url: String?
        let client_id: String?
        let audience: String?
        let redirect_uri: String?
        let scopes: [String]?
    }

    struct DiscoveryDocument: Codable {
        let issuer: String
        let authorization_endpoint: String
        let token_endpoint: String
        let userinfo_endpoint: String?
        let jwks_uri: String
        let revocation_endpoint: String?
        let end_session_endpoint: String?
    }

    struct JwkSet: Codable {
        struct Key: Codable {
            let kty: String
            let use: String?
            let alg: String?
            let kid: String?
            let crv: String?
            let n: String?
            let e: String?
            let x: String?
            let y: String?
        }
        let keys: [Key]
    }

    struct TokenEndpointResponse: Codable {
        let access_token: String
        let token_type: String?
        let expires_in: Int?
        let refresh_token: String?
        let id_token: String?
        let scope: String?
    }

    struct DirectMobileTokenResponse: Codable {
        struct UserInfo: Codable {
            let sub: String
            let username: String
            let role: String?
        }
        let ok: Bool
        let access_token: String?
        let expires_in: Int?
        let refresh_token: String?
        let id_token: String?
        let scope: String?
        let issuer: String?
        let token_endpoint: String?
        let revocation_endpoint: String?
        let user: UserInfo?
        let error_description: String?
    }

    struct StoredSession: Codable {
        let domainOrigin: String
        let issuer: String
        let clientId: String
        let tokenEndpoint: String
        let revocationEndpoint: String?
        var accessToken: String
        var refreshToken: String?
        var idToken: String?
        var expiresAt: Date
        let subject: String
        let username: String
        var scope: String
    }

    enum OidcError: LocalizedError {
        case emptyDomain
        case insecureTransport(String)
        case invalidDiscovery(String)
        case cancelled
        case stateMismatch
        case oauthError(String)
        case missingAuthCode
        case tokenExchangeFailed(String)
        case invalidIdToken(String)
        case notAuthenticated

        var errorDescription: String? {
            switch self {
            case .emptyDomain:
                return "Enter your SkySolve HTTPS domain first."
            case .insecureTransport(let msg):
                return msg
            case .invalidDiscovery(let msg):
                return "OIDC discovery failed: \(msg)"
            case .cancelled:
                return "Sign-in cancelled."
            case .stateMismatch:
                return "OAuth state verification failed (possible CSRF)."
            case .oauthError(let msg):
                return msg
            case .missingAuthCode:
                return "Authorization callback did not contain a code."
            case .tokenExchangeFailed(let msg):
                return "Token exchange failed: \(msg)"
            case .invalidIdToken(let msg):
                return "OIDC ID token verification failed: \(msg)"
            case .notAuthenticated:
                return "Sign in to sync with SkySolve."
            }
        }
    }

    private static let keychainService = "app.skysolve.pnt.oidc.v1"
    private static let callbackScheme = "skysolve"
    private static let callbackUri = "skysolve://oauth/callback"

    @Published private(set) var session: StoredSession?
    @Published private(set) var isAuthenticating = false

    private var activeWebSession: ASWebAuthenticationSession?
    private var activeRefreshTask: Task<String, Error>?

    var isSignedIn: Bool { session != nil }
    var signedInUsername: String? { session?.username }

    /// Normalizes a configured domain (`skysolve.imabee.com` or `https://skysolve.imabee.com`) into a canonical HTTPS origin.
    static func normalizeDomainOrigin(_ raw: String) throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard !trimmed.isEmpty else { throw OidcError.emptyDomain }

        let candidate = trimmed.contains("://") ? trimmed : "https://\(trimmed)"
        guard let comps = URLComponents(string: candidate),
              let scheme = comps.scheme?.lowercased(),
              let host = comps.host?.lowercased(),
              !host.isEmpty else {
            throw OidcError.invalidDiscovery("Malformed domain '\(trimmed)'")
        }

        if scheme != "https" {
            #if DEBUG
            let isLoopback = (host == "127.0.0.1" || host == "localhost" || host == "::1")
            if !(scheme == "http" && isLoopback) {
                throw OidcError.insecureTransport("HTTPS is required for all non-loopback domains.")
            }
            #else
            throw OidcError.insecureTransport("Production OIDC requires HTTPS (\(host)).")
            #endif
        }

        let portPart = comps.port.map { ":\($0)" } ?? ""
        return "\(scheme)://\(host)\(portPart)"
    }

    func loadSavedSession(for rawDomain: String) {
        guard let origin = try? Self.normalizeDomainOrigin(rawDomain) else {
            session = nil
            return
        }
        session = Self.readKeychain(account: origin)
    }

    /// Direct first-party native mobile sign-in (`POST /api/auth/token`) using `SkySolveTlsSession`
    /// (trusting the bundled CA anchor directly with zero Safari popup or browser redirect).
    func signInWithPassword(domain rawDomain: String, username: String, password: String) async throws {
        let origin = try Self.normalizeDomainOrigin(rawDomain)
        isAuthenticating = true
        defer { isAuthenticating = false }

        guard let url = URL(string: "\(origin)/api/auth/token") else {
            throw OidcError.invalidDiscovery("Invalid sign-in URL")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 15
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        let payload: [String: String] = [
            "username": username.trimmingCharacters(in: .whitespacesAndNewlines),
            "password": password,
            "client_id": "skysolve-ios",
        ]
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await SkySolveTlsSession.shared.data(for: req)
        let status = (resp as? HTTPURLResponse)?.statusCode ?? 0
        let decoded = try? JSONDecoder().decode(DirectMobileTokenResponse.self, from: data)

        guard status == 200,
              decoded?.ok == true,
              let accessToken = decoded?.access_token,
              let user = decoded?.user else {
            let msg = decoded?.error_description ?? "Invalid username or password."
            throw OidcError.oauthError(msg)
        }

        let ttl = TimeInterval(max(60, decoded?.expires_in ?? 3600))
        let stored = StoredSession(
            domainOrigin: origin,
            issuer: decoded?.issuer ?? origin,
            clientId: "skysolve-ios",
            tokenEndpoint: decoded?.token_endpoint ?? "\(origin)/oauth/token",
            revocationEndpoint: decoded?.revocation_endpoint ?? "\(origin)/oauth/revoke",
            accessToken: accessToken,
            refreshToken: decoded?.refresh_token,
            idToken: decoded?.id_token,
            expiresAt: Date().addingTimeInterval(ttl),
            subject: user.sub,
            username: user.username,
            scope: decoded?.scope ?? "openid profile offline_access telemetry:write"
        )
        try Self.writeKeychain(stored, account: origin)
        self.session = stored
    }

    /// Discovers OIDC metadata from the domain, executes Authorization Code + PKCE (`S256`) in `ASWebAuthenticationSession`,
    /// verifies the cryptographic `RS256` / `ES256` signature & claims on `id_token`, and persists credentials in iOS Keychain.
    func signIn(domain rawDomain: String) async throws {
        let origin = try Self.normalizeDomainOrigin(rawDomain)
        isAuthenticating = true
        defer { isAuthenticating = false }

        let (bootstrap, discovery, jwks) = try await discoverConfiguration(origin: origin)
        let clientId = bootstrap?.client_id ?? "skysolve-ios"
        let redirectUri = bootstrap?.redirect_uri ?? Self.callbackUri
        let scopes = (bootstrap?.scopes ?? [
            "openid",
            "profile",
            "offline_access",
            "training:write",
            "training:retrain",
        ]).joined(separator: " ")

        let verifier = try Self.randomBase64Url(byteCount: 32)
        let challenge = Self.base64UrlEncode(Data(SHA256.hash(data: Data(verifier.utf8))))
        let state = try Self.randomBase64Url(byteCount: 18)
        let nonce = try Self.randomBase64Url(byteCount: 18)

        guard var authComps = URLComponents(string: discovery.authorization_endpoint) else {
            throw OidcError.invalidDiscovery("Invalid authorization_endpoint")
        }
        authComps.queryItems = [
            URLQueryItem(name: "response_type", value: "code"),
            URLQueryItem(name: "client_id", value: clientId),
            URLQueryItem(name: "redirect_uri", value: redirectUri),
            URLQueryItem(name: "scope", value: scopes),
            URLQueryItem(name: "state", value: state),
            URLQueryItem(name: "nonce", value: nonce),
            URLQueryItem(name: "code_challenge", value: challenge),
            URLQueryItem(name: "code_challenge_method", value: "S256"),
        ]
        guard let authUrl = authComps.url else {
            throw OidcError.invalidDiscovery("Unable to construct authorization URL")
        }

        let callbackUrl = try await runWebAuthSession(url: authUrl)
        guard let cbComps = URLComponents(url: callbackUrl, resolvingAgainstBaseURL: false) else {
            throw OidcError.missingAuthCode
        }
        let q = Dictionary(
            uniqueKeysWithValues: (cbComps.queryItems ?? []).compactMap { item in
                item.value.map { (item.name, $0) }
            }
        )

        guard q["state"] == state else {
            throw OidcError.stateMismatch
        }
        if let err = q["error"] {
            let desc = q["error_description"] ?? err
            throw OidcError.oauthError(desc)
        }
        guard let code = q["code"], !code.isEmpty else {
            throw OidcError.missingAuthCode
        }

        let tokenResp = try await exchangeAuthorizationCode(
            tokenEndpoint: discovery.token_endpoint,
            clientId: clientId,
            redirectUri: redirectUri,
            code: code,
            codeVerifier: verifier
        )

        let (sub, username) = try verifyIdTokenIfPresent(
            idToken: tokenResp.id_token,
            accessToken: tokenResp.access_token,
            expectedIssuer: discovery.issuer,
            expectedClientId: clientId,
            expectedNonce: nonce,
            jwks: jwks
        )

        let ttl = TimeInterval(max(60, tokenResp.expires_in ?? 3600))
        let stored = StoredSession(
            domainOrigin: origin,
            issuer: discovery.issuer,
            clientId: clientId,
            tokenEndpoint: discovery.token_endpoint,
            revocationEndpoint: discovery.revocation_endpoint,
            accessToken: tokenResp.access_token,
            refreshToken: tokenResp.refresh_token,
            idToken: tokenResp.id_token,
            expiresAt: Date().addingTimeInterval(ttl),
            subject: sub,
            username: username,
            scope: tokenResp.scope ?? scopes
        )
        try Self.writeKeychain(stored, account: origin)
        self.session = stored
    }

    /// Returns a valid Bearer `access_token`, coalescing concurrent refresh calls into a single OAuth2 refresh rotation.
    func validAccessToken(for rawDomain: String, forceRefresh: Bool = false) async throws -> String {
        let origin = try Self.normalizeDomainOrigin(rawDomain)
        if session?.domainOrigin != origin {
            session = Self.readKeychain(account: origin)
        }
        guard let current = session else {
            throw OidcError.notAuthenticated
        }

        if !forceRefresh && current.expiresAt.timeIntervalSinceNow > 60 {
            return current.accessToken
        }

        if let inflight = activeRefreshTask {
            return try await inflight.value
        }

        guard let rt = current.refreshToken, !rt.isEmpty else {
            if !forceRefresh && current.expiresAt > Date() {
                return current.accessToken
            }
            clearLocalSession(origin: origin)
            throw OidcError.notAuthenticated
        }

        let task = Task<String, Error> { @MainActor in
            defer { self.activeRefreshTask = nil }
            do {
                let refreshed = try await self.exchangeRefreshToken(
                    tokenEndpoint: current.tokenEndpoint,
                    clientId: current.clientId,
                    refreshToken: rt
                )
                var updated = current
                updated.accessToken = refreshed.access_token
                if let nextRt = refreshed.refresh_token, !nextRt.isEmpty {
                    updated.refreshToken = nextRt
                }
                if let nextId = refreshed.id_token, !nextId.isEmpty {
                    updated.idToken = nextId
                }
                if let sc = refreshed.scope {
                    updated.scope = sc
                }
                updated.expiresAt = Date().addingTimeInterval(TimeInterval(max(60, refreshed.expires_in ?? 3600)))
                try Self.writeKeychain(updated, account: origin)
                self.session = updated
                return updated.accessToken
            } catch {
                self.clearLocalSession(origin: origin)
                throw OidcError.notAuthenticated
            }
        }
        activeRefreshTask = task
        return try await task.value
    }

    func signOut(domain rawDomain: String) async {
        let origin = (try? Self.normalizeDomainOrigin(rawDomain)) ?? session?.domainOrigin
        let current = session
        if let origin {
            clearLocalSession(origin: origin)
        } else {
            session = nil
        }

        guard let current, let revUrlStr = current.revocationEndpoint, let revUrl = URL(string: revUrlStr) else {
            return
        }
        for tok in [current.refreshToken, current.accessToken].compactMap({ $0 }) {
            var req = URLRequest(url: revUrl)
            req.httpMethod = "POST"
            req.timeoutInterval = 8
            req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
            var form = URLComponents()
            form.queryItems = [
                URLQueryItem(name: "client_id", value: current.clientId),
                URLQueryItem(name: "token", value: tok),
            ]
            req.httpBody = form.percentEncodedQuery?.data(using: .utf8)
            _ = try? await SkySolveTlsSession.shared.data(for: req)
        }
    }

    private func clearLocalSession(origin: String) {
        Self.deleteKeychain(account: origin)
        if session?.domainOrigin == origin {
            session = nil
        }
    }

    // MARK: - Discovery, Token Exchange & Cryptographic JWS Verification

    private func discoverConfiguration(origin: String) async throws -> (AuthBootstrap?, DiscoveryDocument, JwkSet) {
        var bootstrap: AuthBootstrap? = nil
        if let bootUrl = URL(string: "\(origin)/api/auth/config") {
            var req = URLRequest(url: bootUrl)
            req.timeoutInterval = 8
            if let (data, resp) = try? await SkySolveTlsSession.shared.data(for: req),
               let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                bootstrap = try? JSONDecoder().decode(AuthBootstrap.self, from: data)
            }
        }

        let issuerBase = try Self.normalizeDomainOrigin(bootstrap?.issuer ?? origin)
        let discUrlStr = bootstrap?.discovery_url ?? "\(issuerBase)/.well-known/openid-configuration"
        guard let discUrl = URL(string: discUrlStr) else {
            throw OidcError.invalidDiscovery("Invalid discovery URL")
        }

        var dReq = URLRequest(url: discUrl)
        dReq.timeoutInterval = 10
        let (dData, dResp) = try await SkySolveTlsSession.shared.data(for: dReq)
        guard let dHttp = dResp as? HTTPURLResponse, dHttp.statusCode == 200 else {
            throw OidcError.invalidDiscovery("HTTP \((dResp as? HTTPURLResponse)?.statusCode ?? 0)")
        }
        let discovery = try JSONDecoder().decode(DiscoveryDocument.self, from: dData)
        let normalizedDiscIssuer = try Self.normalizeDomainOrigin(discovery.issuer)
        guard normalizedDiscIssuer == issuerBase else {
            throw OidcError.invalidDiscovery("Discovery issuer mismatch (\(discovery.issuer))")
        }

        guard let jwksUrl = URL(string: discovery.jwks_uri) else {
            throw OidcError.invalidDiscovery("Invalid jwks_uri")
        }
        var jReq = URLRequest(url: jwksUrl)
        jReq.timeoutInterval = 10
        let (jData, jResp) = try await SkySolveTlsSession.shared.data(for: jReq)
        guard let jHttp = jResp as? HTTPURLResponse, jHttp.statusCode == 200 else {
            throw OidcError.invalidDiscovery("JWKS HTTP \((jResp as? HTTPURLResponse)?.statusCode ?? 0)")
        }
        let jwks = try JSONDecoder().decode(JwkSet.self, from: jData)
        return (bootstrap, discovery, jwks)
    }

    private func runWebAuthSession(url: URL) async throws -> URL {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<URL, Error>) in
            let webSession = ASWebAuthenticationSession(
                url: url,
                callbackURLScheme: Self.callbackScheme
            ) { [weak self] callbackURL, error in
                self?.activeWebSession = nil
                if let error = error as? ASWebAuthenticationSessionError,
                   error.code == .canceledLogin {
                    cont.resume(throwing: OidcError.cancelled)
                    return
                }
                if let error {
                    cont.resume(throwing: error)
                    return
                }
                guard let callbackURL else {
                    cont.resume(throwing: OidcError.missingAuthCode)
                    return
                }
                cont.resume(returning: callbackURL)
            }
            webSession.presentationContextProvider = self
            webSession.prefersEphemeralWebBrowserSession = false
            self.activeWebSession = webSession
            if !webSession.start() {
                self.activeWebSession = nil
                cont.resume(throwing: OidcError.invalidDiscovery("Unable to launch ASWebAuthenticationSession"))
            }
        }
    }

    private func exchangeAuthorizationCode(
        tokenEndpoint: String,
        clientId: String,
        redirectUri: String,
        code: String,
        codeVerifier: String
    ) async throws -> TokenEndpointResponse {
        guard let url = URL(string: tokenEndpoint) else {
            throw OidcError.tokenExchangeFailed("Invalid token_endpoint")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 15
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.setValue("application/json", forHTTPHeaderField: "Accept")

        var form = URLComponents()
        form.queryItems = [
            URLQueryItem(name: "grant_type", value: "authorization_code"),
            URLQueryItem(name: "client_id", value: clientId),
            URLQueryItem(name: "redirect_uri", value: redirectUri),
            URLQueryItem(name: "code", value: code),
            URLQueryItem(name: "code_verifier", value: codeVerifier),
        ]
        req.httpBody = form.percentEncodedQuery?.data(using: .utf8)

        let (data, resp) = try await SkySolveTlsSession.shared.data(for: req)
        let codeStatus = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard codeStatus == 200 else {
            let msg = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["error_description"] as? String
                ?? "HTTP \(codeStatus)"
            throw OidcError.tokenExchangeFailed(msg)
        }
        return try JSONDecoder().decode(TokenEndpointResponse.self, from: data)
    }

    private func exchangeRefreshToken(
        tokenEndpoint: String,
        clientId: String,
        refreshToken: String
    ) async throws -> TokenEndpointResponse {
        guard let url = URL(string: tokenEndpoint) else {
            throw OidcError.tokenExchangeFailed("Invalid token_endpoint")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 15
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        req.setValue("application/json", forHTTPHeaderField: "Accept")

        var form = URLComponents()
        form.queryItems = [
            URLQueryItem(name: "grant_type", value: "refresh_token"),
            URLQueryItem(name: "client_id", value: clientId),
            URLQueryItem(name: "refresh_token", value: refreshToken),
        ]
        req.httpBody = form.percentEncodedQuery?.data(using: .utf8)

        let (data, resp) = try await SkySolveTlsSession.shared.data(for: req)
        let status = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            throw OidcError.tokenExchangeFailed("Refresh HTTP \(status)")
        }
        return try JSONDecoder().decode(TokenEndpointResponse.self, from: data)
    }

    private func verifyIdTokenIfPresent(
        idToken: String?,
        accessToken: String,
        expectedIssuer: String,
        expectedClientId: String,
        expectedNonce: String,
        jwks: JwkSet
    ) throws -> (String, String) {
        guard let idToken, !idToken.isEmpty else {
            throw OidcError.invalidIdToken("Missing OIDC id_token in token response")
        }
        let segments = idToken.split(separator: ".", omittingEmptySubsequences: false)
        guard segments.count == 3 else {
            throw OidcError.invalidIdToken("Malformed JWT structure")
        }
        let hStr = String(segments[0])
        let pStr = String(segments[1])
        let sStr = String(segments[2])

        guard let hData = Self.base64UrlDecode(hStr),
              let pData = Self.base64UrlDecode(pStr),
              let sigData = Self.base64UrlDecode(sStr),
              let header = try JSONSerialization.jsonObject(with: hData) as? [String: Any],
              let claims = try JSONSerialization.jsonObject(with: pData) as? [String: Any] else {
            throw OidcError.invalidIdToken("Unparseable JWT header or payload")
        }

        let alg = (header["alg"] as? String) ?? ""
        let kid = header["kid"] as? String
        let signingInput = Data("\(hStr).\(pStr)".utf8)

        let matchingKey = jwks.keys.first { k in
            (k.use == nil || k.use == "sig") && (kid == nil || k.kid == kid)
        } ?? (jwks.keys.count == 1 ? jwks.keys.first : nil)

        guard let jwk = matchingKey else {
            throw OidcError.invalidIdToken("Signing key kid not found in JWKS")
        }
        try Self.verifyJwsSignature(alg: alg, jwk: jwk, signingInput: signingInput, signature: sigData)

        let iss = (claims["iss"] as? String)?.trimmingCharacters(in: CharacterSet(charactersIn: "/")) ?? ""
        let expIss = expectedIssuer.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard iss == expIss else {
            throw OidcError.invalidIdToken("Issuer claim mismatch")
        }

        let audOk: Bool = {
            if let s = claims["aud"] as? String { return s == expectedClientId }
            if let arr = claims["aud"] as? [String] { return arr.contains(expectedClientId) }
            return false
        }()
        guard audOk else {
            throw OidcError.invalidIdToken("Audience claim mismatch")
        }

        let nowSec = Date().timeIntervalSince1970
        guard let exp = (claims["exp"] as? NSNumber)?.doubleValue, exp + 30.0 > nowSec else {
            throw OidcError.invalidIdToken("ID token expired")
        }

        if let tokenNonce = claims["nonce"] as? String, tokenNonce != expectedNonce {
            throw OidcError.invalidIdToken("OIDC nonce mismatch")
        }

        if let atHash = claims["at_hash"] as? String, alg == "RS256" || alg == "ES256" {
            let digest = Data(SHA256.hash(data: Data(accessToken.utf8)))
            let expectedAtHash = Self.base64UrlEncode(digest.prefix(16))
            guard atHash == expectedAtHash else {
                throw OidcError.invalidIdToken("at_hash mismatch against access_token")
            }
        }

        guard let sub = claims["sub"] as? String, !sub.isEmpty else {
            throw OidcError.invalidIdToken("Missing sub claim")
        }
        let username = (claims["preferred_username"] as? String)
            ?? (claims["email"] as? String)
            ?? (claims["name"] as? String)
            ?? sub
        return (sub, username)
    }

    // MARK: - Native Security.framework RS256 & ES256 Signature Verification

    private static func verifyJwsSignature(
        alg: String,
        jwk: JwkSet.Key,
        signingInput: Data,
        signature: Data
    ) throws {
        switch alg {
        case "RS256":
            guard jwk.kty == "RSA",
                  let nStr = jwk.n, let nBytes = base64UrlDecode(nStr),
                  let eStr = jwk.e, let eBytes = base64UrlDecode(eStr) else {
                throw OidcError.invalidIdToken("Invalid RSA JWK parameters")
            }
            let derPub = asn1Sequence(asn1Integer(nBytes) + asn1Integer(eBytes))
            let attrs: [CFString: Any] = [
                kSecAttrKeyType: kSecAttrKeyTypeRSA,
                kSecAttrKeyClass: kSecAttrKeyClassPublic,
                kSecAttrKeySizeInBits: max(2048, nBytes.count * 8),
            ]
            var cfErr: Unmanaged<CFError>?
            guard let secKey = SecKeyCreateWithData(derPub as CFData, attrs as CFDictionary, &cfErr) else {
                throw OidcError.invalidIdToken("RSA SecKey creation failed")
            }
            guard SecKeyVerifySignature(
                secKey,
                .rsaSignatureMessagePKCS1v15SHA256,
                signingInput as CFData,
                signature as CFData,
                &cfErr
            ) else {
                throw OidcError.invalidIdToken("RS256 cryptographic signature invalid")
            }

        case "ES256":
            guard jwk.kty == "EC",
                  let xStr = jwk.x, let xBytes = base64UrlDecode(xStr),
                  let yStr = jwk.y, let yBytes = base64UrlDecode(yStr),
                  xBytes.count == 32, yBytes.count == 32, signature.count == 64 else {
                throw OidcError.invalidIdToken("Invalid P-256 EC JWK or signature length")
            }
            var x963 = Data([0x04])
            x963.append(xBytes)
            x963.append(yBytes)
            let attrs: [CFString: Any] = [
                kSecAttrKeyType: kSecAttrKeyTypeECSECPrimeRandom,
                kSecAttrKeyClass: kSecAttrKeyClassPublic,
                kSecAttrKeySizeInBits: 256,
            ]
            var cfErr: Unmanaged<CFError>?
            guard let secKey = SecKeyCreateWithData(x963 as CFData, attrs as CFDictionary, &cfErr) else {
                throw OidcError.invalidIdToken("EC SecKey creation failed")
            }
            let r = signature.prefix(32)
            let s = signature.suffix(32)
            let derSig = asn1Sequence(asn1Integer(Data(r)) + asn1Integer(Data(s)))
            guard SecKeyVerifySignature(
                secKey,
                .ecdsaSignatureMessageX962SHA256,
                signingInput as CFData,
                derSig as CFData,
                &cfErr
            ) else {
                throw OidcError.invalidIdToken("ES256 cryptographic signature invalid")
            }

        default:
            throw OidcError.invalidIdToken("Unsupported JWS alg '\(alg)'")
        }
    }

    private static func asn1Length(_ len: Int) -> Data {
        if len < 0x80 {
            return Data([UInt8(len)])
        }
        var bytes: [UInt8] = []
        var v = len
        while v > 0 {
            bytes.insert(UInt8(v & 0xff), at: 0)
            v >>= 8
        }
        var out = Data([0x80 | UInt8(bytes.count)])
        out.append(contentsOf: bytes)
        return out
    }

    private static func asn1Integer(_ rawUnsigned: Data) -> Data {
        var stripped = rawUnsigned
        while stripped.count > 1 && stripped.first == 0x00 {
            stripped.removeFirst()
        }
        var body = Data()
        if let first = stripped.first, (first & 0x80) != 0 {
            body.append(0x00)
        }
        body.append(stripped)
        var out = Data([0x02])
        out.append(asn1Length(body.count))
        out.append(body)
        return out
    }

    private static func asn1Sequence(_ content: Data) -> Data {
        var out = Data([0x30])
        out.append(asn1Length(content.count))
        out.append(content)
        return out
    }

    // MARK: - iOS Hardware Keychain Helpers

    private static func writeKeychain(_ value: StoredSession, account: String) throws {
        let encoded = try JSONEncoder().encode(value)
        deleteKeychain(account: account)
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: keychainService,
            kSecAttrAccount: account,
            kSecAttrAccessible: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
            kSecAttrSynchronizable: kCFBooleanFalse as Any,
            kSecValueData: encoded,
        ]
        let status = SecItemAdd(query as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(status))
        }
    }

    private static func readKeychain(account: String) -> StoredSession? {
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: keychainService,
            kSecAttrAccount: account,
            kSecReturnData: kCFBooleanTrue as Any,
            kSecMatchLimit: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else {
            return nil
        }
        return try? JSONDecoder().decode(StoredSession.self, from: data)
    }

    private static func deleteKeychain(account: String) {
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: keychainService,
            kSecAttrAccount: account,
        ]
        SecItemDelete(query as CFDictionary)
    }

    // MARK: - RFC 4648 Base64URL & CSPRNG

    private static func randomBase64Url(byteCount: Int) throws -> String {
        var buf = [UInt8](repeating: 0, count: byteCount)
        let rc = SecRandomCopyBytes(kSecRandomDefault, byteCount, &buf)
        guard rc == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(rc))
        }
        return base64UrlEncode(Data(buf))
    }

    static func base64UrlEncode(_ data: Data) -> String {
        data.base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    static func base64UrlDecode(_ str: String) -> Data? {
        var b64 = str
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let rem = b64.count % 4
        if rem > 0 {
            b64.append(String(repeating: "=", count: 4 - rem))
        }
        return Data(base64Encoded: b64)
    }
}

extension OidcAuthManager: ASWebAuthenticationPresentationContextProviding {
    func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        let scenes = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .filter { $0.activationState == .foregroundActive }
        if let keyWin = scenes.first?.windows.first(where: \.isKeyWindow) {
            return keyWin
        }
        if let anyWin = scenes.first?.windows.first {
            return anyWin
        }
        return ASPresentationAnchor()
    }
}
