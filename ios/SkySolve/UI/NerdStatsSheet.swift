import SwiftUI

/// Dedicated read-only "Stats for Nerds" telemetry HUD + native first-party Sign-In sheet.
/// Zero knobs, zero toggles, zero lens selectors, zero manual weather labeling.
struct NerdStatsSheet: View {
    @ObservedObject var optics: OpticsCaptureEngine
    @ObservedObject var motion: MotionSensorHub
    @ObservedObject var mapController: MapWebController

    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    polarSkyRadarCard

                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                        statCard(
                            kicker: "CMOS RADIOMETRY",
                            value: String(format: "EV %.1f", optics.liveEv100),
                            detail: String(format: "B/R %.2f · Dipole %.1f", optics.liveBlueRedRatio, optics.liveDipoleSnr),
                            accent: .cyan,
                            progress: min(1.0, max(0.06, (optics.liveBlueRedRatio - 0.85) / 0.95))
                        )

                        statCard(
                            kicker: "DUAL-CAM HEMISPHERE",
                            value: optics.activeSkySource == .frontTrueDepth ? "Zenith Cam" : "Ultra-Wide",
                            detail: String(format: "Rear %.0f%% · Zenith %.0f%%", optics.backSkyFraction * 100, optics.frontSkyFraction * 100),
                            accent: .mint,
                            progress: max(optics.backSkyFraction, optics.frontSkyFraction)
                        )

                        statCard(
                            kicker: "VISUAL ODOMETRY",
                            value: "\(optics.vioTrackCount) pts",
                            detail: String(format: "Flow %.0f px/s · Level %.0f%%", optics.opticalFlowPxS, optics.horizonLockScore * 100),
                            accent: .green,
                            progress: min(1.0, Double(optics.vioTrackCount) / 56.0)
                        )

                        statCard(
                            kicker: "INERTIAL & GEOPHYSICS",
                            value: String(format: "%.0f Hz", motion.sampleRateHz),
                            detail: String(
                                format: "%.1f µT · %.0f hPa",
                                motion.magneticFieldUtNorm ?? 0,
                                motion.pressureDisplayHpa ?? 1013
                            ),
                            accent: .yellow,
                            progress: min(1.0, motion.sampleRateHz / 100.0)
                        )
                    }

                    solverStateCard
                }
                .padding(16)
            }
            .background(Color(red: 0.04, green: 0.07, blue: 0.12).ignoresSafeArea())
            .preferredColorScheme(.dark)
            .navigationTitle("Stats for Nerds")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .fontWeight(.semibold)
                }
            }
        }
    }

    private var polarSkyRadarCard: some View {
        HStack(spacing: 18) {
            ZStack {
                Circle()
                    .fill(
                        RadialGradient(
                            colors: [Color.cyan.opacity(0.28), Color.blue.opacity(0.08), Color.black.opacity(0.4)],
                            center: .center,
                            startRadius: 4,
                            endRadius: 56
                        )
                    )
                    .frame(width: 112, height: 112)

                Canvas { ctx, size in
                    let c = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                    for frac in [0.34, 0.67, 1.0] {
                        let r = 48.0 * frac
                        ctx.stroke(
                            Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2)),
                            with: .color(.white.opacity(0.18)),
                            lineWidth: 1
                        )
                    }
                    let ang = optics.solarBearingRad
                    let tip = CGPoint(
                        x: c.x + CGFloat(sin(ang)) * 42,
                        y: c.y - CGFloat(cos(ang)) * 42
                    )
                    var ray = Path()
                    ray.move(to: c)
                    ray.addLine(to: tip)
                    ctx.stroke(ray, with: .color(.yellow), lineWidth: 2.4)
                    ctx.fill(
                        Path(ellipseIn: CGRect(x: tip.x - 4, y: tip.y - 4, width: 8, height: 8)),
                        with: .color(.yellow)
                    )
                }
                .frame(width: 112, height: 112)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("SKY DOME & SOLAR VECTOR")
                    .font(.system(size: 10, weight: .heavy, design: .rounded))
                    .foregroundStyle(.cyan)
                    .tracking(0.7)
                Text(optics.autoRegimeLabel)
                    .font(.title3.weight(.bold))
                    .foregroundStyle(.white)
                if let hdg = motion.headingDisplayDeg {
                    Text(String(format: "Compass Heading %.0f°", hdg))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Text("16-bit un-white-balanced linear RGGB stream")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            Spacer(minLength: 0)
        }
        .padding(14)
        .background(Color.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var solverStateCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("NAVIGATION FILTER STATE")
                .font(.system(size: 10, weight: .heavy, design: .rounded))
                .foregroundStyle(.mint)
                .tracking(0.7)

            if let fix = mapController.latestFix,
               fix.has_global_fix == true,
               let lat = fix.lat,
               let lon = fix.lon {
                Text(String(format: "WGS-84  %.5f°, %.5f°", lat, lon))
                    .font(.subheadline.weight(.bold).monospacedDigit())
                    .foregroundStyle(.white)
                let stdM = fix.horiz_std_m ?? 0
                Text(
                    String(
                        format: "1σ Uncertainty: %@ · Source: %@",
                        stdM >= 1000 ? String(format: "±%.2f km", stdM / 1000) : String(format: "±%.0f m", stdM),
                        fix.last_source ?? "Sky + Inertial EKF"
                    )
                )
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
            } else {
                Text("Acquiring sky & inertial solution…")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white)
                Text("15-state Error-State EKF active in background")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private func statCard(
        kicker: String,
        value: String,
        detail: String,
        accent: Color,
        progress: Double
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(kicker)
                .font(.system(size: 9.5, weight: .heavy, design: .rounded))
                .foregroundStyle(accent)
                .tracking(0.7)
            Text(value)
                .font(.system(size: 19, weight: .bold, design: .rounded).monospacedDigit())
                .foregroundStyle(.white)
            ProgressView(value: min(1.0, max(0.0, progress)))
                .tint(accent)
            Text(detail)
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

/// Clean Native First-Party Sign-In Sheet (Username + Password with iOS Keychain Autofill, zero browser redirect).
struct NativeSignInSheet: View {
    @ObservedObject var syncClient: TelemetrySyncClient
    var onSignedIn: () -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var username = ""
    @State private var password = ""
    @State private var showPassword = false
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 18) {
                Text("Sign in to sync silently across your devices.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)

                if let errorMessage {
                    Text(errorMessage)
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(.red)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.red.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Username")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    TextField("Username", text: $username)
                        .textContentType(.username)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .padding(12)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Password")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    HStack(spacing: 8) {
                        Group {
                            if showPassword {
                                TextField("Password", text: $password)
                                    .textContentType(.password)
                                    .textInputAutocapitalization(.never)
                                    .autocorrectionDisabled()
                            } else {
                                SecureField("Password", text: $password)
                                    .textContentType(.password)
                            }
                        }
                        Button(showPassword ? "Hide" : "Show") {
                            showPassword.toggle()
                        }
                        .font(.caption.weight(.bold))
                    }
                    .padding(12)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                }

                Button {
                    Task { await submit() }
                } label: {
                    HStack {
                        Spacer()
                        if syncClient.oidc.isAuthenticating {
                            ProgressView().tint(.white).padding(.trailing, 6)
                        }
                        Text(syncClient.oidc.isAuthenticating ? "Signing In…" : "Sign In")
                            .font(.headline)
                        Spacer()
                    }
                    .padding(.vertical, 13)
                    .background(Color.blue, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .foregroundStyle(.white)
                }
                .disabled(
                    syncClient.oidc.isAuthenticating ||
                    username.trimmingCharacters(in: .whitespaces).isEmpty ||
                    password.isEmpty
                )

                Spacer()
            }
            .padding(20)
            .navigationTitle("Sign in to SkySolve")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Cancel") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
    }

    private func submit() async {
        errorMessage = nil
        do {
            try await syncClient.signIn(username: username, password: password)
            onSignedIn()
            dismiss()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
