import SwiftUI

/// Google-Maps-Live-View Inspired Dual-Camera Silent Radiometric & VIO Science Visor:
/// - Zero shutter sounds (`AVCaptureMultiCamSession` continuous silent video radiometry)
/// - Zero manual labeling (automatic Rayleigh/Mie B/R, EV100, solar dipole & dual-hemisphere physics classification)
/// - Live cyan VIO feature keypoints, skyline horizon lock curve, Front Sky-Dome zenith PiP radar,
///   and real-time blind PNT solver convergence sparkline.
struct TrainingStudioSheet: View {
    @ObservedObject var optics: OpticsCaptureEngine
    @ObservedObject var motion: MotionSensorHub
    @ObservedObject var truth: TrainingGroundTruth
    @ObservedObject var api: TrainingApiClient

    @Binding var autoCollect: Bool
    var onToggleAuto: (Bool) -> Void
    var onCaptureSingle: () -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var showAccountSettings = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    // 1. Live Google-Maps-Live-View Dual-Camera AR Visor
                    dualCameraVisorCard

                    // 2. Effortless 1-Tap Control Bar
                    primaryControlCard

                    // 3. Addictive Live Physics & VIO Telemetry Grid
                    scienceMetricsGrid

                    // 4. Blind Zero-Trust PNT Convergence Sparkline
                    convergenceSparklineCard

                    // 5. Discreet Collapsible Account & RTX 4090 Server Drawer
                    accountDrawer
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
            }
            .background(Color(red: 0.05, green: 0.09, blue: 0.14).ignoresSafeArea())
            .preferredColorScheme(.dark)
            .navigationTitle("Live Science Visor")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Map") { dismiss() }
                        .fontWeight(.semibold)
                }
            }
            .task {
                motion.start()
                truth.startForTrainingCollection()
                if !optics.isRunning || optics.isSurveyLiDAR {
                    try? await optics.startCamera(surveyLiDAR: false)
                }
                await api.checkStatus()
            }
        }
    }

    // MARK: - Dual-Camera Live AR Visor (Back 0.5× Street/Horizon VIO + Front Zenith Sky PiP)
    private var dualCameraVisorCard: some View {
        ZStack(alignment: .topLeading) {
            GeometryReader { geo in
                ZStack {
                    if let cgBack = optics.backVisorImage {
                        Image(decorative: cgBack, scale: 1.0, orientation: .up)
                            .resizable()
                            .scaledToFill()
                            .frame(width: geo.size.width, height: geo.size.height)
                            .clipped()
                    } else {
                        Rectangle()
                            .fill(
                                LinearGradient(
                                    colors: [Color(red: 0.08, green: 0.15, blue: 0.24), Color(red: 0.04, green: 0.08, blue: 0.13)],
                                    startPoint: .top,
                                    endPoint: .bottom
                                )
                            )
                        VStack(spacing: 8) {
                            ProgressView().tint(.cyan)
                            Text("Starting Silent Dual-Camera Radiometry…")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }

                    // Google-Maps-Live-View Style Feature Keypoint Reticles & Skyline Horizon Line
                    Canvas { ctx, size in
                        // Skyline horizon dashed lock line
                        let hy = CGFloat(optics.horizonLineYNorm) * size.height
                        var hPath = Path()
                        hPath.move(to: CGPoint(x: 0, y: hy))
                        hPath.addLine(to: CGPoint(x: size.width, y: hy))
                        ctx.stroke(
                            hPath,
                            with: .color(Color.green.opacity(0.75)),
                            style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])
                        )

                        // Glowing cyan VIO tracked landmarks
                        for pt in optics.liveFeatures {
                            let x = CGFloat(pt.xNorm) * size.width
                            let y = CGFloat(pt.yNorm) * size.height
                            let r: CGFloat = pt.strength > 0.04 ? 4.2 : 2.8
                            let halo = CGRect(x: x - r * 1.9, y: y - r * 1.9, width: r * 3.8, height: r * 3.8)
                            ctx.fill(Path(ellipseIn: halo), with: .color(Color.cyan.opacity(0.24)))
                            let core = CGRect(x: x - r * 0.65, y: y - r * 0.65, width: r * 1.3, height: r * 1.3)
                            ctx.fill(Path(ellipseIn: core), with: .color(Color.cyan))
                        }
                    }
                }
            }
            .frame(height: 256)
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .stroke(
                        optics.activeSkySource != .frontTrueDepth ? Color.cyan.opacity(0.8) : Color.white.opacity(0.18),
                        lineWidth: 1.5
                    )
            )

            // Top-Left Automatic Physics Regime Pill
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(autoCollect ? Color.green : Color.cyan)
                        .frame(width: 7, height: 7)
                    Text("AUTO · \(optics.autoRegimeLabel.uppercased())")
                        .font(.system(size: 10.5, weight: .heavy, design: .rounded))
                        .tracking(0.4)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(.black.opacity(0.62), in: Capsule())

                HStack(spacing: 8) {
                    Text("\(optics.vioTrackCount) VIO tracks")
                    Text("·")
                    Text(String(format: "Horizon %.0f%%", optics.horizonLockScore * 100))
                }
                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(.cyan)
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(.black.opacity(0.55), in: Capsule())
            }
            .padding(11)

            // Top-Right Front TrueDepth Zenith Sky-Dome Circular Radar PiP
            VStack(alignment: .trailing, spacing: 4) {
                ZStack {
                    if let cgFront = optics.frontSkyImage {
                        Image(decorative: cgFront, scale: 1.0, orientation: .up)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 86, height: 86)
                            .clipShape(Circle())
                    } else {
                        Circle()
                            .fill(Color.black.opacity(0.65))
                            .frame(width: 86, height: 86)
                    }

                    // Zenith crosshair + Solar dipole bearing arrow
                    Canvas { ctx, size in
                        let c = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                        let r = min(size.width, size.height) * 0.34
                        ctx.stroke(
                            Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2)),
                            with: .color(.white.opacity(0.35)),
                            lineWidth: 1
                        )
                        let ang = optics.solarBearingRad
                        let tip = CGPoint(
                            x: c.x + CGFloat(sin(ang)) * r * 1.1,
                            y: c.y - CGFloat(cos(ang)) * r * 1.1
                        )
                        var vec = Path()
                        vec.move(to: c)
                        vec.addLine(to: tip)
                        ctx.stroke(vec, with: .color(.yellow), lineWidth: 2)
                        ctx.fill(
                            Path(ellipseIn: CGRect(x: tip.x - 3, y: tip.y - 3, width: 6, height: 6)),
                            with: .color(.yellow)
                        )
                    }
                    .frame(width: 86, height: 86)
                }
                .overlay(
                    Circle().stroke(
                        optics.activeSkySource == .frontTrueDepth ? Color.green : Color.white.opacity(0.45),
                        lineWidth: optics.activeSkySource == .frontTrueDepth ? 2.5 : 1.2
                    )
                )
                .shadow(color: .black.opacity(0.4), radius: 6)

                Text(optics.activeSkySource == .frontTrueDepth ? "FRONT SKY ★" : "FRONT SKY")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(.black.opacity(0.6), in: Capsule())
                    .foregroundStyle(optics.activeSkySource == .frontTrueDepth ? .green : .secondary)
            }
            .frame(maxWidth: .infinity, alignment: .trailing)
            .padding(11)
        }
    }

    // MARK: - Effortless Primary Controls
    private var primaryControlCard: some View {
        VStack(spacing: 10) {
            if api.oidc.isSignedIn {
                HStack(spacing: 10) {
                    Button {
                        onToggleAuto(!autoCollect)
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: autoCollect ? "pause.circle.fill" : "figure.walk.motion")
                                .font(.title3)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(autoCollect ? "Silent Auto-Walk Active" : "Start Silent Auto-Walk")
                                    .font(.subheadline.weight(.bold))
                                Text(autoCollect ? "Dual-cam + 100 Hz IMU · Zero shutter sound" : "Walk naturally — auto-labels & streams")
                                    .font(.caption2)
                                    .opacity(0.85)
                            }
                            Spacer()
                            if api.isUploading {
                                ProgressView().tint(.white)
                            }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 11)
                        .background(
                            LinearGradient(
                                colors: autoCollect
                                    ? [Color(red: 0.07, green: 0.58, blue: 0.42), Color(red: 0.05, green: 0.44, blue: 0.34)]
                                    : [Color.blue, Color(red: 0.08, green: 0.38, blue: 0.88)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            ),
                            in: RoundedRectangle(cornerRadius: 16, style: .continuous)
                        )
                    }
                    .foregroundStyle(.white)

                    Button {
                        onCaptureSingle()
                    } label: {
                        VStack(spacing: 3) {
                            Image(systemName: "bolt.horizontal.circle.fill")
                                .font(.title3)
                            Text("Pulse")
                                .font(.caption2.weight(.bold))
                        }
                        .frame(width: 62, height: 58)
                        .background(Color.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    }
                    .foregroundStyle(.cyan)
                    .disabled(api.isUploading)
                }
            } else {
                Button {
                    Task {
                        await api.signInWithOidc()
                        if api.oidc.isSignedIn {
                            onToggleAuto(true)
                        }
                    }
                } label: {
                    HStack {
                        Spacer()
                        if api.oidc.isAuthenticating {
                            ProgressView().tint(.white).padding(.trailing, 6)
                        }
                        Image(systemName: "person.badge.key.fill")
                        Text("Sign In & Start Silent Auto-Walk")
                            .font(.subheadline.weight(.bold))
                        Spacer()
                    }
                    .padding(.vertical, 13)
                    .background(Color.blue, in: RoundedRectangle(cornerRadius: 15, style: .continuous))
                }
                .foregroundStyle(.white)
            }

            HStack {
                Circle()
                    .fill(api.connected ? Color.green : Color.orange)
                    .frame(width: 7, height: 7)
                Text(api.lastFeedback)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                if api.pendingQueueCount > 0 {
                    Button("Sync \(api.pendingQueueCount)Q") {
                        Task { await api.flushPendingQueue() }
                    }
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.orange)
                }
            }
        }
        .padding(13)
        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: - Science Telemetry Grid
    private var scienceMetricsGrid: some View {
        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
            metricTile(
                kicker: "SKY RADIOMETRY",
                value: String(format: "EV %.1f", optics.liveEv100),
                detail: String(format: "Rayleigh B/R %.2f · SNR %.1f", optics.liveBlueRedRatio, optics.liveDipoleSnr),
                accent: .cyan,
                progress: min(1.0, max(0.05, (optics.liveBlueRedRatio - 0.85) / 0.95))
            )

            metricTile(
                kicker: "DUAL-CAM SKY SHARE",
                value: optics.activeSkySource == .frontTrueDepth ? "Front Zenith" : "Back 108.6°",
                detail: String(format: "Back %.0f%% · Front %.0f%% sky", optics.backSkyFraction * 100, optics.frontSkyFraction * 100),
                accent: .green,
                progress: max(optics.backSkyFraction, optics.frontSkyFraction)
            )

            metricTile(
                kicker: "GOOGLE-VPS VIO",
                value: "\(optics.vioTrackCount) pts",
                detail: String(format: "Flow %.0f px/s · Horizon %.0f%%", optics.opticalFlowPxS, optics.horizonLockScore * 100),
                accent: .mint,
                progress: min(1.0, Double(optics.vioTrackCount) / 60.0)
            )

            metricTile(
                kicker: "100 HZ IMU & WMM",
                value: String(format: "%.0f Hz", motion.sampleRateHz),
                detail: String(
                    format: "B %.1f µT · %.0f hPa",
                    motion.magneticFieldUtNorm ?? 0,
                    motion.pressureDisplayHpa ?? 1013
                ),
                accent: .yellow,
                progress: min(1.0, motion.sampleRateHz / 100.0)
            )
        }
    }

    private func metricTile(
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

    // MARK: - Live Blind Zero-Trust PNT Convergence Sparkline
    private var convergenceSparklineCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("ZERO-TRUST BLIND SOLVER VS. ISOLATED GPS")
                        .font(.system(size: 9.5, weight: .heavy, design: .rounded))
                        .foregroundStyle(.teal)
                        .tracking(0.7)
                    if let lastErr = api.lastBlindErrorM {
                        Text(lastErr >= 1000
                             ? String(format: "Latest Δ %.2f km (%d streamed)", lastErr / 1000.0, api.serverCapturesCount)
                             : String(format: "Latest Δ %.0f m (%d streamed)", lastErr, api.serverCapturesCount))
                            .font(.subheadline.weight(.bold).monospacedDigit())
                    } else {
                        Text("Stream packets while walking to plot live PNT convergence")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer()
                if let snap = truth.currentSnapshot() {
                    Text(String(format: "Ref ±%.0fm", snap.horizAccM))
                        .font(.caption2.monospacedDigit())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.blue.opacity(0.22), in: Capsule())
                        .foregroundStyle(.cyan)
                }
            }

            Canvas { ctx, size in
                let pts = api.errorHistoryM
                guard pts.count >= 2 else {
                    var base = Path()
                    base.move(to: CGPoint(x: 0, y: size.height * 0.5))
                    base.addLine(to: CGPoint(x: size.width, y: size.height * 0.5))
                    ctx.stroke(base, with: .color(.white.opacity(0.12)), style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
                    return
                }
                let maxV = max(100.0, pts.max() ?? 1000.0)
                let minV = min(0.0, pts.min() ?? 0.0)
                let span = max(1.0, maxV - minV)

                var line = Path()
                for (i, v) in pts.enumerated() {
                    let x = CGFloat(i) / CGFloat(pts.count - 1) * size.width
                    let y = size.height - CGFloat((v - minV) / span) * (size.height - 10) - 5
                    if i == 0 { line.move(to: CGPoint(x: x, y: y)) }
                    else { line.addLine(to: CGPoint(x: x, y: y)) }
                }
                ctx.stroke(line, with: .color(.teal), lineWidth: 2.2)
            }
            .frame(height: 54)
        }
        .padding(13)
        .background(Color.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    // MARK: - Discreet Advanced Drawer
    private var accountDrawer: some View {
        DisclosureGroup("Server, OIDC & RTX 4090 Controls", isExpanded: $showAccountSettings) {
            VStack(alignment: .leading, spacing: 10) {
                TextField("https://skysolve.imabee.com", text: $api.domain)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .padding(9)
                    .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))

                if api.oidc.isSignedIn {
                    HStack(spacing: 10) {
                        Button("Refresh") {
                            Task { await api.checkStatus() }
                        }
                        .buttonStyle(.bordered)

                        if api.canRetrain {
                            Button("Run RTX 4090 Retrain") {
                                Task { await api.triggerRetrain() }
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.indigo)
                            .disabled(!api.connected || api.serverTrainingActive)
                        }

                        Spacer()

                        Button("Sign Out", role: .destructive) {
                            onToggleAuto(false)
                            Task { await api.signOut() }
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
            .padding(.top, 8)
        }
        .font(.footnote.weight(.semibold))
        .padding(13)
        .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}
