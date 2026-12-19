import SwiftUI

struct ContentView: View {
    @StateObject private var optics = OpticsCaptureEngine()
    @StateObject private var motion = MotionSensorHub()
    @StateObject private var truth = TrainingGroundTruth()
    @StateObject private var api = TrainingApiClient()

    @State private var showVisor = false
    @State private var autoCollect = false
    @State private var collectorTask: Task<Void, Never>?

    var body: some View {
        ZStack(alignment: .top) {
            SkySolveWebContainer(optics: optics, motion: motion)
                .ignoresSafeArea()

            // Minimal Effortless Control Bar (1-Tap Auto-Walk + Live Google-Maps-Style Science Visor)
            HStack(spacing: 8) {
                if api.oidc.isSignedIn {
                    Button {
                        setAutoCollect(!autoCollect)
                    } label: {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(autoCollect ? Color.green : Color.gray.opacity(0.6))
                                .frame(width: 8, height: 8)
                            Text(autoCollect ? "AUTO WALK" : "Start Walk")
                                .font(.caption.weight(.bold))
                            if api.serverCapturesCount > 0 {
                                Text("· #\(api.serverCapturesCount)")
                                    .font(.caption2.monospacedDigit())
                            }
                            if let err = api.lastBlindErrorM {
                                Text(err >= 1000 ? String(format: "Δ%.1fkm", err / 1000) : String(format: "Δ%.0fm", err))
                                    .font(.caption2.weight(.semibold).monospacedDigit())
                                    .foregroundStyle(.teal)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().stroke(autoCollect ? Color.green.opacity(0.7) : Color.white.opacity(0.75), lineWidth: 1.2))
                    }
                    .foregroundStyle(.primary)
                } else {
                    Button {
                        Task {
                            await api.signInWithOidc()
                            if api.oidc.isSignedIn {
                                setAutoCollect(true)
                                showVisor = true
                            }
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Circle().fill(Color.blue).frame(width: 8, height: 8)
                            Text(api.oidc.isAuthenticating ? "Signing In…" : "Sign In · Auto-Collect")
                                .font(.caption.weight(.bold))
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().stroke(Color.white.opacity(0.8), lineWidth: 1))
                    }
                    .foregroundStyle(.primary)
                }

                Button {
                    showVisor = true
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "viewfinder")
                            .font(.caption.weight(.bold))
                        Text("Visor")
                            .font(.caption.weight(.bold))
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 7)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().stroke(Color.white.opacity(0.75), lineWidth: 1))
                }
                .foregroundStyle(.primary)
            }
            .shadow(color: .black.opacity(0.14), radius: 8, y: 3)
            .padding(.top, 8)
        }
        .sheet(isPresented: $showVisor) {
            TrainingStudioSheet(
                optics: optics,
                motion: motion,
                truth: truth,
                api: api,
                autoCollect: $autoCollect,
                onToggleAuto: { setAutoCollect($0) },
                onCaptureSingle: { Task { await collectAndUploadPacket() } }
            )
        }
        .task {
            motion.start()
            await api.checkStatus()
            // Continuous lightweight IMU -> Optics hint feeder for de-blurred stride gating
            while !Task.isCancelled {
                let (recent, up, _, _) = motion.recentSamples(maxCount: 4)
                let gyroNorm: Double = {
                    guard let g = recent.last?.gyro, g.count == 3 else { return 0 }
                    return (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).squareRoot()
                }()
                optics.updateMotionHint(upDev: up, gyroNorm: gyroNorm)
                try? await Task.sleep(nanoseconds: 140_000_000)
            }
        }
    }

    private func setAutoCollect(_ enabled: Bool) {
        autoCollect = enabled
        collectorTask?.cancel()
        if enabled {
            motion.start()
            truth.startForTrainingCollection()
            collectorTask = Task {
                try? await optics.startCamera(surveyLiDAR: false)
                // Brief warmup for continuous dual-camera ring buffer
                try? await Task.sleep(nanoseconds: 750_000_000)
                while !Task.isCancelled && autoCollect {
                    // Wait up to 1.2s for low angular velocity phase of walking stride (< 0.65 rad/s)
                    for _ in 0..<8 {
                        let (s, _, _, _) = motion.recentSamples(maxCount: 2)
                        if let g = s.last?.gyro, g.count == 3 {
                            let w = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).squareRoot()
                            if w < 0.65 { break }
                        }
                        try? await Task.sleep(nanoseconds: 150_000_000)
                    }
                    await collectAndUploadPacket()
                    try? await Task.sleep(nanoseconds: 4_500_000_000)
                }
            }
        } else {
            truth.stop()
        }
    }

    private func collectAndUploadPacket() async {
        guard !api.isUploading else { return }
        do {
            if !optics.isRunning || optics.isSurveyLiDAR {
                try await optics.startCamera(surveyLiDAR: false)
                try? await Task.sleep(nanoseconds: 400_000_000)
            }
            let (imuWindow, _, _, pHpa) = motion.recentSamples(maxCount: 110)
            let (frames, telemetry) = try await optics.captureSilentAutoBurst(
                frameCount: 4,
                magNormUt: motion.magneticFieldUtNorm,
                pressureHpa: pHpa
            )
            let snap = truth.currentSnapshot()
            let evalPayload = SkyPackEncoder.EvalTruthPayload(
                ref_lat: snap?.lat,
                ref_lon: snap?.lon,
                ref_alt_m: snap?.altM,
                unverified_device_utc: snap?.wallUtc ?? Date().timeIntervalSince1970,
                notes: "auto_multicam_silent"
            )
            let packData = try SkyPackEncoder.encode(
                frames: frames,
                imu: imuWindow,
                lensPreset: telemetry.active_sky_camera,
                weatherTag: telemetry.auto_regime,
                evalTruth: evalPayload
            )
            await api.uploadSkyPack(
                skypack: packData,
                dng: nil,
                weatherTag: telemetry.auto_regime,
                telemetry: telemetry
            )
        } catch {
            api.lastFeedback = "Stream warmup: \(error.localizedDescription)"
        }
    }
}
