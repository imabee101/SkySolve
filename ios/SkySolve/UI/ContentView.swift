import SwiftUI

struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase

    @StateObject private var optics = OpticsCaptureEngine()
    @StateObject private var motion = MotionSensorHub()
    @StateObject private var referenceTracker = ReferenceLocationTracker()
    @StateObject private var syncClient = TelemetrySyncClient()
    @StateObject private var mapController = MapWebController()

    @State private var showVisor = false
    @State private var showSignIn = false
    @State private var showNerdStats = false
    @State private var autoEngineTask: Task<Void, Never>?

    var body: some View {
        ZStack(alignment: .topTrailing) {
            SkySolveWebContainer(
                optics: optics,
                motion: motion,
                controller: mapController,
                onOpenVisor: { showVisor = true }
            )
            .ignoresSafeArea()

            // Clean Consumer Floating Controls (Live View + Account / Stats for Nerds)
            HStack(spacing: 8) {
                Button {
                    showVisor = true
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "viewfinder")
                            .font(.caption.weight(.bold))
                        Text("Live View")
                            .font(.caption.weight(.bold))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().stroke(Color.white.opacity(0.75), lineWidth: 1))
                }
                .foregroundStyle(.primary)

                Menu {
                    if syncClient.oidc.isSignedIn {
                        if let user = syncClient.authenticatedUser {
                            Text("Signed in as \(user)")
                        }
                        Button {
                            showNerdStats = true
                        } label: {
                            Label("Stats for Nerds", systemImage: "waveform.path.ecg")
                        }
                        Divider()
                        Button(role: .destructive) {
                            referenceTracker.stop()
                            Task { await syncClient.signOut() }
                        } label: {
                            Label("Sign Out", systemImage: "rectangle.portrait.and.arrow.right")
                        }
                    } else {
                        Button {
                            showSignIn = true
                        } label: {
                            Label("Sign In", systemImage: "person.crop.circle")
                        }
                        Button {
                            showNerdStats = true
                        } label: {
                            Label("Stats for Nerds", systemImage: "waveform.path.ecg")
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        if syncClient.oidc.isSignedIn {
                            Circle()
                                .fill(syncClient.connected ? Color.green : Color.blue)
                                .frame(width: 8, height: 8)
                            Text(syncClient.authenticatedUser ?? "Account")
                                .font(.caption.weight(.semibold))
                                .lineLimit(1)
                        } else {
                            Image(systemName: "person.crop.circle")
                                .font(.subheadline.weight(.semibold))
                            Text("Sign in")
                                .font(.caption.weight(.bold))
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().stroke(Color.white.opacity(0.75), lineWidth: 1))
                }
                .foregroundStyle(.primary)
            }
            .shadow(color: .black.opacity(0.14), radius: 8, y: 3)
            .padding(.top, 10)
            .padding(.trailing, 12)
        }
        .sheet(isPresented: $showVisor) {
            LiveVisorSheet(
                optics: optics,
                motion: motion,
                mapController: mapController,
                onOpenNerdStats: { showNerdStats = true }
            )
        }
        .sheet(isPresented: $showSignIn) {
            NativeSignInSheet(
                syncClient: syncClient,
                onSignedIn: {
                    referenceTracker.start()
                }
            )
        }
        .sheet(isPresented: $showNerdStats) {
            NerdStatsSheet(
                optics: optics,
                motion: motion,
                mapController: mapController
            )
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                startContinuousAutomaticEngine()
            } else if phase == .background {
                stopContinuousAutomaticEngine()
            }
        }
        .task {
            await syncClient.refreshStatus()
            if syncClient.oidc.isSignedIn {
                referenceTracker.start()
                await syncClient.flushPendingQueue()
            }
            startContinuousAutomaticEngine()
        }
    }

    /// Starts 100% automatic silent positioning + optional background sync as soon as the app is active.
    private func startContinuousAutomaticEngine() {
        guard autoEngineTask == nil else { return }
        motion.start()
        if syncClient.oidc.isSignedIn {
            referenceTracker.start()
        }

        autoEngineTask = Task {
            try? await optics.startCamera(surveyLiDAR: false)
            try? await Task.sleep(nanoseconds: 700_000_000)

            var tickCount = 0
            while !Task.isCancelled {
                let (recent, up, _, _) = motion.recentSamples(maxCount: 4)
                let gyroNorm: Double = {
                    guard let g = recent.last?.gyro, g.count == 3 else { return 0 }
                    return (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).squareRoot()
                }()
                optics.updateMotionHint(upDev: up, gyroNorm: gyroNorm)

                // Continuous silent visual-inertial step (~3 Hz on map, ~6 Hz in Live View)
                await mapController.stepAutoVisualFrame()

                tickCount += 1
                // Every ~2.4s when motion blur is low, run automatic silent sky+compass solve
                if tickCount % 7 == 0 && gyroNorm < 0.85 {
                    _ = await mapController.stepAutoSkySolve()
                }

                // Every ~5.6s when signed in, stream silent telemetry packet in background
                if tickCount % 16 == 0 && syncClient.oidc.isSignedIn && gyroNorm < 0.70 {
                    await captureAndSyncSilently()
                }

                try? await Task.sleep(nanoseconds: showVisor ? 180_000_000 : 340_000_000)
            }
        }
    }

    private func stopContinuousAutomaticEngine() {
        autoEngineTask?.cancel()
        autoEngineTask = nil
        optics.stop()
        referenceTracker.stop()
    }

    private func captureAndSyncSilently() async {
        guard syncClient.oidc.isSignedIn, !syncClient.isSyncing else { return }
        do {
            if !optics.isRunning || optics.isSurveyLiDAR {
                try await optics.startCamera(surveyLiDAR: false)
                try? await Task.sleep(nanoseconds: 300_000_000)
            }
            let (imuWindow, _, _, pHpa) = motion.recentSamples(maxCount: 110)
            let (frames, telemetry) = try await optics.captureSilentAutoBurst(
                frameCount: 4,
                magNormUt: motion.magneticFieldUtNorm,
                pressureHpa: pHpa
            )
            let snap = referenceTracker.currentSnapshot()
            let evalPayload = SkyPackEncoder.EvalTruthPayload(
                ref_lat: snap?.lat,
                ref_lon: snap?.lon,
                ref_alt_m: snap?.altM,
                unverified_device_utc: snap?.wallUtc ?? Date().timeIntervalSince1970,
                notes: "ios_auto_silent"
            )
            let packData = try SkyPackEncoder.encode(
                frames: frames,
                imu: imuWindow,
                lensPreset: telemetry.active_sky_camera,
                weatherTag: telemetry.auto_regime,
                evalTruth: evalPayload
            )
            await syncClient.syncSkyPackSilently(
                skypack: packData,
                weatherTag: telemetry.auto_regime,
                telemetry: telemetry
            )
        } catch {}
    }
}
