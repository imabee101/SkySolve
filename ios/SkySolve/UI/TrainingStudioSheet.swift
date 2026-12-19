import SwiftUI

/// Native SwiftUI Training Data Studio:
/// Authenticates against the SkySolve HTTPS domain via OpenID Connect 1.0 + PKCE (`S256`),
/// captures true 14-bit Bayer RAW sensor bursts + 100 Hz CoreMotion IMU/Mag/Barometer + isolated GPS/UTC
/// ground-truth labels (`EVALTRTH`), verifies SHA-256 upload integrity, displays blind PNT error vs. GPS,
/// and triggers GPU fine-tuning jobs remotely.
struct TrainingStudioSheet: View {
    @ObservedObject var optics: OpticsCaptureEngine
    @ObservedObject var motion: MotionSensorHub
    @ObservedObject var truth: TrainingGroundTruth
    @ObservedObject var api: TrainingApiClient

    @Environment(\.dismiss) private var dismiss

    @State private var weatherTag = "heavy_overcast"
    @State private var burstCount = 4
    @State private var includeDng = false
    @State private var includeEvalTruth = true
    @State private var fieldNotes = ""
    @State private var isCapturing = false
    @State private var autoStream = false
    @State private var autoTask: Task<Void, Never>?

    private let weatherOptions: [(String, String)] = [
        ("heavy_overcast", "Heavy Overcast"),
        ("thin_cloud", "Thin / Broken Clouds"),
        ("clear_day", "Clear Daytime"),
        ("twilight", "Civil / Nautical Twilight"),
        ("night_sky", "Night Sky (Stars / Moon)"),
        ("rain_fog", "Rain / Fog"),
        ("indoor_walk", "Indoor / Urban Walk"),
    ]

    private var domainIsBlank: Bool {
        api.domain.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("SkySolve Domain & OIDC Authentication") {
                    TextField("pnt.yourdomain.com", text: $api.domain)
                        .keyboardType(.URL)
                        .textContentType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()

                    HStack(spacing: 8) {
                        Circle()
                            .fill(api.connected ? Color.green : (api.oidc.isSignedIn ? Color.yellow : Color.orange))
                            .frame(width: 9, height: 9)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(api.lastFeedback)
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                            if let issuer = api.oidcIssuer {
                                Text("OIDC Issuer: \(issuer)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.tertiary)
                            }
                            if let sha = api.latestModelSha256 {
                                Text("Active Model SHA-256: \(sha.prefix(16))…")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.tertiary)
                            }
                        }
                    }

                    if api.oidc.isSignedIn {
                        HStack(spacing: 10) {
                            Button("Refresh") {
                                Task { await api.checkStatus() }
                            }
                            .buttonStyle(.bordered)

                            if api.pendingQueueCount > 0 {
                                Button("Sync (\(api.pendingQueueCount))") {
                                    Task { await api.flushPendingQueue() }
                                }
                                .buttonStyle(.borderedProminent)
                            }

                            if api.canRetrain {
                                Button("Retrain GPU") {
                                    Task { await api.triggerRetrain() }
                                }
                                .buttonStyle(.bordered)
                                .disabled(!api.connected || api.serverTrainingActive)
                            }

                            Spacer()

                            Button("Sign Out", role: .destructive) {
                                Task { await api.signOut() }
                            }
                            .buttonStyle(.bordered)
                        }
                    } else {
                        Button {
                            Task { await api.signInWithOidc() }
                        } label: {
                            HStack {
                                Spacer()
                                if api.oidc.isAuthenticating {
                                    ProgressView()
                                        .padding(.trailing, 8)
                                }
                                Text("Sign In with OIDC")
                                    .font(.subheadline.weight(.semibold))
                                Spacer()
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(domainIsBlank || api.oidc.isAuthenticating)
                    }
                }

                Section("Raw Sensor Viewfinder") {
                    CameraPreviewView(session: optics.captureSession)
                        .frame(height: 210)
                        .clipShape(RoundedRectangle(cornerRadius: 14))

                    Picker("Optical Lens", selection: $optics.selectedLens) {
                        ForEach(OpticsCaptureEngine.LensChoice.allCases) { lens in
                            Text(lens.label).tag(lens)
                        }
                    }
                    .onChange(of: optics.selectedLens) { _, newLens in
                        Task { try? await optics.startCamera(lens: newLens, surveyLiDAR: false) }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text(optics.statusText)
                            .font(.caption.weight(.semibold))
                        HStack(spacing: 12) {
                            Text(String(format: "IMU %.0f Hz", motion.sampleRateHz))
                            if let m = motion.magneticFieldUtNorm {
                                Text(String(format: "Mag %.1f µT", m))
                            }
                            if let p = motion.pressureDisplayHpa {
                                Text(String(format: "Baro %.1f hPa", p))
                            }
                        }
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)

                        if includeEvalTruth {
                            if let snap = truth.currentSnapshot() {
                                Text(String(format: "Isolated Eval GPS: %.5f°, %.5f° (±%.1f m)", snap.lat, snap.lon, snap.horizAccM))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.blue)
                            } else {
                                Text("Isolated Eval GPS: Acquiring satellite reference…")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                            }
                        }
                    }
                }

                Section("Training Sample Configuration") {
                    Picker("Weather Regime", selection: $weatherTag) {
                        ForEach(weatherOptions, id: \.0) { id, title in
                            Text(title).tag(id)
                        }
                    }
                    Stepper("14-Bit Bayer RAW Burst: \(burstCount) frames", value: $burstCount, in: 1...6)
                    Toggle("Attach Full 12MP Lossless .DNG Sidecar", isOn: $includeDng)
                    Toggle("Attach Isolated Eval GPS/UTC Footer", isOn: $includeEvalTruth)
                        .onChange(of: includeEvalTruth) { _, on in
                            if on { truth.startForTrainingCollection() } else { truth.stop() }
                        }
                    TextField("Field notes (e.g. thick stratus, wet street)", text: $fieldNotes)
                }

                Section {
                    Button {
                        Task { await captureAndUploadOnce() }
                    } label: {
                        HStack {
                            Spacer()
                            if isCapturing || api.isUploading {
                                ProgressView()
                                    .padding(.trailing, 8)
                            }
                            Text(isCapturing ? "Capturing 14-Bit RAW + IMU…" : "Capture RAW Burst & Upload")
                                .font(.headline)
                            Spacer()
                        }
                    }
                    .disabled(isCapturing || api.isUploading)

                    Toggle("Auto-Stream Sample Every 15 Seconds", isOn: $autoStream)
                        .onChange(of: autoStream) { _, active in
                            toggleAutoStream(active)
                        }
                }

                if let log = api.lastTrainLog, !log.isEmpty {
                    Section("Latest GPU Training Job Output") {
                        ScrollView(.horizontal) {
                            Text(log)
                                .font(.system(size: 11, design: .monospaced))
                        }
                        .frame(maxHeight: 160)
                    }
                }
            }
            .navigationTitle("Training Studio")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
            .task {
                motion.start()
                if includeEvalTruth {
                    truth.startForTrainingCollection()
                }
                if !optics.isRunning || optics.isSurveyLiDAR {
                    try? await optics.startCamera(lens: optics.selectedLens, surveyLiDAR: false)
                }
                await api.checkStatus()
            }
            .onDisappear {
                autoStream = false
                autoTask?.cancel()
                truth.stop()
            }
        }
    }

    private func toggleAutoStream(_ enabled: Bool) {
        autoTask?.cancel()
        guard enabled else { return }
        autoTask = Task {
            while !Task.isCancelled && autoStream {
                await captureAndUploadOnce()
                try? await Task.sleep(nanoseconds: 15_000_000_000)
            }
        }
    }

    private func captureAndUploadOnce() async {
        guard !isCapturing else { return }
        isCapturing = true
        defer { isCapturing = false }

        do {
            motion.beginRecordingWindow()
            let rawFrames = try await optics.captureRawBurst(frameCount: burstCount, includeDngFile: includeDng)
            try? await Task.sleep(nanoseconds: 120_000_000)
            let imuSamples = motion.finishRecordingWindow()

            let evalPayload: SkyPackEncoder.EvalTruthPayload? = {
                guard includeEvalTruth else { return nil }
                let snap = truth.currentSnapshot()
                return .init(
                    ref_lat: snap?.lat,
                    ref_lon: snap?.lon,
                    ref_alt_m: snap?.altM,
                    unverified_device_utc: snap?.wallUtc ?? Date().timeIntervalSince1970,
                    notes: fieldNotes
                )
            }()

            let packData = try SkyPackEncoder.encode(
                frames: rawFrames,
                imu: imuSamples,
                lensPreset: optics.selectedLens.rawValue,
                weatherTag: weatherTag,
                evalTruth: evalPayload
            )
            let dngData = rawFrames.last?.fullDngData
            await api.uploadSkyPack(skypack: packData, dng: dngData, weatherTag: weatherTag)
        } catch {
            api.lastFeedback = "Capture error: \(error.localizedDescription)"
        }
    }
}
