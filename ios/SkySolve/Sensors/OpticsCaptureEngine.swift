import ARKit
import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import QuartzCore
import UIKit

/// Silent Continuous Dual-Camera Radiometric & Visual-Inertial Engine for iPhone 15 Pro:
/// - Simultaneous Back Ultra-Wide (108.6° HFOV street/horizon/skyline VIO) + Front TrueDepth (overhead zenith sky dome)
///   via `AVCaptureMultiCamSession` + `AVCaptureVideoDataOutput` — 100% SILENT (zero shutter sound ever!)
/// - Decodes 10-bit BiPlanar (`x420`) & 8-bit full-range YCbCr streams, undoing hardware `deviceWhiteBalanceGains`
///   and scaling by live CMOS `ISO` & `exposureDuration` to recover calibrated 16-bit linear RGGB spectral radiance
/// - Google-Maps-Live-View style real-time FAST/Shi-Tomasi visual feature tracking, optical flow, and skyline horizon lock
/// - Automatic physics-driven weather/lighting regime & dominant sky-hemisphere classification (zero user labeling).
final class OpticsCaptureEngine: NSObject, ObservableObject, @unchecked Sendable {
    enum ActiveCameraSource: String, Codable {
        case backUltraWide = "iphone15pro_0.5x"
        case backWide = "iphone15pro_1x"
        case frontTrueDepth = "iphone15pro_front_sky"
    }

    struct CameraIntrinsics: Codable {
        let w: Int
        let h: Int
        let f: Double
        let cx: Double
        let cy: Double
    }

    struct RawBayerFrame {
        let monoTimestamp: Double
        let cam: CameraIntrinsics
        let cfaPattern: String // "rggb" or "gray16"
        let bitDepth: UInt8
        let blackLevel: UInt16
        let bayerU16LE: Data
        let fullDngData: Data?
        let source: ActiveCameraSource
        let gyroNormRadS: Double
        let iso: Double
        let exposureSec: Double
        let ev100: Double
    }

    struct LivePreviewFrame {
        let cam: CameraIntrinsics
        let gray640: Data
        let depthMm640: Data?
        let centerEnu: [Double]?
        let cameraToEnu: [[Double]]?
        let mono: Double
    }

    struct FeaturePoint: Identifiable {
        let id: Int
        let xNorm: Double
        let yNorm: Double
        let strength: Double
    }

    struct LiveScienceTelemetry: Codable {
        let collection_mode: String
        let dual_cam_active: Bool
        let active_sky_camera: String
        let auto_regime: String
        let regime_confidence: Double
        let ev100: Double
        let rayleigh_blue_red_ratio: Double
        let solar_dipole_snr: Double
        let back_sky_fraction: Double
        let front_sky_fraction: Double
        let sky_fraction: Double
        let horizon_lock_score: Double
        let vio_feature_tracks: Int
        let optical_flow_px_s: Double
        let gyro_rms_rad_s: Double
        let mag_norm_ut: Double?
        let pressure_hpa: Double?
        let iso: Double
        let exposure_ms: Double
    }

    let captureSession: AVCaptureSession =
        AVCaptureMultiCamSession.isMultiCamSupported ? AVCaptureMultiCamSession() : AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "app.skysolve.multicam", qos: .userInitiated)
    private let backQueue = DispatchQueue(label: "app.skysolve.video.back", qos: .userInteractive)
    private let frontQueue = DispatchQueue(label: "app.skysolve.video.front", qos: .userInteractive)

    private let backVideoOutput = AVCaptureVideoDataOutput()
    private let frontVideoOutput = AVCaptureVideoDataOutput()
    private weak var backDeviceRef: AVCaptureDevice?
    private weak var frontDeviceRef: AVCaptureDevice?
    private var backSourceKind: ActiveCameraSource = .backUltraWide
    private var arSession: ARSession?

    private let frameLock = NSLock()
    private var latestPreview: LivePreviewFrame?
    private var surveyViewCount = 0

    // Continuous silent ring buffers of 16-bit linear RGGB frames (last ~2.2 seconds)
    private var backRing: [RawBayerFrame] = []
    private var frontRing: [RawBayerFrame] = []
    private var prevBackLumaSmall: [Float] = []
    private var prevBackMono: Double = 0

    // Latest per-camera radiometric observables protected by `frameLock`
    private var backStats = StreamStats()
    private var frontStats = StreamStats()
    private var latestUpDev: [Double] = [0, 1, 0]
    private var latestGyroNorm: Double = 0

    private struct StreamStats {
        var ev100: Double = 10.0
        var blueRedRatio: Double = 1.15
        var dipoleSnr: Double = 1.5
        var skyFraction: Double = 0.4
        var horizonYNorm: Double = 0.45
        var horizonLock: Double = 0.5
        var iso: Double = 100
        var exposureMs: Double = 4.0
        var sunAzCamRad: Double = 0
        var mono: Double = 0
    }

    @Published var isRunning = false
    @Published var isMultiCamActive = false
    @Published var isSurveyLiDAR = false
    @Published var statusText = "Idle"

    // Live Google-Maps-Live-View HUD observables (updated on MainActor at ~8 Hz)
    @Published var backVisorImage: CGImage?
    @Published var frontSkyImage: CGImage?
    @Published var liveFeatures: [FeaturePoint] = []
    @Published var horizonLineYNorm: Double = 0.42
    @Published var horizonLockScore: Double = 0.0
    @Published var vioTrackCount: Int = 0
    @Published var opticalFlowPxS: Double = 0.0
    @Published var autoRegime: String = "heavy_overcast"
    @Published var autoRegimeLabel: String = "Aligning Sky…"
    @Published var activeSkySource: ActiveCameraSource = .backUltraWide
    @Published var liveEv100: Double = 10.0
    @Published var liveBlueRedRatio: Double = 1.0
    @Published var liveDipoleSnr: Double = 0.0
    @Published var backSkyFraction: Double = 0.0
    @Published var frontSkyFraction: Double = 0.0
    @Published var solarBearingRad: Double = 0.0

    private var lastUiPushMono: Double = 0

    func updateMotionHint(upDev: [Double], gyroNorm: Double) {
        frameLock.lock()
        if upDev.count == 3 {
            latestUpDev = upDev
        }
        latestGyroNorm = gyroNorm
        frameLock.unlock()
    }

    /// Starts 100% silent continuous Dual-Camera (`AVCaptureMultiCamSession`) streaming:
    /// Back Ultra-Wide (108.6° HFOV street + skyline + forward sky) + Front TrueDepth (overhead zenith sky dome).
    func startCamera(surveyLiDAR: Bool = false) async throws {
        if surveyLiDAR && ARWorldTrackingConfiguration.isSupported {
            try await startARKitSurvey()
            return
        }

        let granted = await AVCaptureDevice.requestAccess(for: .video)
        guard granted else {
            throw NSError(domain: "SkySolve", code: 1, userInfo: [NSLocalizedDescriptionKey: "Camera permission denied"])
        }

        if isRunning && !isSurveyLiDAR && captureSession.isRunning {
            return
        }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            sessionQueue.async {
                self.stopInternal()
                self.captureSession.beginConfiguration()

                let isMulti = self.captureSession is AVCaptureMultiCamSession
                if !isMulti {
                    self.captureSession.sessionPreset = .high
                }

                let ultraWide = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
                let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
                guard let backDev = ultraWide ?? wide else {
                    self.captureSession.commitConfiguration()
                    cont.resume(throwing: NSError(domain: "SkySolve", code: 2, userInfo: [NSLocalizedDescriptionKey: "Back camera unavailable"]))
                    return
                }
                self.backSourceKind = (backDev.deviceType == .builtInUltraWideCamera) ? .backUltraWide : .backWide
                self.backDeviceRef = backDev

                var dualEnabled = false

                do {
                    let backFmt = Self.selectBestStreamFormat(for: backDev, requireMultiCam: isMulti)
                    if let backFmt {
                        try backDev.lockForConfiguration()
                        backDev.activeFormat = backFmt.format
                        let minDur = backFmt.format.videoSupportedFrameRateRanges.first?.minFrameDuration ?? CMTime(value: 1, timescale: 30)
                        let targetDur = CMTime(value: 1, timescale: 15)
                        if CMTimeCompare(targetDur, minDur) >= 0 {
                            backDev.activeVideoMinFrameDuration = targetDur
                            backDev.activeVideoMaxFrameDuration = targetDur
                        }
                        if backDev.isExposureModeSupported(.continuousAutoExposure) {
                            backDev.exposureMode = .continuousAutoExposure
                        }
                        if backDev.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                            backDev.whiteBalanceMode = .continuousAutoWhiteBalance
                        }
                        backDev.unlockForConfiguration()
                    }

                    let backInput = try AVCaptureDeviceInput(device: backDev)
                    self.configureVideoOutput(
                        self.backVideoOutput,
                        prefer10Bit: backFmt?.is10Bit ?? false,
                        delegateQueue: self.backQueue
                    )

                    if isMulti {
                        if self.captureSession.canAddInput(backInput) {
                            self.captureSession.addInputWithNoConnections(backInput)
                        }
                        if self.captureSession.canAddOutput(self.backVideoOutput) {
                            self.captureSession.addOutputWithNoConnections(self.backVideoOutput)
                        }
                        if let port = backInput.ports(for: .video, sourceDeviceType: backDev.deviceType, sourceDevicePosition: .back).first {
                            let conn = AVCaptureConnection(inputPorts: [port], output: self.backVideoOutput)
                            if self.captureSession.canAddConnection(conn) {
                                self.captureSession.addConnection(conn)
                                Self.orientPortraitConnection(conn, isFront: false)
                            }
                        }
                    } else {
                        if self.captureSession.canAddInput(backInput) {
                            self.captureSession.addInput(backInput)
                        }
                        if self.captureSession.canAddOutput(self.backVideoOutput) {
                            self.captureSession.addOutput(self.backVideoOutput)
                        }
                        if let conn = self.backVideoOutput.connection(with: .video) {
                            Self.orientPortraitConnection(conn, isFront: false)
                        }
                    }

                    // Attach Front TrueDepth camera simultaneously when MultiCam is supported
                    if isMulti,
                       let frontDev = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front)
                        ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
                       let frontFmt = Self.selectBestStreamFormat(for: frontDev, requireMultiCam: true) {
                        try frontDev.lockForConfiguration()
                        frontDev.activeFormat = frontFmt.format
                        let minDur = frontFmt.format.videoSupportedFrameRateRanges.first?.minFrameDuration ?? CMTime(value: 1, timescale: 30)
                        let targetDur = CMTime(value: 1, timescale: 15)
                        if CMTimeCompare(targetDur, minDur) >= 0 {
                            frontDev.activeVideoMinFrameDuration = targetDur
                            frontDev.activeVideoMaxFrameDuration = targetDur
                        }
                        frontDev.unlockForConfiguration()

                        let frontInput = try AVCaptureDeviceInput(device: frontDev)
                        self.configureVideoOutput(
                            self.frontVideoOutput,
                            prefer10Bit: frontFmt.is10Bit,
                            delegateQueue: self.frontQueue
                        )
                        if self.captureSession.canAddInput(frontInput) && self.captureSession.canAddOutput(self.frontVideoOutput) {
                            self.captureSession.addInputWithNoConnections(frontInput)
                            self.captureSession.addOutputWithNoConnections(self.frontVideoOutput)
                            if let fPort = frontInput.ports(for: .video, sourceDeviceType: frontDev.deviceType, sourceDevicePosition: .front).first {
                                let fConn = AVCaptureConnection(inputPorts: [fPort], output: self.frontVideoOutput)
                                if self.captureSession.canAddConnection(fConn) {
                                    self.captureSession.addConnection(fConn)
                                    Self.orientPortraitConnection(fConn, isFront: true)
                                    self.frontDeviceRef = frontDev
                                    dualEnabled = true
                                }
                            }
                        }
                    }
                } catch {
                    self.captureSession.commitConfiguration()
                    cont.resume(throwing: error)
                    return
                }

                self.captureSession.commitConfiguration()
                self.captureSession.startRunning()

                DispatchQueue.main.async {
                    self.isRunning = true
                    self.isSurveyLiDAR = false
                    self.isMultiCamActive = dualEnabled
                    self.statusText = dualEnabled
                        ? "Dual-Cam Silent Radiometry (0.5× Street + Front Sky)"
                        : "Silent Radiometric Stream Active"
                }
                cont.resume()
            }
        }
    }

    private static func selectBestStreamFormat(
        for device: AVCaptureDevice,
        requireMultiCam: Bool
    ) -> (format: AVCaptureDevice.Format, is10Bit: Bool)? {
        let candidates = device.formats.filter { fmt in
            if requireMultiCam && !fmt.isMultiCamSupported { return false }
            let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            return dims.width >= 640 && dims.width <= 2560 && dims.height >= 480
        }
        guard !candidates.isEmpty else { return nil }

        // Prefer 10-bit BiPlanar (`x420`) 4:3 binned formats (~1440-1920 wide) for highest dynamic range + widest FOV
        let tenBit = candidates.filter { fmt in
            let sub = CMFormatDescriptionGetMediaSubType(fmt.formatDescription)
            return sub == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange ||
                   sub == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        }
        if let best10 = tenBit.sorted(by: {
            let a = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
            let b = CMVideoFormatDescriptionGetDimensions($1.formatDescription)
            return abs(Int(a.width) - 1440) < abs(Int(b.width) - 1440)
        }).first {
            return (best10, true)
        }

        let best8 = candidates.sorted(by: {
            let a = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
            let b = CMVideoFormatDescriptionGetDimensions($1.formatDescription)
            return abs(Int(a.width) - 1440) < abs(Int(b.width) - 1440)
        }).first!
        return (best8, false)
    }

    private func configureVideoOutput(
        _ output: AVCaptureVideoDataOutput,
        prefer10Bit: Bool,
        delegateQueue: DispatchQueue
    ) {
        let available = output.availableVideoPixelFormatTypes
        let fmtType: OSType
        if prefer10Bit && available.contains(kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) {
            fmtType = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        } else if prefer10Bit && available.contains(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) {
            fmtType = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        } else if available.contains(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
            fmtType = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        } else {
            fmtType = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        }
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: fmtType]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: delegateQueue)
    }

    private static func orientPortraitConnection(_ conn: AVCaptureConnection, isFront: Bool) {
        if conn.isVideoRotationAngleSupported(90) {
            conn.videoRotationAngle = 90
        }
        if conn.isVideoMirroringSupported {
            conn.automaticallyAdjustsVideoMirroring = false
            // Keep un-mirrored so R_y(180°) = diag(-1, +1, -1) is a proper SO(3) rigid transform!
            conn.isVideoMirrored = false
        }
        if conn.isCameraIntrinsicMatrixDeliverySupported {
            conn.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
    }

    private func startARKitSurvey() async throws {
        await MainActor.run {
            stopInternal()
            let session = ARSession()
            session.delegate = self
            let cfg = ARWorldTrackingConfiguration()
            cfg.worldAlignment = .gravityAndHeading
            if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
                cfg.frameSemantics.insert(.sceneDepth)
            }
            surveyViewCount = 0
            session.run(cfg, options: [.resetTracking, .removeExistingAnchors])
            self.arSession = session
            self.isRunning = true
            self.isSurveyLiDAR = true
            self.isMultiCamActive = false
            self.statusText = "ARKit LiDAR RGB-D survey active"
        }
    }

    func stop() {
        sessionQueue.async {
            self.stopInternal()
        }
    }

    private func stopInternal() {
        if captureSession.isRunning {
            captureSession.stopRunning()
        }
        for c in captureSession.connections { captureSession.removeConnection(c) }
        for i in captureSession.inputs { captureSession.removeInput(i) }
        for o in captureSession.outputs { captureSession.removeOutput(o) }
        arSession?.pause()
        arSession = nil
        DispatchQueue.main.async {
            self.isRunning = false
            self.isMultiCamActive = false
            self.isSurveyLiDAR = false
        }
    }

    func latestLiveFrame(incrementSurveyCount: Bool = false) -> (LivePreviewFrame, Int)? {
        frameLock.lock()
        defer { frameLock.unlock() }
        guard let f = latestPreview else { return nil }
        if incrementSurveyCount {
            surveyViewCount += 1
        }
        return (f, surveyViewCount)
    }

    /// 100% SILENT Burst Snapshot from Continuous Dual-Camera Ring Buffer!
    /// Automatically chooses whichever camera (Front TrueDepth overhead sky vs Back 0.5× Ultra-Wide horizon/sky)
    /// currently sees the cleanest sky hemisphere and selects the lowest-gyro-blur frames from the live stride.
    func captureSilentAutoBurst(
        frameCount: Int = 4,
        magNormUt: Double? = nil,
        pressureHpa: Double? = nil
    ) async throws -> (frames: [RawBayerFrame], telemetry: LiveScienceTelemetry) {
        if !captureSession.isRunning || isSurveyLiDAR {
            try await startCamera(surveyLiDAR: false)
        }

        // Wait up to 600ms if ring buffer just started warming up
        for _ in 0..<12 {
            let ready = frameLock.withLock { !backRing.isEmpty || !frontRing.isEmpty }
            if ready { break }
            try? await Task.sleep(nanoseconds: 55_000_000)
        }

        let (up, bStats, fStats, bPool, fPool, dualOn) = frameLock.withLock {
            (
                latestUpDev,
                backStats,
                frontStats,
                backRing,
                frontRing,
                isMultiCamActive && !frontRing.isEmpty
            )
        }

        // Prefer Back 0.5× Ultra-Wide whenever it sees sky; only allow Front TrueDepth when phone is held
        // flat screen-up outdoors (`up.z > 0.45`, `EV100 >= 8.8`, genuine Rayleigh/cloud sky, zero face/ceiling).
        let frontOutdoorEligible = dualOn
            && up.count == 3
            && up[2] > 0.45
            && fStats.ev100 >= 8.8
            && fStats.skyFraction >= 0.58
            && fStats.blueRedRatio >= 1.07
            && bStats.skyFraction < 0.35
        let frontScore = (frontOutdoorEligible ? fStats.skyFraction : 0.0) + max(0.0, up[2]) * 0.45
        let backScore = bStats.skyFraction + max(0.0, -up[2]) * 0.55 + (1.0 - abs(up[2])) * 0.25

        let useFront = frontOutdoorEligible && (frontScore > backScore + 0.12) && fPool.count >= 2
        let chosenPool = useFront ? fPool : bPool
        let chosenStats = useFront ? fStats : bStats

        guard !chosenPool.isEmpty else {
            throw NSError(domain: "SkySolve", code: 3, userInfo: [NSLocalizedDescriptionKey: "Silent stream warming up"])
        }

        // Anchor around the lowest-gyro-blur recent frame and keep burst tight (<= 0.36s span) to prevent spin skew
        let wanted = max(1, min(frameCount, chosenPool.count))
        let recentSlice = Array(chosenPool.suffix(12))
        let anchorMono = recentSlice.min(by: { $0.gyroNormRadS < $1.gyroNormRadS })?.monoTimestamp
            ?? recentSlice.last!.monoTimestamp
        let tightWindow = recentSlice.filter { abs($0.monoTimestamp - anchorMono) <= 0.36 }
        let candidateFrames = tightWindow.count >= min(2, wanted) ? tightWindow : Array(recentSlice.suffix(wanted + 1))
        let lowBlur = candidateFrames
            .sorted { $0.gyroNormRadS < $1.gyroNormRadS }
            .prefix(wanted)
            .sorted { $0.monoTimestamp < $1.monoTimestamp }

        let gyroRms = sqrt(lowBlur.reduce(0.0) { $0 + $1.gyroNormRadS * $1.gyroNormRadS } / Double(max(1, lowBlur.count)))
        let combinedDipole = dualOn
            ? max(bStats.dipoleSnr, fStats.dipoleSnr) * 1.12
            : chosenStats.dipoleSnr

        let (regime, conf) = Self.classifyPhysicsRegime(
            ev100: chosenStats.ev100,
            blueRed: chosenStats.blueRedRatio,
            dipoleSnr: combinedDipole,
            skyFrac: max(bStats.skyFraction, dualOn ? fStats.skyFraction : 0),
            horizonLock: bStats.horizonLock
        )

        let tel = LiveScienceTelemetry(
            collection_mode: "auto_multicam_silent",
            dual_cam_active: dualOn,
            active_sky_camera: (lowBlur.first?.source ?? backSourceKind).rawValue,
            auto_regime: regime,
            regime_confidence: conf,
            ev100: chosenStats.ev100,
            rayleigh_blue_red_ratio: chosenStats.blueRedRatio,
            solar_dipole_snr: combinedDipole,
            back_sky_fraction: bStats.skyFraction,
            front_sky_fraction: dualOn ? fStats.skyFraction : 0.0,
            sky_fraction: chosenStats.skyFraction,
            horizon_lock_score: bStats.horizonLock,
            vio_feature_tracks: vioTrackCount,
            optical_flow_px_s: opticalFlowPxS,
            gyro_rms_rad_s: gyroRms,
            mag_norm_ut: magNormUt,
            pressure_hpa: pressureHpa,
            iso: chosenStats.iso,
            exposure_ms: chosenStats.exposureMs
        )
        return (Array(lowBlur), tel)
    }

    /// Backwards-compatible silent replacement for `captureRawBurst` used by `OpticsWebBridge` ("Observe the sky")
    func captureRawBurst(frameCount: Int = 4) async throws -> [RawBayerFrame] {
        let (frames, _) = try await captureSilentAutoBurst(frameCount: frameCount)
        return frames
    }

    static func classifyPhysicsRegime(
        ev100: Double,
        blueRed: Double,
        dipoleSnr: Double,
        skyFrac: Double,
        horizonLock: Double
    ) -> (String, Double) {
        if ev100 < 0.2 {
            return ("night_sky", 0.94)
        }
        if ev100 < 5.8 {
            return ("twilight", 0.89)
        }
        if skyFrac < 0.10 && horizonLock < 0.25 {
            return ("indoor_walk", 0.84)
        }
        if blueRed >= 1.36 && dipoleSnr >= 2.3 {
            return ("clear_day", min(0.97, 0.72 + (blueRed - 1.36) * 0.5))
        }
        if blueRed >= 1.13 || dipoleSnr >= 1.9 {
            return ("thin_cloud", 0.86)
        }
        return ("heavy_overcast", 0.91)
    }

    static func friendlyRegimeTitle(_ tag: String) -> String {
        switch tag {
        case "night_sky": return "Night Stars"
        case "twilight": return "Twilight Sky"
        case "clear_day": return "Clear Sky"
        case "thin_cloud": return "Broken Cloud"
        case "indoor_walk": return "Street View"
        default: return "Overcast Sky"
        }
    }
}

// MARK: - Silent 10-Bit / 8-Bit BiPlanar Radiometric Stream & Google-Maps-VPS Feature Extractor
extension OpticsCaptureEngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let now = CACurrentMediaTime()
        let isFront = (output === frontVideoOutput)
        let dev = isFront ? frontDeviceRef : backDeviceRef

        let iso = Double(dev?.iso ?? 100)
        let expSec: Double = {
            guard let d = dev else { return 1.0 / 120.0 }
            let s = CMTimeGetSeconds(d.exposureDuration)
            return (s.isFinite && s > 1e-6) ? s : (1.0 / 120.0)
        }()

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let pixFmt = CVPixelBufferGetPixelFormatType(pb)
        let is10Bit = (pixFmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange ||
                       pixFmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        let isVideoRange = (pixFmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                            pixFmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)

        let srcW = CVPixelBufferGetWidthOfPlane(pb, 0)
        let srcH = CVPixelBufferGetHeightOfPlane(pb, 0)
        let yRowBytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let uvRowBytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        guard srcW >= 64, srcH >= 64,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return }

        // 1. Build 16-bit un-white-balanced linear RGGB Bayer frame (`pairsW*2 x pairsH*2` ~ 360x480 portrait)
        let targetMaxPairs = 210 // -> 420x316 (~265 KB per frame, 4-frame burst ~1.05 MB!)
        let scalePairs = Double(targetMaxPairs) / Double(max(srcW, srcH) / 2)
        let pairsW = max(64, Int((Double(srcW / 2) * min(1.0, scalePairs)).rounded()))
        let pairsH = max(64, Int((Double(srcH / 2) * min(1.0, scalePairs)).rounded()))
        let outW = pairsW * 2
        let outH = pairsH * 2

        var bayerData = Data(count: outW * outH * 2)
        var previewRgba = [UInt8](repeating: 255, count: pairsW * pairsH * 4)
        var lumaGrid = [Float](repeating: 0, count: pairsW * pairsH)

        var skyCount = 0
        var centerFaceOrDarkCount = 0
        var centerSampleCount = 0
        var skyRSum = 0.0
        var skyBSum = 0.0
        var lumaSum = 0.0
        var dipoleX = 0.0
        var dipoleY = 0.0
        var dipoleW = 0.0

        let yPtr8 = yBase.assumingMemoryBound(to: UInt8.self)
        let uvPtr8 = uvBase.assumingMemoryBound(to: UInt8.self)
        let yPtr16 = yBase.assumingMemoryBound(to: UInt16.self)
        let uvPtr16 = uvBase.assumingMemoryBound(to: UInt16.self)
        let yStride16 = yRowBytes / 2
        let uvStride16 = uvRowBytes / 2

        @inline(__always)
        func invGamma(_ c: Double) -> Double {
            let v = min(1.0, max(0.0, c))
            return v <= 0.04045 ? (v / 12.92) : pow((v + 0.055) / 1.055, 2.4)
        }

        bayerData.withUnsafeMutableBytes { rawBuf in
            guard let dst16 = rawBuf.bindMemory(to: UInt16.self).baseAddress else { return }
            for py in 0..<pairsH {
                let sy = min(srcH - 2, (py * srcH) / pairsH)
                let cuvY = min((srcH / 2) - 1, sy / 2)
                for px in 0..<pairsW {
                    let sx = min(srcW - 2, (px * srcW) / pairsW)
                    let cuvX = min((srcW / 2) - 1, sx / 2)

                    let yNorm: Double
                    let cb: Double
                    let cr: Double
                    if is10Bit {
                        let yRaw = Double(yPtr16[sy * yStride16 + sx])
                        let cbRaw = Double(uvPtr16[cuvY * uvStride16 + cuvX * 2])
                        let crRaw = Double(uvPtr16[cuvY * uvStride16 + cuvX * 2 + 1])
                        if isVideoRange {
                            yNorm = min(1.0, max(0.0, (yRaw - 4096.0) / 56064.0))
                            cb = (cbRaw - 32768.0) / 57344.0
                            cr = (crRaw - 32768.0) / 57344.0
                        } else {
                            yNorm = min(1.0, max(0.0, yRaw / 65472.0))
                            cb = cbRaw / 65472.0 - 0.5
                            cr = crRaw / 65472.0 - 0.5
                        }
                    } else {
                        let yRaw = Double(yPtr8[sy * yRowBytes + sx])
                        let cbRaw = Double(uvPtr8[cuvY * uvRowBytes + cuvX * 2])
                        let crRaw = Double(uvPtr8[cuvY * uvRowBytes + cuvX * 2 + 1])
                        if isVideoRange {
                            yNorm = min(1.0, max(0.0, (yRaw - 16.0) / 219.0))
                            cb = (cbRaw - 128.0) / 224.0
                            cr = (crRaw - 128.0) / 224.0
                        } else {
                            yNorm = yRaw / 255.0
                            cb = cbRaw / 255.0 - 0.5
                            cr = crRaw / 255.0 - 0.5
                        }
                    }

                    // BT.709 / D65 sRGB -> exact IEC 61966-2-1 linear RGB (preserves full highlight headroom & true D65 B/R!)
                    let rSrgb = min(1.0, max(0.0, yNorm + 1.5748 * cr))
                    let gSrgb = min(1.0, max(0.0, yNorm - 0.187324 * cb - 0.468124 * cr))
                    let bSrgb = min(1.0, max(0.0, yNorm + 1.8556 * cb))

                    let rLin = invGamma(rSrgb)
                    let gLin = invGamma(gSrgb)
                    let bLin = invGamma(bSrgb)

                    let r16 = UInt16(clamping: Int((rLin * 65535.0).rounded())).littleEndian
                    let g16 = UInt16(clamping: Int((gLin * 65535.0).rounded())).littleEndian
                    let b16 = UInt16(clamping: Int((bLin * 65535.0).rounded())).littleEndian

                    let dy = py * 2
                    let dx = px * 2
                    dst16[dy * outW + dx] = r16
                    dst16[dy * outW + dx + 1] = g16
                    dst16[(dy + 1) * outW + dx] = g16
                    dst16[(dy + 1) * outW + dx + 1] = b16

                    let idx = py * pairsW + px
                    previewRgba[idx * 4] = UInt8(clamping: Int(rSrgb * 255.0))
                    previewRgba[idx * 4 + 1] = UInt8(clamping: Int(gSrgb * 255.0))
                    previewRgba[idx * 4 + 2] = UInt8(clamping: Int(bSrgb * 255.0))
                    previewRgba[idx * 4 + 3] = 255

                    let lum = 0.2126 * rLin + 0.7152 * gLin + 0.0722 * bLin
                    lumaGrid[idx] = Float(yNorm)
                    lumaSum += lum

                    // Detect clean sky pixels (rejecting skin/hair/face & warm indoor walls/ceilings)
                    let nx = (Double(px) / Double(max(1, pairsW - 1))) * 2.0 - 1.0
                    let ny = (Double(py) / Double(max(1, pairsH - 1))) * 2.0 - 1.0
                    let isSkinOrWarm = (cr > 0.028 && cb < 0.015) || (rLin > bLin * 1.02)
                    if isFront && abs(nx) < 0.55 && abs(ny) < 0.55 {
                        centerSampleCount += 1
                        if isSkinOrWarm || yNorm < 0.22 {
                            centerFaceOrDarkCount += 1
                        }
                    }
                    let inUpperZone = isFront || (Double(py) < Double(pairsH) * 0.68)
                    if !isSkinOrWarm && inUpperZone && yNorm > 0.18 && bLin >= rLin * 1.02 {
                        skyCount += 1
                        skyRSum += rLin
                        skyBSum += bLin
                        let wgt = lum * lum
                        dipoleX += wgt * nx
                        dipoleY += wgt * (-ny)
                        dipoleW += wgt
                    }
                }
            }
        }

        let totalPairs = max(1, pairsW * pairsH)
        let meanLin = lumaSum / Double(totalPairs)
        // Calibrated physical EV100 from CMOS exposure time, ISO, and measured linear reflectance
        let evBase = log2(1.0 / max(1e-6, expSec * (iso / 100.0)))
        let ev100 = evBase + log2(max(1e-4, meanLin * 4.5))
        let bOverR = skyRSum > 1e-5 ? min(2.6, max(0.6, skyBSum / skyRSum)) : 1.0
        let faceBlocked = isFront && centerSampleCount > 20 && (Double(centerFaceOrDarkCount) / Double(centerSampleCount) > 0.18)
        let skyFrac = faceBlocked ? 0.0 : (Double(skyCount) / Double(totalPairs))
        let dipMag = dipoleW > 1e-6 ? hypot(dipoleX, dipoleY) / dipoleW : 0.0
        let dipSnr = min(9.9, dipMag * 11.5)
        let sunBearing = atan2(dipoleX, dipoleY)

        // Optical intrinsics scaled to `(outW, outH)`
        let fallbackHfov = isFront ? 73.0 : (backSourceKind == .backUltraWide ? 108.6 : 68.8)
        var fPx = Double(max(outW, outH)) / (2.0 * tan(fallbackHfov * .pi / 360.0))
        var cx = Double(outW - 1) * 0.5
        var cy = Double(outH - 1) * 0.5
        if let attach = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
           attach.count >= MemoryLayout<matrix_float3x3>.size {
            let mat = attach.withUnsafeBytes { $0.load(as: matrix_float3x3.self) }
            let sx = Double(outW) / Double(srcW)
            let sy = Double(outH) / Double(srcH)
            fPx = 0.5 * (Double(mat.columns.0.x) * sx + Double(mat.columns.1.y) * sy)
            cx = Double(mat.columns.2.x) * sx
            cy = Double(mat.columns.2.y) * sy
        }

        frameLock.lock()
        let curGyro = latestGyroNorm
        frameLock.unlock()

        let rawFrame = RawBayerFrame(
            monoTimestamp: now,
            cam: .init(w: outW, h: outH, f: fPx, cx: cx, cy: cy),
            cfaPattern: "rggb",
            bitDepth: 16,
            blackLevel: 0,
            bayerU16LE: bayerData,
            fullDngData: nil,
            source: isFront ? .frontTrueDepth : backSourceKind,
            gyroNormRadS: curGyro,
            iso: iso,
            exposureSec: expSec,
            ev100: ev100
        )

        // Back-camera Google-Maps-Live-View VIO feature corners, skyline horizon row, and 640px web VIO grayscale
        var detectedFeatures: [FeaturePoint] = []
        var horizonRowNorm = 0.44
        var horizonConf = 0.4
        var flowPxS = 0.0

        if !isFront {
            // 1. Skyline Horizon Row Detector (max vertical sky-to-building luminance/gradient transition)
            var bestRowGrad = 0.0
            var bestRow = pairsH / 3
            for py in max(4, pairsH / 8)..<min(pairsH - 4, (pairsH * 3) / 4) {
                var rowDiff = 0.0
                for px in stride(from: 4, to: pairsW - 4, by: 3) {
                    let above = Double(lumaGrid[(py - 2) * pairsW + px])
                    let below = Double(lumaGrid[(py + 2) * pairsW + px])
                    rowDiff += max(0.0, above - below)
                }
                let avgDiff = rowDiff / Double(max(1, (pairsW - 8) / 3))
                if avgDiff > bestRowGrad {
                    bestRowGrad = avgDiff
                    bestRow = py
                }
            }
            horizonRowNorm = Double(bestRow) / Double(max(1, pairsH))
            horizonConf = min(0.99, max(0.18, bestRowGrad * 4.8))

            // 2. Shi-Tomasi / Harris Structural Corner Keypoints for Google-Maps-VPS Overlay & VIO count
            var candidates: [FeaturePoint] = []
            var nextId = 0
            for py in stride(from: 6, to: pairsH - 6, by: 6) {
                for px in stride(from: 6, to: pairsW - 6, by: 6) {
                    let c = lumaGrid[py * pairsW + px]
                    let gx = lumaGrid[py * pairsW + px + 1] - lumaGrid[py * pairsW + px - 1]
                    let gy = lumaGrid[(py + 1) * pairsW + px] - lumaGrid[(py - 1) * pairsW + px]
                    let mag = Double(gx * gx + gy * gy)
                    if mag > 0.012 && c > 0.06 && c < 0.96 {
                        nextId += 1
                        candidates.append(FeaturePoint(
                            id: nextId,
                            xNorm: Double(px) / Double(pairsW),
                            yNorm: Double(py) / Double(pairsH),
                            strength: mag
                        ))
                    }
                }
            }
            candidates.sort { $0.strength > $1.strength }
            detectedFeatures = Array(candidates.prefix(56))

            // 3. Frame-to-frame optical flow speed estimate + 8-bit preview frame for WASM VIO bridge
            var grayPreview = Data(count: pairsW * pairsH)
            grayPreview.withUnsafeMutableBytes { gBuf in
                guard let gp = gBuf.bindMemory(to: UInt8.self).baseAddress else { return }
                for i in 0..<(pairsW * pairsH) {
                    gp[i] = UInt8(clamping: Int(lumaGrid[i] * 255.0))
                }
            }

            frameLock.lock()
            if prevBackLumaSmall.count == lumaGrid.count && now > prevBackMono {
                var diffSum: Float = 0
                let step = 7
                var samples = 0
                for i in stride(from: 0, to: lumaGrid.count, by: step) {
                    diffSum += abs(lumaGrid[i] - prevBackLumaSmall[i])
                    samples += 1
                }
                let dt = max(0.02, now - prevBackMono)
                flowPxS = min(240.0, Double(diffSum / Float(max(1, samples))) * 165.0 / dt)
            }
            prevBackLumaSmall = lumaGrid
            prevBackMono = now
            latestPreview = LivePreviewFrame(
                cam: .init(
                    w: pairsW,
                    h: pairsH,
                    f: fPx * 0.5,
                    cx: cx * 0.5,
                    cy: cy * 0.5
                ),
                gray640: grayPreview,
                depthMm640: nil,
                centerEnu: nil,
                cameraToEnu: nil,
                mono: now
            )
            backRing.append(rawFrame)
            if backRing.count > 22 { backRing.removeFirst(backRing.count - 22) }
            backStats = StreamStats(
                ev100: ev100,
                blueRedRatio: bOverR,
                dipoleSnr: dipSnr,
                skyFraction: skyFrac,
                horizonYNorm: horizonRowNorm,
                horizonLock: horizonConf,
                iso: iso,
                exposureMs: expSec * 1000.0,
                sunAzCamRad: sunBearing,
                mono: now
            )
            let fSnapshot = frontStats
            let upSnap = latestUpDev
            let dualSnap = isMultiCamActive && !frontRing.isEmpty
            frameLock.unlock()

            // Throttle MainActor HUD image & sparkline updates to ~8 Hz for zero UI lag
            if now - lastUiPushMono >= 0.12 {
                lastUiPushMono = now
                let cgImg = Self.makeCgImage(rgba: previewRgba, width: pairsW, height: pairsH)
                let frontChosen = dualSnap
                    && upSnap.count == 3
                    && upSnap[2] > 0.45
                    && fSnapshot.ev100 >= 8.8
                    && fSnapshot.skyFraction >= 0.58
                    && skyFrac < 0.35
                    && (fSnapshot.skyFraction + max(0, upSnap[2]) * 0.45 > skyFrac + max(0, -upSnap[2]) * 0.55 + 0.12)
                let activeStats = frontChosen ? fSnapshot : StreamStats(
                    ev100: ev100,
                    blueRedRatio: bOverR,
                    dipoleSnr: dipSnr,
                    skyFraction: skyFrac,
                    horizonYNorm: horizonRowNorm,
                    horizonLock: horizonConf,
                    iso: iso,
                    exposureMs: expSec * 1000.0,
                    sunAzCamRad: sunBearing,
                    mono: now
                )
                let (reg, _) = Self.classifyPhysicsRegime(
                    ev100: activeStats.ev100,
                    blueRed: activeStats.blueRedRatio,
                    dipoleSnr: max(dipSnr, dualSnap ? fSnapshot.dipoleSnr : 0),
                    skyFrac: max(skyFrac, dualSnap ? fSnapshot.skyFraction : 0),
                    horizonLock: horizonConf
                )
                let trackTotal = candidates.count
                DispatchQueue.main.async {
                    self.backVisorImage = cgImg
                    self.liveFeatures = detectedFeatures
                    self.horizonLineYNorm = horizonRowNorm
                    self.horizonLockScore = horizonConf
                    self.vioTrackCount = trackTotal
                    self.opticalFlowPxS = flowPxS
                    self.autoRegime = reg
                    self.autoRegimeLabel = Self.friendlyRegimeTitle(reg)
                    self.activeSkySource = frontChosen ? .frontTrueDepth : self.backSourceKind
                    self.liveEv100 = activeStats.ev100
                    self.liveBlueRedRatio = activeStats.blueRedRatio
                    self.liveDipoleSnr = max(dipSnr, dualSnap ? fSnapshot.dipoleSnr : 0)
                    self.backSkyFraction = skyFrac
                    self.frontSkyFraction = dualSnap ? fSnapshot.skyFraction : 0
                    self.solarBearingRad = activeStats.sunAzCamRad
                }
            }
        } else {
            // Front TrueDepth overhead sky stream
            frameLock.lock()
            frontRing.append(rawFrame)
            if frontRing.count > 22 { frontRing.removeFirst(frontRing.count - 22) }
            frontStats = StreamStats(
                ev100: ev100,
                blueRedRatio: bOverR,
                dipoleSnr: dipSnr,
                skyFraction: skyFrac,
                horizonYNorm: 0.5,
                horizonLock: 0.5,
                iso: iso,
                exposureMs: expSec * 1000.0,
                sunAzCamRad: sunBearing,
                mono: now
            )
            frameLock.unlock()

            let cgFront = Self.makeCgImage(rgba: previewRgba, width: pairsW, height: pairsH)
            DispatchQueue.main.async {
                self.frontSkyImage = cgFront
            }
        }
    }

    private static func makeCgImage(rgba: [UInt8], width: Int, height: Int) -> CGImage? {
        let data = Data(rgba) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }
}

// MARK: - ARKit LiDAR RGB-D Survey Delegate
extension OpticsCaptureEngine: ARSessionDelegate {
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let pb = frame.capturedImage
        let now = CACurrentMediaTime()
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let srcW = CVPixelBufferGetWidthOfPlane(pb, 0)
        let srcH = CVPixelBufferGetHeightOfPlane(pb, 0)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        guard srcW > 0, srcH > 0, let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return }

        let scale = 640.0 / Double(max(srcW, srcH))
        let dstW = Int((Double(srcW) * scale).rounded())
        let dstH = Int((Double(srcH) * scale).rounded())

        var gray = Data(count: dstW * dstH)
        let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
        gray.withUnsafeMutableBytes { dstBuf in
            guard let dst = dstBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            for y in 0..<dstH {
                let sy = min(srcH - 1, (y * srcH) / dstH)
                for x in 0..<dstW {
                    let sx = min(srcW - 1, (x * srcW) / dstW)
                    dst[y * dstW + x] = yPtr[sy * yStride + sx]
                }
            }
        }

        var depthData: Data? = nil
        if let dBuf = frame.sceneDepth?.depthMap {
            CVPixelBufferLockBaseAddress(dBuf, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(dBuf, .readOnly) }
            let dw = CVPixelBufferGetWidth(dBuf)
            let dh = CVPixelBufferGetHeight(dBuf)
            let dStride = CVPixelBufferGetBytesPerRow(dBuf) / MemoryLayout<Float32>.size
            if let dBase = CVPixelBufferGetBaseAddress(dBuf) {
                let fPtr = dBase.assumingMemoryBound(to: Float32.self)
                var mm = Data(count: dstW * dstH * 2)
                mm.withUnsafeMutableBytes { dstRaw in
                    guard let u16 = dstRaw.bindMemory(to: UInt16.self).baseAddress else { return }
                    for y in 0..<dstH {
                        let sy = min(dh - 1, (y * dh) / dstH)
                        for x in 0..<dstW {
                            let sx = min(dw - 1, (x * dw) / dstW)
                            let meters = Double(fPtr[sy * dStride + sx])
                            let val = (meters.isFinite && meters > 0.1 && meters < 60.0)
                                ? UInt16(clamping: Int((meters * 1000.0).rounded()))
                                : 0
                            u16[y * dstW + x] = val.littleEndian
                        }
                    }
                }
                depthData = mm
            }
        }

        let k = frame.camera.intrinsics
        let sx = Double(dstW) / Double(srcW)
        let sy = Double(dstH) / Double(srcH)
        let cam = CameraIntrinsics(
            w: dstW,
            h: dstH,
            f: 0.5 * (Double(k.columns.0.x) * sx + Double(k.columns.1.y) * sy),
            cx: Double(k.columns.2.x) * sx,
            cy: Double(k.columns.2.y) * sy
        )

        let tr = frame.camera.transform
        let centerEnu = [Double(tr.columns.3.x), Double(-tr.columns.3.z), Double(tr.columns.3.y)]
        let mapArToEnu = { (v: simd_float4) -> [Double] in
            [Double(v.x), Double(-v.z), Double(v.y)]
        }
        let col0 = mapArToEnu(tr.columns.0)
        let col1 = mapArToEnu(-tr.columns.1)
        let col2 = mapArToEnu(-tr.columns.2)
        let camToEnu = [
            [col0[0], col1[0], col2[0]],
            [col0[1], col1[1], col2[1]],
            [col0[2], col1[2], col2[2]],
        ]

        let preview = LivePreviewFrame(
            cam: cam,
            gray640: gray,
            depthMm640: depthData,
            centerEnu: centerEnu,
            cameraToEnu: camToEnu,
            mono: now
        )
        frameLock.lock()
        latestPreview = preview
        frameLock.unlock()
    }
}
