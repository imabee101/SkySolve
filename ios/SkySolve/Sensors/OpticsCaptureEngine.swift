import ARKit
import AVFoundation
import CoreVideo
import Foundation
import QuartzCore
import UIKit

/// Hardware Camera & LiDAR Engine for iPhone 15 Pro:
/// - True un-demosaiced 14-bit Bayer RAW burst capture (`AVCapturePhotoOutput` Bayer RAW)
///   with super-pixel photon-summing to compact 16-bit linear Bayer (`RGGB`/`BGGR`/`GRBG`/`GBRG`) + optional full `.DNG`
/// - Exact optical intrinsics from `AVCameraCalibrationData` / `CMSampleBuffer` attachments
/// - `ARKit` LiDAR RGB-D survey mode (`ARFrame.sceneDepth`) for 3D scene atlas generation.
final class OpticsCaptureEngine: NSObject, ObservableObject {
    enum LensChoice: String, CaseIterable, Identifiable {
        case ultraWide = "iphone15pro_0.5x"
        case main1x = "iphone15pro_1x"
        case tele3x = "iphone15pro_3x"

        var id: String { rawValue }
        var label: String {
            switch self {
            case .ultraWide: return "0.5× Ultra-Wide (13mm)"
            case .main1x: return "1× Main RAW (24mm)"
            case .tele3x: return "3× Telephoto (77mm)"
            }
        }
        var deviceType: AVCaptureDevice.DeviceType {
            switch self {
            case .ultraWide: return .builtInUltraWideCamera
            case .main1x: return .builtInWideAngleCamera
            case .tele3x: return .builtInTelephotoCamera
            }
        }
        var fallbackHfovDeg: Double {
            switch self {
            case .ultraWide: return 108.6
            case .main1x: return 68.8
            case .tele3x: return 26.4
            }
        }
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
        let cfaPattern: String // "rggb", "bggr", "grbg", "gbrg"
        let bitDepth: UInt8
        let blackLevel: UInt16
        let bayerU16LE: Data
        let fullDngData: Data?
    }

    struct LivePreviewFrame {
        let cam: CameraIntrinsics
        let gray640: Data
        let depthMm640: Data?
        let centerEnu: [Double]?
        let cameraToEnu: [[Double]]?
        let mono: Double
    }

    let captureSession = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "app.skysolve.avcapture", qos: .userInitiated)
    private let videoQueue = DispatchQueue(label: "app.skysolve.videoout", qos: .userInteractive)
    private let photoOutput = AVCapturePhotoOutput()
    private let videoOutput = AVCaptureVideoDataOutput()
    private var arSession: ARSession?

    private let frameLock = NSLock()
    private var latestPreview: LivePreviewFrame?
    private var surveyViewCount = 0
    private var activeRawDelegate: RawBurstDelegate?

    @Published var selectedLens: LensChoice = .main1x
    @Published var isRunning = false
    @Published var isSurveyLiDAR = false
    @Published var supports14BitBayerRaw = false
    @Published var statusText = "Idle"

    func startCamera(lens: LensChoice? = nil, surveyLiDAR: Bool = false) async throws {
        if let lens {
            await MainActor.run { self.selectedLens = lens }
        }
        let targetLens = lens ?? selectedLens

        if surveyLiDAR && ARWorldTrackingConfiguration.isSupported {
            try await startARKitSurvey()
            return
        }

        let granted = await AVCaptureDevice.requestAccess(for: .video)
        guard granted else {
            throw NSError(domain: "SkySolve", code: 1, userInfo: [NSLocalizedDescriptionKey: "Camera permission denied"])
        }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            sessionQueue.async {
                self.stopInternal()
                self.captureSession.beginConfiguration()
                self.captureSession.sessionPreset = .photo

                let dev = AVCaptureDevice.default(targetLens.deviceType, for: .video, position: .back)
                    ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
                guard let device = dev else {
                    self.captureSession.commitConfiguration()
                    cont.resume(throwing: NSError(domain: "SkySolve", code: 2, userInfo: [NSLocalizedDescriptionKey: "Back camera unavailable"]))
                    return
                }

                do {
                    let input = try AVCaptureDeviceInput(device: device)
                    if self.captureSession.canAddInput(input) {
                        self.captureSession.addInput(input)
                    }
                } catch {
                    self.captureSession.commitConfiguration()
                    cont.resume(throwing: error)
                    return
                }

                self.videoOutput.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                ]
                self.videoOutput.alwaysDiscardsLateVideoFrames = true
                self.videoOutput.setSampleBufferDelegate(self, queue: self.videoQueue)
                if self.captureSession.canAddOutput(self.videoOutput) {
                    self.captureSession.addOutput(self.videoOutput)
                }
                if let conn = self.videoOutput.connection(with: .video) {
                    if #available(iOS 17.0, *), conn.isVideoRotationAngleSupported(90) {
                        conn.videoRotationAngle = 90
                    } else if conn.isVideoOrientationSupported {
                        conn.videoOrientation = .portrait
                    }
                    if conn.isCameraIntrinsicMatrixDeliverySupported {
                        conn.isCameraIntrinsicMatrixDeliveryEnabled = true
                    }
                }

                if self.captureSession.canAddOutput(self.photoOutput) {
                    self.captureSession.addOutput(self.photoOutput)
                }
                if #available(iOS 16.0, *) {
                    // Use 12MP native quad-pixel sensor mode so Bayer RAW is available immediately
                    self.photoOutput.maxPhotoDimensions = CMVideoDimensions(width: 4032, height: 3024)
                }

                let hasBayer = self.photoOutput.availableRawPhotoPixelFormatTypes.contains {
                    AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
                }
                self.captureSession.commitConfiguration()
                self.captureSession.startRunning()

                DispatchQueue.main.async {
                    self.isRunning = true
                    self.isSurveyLiDAR = false
                    self.supports14BitBayerRaw = hasBayer || !self.photoOutput.availableRawPhotoPixelFormatTypes.isEmpty
                    self.statusText = hasBayer ? "14-bit Bayer RAW active (\(targetLens.label))" : "Linear capture active (\(targetLens.label))"
                }
                cont.resume()
            }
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
        for i in captureSession.inputs { captureSession.removeInput(i) }
        for o in captureSession.outputs { captureSession.removeOutput(o) }
        arSession?.pause()
        arSession = nil
        DispatchQueue.main.async {
            self.isRunning = false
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

    /// Captures `frameCount` true 14-bit linear Bayer RAW frames (`u16` little-endian, super-pixel decimated
    /// to ~1008x756 preserving exact 2x2 RGGB Bayer parity for high-SNR 16-bit effective dynamic range),
    /// optionally retaining the lossless `.DNG` file representation of the final frame.
    func captureRawBurst(frameCount: Int = 4, includeDngFile: Bool = false) async throws -> [RawBayerFrame] {
        if !captureSession.isRunning || isSurveyLiDAR {
            try await startCamera(lens: selectedLens, surveyLiDAR: false)
        }
        let count = max(1, min(frameCount, 8))
        var results: [RawBayerFrame] = []
        let fallbackFov = selectedLens.fallbackHfovDeg

        for idx in 0..<count {
            let wantDng = includeDngFile && (idx == count - 1)
            let frame = try await captureSingleRawFrame(includeDng: wantDng, fallbackHfovDeg: fallbackFov)
            results.append(frame)
        }
        return results
    }

    private func captureSingleRawFrame(includeDng: Bool, fallbackHfovDeg: Double) async throws -> RawBayerFrame {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<RawBayerFrame, Error>) in
            sessionQueue.async {
                let rawTypes = self.photoOutput.availableRawPhotoPixelFormatTypes
                let chosenRaw = rawTypes.first(where: { AVCapturePhotoOutput.isBayerRAWPixelFormat($0) }) ?? rawTypes.first

                guard let rawFmt = chosenRaw else {
                    // Fallback if running on Simulator or non-RAW lens: convert latest live Y frame into 16-bit linear
                    self.frameLock.lock()
                    let live = self.latestPreview
                    self.frameLock.unlock()
                    guard let live else {
                        cont.resume(throwing: NSError(domain: "SkySolve", code: 3, userInfo: [NSLocalizedDescriptionKey: "Bayer RAW unavailable and no preview frame ready"]))
                        return
                    }
                    var u16Data = Data(capacity: live.gray640.count * 2)
                    for b in live.gray640 {
                        let c = Double(b) / 255.0
                        let lin = c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4)
                        var v = UInt16(clamping: Int((lin * 65535.0).rounded()))
                        withUnsafeBytes(of: &v) { u16Data.append(contentsOf: $0) }
                    }
                    cont.resume(returning: RawBayerFrame(
                        monoTimestamp: live.mono,
                        cam: live.cam,
                        cfaPattern: "gray16",
                        bitDepth: 16,
                        blackLevel: 0,
                        bayerU16LE: u16Data,
                        fullDngData: nil
                    ))
                    return
                }

                let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFmt)
                if self.photoOutput.isCameraCalibrationDataDeliverySupported {
                    settings.isCameraCalibrationDataDeliveryEnabled = true
                }
                let delegate = RawBurstDelegate(
                    includeDng: includeDng,
                    fallbackHfovDeg: fallbackHfovDeg
                ) { [weak self] res in
                    self?.activeRawDelegate = nil
                    cont.resume(with: res)
                }
                self.activeRawDelegate = delegate
                self.photoOutput.capturePhoto(with: settings, delegate: delegate)
            }
        }
    }
}

// MARK: - 14-Bit Bayer RAW Delegate & Super-Pixel Photon Aggregator
private final class RawBurstDelegate: NSObject, AVCapturePhotoCaptureDelegate {
    private let includeDng: Bool
    private let fallbackHfovDeg: Double
    private let completion: (Result<OpticsCaptureEngine.RawBayerFrame, Error>) -> Void
    private var shutterMono: Double = CACurrentMediaTime()

    init(
        includeDng: Bool,
        fallbackHfovDeg: Double,
        completion: @escaping (Result<OpticsCaptureEngine.RawBayerFrame, Error>) -> Void
    ) {
        self.includeDng = includeDng
        self.fallbackHfovDeg = fallbackHfovDeg
        self.completion = completion
    }

    func photoOutput(_ output: AVCapturePhotoOutput, willCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) {
        shutterMono = CACurrentMediaTime()
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if let error {
            completion(.failure(error))
            return
        }
        guard let pb = photo.pixelBuffer else {
            completion(.failure(NSError(domain: "SkySolve", code: 4, userInfo: [NSLocalizedDescriptionKey: "Missing RAW pixelBuffer"])))
            return
        }

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else {
            completion(.failure(NSError(domain: "SkySolve", code: 5, userInfo: [NSLocalizedDescriptionKey: "Unreadable RAW base address"])))
            return
        }

        let pixFmt = CVPixelBufferGetPixelFormatType(pb)
        let cfa: String = {
            switch pixFmt {
            case kCVPixelFormatType_14Bayer_BGGR: return "bggr"
            case kCVPixelFormatType_14Bayer_GRBG: return "grbg"
            case kCVPixelFormatType_14Bayer_GBRG: return "gbrg"
            default: return "rggb"
            }
        }()

        let dngDict = photo.metadata["{DNG}"] as? [String: Any]
        let blackVal: UInt16 = {
            if let arr = dngDict?["BlackLevel"] as? [NSNumber], let first = arr.first {
                return UInt16(clamping: first.intValue)
            }
            if let num = dngDict?["BlackLevel"] as? NSNumber {
                return UInt16(clamping: num.intValue)
            }
            return 528
        }()
        let whiteVal: Int = {
            if let arr = dngDict?["WhiteLevel"] as? [NSNumber], let first = arr.first {
                return first.intValue
            }
            if let num = dngDict?["WhiteLevel"] as? NSNumber {
                return num.intValue
            }
            return 16383
        }()

        // Aggregate `binK x binK` same-color Bayer super-pixels (`binK = 4` turns 4032x3024 14-bit into
        // 756x1008 portrait true linear Bayer summed/averaged in 16-bit range for +12 dB per-site SNR).
        // When the native CMOS buffer is landscape-left (`srcW > srcH`), rotate 2x2 Bayer quads 90° CW
        // so image axes (+X right, +Y down, +Z out back lens) match CoreMotion portrait device axes!
        let rotate90CW = srcW > srcH
        let binK = max(1, (max(srcW, srcH) / 1024))
        let sensorPairsW = (srcW / 2) / binK
        let sensorPairsH = (srcH / 2) / binK
        let outW = rotate90CW ? (sensorPairsH * 2) : (sensorPairsW * 2)
        let outH = rotate90CW ? (sensorPairsW * 2) : (sensorPairsH * 2)

        let outCfa: String = {
            guard rotate90CW else { return cfa }
            // Rotating a 2x2 Bayer quad [s00 s01; s10 s11] by 90° CW yields [s10 s00; s11 s01]
            switch cfa {
            case "rggb": return "grbg"
            case "bggr": return "gbrg"
            case "grbg": return "bggr"
            case "gbrg": return "rggb"
            default: return cfa
            }
        }()

        // Scale to full 16-bit [0..65535] linear photon counts so Rust `bit_depth = 16` gets maximum precision
        let scale16 = 65535.0 / Double(max(whiteVal, 1023) * binK * binK)
        let scaledBlack = UInt16(clamping: Int((Double(blackVal) * Double(binK * binK) * scale16).rounded()))

        var outData = Data(count: outW * outH * 2)
        outData.withUnsafeMutableBytes { dstRaw in
            guard let dst16 = dstRaw.bindMemory(to: UInt16.self).baseAddress else { return }
            for py in 0..<sensorPairsH {
                for px in 0..<sensorPairsW {
                    var s00 = 0, s01 = 0, s10 = 0, s11 = 0
                    for ky in 0..<binK {
                        let sy = 2 * (py * binK + ky)
                        let row0 = (base + sy * rowBytes).assumingMemoryBound(to: UInt16.self)
                        let row1 = (base + (sy + 1) * rowBytes).assumingMemoryBound(to: UInt16.self)
                        for kx in 0..<binK {
                            let sx = 2 * (px * binK + kx)
                            s00 += Int(row0[sx])
                            s01 += Int(row0[sx + 1])
                            s10 += Int(row1[sx])
                            s11 += Int(row1[sx + 1])
                        }
                    }
                    let q00 = UInt16(clamping: Int((Double(s00) * scale16).rounded())).littleEndian
                    let q01 = UInt16(clamping: Int((Double(s01) * scale16).rounded())).littleEndian
                    let q10 = UInt16(clamping: Int((Double(s10) * scale16).rounded())).littleEndian
                    let q11 = UInt16(clamping: Int((Double(s11) * scale16).rounded())).littleEndian

                    if rotate90CW {
                        let rpx = sensorPairsH - 1 - py
                        let rpy = px
                        let dy = 2 * rpy
                        let dx = 2 * rpx
                        dst16[dy * outW + dx] = q10
                        dst16[dy * outW + dx + 1] = q00
                        dst16[(dy + 1) * outW + dx] = q11
                        dst16[(dy + 1) * outW + dx + 1] = q01
                    } else {
                        let dy = 2 * py
                        let dx = 2 * px
                        dst16[dy * outW + dx] = q00
                        dst16[dy * outW + dx + 1] = q01
                        dst16[(dy + 1) * outW + dx] = q10
                        dst16[(dy + 1) * outW + dx + 1] = q11
                    }
                }
            }
        }

        // Exact optical intrinsics scaled & rotated to `(outW, outH)`
        let cam: OpticsCaptureEngine.CameraIntrinsics = {
            if let calib = photo.cameraCalibrationData {
                let m = calib.intrinsicMatrix
                let refDim = calib.intrinsicMatrixReferenceDimensions
                if rotate90CW && refDim.width > refDim.height {
                    let sx = Double(outH) / Double(max(1.0, refDim.width))
                    let sy = Double(outW) / Double(max(1.0, refDim.height))
                    let f = 0.5 * (Double(m.columns.0.x) * sx + Double(m.columns.1.y) * sy)
                    let cx = Double(outW - 1) - Double(m.columns.2.y) * sy
                    let cy = Double(m.columns.2.x) * sx
                    return .init(w: outW, h: outH, f: f, cx: cx, cy: cy)
                } else {
                    let sx = Double(outW) / Double(max(1.0, refDim.width))
                    let sy = Double(outH) / Double(max(1.0, refDim.height))
                    let f = 0.5 * (Double(m.columns.0.x) * sx + Double(m.columns.1.y) * sy)
                    let cx = Double(m.columns.2.x) * sx
                    let cy = Double(m.columns.2.y) * sy
                    return .init(w: outW, h: outH, f: f, cx: cx, cy: cy)
                }
            }
            let f = Double(max(outW, outH)) / (2.0 * tan(fallbackHfovDeg * .pi / 360.0))
            return .init(w: outW, h: outH, f: f, cx: Double(outW - 1) * 0.5, cy: Double(outH - 1) * 0.5)
        }()

        let dngBytes = includeDng ? photo.fileDataRepresentation() : nil
        completion(.success(.init(
            monoTimestamp: shutterMono,
            cam: cam,
            cfaPattern: outCfa,
            bitDepth: 16,
            blackLevel: scaledBlack,
            bayerU16LE: outData,
            fullDngData: dngBytes
        )))
    }
}

// MARK: - Live 640-px Video Output (VIO & Visual Atlas Relocalization)
extension OpticsCaptureEngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let now = CACurrentMediaTime()
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let srcW = CVPixelBufferGetWidthOfPlane(pb, 0)
        let srcH = CVPixelBufferGetHeightOfPlane(pb, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        guard srcW > 0, srcH > 0, let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return }

        let scale = 640.0 / Double(max(srcW, srcH))
        let dstW = max(192, Int((Double(srcW) * scale).rounded()))
        let dstH = max(192, Int((Double(srcH) * scale).rounded()))

        var gray = Data(count: dstW * dstH)
        let srcPtr = yBase.assumingMemoryBound(to: UInt8.self)
        gray.withUnsafeMutableBytes { dstBuf in
            guard let dst = dstBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            for y in 0..<dstH {
                let sy = min(srcH - 1, (y * srcH) / dstH)
                let row = srcPtr + sy * stride
                for x in 0..<dstW {
                    let sx = min(srcW - 1, (x * srcW) / dstW)
                    dst[y * dstW + x] = row[sx]
                }
            }
        }

        var fPx = Double(max(dstW, dstH)) / (2.0 * tan(selectedLens.fallbackHfovDeg * .pi / 360.0))
        var cx = Double(dstW - 1) * 0.5
        var cy = Double(dstH - 1) * 0.5
        if let attach = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
           attach.count >= MemoryLayout<matrix_float3x3>.size {
            let mat = attach.withUnsafeBytes { $0.load(as: matrix_float3x3.self) }
            let sx = Double(dstW) / Double(srcW)
            let sy = Double(dstH) / Double(srcH)
            fPx = 0.5 * (Double(mat.columns.0.x) * sx + Double(mat.columns.1.y) * sy)
            cx = Double(mat.columns.2.x) * sx
            cy = Double(mat.columns.2.y) * sy
        }

        let preview = LivePreviewFrame(
            cam: .init(w: dstW, h: dstH, f: fPx, cx: cx, cy: cy),
            gray640: gray,
            depthMm640: nil,
            centerEnu: nil,
            cameraToEnu: nil,
            mono: now
        )
        frameLock.lock()
        latestPreview = preview
        frameLock.unlock()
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

        // Convert ARKit `.gravityAndHeading` world (+X East, +Y Up, +Z South) & ARCamera (+X right, +Y up, -Z fwd)
        // to SkySolve ENU (+X East, +Y North, +Z Up) & Vision Camera (+X right, +Y down, +Z fwd)
        let tr = frame.camera.transform
        let centerEnu = [Double(tr.columns.3.x), Double(-tr.columns.3.z), Double(tr.columns.3.y)]

        let mapArToEnu = { (v: simd_float4) -> [Double] in
            [Double(v.x), Double(-v.z), Double(v.y)]
        }
        let col0 = mapArToEnu(tr.columns.0) // +X cam
        let col1 = mapArToEnu(-tr.columns.1) // +Y_vision = -Y_ar
        let col2 = mapArToEnu(-tr.columns.2) // +Z_vision = -Z_ar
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
