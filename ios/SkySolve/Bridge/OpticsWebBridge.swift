import Foundation
import QuartzCore
import WebKit

/// Implements `window.webkit.messageHandlers.optics` (`WKScriptMessageHandlerWithReply`)
/// bridging the embedded SkySolve WASM PNT UI directly to native 14-bit Bayer RAW `AVFoundation`,
/// 100 Hz `CoreMotion` (accel + gyro + calibrated magnetometer + barometer), and `ARKit` LiDAR depth.
final class OpticsWebBridge: NSObject, WKScriptMessageHandlerWithReply {
    private let optics: OpticsCaptureEngine
    private let motion: MotionSensorHub

    init(optics: OpticsCaptureEngine, motion: MotionSensorHub) {
        self.optics = optics
        self.motion = motion
        super.init()
    }

    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage,
        replyHandler: @escaping (Any?, String?) -> Void
    ) {
        guard let body = message.body as? [String: Any],
              let action = body["action"] as? String else {
            replyHandler(nil, "Invalid optics bridge request")
            return
        }

        Task {
            do {
                let result = try await handle(action: action, params: body)
                await MainActor.run {
                    replyHandler(result, nil)
                }
            } catch {
                await MainActor.run {
                    replyHandler(nil, error.localizedDescription)
                }
            }
        }
    }

    private func handle(action: String, params: [String: Any]) async throws -> Any {
        switch action {
        case "begin":
            let survey = (params["survey"] as? Bool) ?? false
            motion.start()
            try await optics.startCamera(surveyLiDAR: survey)
            return ["ok": true]

        case "stop":
            optics.stop()
            return ["ok": true]

        case "frame":
            let save = (params["save"] as? Bool) ?? false
            guard let (live, views) = optics.latestLiveFrame(incrementSurveyCount: save) else {
                throw NSError(domain: "SkySolve", code: 20, userInfo: [NSLocalizedDescriptionKey: "Camera warming up"])
            }
            let (imuSlice, _, _, _) = motion.recentSamples(maxCount: 40)
            let imuJson = try JSONEncoder().encode(imuSlice)
            let imuArr = (try? JSONSerialization.jsonObject(with: imuJson)) ?? []

            var resp: [String: Any] = [
                "cam": [
                    "w": live.cam.w,
                    "h": live.cam.h,
                    "f": live.cam.f,
                    "cx": live.cam.cx,
                    "cy": live.cam.cy,
                ],
                "frame": live.gray640.base64EncodedString(),
                "imu": imuArr,
                "views": views,
                "folder": "Documents/Surveys",
            ]
            if let depth = live.depthMm640 {
                resp["depth"] = depth.base64EncodedString()
            }
            if let ctr = live.centerEnu, let rot = live.cameraToEnu {
                resp["record"] = [
                    "center": ctr,
                    "camera_to_enu": rot,
                ]
            }
            return resp

        case "captureRawBurst":
            motion.start()
            let count = (params["count"] as? Int) ?? 4
            let (_, rawUp, rawMag, pHpa) = motion.recentSamples(maxCount: 10)
            optics.updateMotionHint(upDev: rawUp, gyroNorm: 0.1)
            let rawFrames = try await optics.captureRawBurst(frameCount: count)
            let (imuSlice, _, _, _) = motion.recentSamples(maxCount: 90)
            guard let first = rawFrames.first else {
                throw NSError(domain: "SkySolve", code: 21, userInfo: [NSLocalizedDescriptionKey: "Empty silent sky burst"])
            }

            let isFront = (first.source == .frontTrueDepth)
            let alignedImu = isFront ? SkyPackEncoder.rotateFrontImu(imuSlice) : imuSlice
            let up = (isFront && rawUp.count == 3) ? [-rawUp[0], rawUp[1], -rawUp[2]] : rawUp
            let mag = (isFront && rawMag?.count == 3) ? [-rawMag![0], rawMag![1], -rawMag![2]] : rawMag

            var combined = Data(capacity: rawFrames.reduce(0) { $0 + $1.bayerU16LE.count })
            for f in rawFrames { combined.append(f.bayerU16LE) }

            let imuJson = try JSONEncoder().encode(alignedImu)
            let imuArr = (try? JSONSerialization.jsonObject(with: imuJson)) ?? []
            let fmtObj: Any = first.cfaPattern == "gray16" ? "linear_gray16" : ["bayer16": first.cfaPattern]

            return [
                "cam": [
                    "w": first.cam.w,
                    "h": first.cam.h,
                    "f": first.cam.f,
                    "cx": first.cam.cx,
                    "cy": first.cam.cy,
                ],
                "format": fmtObj,
                "bit_depth": Int(first.bitDepth),
                "black_level": Int(first.blackLevel),
                "frame_times": rawFrames.map(\.monoTimestamp),
                "raw_b64": combined.base64EncodedString(),
                "imu": imuArr,
                "up": up,
                "mag_ut": mag as Any? ?? NSNull(),
                "pressure_hpa": pHpa as Any? ?? NSNull(),
                "now_mono": CACurrentMediaTime(),
            ]

        case "capture":
            // Legacy 8-bit dual-frame compatibility fallback
            guard let (live, _) = optics.latestLiveFrame() else {
                throw NSError(domain: "SkySolve", code: 22, userInfo: [NSLocalizedDescriptionKey: "Camera warming up"])
            }
            let (_, up, _, _) = motion.recentSamples(maxCount: 10)
            let b64 = live.gray640.base64EncodedString()
            return [
                "cam": [
                    "w": live.cam.w,
                    "h": live.cam.h,
                    "f": live.cam.f,
                    "cx": live.cam.cx,
                    "cy": live.cam.cy,
                ],
                "frame": b64,
                "second": b64,
                "up": up,
                "stamp": max(0.0, CACurrentMediaTime() - live.mono),
            ]

        case "savePlate":
            let val = (params["value"] as? String) ?? "{}"
            let name = "sky-\(Int(Date().timeIntervalSince1970)).json"
            let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                .appendingPathComponent(name)
            try val.data(using: .utf8)?.write(to: url, options: .atomic)
            return name

        case "saveAtlas":
            let val = (params["value"] as? String) ?? "{}"
            let name = "lidar-\(Int(Date().timeIntervalSince1970)).atlas"
            let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                .appendingPathComponent(name)
            try val.data(using: .utf8)?.write(to: url, options: .atomic)
            return name

        default:
            throw NSError(domain: "SkySolve", code: 29, userInfo: [NSLocalizedDescriptionKey: "Unknown optics action \(action)"])
        }
    }
}
