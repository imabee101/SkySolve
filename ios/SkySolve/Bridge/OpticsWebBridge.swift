import Foundation
import QuartzCore
import WebKit

/// Implements `window.webkit.messageHandlers.optics` (`WKScriptMessageHandlerWithReply`)
/// bridging the embedded SkySolve WASM PNT engine directly to native 16-bit linear RGGB `AVFoundation`,
/// 100 Hz `CoreMotion` (accel + gyro + calibrated magnetometer + barometer), and native Live Visor presentation.
final class OpticsWebBridge: NSObject, WKScriptMessageHandlerWithReply {
    private let optics: OpticsCaptureEngine
    private let motion: MotionSensorHub
    private let onOpenVisor: (@MainActor () -> Void)?

    init(
        optics: OpticsCaptureEngine,
        motion: MotionSensorHub,
        onOpenVisor: (@MainActor () -> Void)? = nil
    ) {
        self.optics = optics
        self.motion = motion
        self.onOpenVisor = onOpenVisor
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
        case "openVisor":
            if let onOpenVisor {
                await MainActor.run {
                    onOpenVisor()
                }
                return ["ok": true]
            }
            return ["ok": false]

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
            let (_, hintUp, _, _) = motion.recentSamples(maxCount: 10)
            optics.updateMotionHint(upDev: hintUp, gyroNorm: 0.1)
            let rawFrames = try await optics.captureRawBurst(frameCount: count)
            let (imuSlice, _, _, _) = motion.recentSamples(maxCount: 110)
            guard let first = rawFrames.first else {
                throw NSError(domain: "SkySolve", code: 21, userInfo: [NSLocalizedDescriptionKey: "Sky stream warming up"])
            }

            let synced = motion.sensorsNear(mono: first.monoTimestamp)
            let isFront = (first.source == .frontTrueDepth)
            let alignedImu = isFront ? SkyPackEncoder.rotateFrontImu(imuSlice) : imuSlice
            let up = (isFront && synced.up.count == 3) ? [-synced.up[0], synced.up[1], -synced.up[2]] : synced.up
            let mag = (isFront && synced.mag?.count == 3) ? [-synced.mag![0], synced.mag![1], -synced.mag![2]] : synced.mag
            let compass: [Double]? = {
                guard let c = synced.compass, c.count == 2 else { return nil }
                let az = isFront ? (c[0] + 180.0).truncatingRemainder(dividingBy: 360.0) : c[0]
                return [az, c[1]]
            }()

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
                "compass_deg": compass as Any? ?? NSNull(),
                "pressure_hpa": synced.pressureHpa as Any? ?? NSNull(),
                "utc_hint": Date().timeIntervalSince1970,
                "iso": first.iso,
                "exposure_s": first.exposureSec,
                "ev100": first.ev100,
                "now_mono": CACurrentMediaTime(),
            ]

        default:
            throw NSError(domain: "SkySolve", code: 29, userInfo: [NSLocalizedDescriptionKey: "Unsupported action \(action)"])
        }
    }
}
