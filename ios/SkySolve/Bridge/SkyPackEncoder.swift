import Foundation
import UIKit

/// Encodes binary `SKYPACK1` bundles (100% byte-compatible with Rust `skysolve::pack`)
/// directly from silent 16-bit linear RGGB dual-camera frames, 100 Hz CoreMotion samples
/// (automatically applying exact `SO(3)` `R_y(180°)` rigid alignment when Front TrueDepth overhead sky is active),
/// and isolated `EVALTRTH` GPS/UTC ground-truth labels.
enum SkyPackEncoder {
    struct EvalTruthPayload: Codable {
        let ref_lat: Double?
        let ref_lon: Double?
        let ref_alt_m: Double?
        let unverified_device_utc: Double?
        let notes: String
    }

    static func rotateFrontImu(_ samples: [MotionSensorHub.ImuSample]) -> [MotionSensorHub.ImuSample] {
        samples.map { s in
            let a = s.accel.count == 3 ? [-s.accel[0], s.accel[1], -s.accel[2]] : s.accel
            let g = s.gyro.count == 3 ? [-s.gyro[0], s.gyro[1], -s.gyro[2]] : s.gyro
            let m = (s.mag_ut?.count == 3) ? [-s.mag_ut![0], s.mag_ut![1], -s.mag_ut![2]] : s.mag_ut
            let c: [Double]? = {
                guard let cd = s.compass_deg, cd.count == 2 else { return s.compass_deg }
                return [(cd[0] + 180.0).truncatingRemainder(dividingBy: 360.0), cd[1]]
            }()
            return MotionSensorHub.ImuSample(
                mono: s.mono,
                accel: a,
                gyro: g,
                mag_ut: m,
                compass_deg: c,
                pressure_hpa: s.pressure_hpa,
                temp_c: s.temp_c
            )
        }
    }

    static func encode(
        frames: [OpticsCaptureEngine.RawBayerFrame],
        imu: [MotionSensorHub.ImuSample],
        lensPreset: String,
        weatherTag: String,
        evalTruth: EvalTruthPayload?
    ) throws -> Data {
        guard let first = frames.first else {
            throw NSError(domain: "SkySolve", code: 10, userInfo: [NSLocalizedDescriptionKey: "No frames to pack"])
        }

        let alignedImu = (first.source == .frontTrueDepth) ? rotateFrontImu(imu) : imu
        let formatObj: Any = first.cfaPattern == "gray16"
            ? "linear_gray16"
            : ["bayer16": first.cfaPattern]

        let imuDicts: [[String: Any]] = alignedImu.map { s in
            var d: [String: Any] = [
                "mono": s.mono,
                "accel": s.accel,
                "gyro": s.gyro,
                "mag_ut": s.mag_ut as Any? ?? NSNull(),
                "compass_deg": s.compass_deg as Any? ?? NSNull(),
                "pressure_hpa": s.pressure_hpa as Any? ?? NSNull(),
                "temp_c": s.temp_c as Any? ?? NSNull(),
            ]
            if s.mag_ut == nil { d["mag_ut"] = NSNull() }
            if s.compass_deg == nil { d["compass_deg"] = NSNull() }
            if s.pressure_hpa == nil { d["pressure_hpa"] = NSNull() }
            if s.temp_c == nil { d["temp_c"] = NSNull() }
            return d
        }

        let headerObj: [String: Any] = [
            "device": UIDevice.current.model + " (iOS " + UIDevice.current.systemVersion + ")",
            "lens_preset": lensPreset,
            "weather_tag": weatherTag,
            "cam": [
                "w": first.cam.w,
                "h": first.cam.h,
                "f": first.cam.f,
                "cx": first.cam.cx,
                "cy": first.cam.cy,
            ],
            "format": formatObj,
            "bit_depth": Int(first.bitDepth),
            "black_level": Int(first.blackLevel),
            "frame_times": frames.map(\.monoTimestamp),
            "imu": imuDicts,
            "capture_utc_s": Date().timeIntervalSince1970,
            "iso": first.iso,
            "exposure_s": first.exposureSec,
            "ev100": first.ev100,
        ]

        let headerJson = try JSONSerialization.data(withJSONObject: headerObj, options: [])
        let payloadLen = frames.reduce(0) { $0 + $1.bayerU16LE.count }

        var out = Data(capacity: 32 + headerJson.count + payloadLen + 256)
        out.append("SKYPACK1".data(using: .utf8)!)
        var hLenLE = UInt32(headerJson.count).littleEndian
        withUnsafeBytes(of: &hLenLE) { out.append(contentsOf: $0) }
        out.append(headerJson)

        var pLenLE = UInt32(payloadLen).littleEndian
        withUnsafeBytes(of: &pLenLE) { out.append(contentsOf: $0) }
        for f in frames {
            out.append(f.bayerU16LE)
        }

        if let evalTruth {
            let evalJson = try JSONEncoder().encode(evalTruth)
            out.append("EVALTRTH".data(using: .utf8)!)
            var eLenLE = UInt32(evalJson.count).littleEndian
            withUnsafeBytes(of: &eLenLE) { out.append(contentsOf: $0) }
            out.append(evalJson)
        }
        return out
    }
}
