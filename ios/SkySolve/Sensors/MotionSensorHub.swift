import CoreMotion
import Foundation
import QuartzCore

/// High-rate (100 Hz) raw CoreMotion sensor hub for iPhone 15 Pro:
/// - 3-axis upward specific force (`accel`, m/s^2, matching SkySolve `+up` device convention)
/// - 3-axis angular rate (`gyro`, rad/s in device frame: +X right, +Y top, +Z out-of-screen)
/// - Calibrated 3-axis geomagnetic vector (`mag_ut`, microTesla)
/// - Barometric static pressure (`pressure_hpa`, hectopascals from `CMAltimeter`)
final class MotionSensorHub: ObservableObject {
    struct ImuSample: Codable {
        let mono: Double
        let accel: [Double]
        let gyro: [Double]
        let mag_ut: [Double]?
        let compass_deg: [Double]?
        let pressure_hpa: Double?
        let temp_c: Double?
    }

    private let motion = CMMotionManager()
    private let altimeter = CMAltimeter()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "app.skysolve.coremotion"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInteractive
        return q
    }()
    private let altimeterQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "app.skysolve.altimeter"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .utility
        return q
    }()

    private let lock = NSLock()
    private var ring: [ImuSample] = []
    private var recordingBuffer: [ImuSample] = []
    private var isRecording = false
    private var latestPressureHpa: Double?
    private var latestUp: [Double] = [0.0, 1.0, 0.0]
    private var latestMagUt: [Double]?
    private var latestCompassDeg: [Double]?

    @Published var isRunning = false
    @Published var sampleRateHz: Double = 0
    @Published var pressureDisplayHpa: Double?
    @Published var magneticFieldUtNorm: Double?
    @Published var headingDisplayDeg: Double?

    func start() {
        guard !isRunning else { return }
        if CMAltimeter.isRelativeAltitudeAvailable() {
            altimeter.startRelativeAltitudeUpdates(to: altimeterQueue) { [weak self] data, _ in
                guard let self, let pKpa = data?.pressure.doubleValue else { return }
                let hpa = pKpa * 10.0
                self.lock.lock()
                self.latestPressureHpa = hpa
                self.lock.unlock()
                DispatchQueue.main.async {
                    self.pressureDisplayHpa = hpa
                }
            }
        }

        guard motion.isDeviceMotionAvailable else { return }
        motion.deviceMotionUpdateInterval = 1.0 / 100.0
        let refFrame: CMAttitudeReferenceFrame =
            CMMotionManager.availableAttitudeReferenceFrames().contains(.xMagneticNorthZVertical)
            ? .xMagneticNorthZVertical
            : .xArbitraryZVertical

        var lastStamp = CACurrentMediaTime()
        var countWindow = 0

        motion.startDeviceMotionUpdates(using: refFrame, to: queue) { [weak self] dm, _ in
            guard let self, let dm else { return }
            let now = CACurrentMediaTime()
            let g0 = 9.80665

            // CoreMotion `dm.gravity` points downward (-1g along zenith); invert so +up points to zenith!
            let gx = -dm.gravity.x
            let gy = -dm.gravity.y
            let gz = -dm.gravity.z
            let gNorm = max(1e-6, (gx * gx + gy * gy + gz * gz).squareRoot())
            let upUnit = [gx / gNorm, gy / gNorm, gz / gNorm]

            let ax = -(dm.gravity.x + dm.userAcceleration.x) * g0
            let ay = -(dm.gravity.y + dm.userAcceleration.y) * g0
            let az = -(dm.gravity.z + dm.userAcceleration.z) * g0

            let wx = dm.rotationRate.x
            let wy = dm.rotationRate.y
            let wz = dm.rotationRate.z

            var mag: [Double]? = nil
            var magNorm: Double? = nil
            if dm.magneticField.accuracy != .uncalibrated {
                let f = dm.magneticField.field
                let mn = (f.x * f.x + f.y * f.y + f.z * f.z).squareRoot()
                if mn > 5.0 && mn < 120.0 {
                    mag = [f.x, f.y, f.z]
                    magNorm = mn
                }
            }

            // Extract immediate magnetic azimuth of rear optical axis `-Z` from `.xMagneticNorthZVertical` attitude
            var compass: [Double]? = nil
            if refFrame == .xMagneticNorthZVertical {
                let r = dm.attitude.rotationMatrix
                let horizNorm = hypot(r.m32, -r.m31)
                if horizNorm > 0.12 {
                    var az = atan2(r.m32, -r.m31) * 180.0 / .pi
                    if az < 0 { az += 360.0 }
                    let acc: Double = (dm.magneticField.accuracy == .high) ? 5.0 : (dm.magneticField.accuracy == .medium ? 9.0 : 14.0)
                    compass = [az, acc]
                }
            }

            self.lock.lock()
            let pHpa = self.latestPressureHpa
            self.latestUp = upUnit
            if let mag { self.latestMagUt = mag }
            if let compass { self.latestCompassDeg = compass }

            let sample = ImuSample(
                mono: now,
                accel: [ax, ay, az],
                gyro: [wx, wy, wz],
                mag_ut: mag,
                compass_deg: compass,
                pressure_hpa: pHpa,
                temp_c: nil
            )
            self.ring.append(sample)
            if self.ring.count > 400 {
                self.ring.removeFirst(self.ring.count - 400)
            }
            if self.isRecording {
                self.recordingBuffer.append(sample)
            }
            self.lock.unlock()

            countWindow += 1
            if now - lastStamp >= 1.0 {
                let hz = Double(countWindow) / (now - lastStamp)
                countWindow = 0
                lastStamp = now
                let hdg = compass?.first
                DispatchQueue.main.async {
                    self.sampleRateHz = hz
                    self.magneticFieldUtNorm = magNorm
                    self.headingDisplayDeg = hdg
                }
            }
        }
        DispatchQueue.main.async {
            self.isRunning = true
        }
    }

    func stop() {
        motion.stopDeviceMotionUpdates()
        altimeter.stopRelativeAltitudeUpdates()
        DispatchQueue.main.async {
            self.isRunning = false
        }
    }

    func beginRecordingWindow() {
        lock.lock()
        recordingBuffer.removeAll(keepingCapacity: true)
        // Include 0.4s of pre-trigger steady IMU history for gravity & gyro dewarping
        let pre = ring.suffix(40)
        recordingBuffer.append(contentsOf: pre)
        isRecording = true
        lock.unlock()
    }

    func finishRecordingWindow() -> [ImuSample] {
        lock.lock()
        isRecording = false
        let out = recordingBuffer
        recordingBuffer.removeAll(keepingCapacity: false)
        lock.unlock()
        return out
    }

    func recentCompass() -> [Double]? {
        lock.lock()
        let c = latestCompassDeg
        lock.unlock()
        return c
    }

    func recentSamples(maxCount: Int = 120) -> ([ImuSample], [Double], [Double]?, Double?) {
        lock.lock()
        let slice = Array(ring.suffix(maxCount))
        let up = latestUp
        let mag = latestMagUt
        let p = latestPressureHpa
        lock.unlock()
        return (slice, up, mag, p)
    }

    /// Returns gravity unit vector, calibrated magnetometer, compass heading, and barometric pressure
    /// synchronized directly to `targetMono` (`frames[0].monoTimestamp`) so burst motion never skews heading.
    func sensorsNear(mono targetMono: Double) -> (up: [Double], mag: [Double]?, compass: [Double]?, pressureHpa: Double?) {
        lock.lock()
        let snap = ring
        let fallbackUp = latestUp
        let fallbackMag = latestMagUt
        let fallbackComp = latestCompassDeg
        let p = latestPressureHpa
        lock.unlock()

        let near = snap.filter { abs($0.mono - targetMono) <= 0.20 }
        let pool = near.isEmpty ? Array(snap.suffix(12)) : near

        var ax = 0.0, ay = 0.0, az = 0.0, nAcc = 0.0
        var mx = 0.0, my = 0.0, mz = 0.0, nMag = 0.0
        for s in pool {
            if s.accel.count == 3 {
                ax += s.accel[0]; ay += s.accel[1]; az += s.accel[2]; nAcc += 1.0
            }
            if let m = s.mag_ut, m.count == 3 {
                mx += m[0]; my += m[1]; mz += m[2]; nMag += 1.0
            }
        }
        let upOut: [Double] = {
            guard nAcc > 0 else { return fallbackUp }
            let norm = max(1e-6, (ax * ax + ay * ay + az * az).squareRoot())
            return [ax / norm, ay / norm, az / norm]
        }()
        let magOut: [Double]? = nMag > 0 ? [mx / nMag, my / nMag, mz / nMag] : fallbackMag
        let compOut: [Double]? = snap
            .compactMap { s -> (Double, [Double])? in
                guard let c = s.compass_deg else { return nil }
                return (abs(s.mono - targetMono), c)
            }
            .min(by: { $0.0 < $1.0 })?
            .1 ?? fallbackComp

        return (upOut, magOut, compOut, p)
    }
}
