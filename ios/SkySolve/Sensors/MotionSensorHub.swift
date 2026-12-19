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

    private let lock = NSLock()
    private var ring: [ImuSample] = []
    private var recordingBuffer: [ImuSample] = []
    private var isRecording = false
    private var latestPressureHpa: Double?
    private var latestUp: [Double] = [0.0, 1.0, 0.0]
    private var latestMagUt: [Double]?

    @Published var isRunning = false
    @Published var sampleRateHz: Double = 0
    @Published var pressureDisplayHpa: Double?
    @Published var magneticFieldUtNorm: Double?

    func start() {
        guard !isRunning else { return }
        if CMAltimeter.isRelativeAltitudeAvailable() {
            altimeter.startRelativeAltitudeUpdates(to: queue) { [weak self] data, _ in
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

            self.lock.lock()
            let pHpa = self.latestPressureHpa
            self.latestUp = upUnit
            if let mag { self.latestMagUt = mag }

            let sample = ImuSample(
                mono: now,
                accel: [ax, ay, az],
                gyro: [wx, wy, wz],
                mag_ut: mag,
                compass_deg: nil,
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
                DispatchQueue.main.async {
                    self.sampleRateHz = hz
                    self.magneticFieldUtNorm = magNorm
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

    func recentSamples(maxCount: Int = 120) -> ([ImuSample], [Double], [Double]?, Double?) {
        lock.lock()
        let slice = Array(ring.suffix(maxCount))
        let up = latestUp
        let mag = latestMagUt
        let p = latestPressureHpa
        lock.unlock()
        return (slice, up, mag, p)
    }
}
