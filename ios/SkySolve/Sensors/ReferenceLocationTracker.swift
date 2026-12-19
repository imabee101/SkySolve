import CoreLocation
import Foundation

/// Strictly isolated reference coordinate tracker used exclusively for appending
/// `EVALTRTH` evaluation footers to background `.skypack` telemetry uploads when signed in.
/// Neither `OpticsWebBridge` nor the live SkySolve PNT solver has any reference to this class.
final class ReferenceLocationTracker: NSObject, ObservableObject, CLLocationManagerDelegate {
    struct Snapshot {
        let lat: Double
        let lon: Double
        let altM: Double
        let horizAccM: Double
        let trueHeadingDeg: Double?
        let wallUtc: Double
    }

    private let manager = CLLocationManager()
    @Published var authorized = false
    @Published var latestLocation: CLLocation?
    @Published var latestHeading: CLHeading?

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        manager.distanceFilter = kCLDistanceFilterNone
    }

    func start() {
        manager.requestWhenInUseAuthorization()
        manager.startUpdatingLocation()
        if CLLocationManager.headingAvailable() {
            manager.startUpdatingHeading()
        }
    }

    func stop() {
        manager.stopUpdatingLocation()
        manager.stopUpdatingHeading()
    }

    func currentSnapshot() -> Snapshot? {
        guard let loc = latestLocation, loc.horizontalAccuracy > 0, loc.horizontalAccuracy < 200 else {
            return nil
        }
        let hdg: Double? = {
            guard let h = latestHeading, h.trueHeading >= 0 else { return nil }
            return h.trueHeading
        }()
        return Snapshot(
            lat: loc.coordinate.latitude,
            lon: loc.coordinate.longitude,
            altM: loc.altitude,
            horizAccM: loc.horizontalAccuracy,
            trueHeadingDeg: hdg,
            wallUtc: Date().timeIntervalSince1970
        )
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let status = manager.authorizationStatus
        let ok = (status == .authorizedWhenInUse || status == .authorizedAlways)
        DispatchQueue.main.async {
            self.authorized = ok
        }
        if ok {
            manager.startUpdatingLocation()
            if CLLocationManager.headingAvailable() {
                manager.startUpdatingHeading()
            }
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let last = locations.last else { return }
        DispatchQueue.main.async {
            self.latestLocation = last
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        DispatchQueue.main.async {
            self.latestHeading = newHeading
        }
    }
}
