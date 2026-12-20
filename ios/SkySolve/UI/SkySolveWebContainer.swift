import AVFoundation
import SwiftUI
import WebKit

/// Coordinates continuous automatic positioning between SwiftUI sensors and the embedded WASM PNT map (`WKWebView`).
@MainActor
final class MapWebController: ObservableObject {
    struct SolvedFix: Decodable {
        let has_global_fix: Bool?
        let has_local_fix: Bool?
        let lat: Double?
        let lon: Double?
        let horiz_std_m: Double?
        let last_source: String?
    }

    weak var webView: WKWebView?
    @Published var latestFix: SolvedFix?

    func stepAutoVisualFrame() async {
        guard let webView else { return }
        guard let raw = try? await webView.callAsyncJavaScript(
            "return window.__skysolveAutoStep ? await window.__skysolveAutoStep() : '{}';",
            arguments: [:],
            in: nil,
            contentWorld: .page
        ) as? String,
        let data = raw.data(using: .utf8),
        let parsed = try? JSONDecoder().decode(SolvedFix.self, from: data) else {
            return
        }
        if parsed.has_global_fix == true || parsed.has_local_fix == true {
            latestFix = parsed
        }
    }

    func stepAutoSkySolve() async -> SolvedFix? {
        guard let webView else { return nil }
        guard let raw = try? await webView.callAsyncJavaScript(
            "return window.__skysolveAutoSky ? await window.__skysolveAutoSky() : '{}';",
            arguments: [:],
            in: nil,
            contentWorld: .page
        ) as? String,
        let data = raw.data(using: .utf8),
        let parsed = try? JSONDecoder().decode(SolvedFix.self, from: data) else {
            return nil
        }
        if parsed.has_global_fix == true || parsed.has_local_fix == true {
            latestFix = parsed
        }
        return parsed
    }
}

/// Hosts the offline SkySolve consumer map (`Resources/index.html`) inside a full-bleed
/// `WKWebView` connected to iPhone hardware via `OpticsWebBridge`.
struct SkySolveWebContainer: UIViewRepresentable {
    let optics: OpticsCaptureEngine
    let motion: MotionSensorHub
    let controller: MapWebController
    let onOpenVisor: @MainActor () -> Void

    final class Coordinator {
        let bridge: OpticsWebBridge
        let schemeHandler = MapAssetSchemeHandler()
        init(
            optics: OpticsCaptureEngine,
            motion: MotionSensorHub,
            onOpenVisor: @escaping @MainActor () -> Void
        ) {
            self.bridge = OpticsWebBridge(
                optics: optics,
                motion: motion,
                onOpenVisor: onOpenVisor
            )
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(optics: optics, motion: motion, onOpenVisor: onOpenVisor)
    }

    func makeUIView(context: Context) -> WKWebView {
        let contentController = WKUserContentController()
        contentController.addScriptMessageHandler(
            context.coordinator.bridge,
            contentWorld: .page,
            name: "optics"
        )

        let config = WKWebViewConfiguration()
        config.userContentController = contentController
        config.setURLSchemeHandler(
            context.coordinator.schemeHandler,
            forURLScheme: "skysolve-map"
        )
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []

        let webView = WKWebView(frame: .zero, configuration: config)
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.scrollView.bounces = false
        webView.isOpaque = true
        webView.backgroundColor = UIColor(red: 0.61, green: 0.78, blue: 0.89, alpha: 1.0)
        controller.webView = webView

        if let appUrl = URL(string: "skysolve-map://app/index.html") {
            webView.load(URLRequest(url: appUrl))
        } else if let indexUrl = Bundle.main.url(forResource: "index", withExtension: "html") {
            webView.loadFileURL(indexUrl, allowingReadAccessTo: indexUrl.deletingLastPathComponent())
        }
        return webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {
        if controller.webView !== uiView {
            controller.webView = uiView
        }
    }
}
