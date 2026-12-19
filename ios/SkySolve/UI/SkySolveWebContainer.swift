import AVFoundation
import SwiftUI
import WebKit

/// Hosts the offline SkySolve WASM PNT application (`Resources/index.html`) inside a full-bleed
/// `WKWebView` connected to native iPhone 15 Pro hardware via `OpticsWebBridge` (`window.webkit.messageHandlers.optics`).
struct SkySolveWebContainer: UIViewRepresentable {
    let optics: OpticsCaptureEngine
    let motion: MotionSensorHub

    final class Coordinator {
        let bridge: OpticsWebBridge
        init(optics: OpticsCaptureEngine, motion: MotionSensorHub) {
            self.bridge = OpticsWebBridge(optics: optics, motion: motion)
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(optics: optics, motion: motion)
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
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []

        let webView = WKWebView(frame: .zero, configuration: config)
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.scrollView.bounces = false
        webView.isOpaque = true
        webView.backgroundColor = UIColor(red: 0.78, green: 0.90, blue: 0.96, alpha: 1.0)

        if let indexUrl = Bundle.main.url(forResource: "index", withExtension: "html") {
            webView.loadFileURL(indexUrl, allowingReadAccessTo: indexUrl.deletingLastPathComponent())
        } else {
            webView.loadHTMLString(
                "<html><body style='font-family:-apple-system;padding:40px'><h2>Bundle index.html missing</h2><p>Run <code>bun run build</code> in the SkySolve root before building in Xcode.</p></body></html>",
                baseURL: nil
            )
        }
        return webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}
}

/// Live hardware `AVCaptureVideoPreviewLayer` view for framing sky/scene shots inside Training Studio.
struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var videoPreviewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.backgroundColor = .black
        view.videoPreviewLayer.session = session
        view.videoPreviewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        if uiView.videoPreviewLayer.session !== session {
            uiView.videoPreviewLayer.session = session
        }
    }
}
