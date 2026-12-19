import SwiftUI

struct ContentView: View {
    @StateObject private var optics = OpticsCaptureEngine()
    @StateObject private var motion = MotionSensorHub()
    @StateObject private var truth = TrainingGroundTruth()
    @StateObject private var api = TrainingApiClient()
    @State private var showTrainingStudio = false

    var body: some View {
        ZStack(alignment: .top) {
            SkySolveWebContainer(optics: optics, motion: motion)
                .ignoresSafeArea()

            // Floating Native Training API Pill (top-center safe area so it never overlaps SkySolve header or zoom controls)
            Button {
                showTrainingStudio = true
            } label: {
                HStack(spacing: 6) {
                    Circle()
                        .fill(api.connected ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                    Text("RAW Train API")
                        .font(.caption.weight(.bold))
                    if api.serverCapturesCount > 0 {
                        Text("· \(api.serverCapturesCount)")
                            .font(.caption2.monospacedDigit())
                    }
                    if api.pendingQueueCount > 0 {
                        Text("(\(api.pendingQueueCount)Q)")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.orange)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().stroke(Color.white.opacity(0.75), lineWidth: 1))
                .shadow(color: .black.opacity(0.12), radius: 8, y: 3)
            }
            .foregroundStyle(.primary)
            .padding(.top, 8)
        }
        .sheet(isPresented: $showTrainingStudio) {
            TrainingStudioSheet(
                optics: optics,
                motion: motion,
                truth: truth,
                api: api
            )
        }
        .task {
            motion.start()
            await api.checkStatus()
        }
    }
}
