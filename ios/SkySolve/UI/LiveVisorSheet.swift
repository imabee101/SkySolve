import SwiftUI
import UIKit

/// 100% Automatic Consumer Live Visor:
/// - Zero manual lock/shutter buttons, zero camera pickers, zero weather dropdowns, zero DNG toggles
/// - Live viewfinder with glowing landmark lock reticles, horizon alignment glow, and overhead Sky Compass PiP
/// - Automatic continuous sky & visual positioning with tactile haptics when position locks in.
struct LiveVisorSheet: View {
    @ObservedObject var optics: OpticsCaptureEngine
    @ObservedObject var motion: MotionSensorHub
    @ObservedObject var mapController: MapWebController
    var onOpenNerdStats: () -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var crossedAlignMilestone = false
    @State private var crossedPeakMilestone = false
    @State private var hadGlobalFix = false

    private var lockScore: Double {
        let skyShare = max(optics.backSkyFraction, optics.frontSkyFraction)
        let featureScore = min(1.0, Double(optics.vioTrackCount) / 36.0)
        let skyClarity = min(1.0, skyShare * 1.45 + min(0.35, optics.liveDipoleSnr * 0.08))
        let base = 0.38 * optics.horizonLockScore + 0.32 * featureScore + 0.30 * skyClarity
        let boost = (mapController.latestFix?.has_global_fix == true) ? 0.16 : 0.0
        return min(1.0, max(0.10, base + boost))
    }

    private var lockPercent: Int {
        Int((lockScore * 100.0).rounded())
    }

    private var ringColor: Color {
        if mapController.latestFix?.has_global_fix == true || lockScore >= 0.78 { return .mint }
        if lockScore >= 0.52 { return .cyan }
        return .blue
    }

    private var statusHeadline: String {
        if let fix = mapController.latestFix,
           fix.has_global_fix == true,
           let lat = fix.lat,
           let lon = fix.lon {
            return String(format: "%.4f°, %.4f°", lat, lon)
        }
        if optics.vioTrackCount > 8 {
            return "Locking sky & skyline…"
        }
        return "Point toward sky or street skyline"
    }

    private var statusSubline: String {
        if let fix = mapController.latestFix,
           fix.has_global_fix == true {
            let stdM = fix.horiz_std_m ?? 1500
            let acc = stdM >= 1000
                ? String(format: "±%.1f km", stdM / 1000.0)
                : String(format: "±%.0f m", stdM)
            return "Position locked automatically (\(acc))"
        }
        return "Automatic continuous positioning — move naturally"
    }

    var body: some View {
        ZStack {
            Color(red: 0.04, green: 0.07, blue: 0.12)
                .ignoresSafeArea()

            VStack(spacing: 16) {
                topBar

                visorStage

                liveStatusCard
            }
            .padding(.horizontal, 16)
            .padding(.top, 14)
            .padding(.bottom, 20)
        }
        .preferredColorScheme(.dark)
        .onChange(of: lockPercent) { _, pct in
            if pct >= 62 && !crossedAlignMilestone {
                crossedAlignMilestone = true
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
            } else if pct < 48 {
                crossedAlignMilestone = false
            }

            if pct >= 85 && !crossedPeakMilestone {
                crossedPeakMilestone = true
                UIImpactFeedbackGenerator(style: .rigid).impactOccurred()
            } else if pct < 72 {
                crossedPeakMilestone = false
            }
        }
        .onChange(of: mapController.latestFix?.has_global_fix ?? false) { _, isGlobal in
            if isGlobal && !hadGlobalFix {
                hadGlobalFix = true
                UINotificationFeedbackGenerator().notificationOccurred(.success)
            }
        }
        .task {
            motion.start()
            if !optics.isRunning || optics.isSurveyLiDAR {
                try? await optics.startCamera(surveyLiDAR: false)
            }
        }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            HStack(spacing: 7) {
                Circle()
                    .fill(ringColor)
                    .frame(width: 8, height: 8)
                Text(optics.autoRegimeLabel)
                    .font(.subheadline.weight(.semibold))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(.ultraThinMaterial, in: Capsule())

            Spacer()

            Button {
                dismiss()
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                    onOpenNerdStats()
                }
            } label: {
                Image(systemName: "waveform.path.ecg")
                    .font(.subheadline.weight(.semibold))
                    .frame(width: 34, height: 34)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .foregroundStyle(.cyan)
            .accessibilityLabel("Stats for Nerds")

            Button {
                dismiss()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "map.fill")
                        .font(.caption.weight(.bold))
                    Text("Map")
                        .font(.subheadline.weight(.semibold))
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial, in: Capsule())
            }
            .foregroundStyle(.white)
        }
    }

    private var visorStage: some View {
        ZStack(alignment: .top) {
            GeometryReader { geo in
                ZStack {
                    if let cgBack = optics.backVisorImage {
                        Image(decorative: cgBack, scale: 1.0, orientation: .up)
                            .resizable()
                            .scaledToFill()
                            .frame(width: geo.size.width, height: geo.size.height)
                            .clipped()
                    } else {
                        LinearGradient(
                            colors: [
                                Color(red: 0.08, green: 0.14, blue: 0.23),
                                Color(red: 0.03, green: 0.06, blue: 0.11),
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                        ProgressView().tint(.cyan)
                    }

                    Canvas { ctx, size in
                        let hy = CGFloat(optics.horizonLineYNorm) * size.height
                        let aligned = optics.horizonLockScore >= 0.65
                        var hPath = Path()
                        hPath.move(to: CGPoint(x: 20, y: hy))
                        hPath.addLine(to: CGPoint(x: size.width - 20, y: hy))
                        ctx.stroke(
                            hPath,
                            with: .color(aligned ? Color.mint.opacity(0.88) : Color.cyan.opacity(0.5)),
                            style: StrokeStyle(lineWidth: aligned ? 2.2 : 1.5, dash: aligned ? [] : [7, 5])
                        )

                        for pt in optics.liveFeatures {
                            let x = CGFloat(pt.xNorm) * size.width
                            let y = CGFloat(pt.yNorm) * size.height
                            let r: CGFloat = pt.strength > 0.04 ? 4.4 : 2.9
                            let halo = CGRect(x: x - r * 1.9, y: y - r * 1.9, width: r * 3.8, height: r * 3.8)
                            ctx.fill(Path(ellipseIn: halo), with: .color(Color.cyan.opacity(0.24)))
                            let core = CGRect(x: x - r * 0.65, y: y - r * 0.65, width: r * 1.3, height: r * 1.3)
                            ctx.fill(Path(ellipseIn: core), with: .color(Color.cyan))
                        }
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 26, style: .continuous)
                    .stroke(ringColor.opacity(0.65), lineWidth: 1.6)
            )

            HStack(alignment: .top) {
                if let hdg = motion.headingDisplayDeg {
                    Text(String(format: "%.0f°", hdg))
                        .font(.caption.weight(.bold).monospacedDigit())
                        .foregroundStyle(.white)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 5)
                        .background(.black.opacity(0.55), in: Capsule())
                }

                Spacer()

                ZStack {
                    if let cgFront = optics.frontSkyImage {
                        Image(decorative: cgFront, scale: 1.0, orientation: .up)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 78, height: 78)
                            .clipShape(Circle())
                    } else {
                        Circle()
                            .fill(Color.black.opacity(0.6))
                            .frame(width: 78, height: 78)
                    }

                    Canvas { ctx, size in
                        let c = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                        let r = min(size.width, size.height) * 0.34
                        ctx.stroke(
                            Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2)),
                            with: .color(.white.opacity(0.32)),
                            lineWidth: 1
                        )
                        let ang = optics.solarBearingRad
                        let tip = CGPoint(
                            x: c.x + CGFloat(sin(ang)) * r * 1.1,
                            y: c.y - CGFloat(cos(ang)) * r * 1.1
                        )
                        var vec = Path()
                        vec.move(to: c)
                        vec.addLine(to: tip)
                        ctx.stroke(vec, with: .color(.yellow), lineWidth: 2)
                        ctx.fill(
                            Path(ellipseIn: CGRect(x: tip.x - 3, y: tip.y - 3, width: 6, height: 6)),
                            with: .color(.yellow)
                        )
                    }
                    .frame(width: 78, height: 78)
                }
                .overlay(
                    Circle().stroke(
                        optics.activeSkySource == .frontTrueDepth ? Color.mint : Color.white.opacity(0.45),
                        lineWidth: optics.activeSkySource == .frontTrueDepth ? 2.2 : 1.2
                    )
                )
                .shadow(color: .black.opacity(0.35), radius: 6)
            }
            .padding(14)
        }
        .frame(maxHeight: .infinity)
    }

    private var liveStatusCard: some View {
        HStack(spacing: 14) {
            ZStack {
                Circle()
                    .stroke(Color.white.opacity(0.12), lineWidth: 5)
                    .frame(width: 56, height: 56)
                Circle()
                    .trim(from: 0, to: lockScore)
                    .stroke(
                        ringColor,
                        style: StrokeStyle(lineWidth: 5, lineCap: .round)
                    )
                    .rotationEffect(.degrees(-90))
                    .frame(width: 56, height: 56)
                    .animation(.easeOut(duration: 0.22), value: lockScore)
                Text("\(lockPercent)%")
                    .font(.caption.weight(.bold).monospacedDigit())
                    .foregroundStyle(.white)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(statusHeadline)
                    .font(.headline.monospacedDigit())
                    .foregroundStyle(.white)
                    .lineLimit(1)
                Text(statusSubline)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            Spacer(minLength: 0)
        }
        .padding(16)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 24, style: .continuous))
    }
}
