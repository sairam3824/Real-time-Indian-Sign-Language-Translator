import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var camera = CameraManager()
    @StateObject private var predictor = CoreMLPredictor()
    @StateObject private var assembler = SentenceAssembler()

    var body: some View {
        HStack(spacing: 0) {
            CameraPreview(session: camera.session)
                .overlay(alignment: .topLeading) {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(predictor.topPredictions) { prediction in
                            HStack {
                                Text(prediction.label)
                                    .font(.system(.headline, design: .rounded))
                                    .frame(width: 120, alignment: .leading)
                                ProgressView(value: prediction.confidence)
                                    .frame(width: 180)
                                Text(prediction.confidence, format: .percent.precision(.fractionLength(0)))
                                    .frame(width: 48, alignment: .trailing)
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .background(.black.opacity(0.55))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                    .padding(16)
                }

            VStack(alignment: .leading, spacing: 18) {
                Text("Current Glosses")
                    .font(.headline)
                Text(assembler.rawGlosses.isEmpty ? "Waiting for stable signs..." : assembler.rawGlosses.joined(separator: " "))
                    .font(.system(.title3, design: .rounded))
                    .frame(maxWidth: .infinity, minHeight: 110, alignment: .topLeading)
                    .textSelection(.enabled)

                Text("Smoothed Sentence")
                    .font(.headline)
                Text(assembler.smoothedSentence.isEmpty ? "Finalize to smooth with local MLX-LM." : assembler.smoothedSentence)
                    .font(.system(.title2, design: .rounded))
                    .frame(maxWidth: .infinity, minHeight: 180, alignment: .topLeading)
                    .textSelection(.enabled)

                HStack {
                    Button("Clear") {
                        assembler.clear()
                    }
                    Button("Finalize") {
                        assembler.smooth()
                    }
                    Button("Speak") {
                        assembler.speak()
                    }
                }
                .buttonStyle(.borderedProminent)

                Spacer()
            }
            .padding(24)
            .frame(width: 360)
            .background(Color(nsColor: .controlBackgroundColor))
        }
        .task {
            await camera.start { sampleBuffer in
                guard let landmarks = camera.landmarkProvider.extract(sampleBuffer: sampleBuffer) else {
                    return
                }
                Task { @MainActor in
                    predictor.predict(window: landmarks)
                    if let top = predictor.topPredictions.first {
                        assembler.update(label: top.label, confidence: top.confidence)
                    }
                }
            }
        }
    }
}

struct CameraPreview: NSViewRepresentable {
    let session: AVCaptureSession

    func makeNSView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateNSView(_ nsView: PreviewView, context: Context) {}
}

final class PreviewView: NSView {
    override var wantsUpdateLayer: Bool { true }

    var previewLayer: AVCaptureVideoPreviewLayer {
        layer as! AVCaptureVideoPreviewLayer
    }

    override func makeBackingLayer() -> CALayer {
        AVCaptureVideoPreviewLayer()
    }
}
