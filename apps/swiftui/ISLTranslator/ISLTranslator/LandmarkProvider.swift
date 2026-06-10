import AVFoundation
import Foundation

protocol LandmarkProvider {
    func extract(sampleBuffer: CMSampleBuffer) -> [[Float]]?
}

final class MediaPipeLandmarkProvider: LandmarkProvider {
    private var rollingWindow: [[Float]] = []
    private let sequenceLength = 30
    private let featureCount = 192

    func extract(sampleBuffer: CMSampleBuffer) -> [[Float]]? {
        // Integrate MediaPipe Tasks Swift here and append one normalized 192-feature frame.
        // Return nil until the rolling window contains 30 frames.
        _ = sampleBuffer
        let placeholderFrame = Array(repeating: Float(0), count: featureCount)
        rollingWindow.append(placeholderFrame)
        if rollingWindow.count > sequenceLength {
            rollingWindow.removeFirst(rollingWindow.count - sequenceLength)
        }
        return rollingWindow.count == sequenceLength ? rollingWindow : nil
    }
}
