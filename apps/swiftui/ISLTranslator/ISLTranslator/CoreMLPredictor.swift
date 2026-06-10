import CoreML
import Foundation

struct GlossPrediction: Identifiable {
    let id = UUID()
    let label: String
    let confidence: Double
}

@MainActor
final class CoreMLPredictor: ObservableObject {
    @Published var topPredictions: [GlossPrediction] = []

    private var model: MLModel?

    init() {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        if let url = Bundle.main.url(forResource: "ISLLandmarkLSTM", withExtension: "mlmodelc") {
            model = try? MLModel(contentsOf: url, configuration: config)
        }
    }

    func predict(window: [[Float]]) {
        guard let model, window.count == 30 else { return }
        let flattened = window.flatMap { $0 }
        guard let array = try? MLMultiArray(shape: [1, 30, 192], dataType: .float32) else { return }
        for (index, value) in flattened.enumerated() {
            array[index] = NSNumber(value: value)
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: ["landmarks": array]),
              let output = try? model.prediction(from: provider),
              let probabilities = output.featureValue(for: "probabilities")?.dictionaryValue
        else { return }

        let ranked = probabilities
            .compactMap { key, value -> GlossPrediction? in
                guard let label = key as? String else { return nil }
                return GlossPrediction(label: label, confidence: value.doubleValue)
            }
            .sorted { $0.confidence > $1.confidence }
            .prefix(3)

        topPredictions = Array(ranked)
    }
}
