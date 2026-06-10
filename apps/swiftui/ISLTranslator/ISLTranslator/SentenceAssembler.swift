import Foundation

@MainActor
final class SentenceAssembler: ObservableObject {
    @Published var rawGlosses: [String] = []
    @Published var smoothedSentence = ""

    private var candidate: String?
    private var candidateCount = 0
    private let confidenceThreshold = 0.8
    private let consecutiveFrames = 5

    func update(label: String, confidence: Double) {
        guard confidence >= confidenceThreshold else {
            candidate = nil
            candidateCount = 0
            return
        }

        if candidate == label {
            candidateCount += 1
        } else {
            candidate = label
            candidateCount = 1
        }

        if candidateCount >= consecutiveFrames,
           ["FINALIZE", "DONE"].contains(label.uppercased()) {
            smooth()
            candidate = nil
            candidateCount = 0
            return
        }

        if candidateCount >= consecutiveFrames, rawGlosses.last != label {
            rawGlosses.append(label)
        }
    }

    func smooth() {
        let glossText = rawGlosses.joined(separator: " ")
        guard !glossText.isEmpty else { return }

        let prompt = "Convert this sequence of ISL glosses into a grammatical English sentence: [\(glossText)]"
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [
            "python", "-m", "mlx_lm.generate",
            "--model", "mlx-community/Phi-3-mini-4k-instruct-4bit",
            "--prompt", prompt,
            "--max-tokens", "48"
        ]

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do {
            try process.run()
            process.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            smoothedSentence = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? glossText
        } catch {
            smoothedSentence = glossText
        }
    }

    func speak() {
        let text = smoothedSentence.isEmpty ? rawGlosses.joined(separator: " ") : smoothedSentence
        guard !text.isEmpty else { return }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/say")
        process.arguments = [text]
        try? process.run()
    }

    func clear() {
        rawGlosses.removeAll()
        smoothedSentence = ""
        candidate = nil
        candidateCount = 0
    }
}
