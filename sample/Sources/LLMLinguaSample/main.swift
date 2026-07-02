import ArgumentParser
import Foundation
import LLMLingua

@main
struct LLMLinguaSample: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "llmlingua-sample",
        abstract: "Compress a prompt with LLMLingua-Swift.",
        discussion: """
            Reads input from --text or stdin. Model and vocabulary paths are read
            from --model/--vocab or the environment variables
            LLMLINGUA_MODEL_PATH and LLMLINGUA_VOCAB_PATH.

            Example:
              export LLMLINGUA_MODEL_PATH=/path/to/llmlingua2.mlpackage
              export LLMLINGUA_VOCAB_PATH=/path/to/vocab.txt
              echo "Your long prompt..." | swift run LLMLinguaSample --rate 0.5
            """
    )

    @Option(name: .shortAndLong, help: "Text to compress (reads stdin if omitted).")
    var text: String?

    @Option(name: .shortAndLong, help: "Compression rate — fraction of tokens to keep (0.0–1.0).")
    var rate: Double = 0.5

    @Option(name: .long, help: "Path to .mlpackage (overrides LLMLINGUA_MODEL_PATH).")
    var model: String?

    @Option(name: .long, help: "Path to vocab.txt (overrides LLMLINGUA_VOCAB_PATH).")
    var vocab: String?

    @Flag(name: .long, help: "Show per-word keep/drop decisions.")
    var showWords: Bool = false

    mutating func run() async throws {
        let modelURL = try resolveURL(
            fromOption: model,
            envVar: "LLMLINGUA_MODEL_PATH",
            label: "model"
        )
        let vocabURL = try resolveURL(
            fromOption: vocab,
            envVar: "LLMLINGUA_VOCAB_PATH",
            label: "vocab"
        )

        let input = try resolveInput()
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("input text is empty")
        }

        print("Loading model...")
        let compressor = try await Compressor(modelURL: modelURL, vocabularyURL: vocabURL)

        print("Compressing at rate \(rate)...\n")
        let result = try await compressor.compress(context: [input], rate: rate)

        print("── Compressed ──────────────────────────────────────")
        print(result.compressedPrompt)
        print()
        print("── Stats ───────────────────────────────────────────")
        print(String(format: "Tokens:  %d → %d  (%.2fx compression)",
                     result.originTokens, result.compressedTokens, result.ratio))
        print(String(format: "Rate:    %.0f%% kept", rate * 100))

        if showWords, let segmentWords = result.wordProbs.first {
            print()
            print("── Word decisions ──────────────────────────────────")
            for w in segmentWords {
                let mark = w.kept ? "✓" : "✗"
                print(String(format: "%@ %-20s  %.3f", mark, w.word, w.prob))
            }
        }
    }

    private func resolveURL(fromOption option: String?, envVar: String, label: String) throws -> URL {
        guard let path = option ?? ProcessInfo.processInfo.environment[envVar] else {
            throw ValidationError(
                "\(label) path required: use --\(label) or set \(envVar)"
            )
        }
        return URL(fileURLWithPath: path)
    }

    private func resolveInput() throws -> String {
        if let t = text { return t }
        // Read from stdin
        var lines: [String] = []
        while let line = readLine(strippingNewline: false) {
            lines.append(line)
        }
        return lines.joined()
    }
}
