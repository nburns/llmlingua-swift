import Foundation
import ArgumentParser
import LLMLingua

// MARK: - Root command

@main
struct CompareCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "compare-cli",
        abstract: "Compare LLMLingua Swift and Python compression outputs",
        subcommands: [Compress.self, Generate.self, Diff.self]
    )
}

// MARK: - Subcommands

extension CompareCLI {
    struct Compress: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            abstract: "Run Python and Swift compressors and compare outputs"
        )

        @Option(help: "Input text to compress") var input: String
        @Option(help: "Compression rate (0.0-1.0)") var rate: Double = 0.5
        @Option(help: "Path to .mlpackage (or LLMLINGUA_MODEL_PATH)") var modelPath: String?
        @Option(help: "Path to vocab.txt (or LLMLINGUA_VOCAB_PATH)") var vocabPath: String?
        @Option(help: "Save Python reference output to this fixture file") var save: String?

        func run() async throws {
            let modelURL = try resolveModelURL(modelPath)
            let vocabURL = try resolveVocabURL(vocabPath)

            print("Running Python reference...")
            let pythonFixture = try runPythonReference(input: [input], rate: rate)

            print("Running Swift compressor...")
            let compressor = try await Compressor(modelURL: modelURL, vocabularyURL: vocabURL)
            let swiftResult = try await compressor.compress(context: [input], rate: rate)

            printComparison(python: pythonFixture, swift: swiftResult)

            if let savePath = save {
                try saveFixture(pythonFixture, to: URL(fileURLWithPath: savePath))
                print("Saved fixture to \(savePath)")
            }
        }
    }

    struct Generate: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            abstract: "Generate fixture JSON files from an input file"
        )

        @Option(help: "File with one input per line") var inputFile: String
        @Option(help: "Output directory for fixture JSON files") var outputDir: String
        @Option(help: "Compression rate (0.0-1.0)") var rate: Double = 0.5

        func run() async throws {
            let text = try String(contentsOfFile: inputFile, encoding: .utf8)
            let lines = text
                .components(separatedBy: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }

            let outputURL = URL(fileURLWithPath: outputDir)
            try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)

            for (i, line) in lines.enumerated() {
                print("[\(i + 1)/\(lines.count)] \(line.prefix(60))...")
                let fixture = try runPythonReference(input: [line], rate: rate)
                let filename = String(format: "fixture_%03d.json", i + 1)
                try saveFixture(fixture, to: outputURL.appendingPathComponent(filename))
                print("  → \(filename)")
            }
        }
    }

    struct Diff: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            abstract: "Compare Swift output against a saved fixture"
        )

        @Option(help: "Path to fixture JSON") var fixture: String
        @Option(help: "Path to .mlpackage (or LLMLINGUA_MODEL_PATH)") var modelPath: String?
        @Option(help: "Path to vocab.txt (or LLMLINGUA_VOCAB_PATH)") var vocabPath: String?

        func run() async throws {
            let modelURL = try resolveModelURL(modelPath)
            let vocabURL = try resolveVocabURL(vocabPath)

            let fixtureURL = URL(fileURLWithPath: fixture)
            let fixtureObj = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: fixtureURL))

            print("Running Swift compressor...")
            let compressor = try await Compressor(modelURL: modelURL, vocabularyURL: vocabURL)
            let result = try await compressor.compress(context: fixtureObj.input, rate: fixtureObj.rate)

            printDiff(fixture: fixtureObj, swift: result)
        }
    }
}

// MARK: - Python reference runner

private func runPythonReference(input: [String], rate: Double) throws -> Fixture {
    let inputJSON = try JSONSerialization.data(withJSONObject: input)
    guard let inputStr = String(data: inputJSON, encoding: .utf8) else {
        throw ValidationError("failed to serialize input as JSON")
    }

    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    // Run from scripts/ so uv finds pyproject.toml and activates the right venv.
    process.currentDirectoryURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        .appendingPathComponent("scripts")
    process.arguments = ["uv", "run", "python3", "reference_compress.py", "--context", inputStr, "--rate", String(rate)]

    let stdoutPipe = Pipe()
    let stderrPipe = Pipe()
    process.standardOutput = stdoutPipe
    process.standardError = stderrPipe

    try process.run()
    process.waitUntilExit()

    guard process.terminationStatus == 0 else {
        let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        let errStr = String(data: errData, encoding: .utf8) ?? "(no stderr)"
        throw ValidationError("Python reference script failed:\n\(errStr)")
    }

    let data = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
    return try JSONDecoder().decode(Fixture.self, from: data)
}

// MARK: - Output

private func printComparison(python: Fixture, swift: CompressionResult) {
    print("\n--- Python ---")
    print(python.compressed)
    print("\n--- Swift ---")
    print(swift.compressedPrompt)
    print("\n--- Metrics ---")
    print(String(format: "Python: %d → %d tokens (%.2fx)", python.originTokens, python.compressedTokens, python.ratio))
    print(String(format: "Swift:  %d → %d tokens (%.2fx)", swift.originTokens, swift.compressedTokens, swift.ratio))
    print(String(format: "Word overlap F1: %.3f", wordOverlapF1(swift.compressedPrompt, python.compressed)))
}

private func printDiff(fixture: Fixture, swift: CompressionResult) {
    let ratioDiff = abs(swift.ratio - fixture.ratio) / fixture.ratio
    let f1 = wordOverlapF1(swift.compressedPrompt, fixture.compressed)

    print("\n--- Fixture ---")
    print(fixture.compressed)
    print("\n--- Swift ---")
    print(swift.compressedPrompt)
    print("\n--- Metrics ---")
    print(String(format: "Ratio:   %.2fx vs %.2fx (delta %.1f%%) %@", swift.ratio, fixture.ratio, ratioDiff * 100, ratioDiff < 0.10 ? "PASS" : "FAIL"))
    print(String(format: "Word F1: %.3f %@", f1, f1 >= 0.85 ? "PASS" : "FAIL"))
    print(ratioDiff < 0.10 && f1 >= 0.85 ? "\nPASS" : "\nFAIL")
}

private func saveFixture(_ fixture: Fixture, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(fixture).write(to: url)
}

// MARK: - URL resolution

private func resolveModelURL(_ path: String?) throws -> URL {
    guard let p = path ?? ProcessInfo.processInfo.environment["LLMLINGUA_MODEL_PATH"] else {
        throw ValidationError("model path required: use --model-path or set LLMLINGUA_MODEL_PATH")
    }
    return URL(fileURLWithPath: p)
}

private func resolveVocabURL(_ path: String?) throws -> URL {
    guard let p = path ?? ProcessInfo.processInfo.environment["LLMLINGUA_VOCAB_PATH"] else {
        throw ValidationError("vocab path required: use --vocab-path or set LLMLINGUA_VOCAB_PATH")
    }
    return URL(fileURLWithPath: p)
}



