import XCTest
@testable import LLMLingua

private func vocabURL() -> URL {
    URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // CompressorTests/
        .deletingLastPathComponent()  // Tests/
        .deletingLastPathComponent()  // project root
        .appendingPathComponent("Sources/LLMLingua/Resources/vocab.txt")
}

// MARK: - Tokenizer

final class TokenizerTests: XCTestCase {
    private var tokenizer: Tokenizer!

    override func setUpWithError() throws {
        tokenizer = try Tokenizer(vocabularyURL: vocabURL())
    }

    func testSpecialTokenIDs() {
        XCTAssertEqual(tokenizer.convertTokensToIDs(["[PAD]"]),  [Tokenizer.padID])
        XCTAssertEqual(tokenizer.convertTokensToIDs(["[UNK]"]),  [Tokenizer.unkID])
        XCTAssertEqual(tokenizer.convertTokensToIDs(["[CLS]"]),  [Tokenizer.clsID])
        XCTAssertEqual(tokenizer.convertTokensToIDs(["[SEP]"]),  [Tokenizer.sepID])
        XCTAssertEqual(tokenizer.convertTokensToIDs(["[MASK]"]), [Tokenizer.maskID])
    }

    func testUnknownTokenFallback() {
        XCTAssertEqual(tokenizer.convertTokensToIDs(["[NOTAVOCABTOKEN99999]"]), [Tokenizer.unkID])
        XCTAssertEqual(tokenizer.convertIDsToTokens([Tokenizer.unkID]), ["[UNK]"])
    }

    func testIsBeginOfNewWord() {
        XCTAssertTrue(tokenizer.isBeginOfNewWord("Hello"))
        XCTAssertTrue(tokenizer.isBeginOfNewWord("the"))
        XCTAssertTrue(tokenizer.isBeginOfNewWord("[CLS]"))
        XCTAssertFalse(tokenizer.isBeginOfNewWord("##ing"))
        XCTAssertFalse(tokenizer.isBeginOfNewWord("##s"))
    }

    func testPureToken() {
        XCTAssertEqual(tokenizer.pureToken("##ing"), "ing")
        XCTAssertEqual(tokenizer.pureToken("##s"), "s")
        XCTAssertEqual(tokenizer.pureToken("Hello"), "Hello")
        XCTAssertEqual(tokenizer.pureToken("##"), "")
    }

    func testConvertTokensToString() {
        XCTAssertEqual(tokenizer.convertTokensToString(["run", "##ning"]), "running")
        XCTAssertEqual(tokenizer.convertTokensToString(["Hello", ",", "world"]), "Hello , world")
        XCTAssertEqual(tokenizer.convertTokensToString([]), "")
    }

    func testDecodeSpecialTokens() {
        XCTAssertEqual(tokenizer.decode([Tokenizer.clsID]), "[CLS]")
        XCTAssertEqual(tokenizer.decode([Tokenizer.sepID]), "[SEP]")
        XCTAssertEqual(tokenizer.decode([]), "")
    }

    func testTokenizeEmpty() {
        XCTAssertEqual(tokenizer.tokenize(""), [])
        XCTAssertEqual(tokenizer.encode(""), [])
    }

    func testTokenizePunctuationSplit() {
        let tokens = tokenizer.tokenize("Hello, world!")
        XCTAssertTrue(tokens.contains(","), "comma should be its own token")
        XCTAssertTrue(tokens.contains("!"), "exclamation should be its own token")
    }

    func testTokenizeProducesValidIDs() {
        let text = "The meeting was scheduled for Tuesday afternoon."
        let ids = tokenizer.encode(text)
        XCTAssertFalse(ids.isEmpty)
        for id in ids {
            XCTAssertGreaterThanOrEqual(id, 0)
            XCTAssertLessThan(id, 200_000)
        }
    }

    func testNoCaseFolding() {
        // BERT-multilingual-cased must not lowercase
        let upper = tokenizer.encode("Hello")
        let lower = tokenizer.encode("hello")
        XCTAssertNotEqual(upper, lower, "cased tokenizer must distinguish Hello vs hello")
    }

    func testTokenizeLongWordReturnsUnknown() {
        // Words longer than maxInputCharsPerWord (100) collapse to [UNK]
        let longWord = String(repeating: "a", count: 101)
        XCTAssertEqual(tokenizer.tokenize(longWord), ["[UNK]"])
    }

    func testTokenizeChineseCharactersAsSeparateTokens() {
        // Each CJK character is surrounded by spaces in pretokenize, so each
        // becomes an independent token (no ## continuations between characters).
        let tokens = tokenizer.tokenize("你好")
        XCTAssertEqual(tokens.count, 2, "each Chinese character should be its own token")
        XCTAssertFalse(tokens[1].hasPrefix("##"), "second Chinese character must not be a continuation")
    }

    func testTokenizeProducesSubwordContinuations() {
        // A word long enough to split into multiple WordPiece subwords
        let tokens = tokenizer.tokenize("tokenization")
        XCTAssertGreaterThan(tokens.count, 1, "long word should split into subwords")
        XCTAssertFalse(tokens[0].hasPrefix("##"), "first subword must not have ## prefix")
        for token in tokens.dropFirst() {
            XCTAssertTrue(token.hasPrefix("##"), "continuation subwords must have ## prefix")
        }
    }

    func testConvertIDsToTokensUnknownID() {
        XCTAssertEqual(tokenizer.convertIDsToTokens([999_999]), ["[UNK]"])
    }

    func testTokenizeRoundTrip() {
        // Tokenizing the reconstructed string should produce the same token sequence.
        let text = "The quick brown fox jumps over the lazy dog."
        let tokens = tokenizer.tokenize(text)
        let reconstructed = tokenizer.convertTokensToString(tokens)
        XCTAssertEqual(tokenizer.tokenize(reconstructed), tokens)
    }
}

// MARK: - Pipeline

final class PipelineTests: XCTestCase {
    private var tokenizer: Tokenizer!

    override func setUpWithError() throws {
        tokenizer = try Tokenizer(vocabularyURL: vocabURL())
    }

    // MARK: chunkTokens

    func testChunkTokensEmpty() {
        XCTAssertTrue(chunkTokens([], maxLen: 510, chunkEndTokens: [".", "\n"]).isEmpty)
    }

    func testChunkTokensShortInput() {
        let tokens = ["Hello", ",", "world", "."]
        let result = chunkTokens(tokens, maxLen: 510, chunkEndTokens: [".", "\n"])
        XCTAssertEqual(result.count, 1)
        XCTAssertEqual(result[0], tokens)
    }

    func testChunkTokensExactMaxLen() {
        let tokens = [String](repeating: "word", count: 510)
        let result = chunkTokens(tokens, maxLen: 510, chunkEndTokens: [".", "\n"])
        XCTAssertEqual(result.count, 1)
        XCTAssertEqual(result[0].count, 510)
    }

    func testChunkTokensSplitsAtSentenceBoundary() {
        // 6 tokens; with maxLen=5 the window covers [a,b,.,c,d]; walking backward
        // finds "." at index 2, so the first chunk ends after "." and the rest spills.
        let tokens = ["a", "b", ".", "c", "d", "e"]
        let result = chunkTokens(tokens, maxLen: 5, chunkEndTokens: ["."])
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result[0], ["a", "b", "."])
        XCTAssertEqual(result[1], ["c", "d", "e"])
    }

    func testChunkTokensNoBoundaryFallsBackToMaxLen() {
        let tokens = ["a", "b", "c", "d", "e", "f"]
        let result = chunkTokens(tokens, maxLen: 4, chunkEndTokens: ["."])
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result[0], ["a", "b", "c", "d"])
        XCTAssertEqual(result[1], ["e", "f"])
    }

    func testChunkTokensLongInputMultipleChunks() {
        let tokens = [String](repeating: "word", count: 1020)
        let result = chunkTokens(tokens, maxLen: 510, chunkEndTokens: [".", "\n"])
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result[0].count + result[1].count, 1020)
    }

    // MARK: keepProb

    func testKeepProbEqualLogits() {
        XCTAssertEqual(keepProb(logit0: 0, logit1: 0), 0.5, accuracy: 1e-6)
        // numerical stability: large equal logits must not NaN
        XCTAssertEqual(keepProb(logit0: 1000, logit1: 1000), 0.5, accuracy: 1e-6)
    }

    func testKeepProbStrongKeep() {
        XCTAssertGreaterThan(keepProb(logit0: 0, logit1: 10), 0.999)
    }

    func testKeepProbStrongDrop() {
        XCTAssertLessThan(keepProb(logit0: 10, logit1: 0), 0.001)
    }

    // MARK: percentile

    func testPercentileEmpty() {
        XCTAssertEqual(percentile([], q: 50), 0)
    }

    func testPercentileSingleElement() {
        XCTAssertEqual(percentile([3.14], q: 0),   3.14, accuracy: 1e-5)
        XCTAssertEqual(percentile([3.14], q: 50),  3.14, accuracy: 1e-5)
        XCTAssertEqual(percentile([3.14], q: 100), 3.14, accuracy: 1e-5)
    }

    func testPercentileExtremes() {
        let arr: [Float] = [1, 2, 3, 4, 5]
        XCTAssertEqual(percentile(arr, q: 0),   1.0, accuracy: 1e-6)
        XCTAssertEqual(percentile(arr, q: 100), 5.0, accuracy: 1e-6)
    }

    func testPercentileMedian() {
        // virtualIndex = 0.5 * 4 = 2.0 → lo=2, frac=0 → sorted[2] = 3
        let arr: [Float] = [1, 2, 3, 4, 5]
        XCTAssertEqual(percentile(arr, q: 50), 3.0, accuracy: 1e-6)
    }

    func testPercentileLinearInterpolation() {
        // virtualIndex = 0.5 * 1 = 0.5 → lo=0, hi=1, frac=0.5 → (1+3)/2 = 2
        let arr: [Float] = [1.0, 3.0]
        XCTAssertEqual(percentile(arr, q: 50), 2.0, accuracy: 1e-6)
    }

    // MARK: buildWordGroups helpers

    private func paddedSeq(_ content: [String]) -> (tokens: [String], mask: [Int32]) {
        let seq = ["[CLS]"] + content + ["[SEP]"]
        let pad = 512 - seq.count
        return (
            seq + [String](repeating: "[PAD]", count: pad),
            [Int32](repeating: 1, count: seq.count) + [Int32](repeating: 0, count: pad)
        )
    }

    private func uniformLogits(_ logit0: Float, _ logit1: Float) -> [[Float]] {
        [[Float]](repeating: [logit0, logit1], count: 512)
    }

    // MARK: buildWordGroups

    func testBuildWordGroupsSingleWord() {
        let (tokens, mask) = paddedSeq(["hello"])
        let groups = buildWordGroups(
            encodedTokens: tokens, logits: uniformLogits(0, 10),
            attentionMask: mask, tokenizer: tokenizer,
            forceTokens: [], forceReserveDigit: false
        )
        XCTAssertEqual(groups.count, 1)
        XCTAssertEqual(groups[0].pureWord, "hello")
        XCTAssertGreaterThan(groups[0].prob, 0.99)
    }

    func testBuildWordGroupsTwoWords() {
        let (tokens, mask) = paddedSeq(["hello", "world"])
        let groups = buildWordGroups(
            encodedTokens: tokens, logits: uniformLogits(0, 10),
            attentionMask: mask, tokenizer: tokenizer,
            forceTokens: [], forceReserveDigit: false
        )
        XCTAssertEqual(groups.count, 2)
        XCTAssertEqual(groups[0].pureWord, "hello")
        XCTAssertEqual(groups[1].pureWord, "world")
    }

    func testBuildWordGroupsMultiSubwordRunningMean() {
        // "run" and "##ning" form one word with two subwords; give them opposite
        // logits so the mean prob must be ~0.5.
        let (tokens, mask) = paddedSeq(["run", "##ning"])
        var logits = uniformLogits(5, -5)   // default: prob ≈ 0
        logits[1] = [-5, 5]                 // "run" at position 1: prob ≈ 1.0
        // logits[2] stays [5, -5]: "##ning" at position 2: prob ≈ 0.0
        let groups = buildWordGroups(
            encodedTokens: tokens, logits: logits,
            attentionMask: mask, tokenizer: tokenizer,
            forceTokens: [], forceReserveDigit: false
        )
        XCTAssertEqual(groups.count, 1)
        XCTAssertEqual(groups[0].pureWord, "running")
        XCTAssertEqual(groups[0].prob, 0.5, accuracy: 0.02)
    }

    func testBuildWordGroupsForceToken() {
        // Both words get "drop" logits, but "world" is in forceTokens → prob must be 1.0.
        let (tokens, mask) = paddedSeq(["hello", "world"])
        let groups = buildWordGroups(
            encodedTokens: tokens, logits: uniformLogits(10, -10),
            attentionMask: mask, tokenizer: tokenizer,
            forceTokens: ["world"], forceReserveDigit: false
        )
        XCTAssertEqual(groups.count, 2)
        XCTAssertLessThan(groups[0].prob, 0.01)
        XCTAssertEqual(groups[1].prob, 1.0)
    }

    func testBuildWordGroupsForceReserveDigit() {
        // "2024" contains a digit; with forceReserveDigit it must become prob == 1.0.
        let (tokens, mask) = paddedSeq(["year", "2024"])
        let groups = buildWordGroups(
            encodedTokens: tokens, logits: uniformLogits(10, -10),
            attentionMask: mask, tokenizer: tokenizer,
            forceTokens: [], forceReserveDigit: true
        )
        XCTAssertEqual(groups.count, 2)
        XCTAssertLessThan(groups[0].prob, 0.01)
        XCTAssertEqual(groups[1].prob, 1.0)
    }

    // MARK: reconstructFromWords

    func testReconstructFromWordsKeepsOnlyKeptWords() {
        var w1 = WordGroup(tokens: ["hello"], prob: 0.9); w1.kept = true
        var w2 = WordGroup(tokens: ["world"], prob: 0.1); w2.kept = false
        var w3 = WordGroup(tokens: ["foo"],   prob: 0.8); w3.kept = true
        XCTAssertEqual(reconstructFromWords([w1, w2, w3], tokenizer: tokenizer), "hello foo")
    }

    func testReconstructFromWordsHandlesSubwords() {
        var w = WordGroup(tokens: ["run", "##ning"], prob: 0.9); w.kept = true
        XCTAssertEqual(reconstructFromWords([w], tokenizer: tokenizer), "running")
    }

    func testReconstructFromWordsAllDropped() {
        var w = WordGroup(tokens: ["hello"], prob: 0.1); w.kept = false
        XCTAssertEqual(reconstructFromWords([w], tokenizer: tokenizer), "")
    }

    func testReconstructFromWordsEmpty() {
        XCTAssertEqual(reconstructFromWords([], tokenizer: tokenizer), "")
    }
}

// MARK: - Metrics

final class MetricsTests: XCTestCase {

    func testWordOverlapF1Identical() {
        XCTAssertEqual(wordOverlapF1("hello world", "hello world"), 1.0, accuracy: 1e-10)
    }

    func testWordOverlapF1Disjoint() {
        XCTAssertEqual(wordOverlapF1("hello", "world"), 0.0, accuracy: 1e-10)
    }

    func testWordOverlapF1Partial() {
        // predicted {"a","b"}, reference {"b","c"}: precision=1/2, recall=1/2, F1=1/2
        XCTAssertEqual(wordOverlapF1("a b", "b c"), 0.5, accuracy: 1e-10)
    }

    func testWordOverlapF1EmptyPredicted() {
        XCTAssertEqual(wordOverlapF1("", "hello world"), 0.0, accuracy: 1e-10)
    }

    func testWordOverlapF1EmptyReference() {
        XCTAssertEqual(wordOverlapF1("hello world", ""), 0.0, accuracy: 1e-10)
    }

    func testWordOverlapF1CaseInsensitive() {
        XCTAssertEqual(wordOverlapF1("Hello World", "hello world"), 1.0, accuracy: 1e-10)
    }

    func testWordOverlapF1SetBased() {
        // Duplicate tokens collapse: {"hello"} vs {"hello"} → F1 = 1.0
        XCTAssertEqual(wordOverlapF1("hello hello", "hello"), 1.0, accuracy: 1e-10)
    }
}

// MARK: - Compressor (requires LLMLINGUA_MODEL_PATH)

final class CompressorTests: XCTestCase {
    private var compressor: Compressor!

    override func setUp() async throws {
        guard let modelPath = ProcessInfo.processInfo.environment["LLMLINGUA_MODEL_PATH"] else {
            throw XCTSkip("LLMLINGUA_MODEL_PATH not set")
        }
        guard let vocabPath = ProcessInfo.processInfo.environment["LLMLINGUA_VOCAB_PATH"] else {
            throw XCTSkip("LLMLINGUA_VOCAB_PATH not set")
        }
        compressor = try await Compressor(
            modelURL: URL(fileURLWithPath: modelPath),
            vocabularyURL: URL(fileURLWithPath: vocabPath)
        )
    }

    func testFixtures() async throws {
        let fixturesDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")

        guard FileManager.default.fileExists(atPath: fixturesDir.path) else {
            throw XCTSkip("Fixtures directory not found at \(fixturesDir.path)")
        }

        let urls = try FileManager.default.contentsOfDirectory(
            at: fixturesDir,
            includingPropertiesForKeys: nil
        )
        .filter { $0.pathExtension == "json" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }

        guard !urls.isEmpty else {
            throw XCTSkip("no fixture JSON files found in \(fixturesDir.path)")
        }

        for url in urls {
            let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
            let name = url.deletingPathExtension().lastPathComponent
            let result = try await compressor.compress(context: fixture.input, rate: fixture.rate)

            let ratioDiff = abs(result.ratio - fixture.ratio) / fixture.ratio
            // 15% tolerance: Swift counts BERT tokens; the fixture counts tiktoken
            // (GPT-3.5-turbo) tokens. The same kept words produce different ratios
            // across tokenizers, especially on text with numbers or abbreviations.
            XCTAssertLessThan(
                ratioDiff, 0.15,
                "\(name): ratio \(String(format: "%.3f", result.ratio)) vs fixture \(String(format: "%.3f", fixture.ratio))"
            )

            let f1 = wordOverlapF1(result.compressedPrompt, fixture.compressed)
            XCTAssertGreaterThanOrEqual(
                f1, 0.85,
                "\(name): word overlap F1 \(String(format: "%.3f", f1))"
            )
        }
    }

    func testEmptyContextThrows() async throws {
        do {
            _ = try await compressor.compress(context: [], rate: 0.5)
            XCTFail("Expected emptyContext error")
        } catch CompressorError.emptyContext { }
    }

    func testInvalidRateTooHighThrows() async throws {
        do {
            _ = try await compressor.compress(context: ["test"], rate: 1.1)
            XCTFail("Expected invalidRate error")
        } catch CompressorError.invalidRate { }
    }

    func testInvalidRateNegativeThrows() async throws {
        do {
            _ = try await compressor.compress(context: ["test"], rate: -0.1)
            XCTFail("Expected invalidRate error")
        } catch CompressorError.invalidRate { }
    }
}
