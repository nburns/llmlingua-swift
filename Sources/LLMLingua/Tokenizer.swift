import Foundation

/// A BERT WordPiece tokenizer backed by a bundled vocabulary file.
///
/// `Tokenizer` implements the same tokenization algorithm as the
/// `bert-base-multilingual-cased` HuggingFace tokenizer:
/// pre-tokenization splits on whitespace and punctuation (matching
/// `BasicTokenizer`), followed by greedy longest-match WordPiece.
///
/// The model is cased — do not lowercase input before tokenizing.
///
/// ## Topics
///
/// ### Tokenizing text
/// - ``tokenize(_:)``
/// - ``encode(_:)``
/// - ``decode(_:)``
///
/// ### Token conversions
/// - ``convertTokensToIDs(_:)``
/// - ``convertIDsToTokens(_:)``
/// - ``convertTokensToString(_:)``
///
/// ### WordPiece helpers
/// - ``isBeginOfNewWord(_:)``
/// - ``pureToken(_:)``
///
/// ### Special token IDs
/// - ``padID``
/// - ``unkID``
/// - ``clsID``
/// - ``sepID``
/// - ``maskID``
public struct Tokenizer {

    /// Token ID for `[PAD]` (padding).
    public static let padID: Int = 0
    /// Token ID for `[UNK]` (unknown word).
    public static let unkID: Int = 100
    /// Token ID for `[CLS]` (sequence start).
    public static let clsID: Int = 101
    /// Token ID for `[SEP]` (sequence end / segment separator).
    public static let sepID: Int = 102
    /// Token ID for `[MASK]`.
    public static let maskID: Int = 103

    private static let unkToken = "[UNK]"
    private static let maxInputCharsPerWord = 100

    private let vocab: [String: Int]
    private let reverseVocab: [Int: String]

    /// Loads a vocabulary file and builds the token ↔ ID mappings.
    ///
    /// - Parameter vocabularyURL: URL to a `vocab.txt` file — one token per line,
    ///   line index equals token ID.
    /// - Throws: If the file cannot be read.
    public init(vocabularyURL: URL) throws {
        let content = try String(contentsOf: vocabularyURL, encoding: .utf8)
        var vocab: [String: Int] = [:]
        var reverseVocab: [Int: String] = [:]
        for (index, line) in content.components(separatedBy: "\n").enumerated() {
            let token = line.trimmingCharacters(in: CharacterSet(charactersIn: "\r"))
            guard !token.isEmpty else { continue }
            vocab[token] = index
            reverseVocab[index] = token
        }
        self.vocab = vocab
        self.reverseVocab = reverseVocab
    }

    // MARK: - Public API

    /// Tokenizes text into WordPiece tokens.
    ///
    /// Subword continuations are prefixed with `##`
    /// (e.g. `"running"` → `["run", "##ning"]`).
    ///
    /// - Parameter text: Input text. Must not be lowercased for the cased model.
    /// - Returns: WordPiece tokens, not including special tokens.
    public func tokenize(_ text: String) -> [String] {
        pretokenize(text).flatMap { wordpiece($0) }
    }

    /// Tokenizes text and returns token IDs.
    ///
    /// Unknown subwords map to ``unkID``. Does not prepend `[CLS]` or append `[SEP]`.
    public func encode(_ text: String) -> [Int] {
        convertTokensToIDs(tokenize(text))
    }

    /// Converts token IDs back to a human-readable string.
    public func decode(_ ids: [Int]) -> String {
        convertTokensToString(convertIDsToTokens(ids))
    }

    /// Joins a token sequence into a string, collapsing `##` continuations.
    ///
    /// Tokens are joined with spaces, then `" ##"` is removed so continuations
    /// re-attach to their stem. Example:
    /// ```swift
    /// convertTokensToString(["run", "##ning", "fast"]) // → "running fast"
    /// ```
    public func convertTokensToString(_ tokens: [String]) -> String {
        tokens.joined(separator: " ")
            .replacingOccurrences(of: " ##", with: "")
            .trimmingCharacters(in: .whitespaces)
    }

    /// Maps token strings to their vocabulary IDs.
    ///
    /// Tokens absent from the vocabulary map to ``unkID``.
    public func convertTokensToIDs(_ tokens: [String]) -> [Int] {
        tokens.map { vocab[$0] ?? Self.unkID }
    }

    /// Maps vocabulary IDs to token strings.
    ///
    /// IDs absent from the vocabulary map to `"[UNK]"`.
    public func convertIDsToTokens(_ ids: [Int]) -> [String] {
        ids.map { reverseVocab[$0] ?? Self.unkToken }
    }

    /// Returns `true` if `token` starts a new word (does not begin with `##`).
    public func isBeginOfNewWord(_ token: String) -> Bool {
        !token.hasPrefix("##")
    }

    /// Strips the leading `##` from a WordPiece continuation token.
    ///
    /// Returns the token unchanged if it does not start with `##`.
    public func pureToken(_ token: String) -> String {
        Tokenizer.stripSubwordPrefix(token)
    }

    /// Strips the `##` continuation prefix from a single WordPiece token.
    ///
    /// Module-internal so `WordGroup.pureWord` can reuse the same logic without
    /// holding a `Tokenizer` reference.
    static func stripSubwordPrefix(_ token: String) -> String {
        token.hasPrefix("##") ? String(token.dropFirst(2)) : token
    }

    // MARK: - Pre-tokenization (BERT BasicTokenizer)

    private func pretokenize(_ text: String) -> [String] {
        // Surround Chinese characters and punctuation with spaces so they become
        // independent tokens after the whitespace split, matching BasicTokenizer behavior.
        var spaced = ""
        spaced.reserveCapacity(text.unicodeScalars.count * 2)
        for scalar in text.unicodeScalars {
            if isChineseChar(scalar) || isPunctuation(scalar) {
                spaced.append(" ")
                spaced.unicodeScalars.append(scalar)
                spaced.append(" ")
            } else {
                spaced.unicodeScalars.append(scalar)
            }
        }
        return spaced.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
    }

    // MARK: - WordPiece

    private func wordpiece(_ word: String) -> [String] {
        let scalars = Array(word.unicodeScalars)
        guard scalars.count <= Self.maxInputCharsPerWord else {
            return [Self.unkToken]
        }
        var subTokens: [String] = []
        var start = 0
        while start < scalars.count {
            var end = scalars.count
            var found: String? = nil
            while start < end {
                var candidate = String(String.UnicodeScalarView(scalars[start..<end]))
                if start > 0 { candidate = "##" + candidate }
                if vocab[candidate] != nil {
                    found = candidate
                    break
                }
                end -= 1
            }
            guard let token = found else {
                return [Self.unkToken]
            }
            subTokens.append(token)
            start = end
        }
        return subTokens
    }

    // MARK: - Character classification

    private func isChineseChar(_ scalar: Unicode.Scalar) -> Bool {
        let cp = scalar.value
        return (cp >= 0x4E00 && cp <= 0x9FFF)   ||
               (cp >= 0x3400 && cp <= 0x4DBF)   ||
               (cp >= 0x20000 && cp <= 0x2A6DF) ||
               (cp >= 0x2A700 && cp <= 0x2B73F) ||
               (cp >= 0x2B740 && cp <= 0x2B81F) ||
               (cp >= 0x2B820 && cp <= 0x2CEAF) ||
               (cp >= 0xF900  && cp <= 0xFAFF)  ||
               (cp >= 0x2F800 && cp <= 0x2FA1F)
    }

    // Matches BERT BasicTokenizer: ASCII non-letter non-digit chars + Unicode P* categories.
    private func isPunctuation(_ scalar: Unicode.Scalar) -> Bool {
        let cp = scalar.value
        if (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) ||
           (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126) {
            return true
        }
        switch scalar.properties.generalCategory {
        case .connectorPunctuation, .dashPunctuation, .openPunctuation,
             .closePunctuation, .initialPunctuation, .finalPunctuation,
             .otherPunctuation:
            return true
        default:
            return false
        }
    }
}
