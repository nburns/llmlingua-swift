import Foundation

/// Serialized format for compression fixture files produced by `scripts/reference_compress.py`.
///
/// Fixtures record a Python reference run so the Swift implementation can be validated against it.
/// Load a fixture with `JSONDecoder().decode(Fixture.self, from: ...)`.
public struct Fixture: Codable {
    public let input: [String]
    public let rate: Double
    public let pythonVersion: String?
    public let tiktokenApproximation: Bool?
    public let compressed: String
    public let compressedList: [String]
    public let originTokens: Int
    public let compressedTokens: Int
    public let ratio: Double
    public let wordProbs: [[WordProb]]

    enum CodingKeys: String, CodingKey {
        case input, rate
        case pythonVersion = "python_version"
        case tiktokenApproximation = "tiktoken_approximation"
        case compressed
        case compressedList = "compressed_list"
        case originTokens = "origin_tokens"
        case compressedTokens = "compressed_tokens"
        case ratio
        case wordProbs = "word_probs"
    }
}
