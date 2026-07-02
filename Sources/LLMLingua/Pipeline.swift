import Foundation

// MARK: - Word group

struct WordGroup {
    var tokens: [String]    // WordPiece tokens (with ## prefix preserved)
    var prob: Float         // mean keep-prob across subwords (running mean during construction)
    var kept: Bool = false  // set after threshold selection

    var pureWord: String {
        // Short-circuit the common single-token case to avoid an intermediate [String] allocation.
        tokens.count == 1
            ? Tokenizer.stripSubwordPrefix(tokens[0])
            : tokens.map(Tokenizer.stripSubwordPrefix).joined()
    }
}

// MARK: - Chunking

/// Splits tokens into chunks of at most maxLen, walking backward from maxLen
/// to find a sentence boundary token before splitting.
func chunkTokens(_ tokens: [String], maxLen: Int = 510, chunkEndTokens: Set<String>) -> [[String]] {
    var chunks: [[String]] = []
    var cur = 0
    while cur < tokens.count {
        var end = min(cur + maxLen, tokens.count)
        // Walk backward to find a chunk_end_token
        var searchEnd = end
        while searchEnd > cur && !chunkEndTokens.contains(tokens[searchEnd - 1]) {
            searchEnd -= 1
        }
        if searchEnd > cur {
            end = searchEnd
        }
        chunks.append(Array(tokens[cur..<end]))
        cur = end
    }
    return chunks
}

// MARK: - Softmax

/// Numerically stable binary softmax; returns keep-probability (class 1).
func keepProb(logit0: Float, logit1: Float) -> Float {
    let m = max(logit0, logit1)
    let e0 = exp(logit0 - m)
    let e1 = exp(logit1 - m)
    return e1 / (e0 + e1)
}

// MARK: - Percentile

/// NumPy-compatible linear-interpolation percentile on a pre-sorted array.
/// q is in [0, 100].
func percentile(_ sorted: [Float], q: Int) -> Float {
    guard !sorted.isEmpty else { return 0 }
    guard sorted.count > 1 else { return sorted[0] }
    let virtualIndex = Double(q) / 100.0 * Double(sorted.count - 1)
    let lo = Int(virtualIndex)
    let hi = min(lo + 1, sorted.count - 1)
    let frac = Float(virtualIndex - Double(lo))
    return sorted[lo] * (1 - frac) + sorted[hi] * frac
}

// MARK: - Word group construction

/// Groups WordPiece tokens into word-level groups, computes keep-probs from logits,
/// applies force overrides, and aggregates subword probs to a scalar per word.
///
/// encodedTokens must be the full 512-length padded sequence: [CLS] + content + [SEP] + [PAD]...
/// attentionMask[i] == 1 for real tokens, 0 for padding.
func buildWordGroups(
    encodedTokens: [String],
    logits: [[Float]],
    attentionMask: [Int32],
    tokenizer: Tokenizer,
    forceTokens: Set<String>,
    forceReserveDigit: Bool
) -> [WordGroup] {
    precondition(encodedTokens.count == attentionMask.count,
                 "encodedTokens (\(encodedTokens.count)) and attentionMask (\(attentionMask.count)) must have the same length")
    precondition(logits.count == 512,
                 "logits must have exactly 512 rows, got \(logits.count)")
    var groups: [WordGroup] = []

    // Skip [CLS] at position 0 and [SEP] at the last real-token position.
    // The real content spans positions 1..<(seqLen - 1) where seqLen is the
    // number of tokens before padding (i.e. last index with attentionMask == 1).
    var seqLen = encodedTokens.count
    // Find last real token position (seqLen - 1 is [SEP])
    while seqLen > 0 && attentionMask[seqLen - 1] == 0 {
        seqLen -= 1
    }
    // seqLen is now the count of real tokens (CLS + content + SEP)
    let contentEnd = seqLen - 1  // exclusive; position seqLen-1 is [SEP]

    for i in 1..<contentEnd {
        guard attentionMask[i] == 1 else { continue }
        let token = encodedTokens[i]
        let subProb = keepProb(logit0: logits[i][0], logit1: logits[i][1])

        if tokenizer.isBeginOfNewWord(token) || groups.isEmpty {
            groups.append(WordGroup(tokens: [token], prob: subProb))
        } else {
            // Update running mean before appending the token so tokens.count is still n (not n+1).
            let n = groups[groups.count - 1].tokens.count
            groups[groups.count - 1].prob += (subProb - groups[groups.count - 1].prob) / Float(n + 1)
            groups[groups.count - 1].tokens.append(token)
        }
    }

    // Force overrides: set prob to 1.0 directly (equivalent to mean([1.0, ...]) == 1.0).
    for i in groups.indices {
        let word = groups[i].pureWord
        if forceTokens.contains(word) || (forceReserveDigit && word.contains(where: \.isNumber)) {
            groups[i].prob = 1.0
        }
    }

    return groups
}

// MARK: - Reconstruction

func reconstructFromWords(_ words: [WordGroup], tokenizer: Tokenizer) -> String {
    let keptTokens = words.filter(\.kept).flatMap(\.tokens)
    return tokenizer.convertTokensToString(keptTokens)
}
