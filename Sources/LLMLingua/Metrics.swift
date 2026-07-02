import Foundation

/// Word-level F1 score between two strings.
///
/// Both strings are lowercased and split on whitespace before comparison.
/// Used to measure overlap between Swift and Python compression outputs.
public func wordOverlapF1(_ predicted: String, _ reference: String) -> Double {
    func words(_ s: String) -> Set<String> {
        Set(s.lowercased().components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty })
    }
    let p = words(predicted)
    let r = words(reference)
    let intersection = p.intersection(r)
    guard !p.isEmpty, !r.isEmpty else { return 0 }
    let precision = Double(intersection.count) / Double(p.count)
    let recall = Double(intersection.count) / Double(r.count)
    guard precision + recall > 0 else { return 0 }
    return 2 * precision * recall / (precision + recall)
}
