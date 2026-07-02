@preconcurrency import CoreML
import Foundation

/// Errors thrown by ``ModelRunner``.
public enum ModelRunnerError: Error {
    /// The model output did not contain the expected key.
    case missingOutput(String)
}

/// Loads a CoreML token classification model and runs inference on 512-token sequences.
///
/// `ModelRunner` is an actor that owns a single `MLModel` instance. All prediction
/// calls are serialized automatically. Load once and reuse across requests.
///
/// ## Model format
///
/// Pass a `.mlpackage` URL; `ModelRunner` compiles it to `.mlmodelc` on first init
/// and caches the compiled bundle alongside the source file. Subsequent inits reuse
/// the cache. Delete the `.mlmodelc` if you update the `.mlpackage`.
///
/// The expected CoreML model signature:
/// - Input `input_ids`: `[1, 512]` Int32
/// - Input `attention_mask`: `[1, 512]` Int32
/// - Output `logits`: `[1, 512, 2]` Float32
public actor ModelRunner {
    private let model: MLModel

    /// Loads the model from `modelURL`, compiling it if necessary.
    ///
    /// - Parameters:
    ///   - modelURL: URL to a `.mlpackage` or pre-compiled `.mlmodelc`.
    ///   - computeUnits: Compute units to use for inference. Defaults to
    ///     `.cpuAndNeuralEngine`, which is recommended for on-device use on Apple
    ///     Silicon. Avoid `.all` on iOS — it can fall back to GPU unpredictably.
    /// - Throws: If the model cannot be compiled or loaded.
    public init(modelURL: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) async throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits

        // .mlpackage files must be compiled to .mlmodelc before loading.
        // Cache the compiled bundle alongside the source so re-init is fast.
        // Both compileModel and MLModel(contentsOf:) are blocking — run them
        // on a background queue so the caller's thread isn't stalled.
        let compiledURL: URL
        if modelURL.pathExtension == "mlpackage" {
            let cachedURL = modelURL.deletingPathExtension().appendingPathExtension("mlmodelc")
            if !FileManager.default.fileExists(atPath: cachedURL.path) {
                let tempURL: URL = try await withCheckedThrowingContinuation { continuation in
                    DispatchQueue.global(qos: .userInitiated).async {
                        do { continuation.resume(returning: try MLModel.compileModel(at: modelURL)) }
                        catch { continuation.resume(throwing: error) }
                    }
                }
                do {
                    try FileManager.default.copyItem(at: tempURL, to: cachedURL)
                } catch let err as CocoaError where err.code == .fileWriteFileExists {
                    // A concurrent init already wrote the cache; use it.
                }
            }
            compiledURL = cachedURL
        } else {
            compiledURL = modelURL
        }

        model = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do { continuation.resume(returning: try MLModel(contentsOf: compiledURL, configuration: config)) }
                catch { continuation.resume(throwing: error) }
            }
        }
    }

    /// Runs the model on a single padded 512-token sequence.
    ///
    /// - Parameters:
    ///   - inputIDs: 512 token IDs (`[CLS]` at index 0, `[SEP]` at the last real
    ///     position, `[PAD]` filling the remainder).
    ///   - attentionMask: 512 values — `1` for real tokens, `0` for padding.
    /// - Returns: Logits of shape `[512][2]` — one `[drop, keep]` pair per position.
    /// - Throws: ``ModelRunnerError/missingOutput(_:)`` if the `logits` key is absent,
    ///   or any CoreML error if inference fails.
    public func predict(inputIDs: [Int32], attentionMask: [Int32]) async throws -> [[Float]] {
        let inputIDsArray = try Self.makeInt32Array(inputIDs)
        let attentionMaskArray = try Self.makeInt32Array(attentionMask)

        let features = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": inputIDsArray,
            "attention_mask": attentionMaskArray,
        ])

        // Run blocking CoreML inference off the actor so other callers can
        // enter while this prediction executes.
        let capturedModel = self.model
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let output = try capturedModel.prediction(from: features)
                    guard let logits = output.featureValue(for: "logits")?.multiArrayValue else {
                        continuation.resume(throwing: ModelRunnerError.missingOutput("logits"))
                        return
                    }
                    continuation.resume(returning: Self.extractLogits(logits))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Helpers

    private static func makeInt32Array(_ values: [Int32]) throws -> MLMultiArray {
        precondition(values.count == 512, "makeInt32Array requires exactly 512 values, got \(values.count)")
        let array = try MLMultiArray(shape: [1, 512], dataType: .int32)
        array.dataPointer.bindMemory(to: Int32.self, capacity: 512)
            .update(from: values, count: 512)
        return array
    }

    private static func extractLogits(_ array: MLMultiArray) -> [[Float]] {
        // shape [1, 512, 2]; use strides from the array in case layout is non-contiguous
        precondition(array.dataType == .float32)
        let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
        let s1 = array.strides[1].intValue   // stride across sequence positions
        let s2 = array.strides[2].intValue   // stride across class logits
        return (0..<512).map { i in [ptr[i * s1], ptr[i * s1 + s2]] }
    }
}
