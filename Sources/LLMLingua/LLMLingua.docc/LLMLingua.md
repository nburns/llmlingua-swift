# ``LLMLingua``

On-device LLM prompt compression for macOS and iOS.

## Overview

LLMLingua-Swift compresses prompts before sending them to a local or context-limited
LLM. It uses a CoreML-converted BERT classifier to score each word and remove
low-salience tokens while preserving meaning.

```swift
let compressor = try Compressor(
    modelURL: modelURL,
    vocabularyURL: vocabURL
)

let result = try await compressor.compress(
    context: ["Your long prompt here..."],
    rate: 0.5   // keep ~50% of tokens
)

print(result.compressedPrompt)  // key content, ~2× shorter
```

The output is not grammatical prose — it's a compressed token sequence that an LLM
can still interpret. It's designed to be consumed by a model, not read by a human.

## Topics

### Getting started
- <doc:GettingStarted>
- <doc:ModelSetup>

### Understanding compression
- <doc:HowItWorks>

### API reference
- ``Compressor``
- ``CompressionResult``
- ``WordProb``
- ``Tokenizer``
- ``ModelRunner``
