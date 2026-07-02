# Getting Started

Add LLMLingua-Swift to your project and compress your first prompt.

## Overview

LLMLingua-Swift is a Swift package. You add it as a dependency, download the
pre-converted CoreML model once, embed it in your app bundle, and then call
``Compressor/compress(context:rate:forceTokens:forceReserveDigit:dropConsecutive:chunkEndTokens:)``
from any async context.

The model is embedded at build time — no runtime network access required.

## Step 1 — Add the package

In Xcode, choose **File › Add Package Dependencies** and enter the repository URL.
Or add it to `Package.swift`:

```swift
.package(url: "https://github.com/nburns/llmlingua-swift", from: "0.1.0")
```

Then add `LLMLingua` to your target's dependencies.

## Step 2 — Download the model

Run the included SPM command plugin from your project directory:

```sh
swift package plugin --allow-writing-to-package-directory download-model
```

This downloads `llmlingua2.mlpackage` (~171 MB) and `vocab.txt` into a `Model/`
directory alongside your project. The plugin skips the download on subsequent
runs if the files are already present.

You can also use the shell script directly:

```sh
REPO_OWNER=nburns ./scripts/download_model.sh
```

See <doc:ModelSetup> for details on what the download contains and how to publish
a new model release.

## Step 3 — Embed in your Xcode target

Drag `Model/llmlingua2.mlpackage` into your Xcode project. In the **Add Files**
sheet, check **Copy items if needed** and select your app target.

That's the only file you need to add. The vocabulary (`vocab.txt`) is bundled with
the LLMLingua package and loaded automatically by ``Compressor/init(bundle:)``.

Xcode compiles the `.mlpackage` to `.mlmodelc` at build time — no network calls
happen at runtime.

> If you're integrating into a Swift package rather than an Xcode app project,
> see <doc:ModelSetup> for the command-line workflow.

## Step 4 — Compress a prompt

```swift
import LLMLingua

// Loads llmlingua2.mlmodelc and vocab.txt from Bundle.main automatically.
// Create once and reuse — model loading is expensive.
let compressor = try Compressor(bundle: .main)

// Call from any async context
let result = try await compressor.compress(
    context: ["Your long system prompt or retrieved context here..."],
    rate: 0.5   // keep ~50% of tokens
)

print(result.compressedPrompt)
print("Compressed \(result.originTokens) → \(result.compressedTokens) tokens")
print(String(format: "%.1fx compression", result.ratio))
```

``Compressor`` is an actor — it's safe to share across tasks and its inference
calls are serialized automatically. Do not call from the main actor without `await`.

## Choosing a rate

| Rate | Effect |
|---|---|
| `0.9` | Light — nearly all words kept |
| `0.5` | Moderate — roughly half the words kept |
| `0.3` | Aggressive — only the most salient words kept |

There's no single correct value. Experiment with your specific prompts and
downstream model. Meeting transcripts and retrieved documents compress well;
instructions and code should use higher rates.

## Multiple context segments

Pass multiple strings to compress them with a shared threshold:

```swift
let result = try await compressor.compress(
    context: [
        "Background document 1...",
        "Background document 2...",
        "Retrieved passage...",
    ],
    rate: 0.5
)

// result.compressedPromptList — one compressed string per input segment
// result.compressedPrompt    — all segments joined with "\n\n"
```

## Force-keeping words

Guarantee that certain words always survive compression:

```swift
let result = try await compressor.compress(
    context: ["..."],
    rate: 0.5,
    forceTokens: ["API", "deadline", "critical"],
    forceReserveDigit: true   // keep all numbers
)
```

## Error handling

``Compressor/init(bundle:)`` throws ``CompressorError/modelNotFound(_:)`` or
``CompressorError/vocabularyNotFound(_:)`` with a descriptive message if either
resource is missing from the bundle. These are the most common setup mistakes —
the message tells you exactly which file to add and where.

```swift
do {
    let compressor = try Compressor(bundle: .main)
    // ...
} catch let error as CompressorError {
    print(error)  // e.g. "llmlingua2.mlmodelc not found in bundle: MyApp.app.
                  //        Add the model file to your target's resources."
}
```
