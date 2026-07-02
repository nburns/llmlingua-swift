# Model Setup

Convert the HuggingFace model to CoreML and prepare it for on-device use.

## Overview

LLMLingua-Swift uses `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`,
a BERT-based token classifier (~179M parameters). The conversion script downloads it
from HuggingFace, traces it to TorchScript, converts to CoreML, applies weight
quantization, and verifies the output numerically.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) — manages the Python environment and deps

## Running the conversion

```sh
cd scripts
uv run python3 convert_model.py --quantization int8
```

The script produces two files in `Model/`:

| File | Description |
|---|---|
| `llmlingua2.mlpackage` | CoreML model package (~171 MB INT8) |
| `model_info.json` | Provenance record (model name, quantization, date, sample I/O) |

### Quantization options

| Flag | Size | Notes |
|---|---|---|
| `--quantization int8` | ~171 MB | Default. Verified: max logit diff 0.30 vs float32. |
| `--quantization int4` | ~90 MB | Requires numpy ≥ 2.0. Verify fixture F1 before using. |

INT8 is recommended. INT4 halves the model size but introduces more approximation
error — run the fixture tests before committing to it.

## Runtime compilation

`.mlpackage` files must be compiled to `.mlmodelc` before `MLModel` can load them.
``ModelRunner`` handles this automatically:

1. On first init, it calls `MLModel.compileModel(at:)` and copies the result to
   `llmlingua2.mlmodelc` alongside the source.
2. On subsequent inits, it loads the cached `.mlmodelc` directly.

The first init may take a few seconds. After that, loading is fast.

> If you update the `.mlpackage`, delete the `.mlmodelc` to force recompilation.

## Bundling in an app

Never download the model at app launch — embed it in the app bundle at build time.

### Step 1 — Get the model

**Option A: Download from GitHub Releases (recommended)**

```sh
REPO_OWNER=nburns swift run --package-path . \
    --allow-writing-to-package-directory \
    download-model
```

Or using the shell script directly:

```sh
REPO_OWNER=nburns ./scripts/download_model.sh
```

**Option B: Convert locally**

```sh
cd scripts && uv run python3 convert_model.py --quantization int8
```

Both options produce `Model/llmlingua2.mlpackage`.

### Step 2 — Add to your Xcode target

Drag `Model/llmlingua2.mlpackage` into your Xcode project. In the **Add Files**
dialog, check **Copy items if needed** and select your app target.

That's the only file you need to add. `vocab.txt` is bundled with the LLMLingua
Swift package and loaded automatically — you don't need to copy it into your target.

Xcode compiles the `.mlpackage` to `.mlmodelc` at build time. No runtime network
access or on-the-fly compilation occurs.

### Step 3 — Initialize

```swift
// Looks up llmlingua2.mlmodelc in Bundle.main; vocab.txt loads from the package bundle.
let compressor = try Compressor(bundle: .main)
```

``Compressor/init(bundle:)`` checks for `llmlingua2.mlmodelc` first (Xcode-compiled),
then falls back to `llmlingua2.mlpackage` (for simulators or development builds).
``CompressorError/modelNotFound(_:)`` is thrown with a descriptive message if the
model file is missing from the bundle.
