# LLMLingua-Swift — Agent Context

## Project Goal

Port LLMLingua-2 to Swift for on-device use on macOS and iOS. The target is a Swift package that compresses LLM prompts using a CoreML-converted BERT token classification model, enabling prompt compression for on-device/limited-context LLMs (e.g. Apple Intelligence, local models).

No training is involved. The Microsoft-trained model on HuggingFace is converted once to CoreML and bundled.

## Reference Implementation

`vendor/llmlingua` is a git submodule of `https://github.com/microsoft/LLMLingua`. Read it, don't modify it. The installed PyPI package (`llmlingua==0.2.2` in `scripts/pyproject.toml`) is what `scripts/reference_compress.py` uses at runtime.

Key files in the reference:
- `llmlingua/prompt_compressor.py` — all compression logic (`PromptCompressor` class)
- `llmlingua/utils.py` — `TokenClfDataset`, `is_begin_of_new_word`, `get_pure_token`

---

## How LLMLingua-2 Works

### What it is

Token classification pipeline — **not** generative. An encoder-only transformer reads a text window and outputs a binary keep/drop probability for each token. No autoregressive decoding, no KV cache, fixed 512-token input windows. Same task family as NER or POS tagging.

### What it is NOT

LLMLingua v1 uses a 7B causal LM (Llama-2) to compute per-token perplexity. LLMLingua-2 replaced that entirely with token classification. Do not conflate the two.

### End-to-end inference pipeline (Swift implementation)

```
Input: [String] (context segments) + rate (0.0–1.0)
                │
                ▼
1. Tokenize each segment (BERT WordPiece, no lowercasing)
                │
                ▼
2. Chunk (chunkTokens in Pipeline.swift)
   Split into ≤510-token chunks; walk backward from 510
   to find a chunk_end_token ("." or "\n") before splitting.
                │
                ▼
3. Encode each chunk
   [CLS] + chunk_tokens + [SEP], pad to 512.
   attention_mask: 1 for real tokens, 0 for padding.
                │
                ▼
4. ModelRunner.predict → logits [512][2]
   Numerically-stable binary softmax → keep_prob per position.
   (buildWordGroups in Pipeline.swift)
                │
                ▼
5. Subword → word grouping
   isBeginOfNewWord (no ## prefix) starts a new group.
   Skip [CLS] (pos 0) and [SEP] (last real-token pos).
   Force overrides: words in forceTokens or containing a digit
   (forceReserveDigit) → subword probs overridden to 1.0.
   Aggregate: mean of subword probs → scalar word prob.
                │
                ▼
6. Global threshold (Compressor.swift)
   reduceRate = max(0, 1 - rate)
   Expand each word's prob by max(1, word.count / 4) repetitions
   (tiktoken approximation — see TODO.md).
   threshold = percentile(expandedProbs, min(100, Int(100*reduceRate)+1))
   (+1 quirk matches Python reference exactly)
   Threshold is computed once across ALL segments together.
                │
                ▼
7. Select + reconstruct per segment
   Keep words where prob > threshold
   (or prob == 1.0 when threshold >= 1.0).
   dropConsecutive: remove back-to-back duplicate force tokens.
   tokenizer.convertTokensToString(keptTokens) per chunk;
   join chunks with ""; join segments with "\n\n".
                │
                ▼
Output: CompressionResult (compressedPrompt, compressedPromptList,
        originTokens, compressedTokens, ratio, wordProbs)
```

### Threshold arithmetic

The threshold is computed on tiktoken-expanded probabilities in the Python reference — each word's scalar prob is repeated N times where N = GPT-3.5-turbo token count of that word. In Swift, N = `max(1, word.count / 4)` (character-based approximation). This is intentional and documented in `TODO.md`. It introduces a small numerical difference that falls within the ±15% ratio tolerance in the tests.

### Key constants

| Constant | Value | Notes |
|---|---|---|
| `max_seq_len` | 512 | includes [CLS] and [SEP]; effective content window is 510 |
| `chunk_end_tokens` | `[".", "\n"]` | sentence boundary markers for chunk splitting |

---

## Model

`microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`
- Base: `bert-base-multilingual-cased`, ~179M params
- Converted to CoreML INT8: ~171 MB (`Model/llmlingua2.mlpackage`)
- WordPiece tokenizer; subword continuations marked with `##` prefix
- Not checked in; produced by `scripts/convert_model.py`

XLM-RoBERTa-Large (~560M params) is excluded — too large for iPhone.

---

## Components

### Python (scripts/)

- `convert_model.py` — downloads HuggingFace model, traces, converts, INT8-quantizes, verifies, saves `Model/llmlingua2.mlpackage` and `Model/model_info.json`
- `reference_compress.py` — thin wrapper around `llmlingua.PromptCompressor`; accepts `--context` (JSON array) and `--rate`; emits fixture JSON to stdout
- `pyproject.toml` + `uv.lock` — locked deps (coremltools, transformers, torch, llmlingua)

Run conversion: `cd scripts && uv run python3 convert_model.py --quantization int8`

### Swift Package (Sources/)

- `LLMLingua/Tokenizer.swift` — BERT WordPiece; pre-tokenizes via Chinese-char spacing + punctuation splitting; no lowercasing
- `LLMLingua/Resources/vocab.txt` — 119,547 tokens, bundled via Package.swift
- `LLMLingua/ModelRunner.swift` — `actor ModelRunner`; auto-compiles `.mlpackage` → `.mlmodelc` on first init (cached alongside source); loads once; `predict(inputIDs:attentionMask:)` returns `[[Float]]` logits
- `LLMLingua/Pipeline.swift` — pure helpers: `chunkTokens`, `keepProb`, `percentile`, `buildWordGroups`, `reconstructFromWords`
- `LLMLingua/Compressor.swift` — `actor Compressor`; public API; orchestrates chunking → inference → threshold → reconstruction
- `CompareCLI/main.swift` — `compress`, `generate`, `diff` subcommands; calls Python reference via subprocess

### Test Harness

- `Tests/CompressorTests/CompressorTests.swift` — `TokenizerTests` (10 unit tests, no model needed) + `CompressorTests.testFixtures` (fixture-driven, skips if env vars unset)
- `Tests/Fixtures/` — checked-in fixture JSON files (5 fixtures, rates 0.4–0.7)

---

## Swift Best Practices

### General
- Use `async`/`await` for model loading and inference — CoreML prediction is blocking and must not run on the main actor
- Use `actor` for the compressor and model runner to serialize inference calls
- Use `throws` — never return a sentinel (nil, empty string, -1) to signal failure
- Prefer named return types (`struct CompressionResult`) over tuples with more than 2 elements

### CoreML
- `ModelRunner.init` auto-compiles `.mlpackage` → `.mlmodelc` via `MLModel.compileModel(at:)` and caches the result alongside the source; delete the `.mlmodelc` if the source model changes
- Use `computeUnits = .cpuAndNeuralEngine` — avoid `.all` which can fall back to GPU unpredictably on iOS
- The model expects `input_ids` and `attention_mask` as `[1, 512]` Int32 `MLMultiArray`
- Logits output is `[1, 512, 2]` float32; use stride-aware pointer access (see `ModelRunner.extractLogits`)
- Do not call `MLModel.prediction` from the main thread

### Tokenizer
- Special token IDs: `[PAD]`=0, `[UNK]`=100, `[CLS]`=101, `[SEP]`=102, `[MASK]`=103
- BERT-multilingual-cased does NOT lowercase — do not add case folding anywhere
- `isBeginOfNewWord`: true if token does not start with `##`
- `pureToken`: strips leading `##`

### Testing
- Fixture JSON schema: `{ "input": [String], "rate": Float, "compressed": String, "compressed_list": [String], "origin_tokens": Int, "compressed_tokens": Int, "ratio": Float, "word_probs": [[{word, prob, kept}]] }`
- Assert compression ratio within ±15% of fixture value (Swift uses BERT token counts; fixture uses tiktoken counts — see TODO.md)
- Assert word overlap F1 ≥ 0.85 between Swift and Python outputs
- Do not assert exact string equality
- `word_probs` in fixtures are binary (0.0/1.0) — the Python public API does not expose raw softmax probs

---

## Python Best Practices (scripts/)

- Use `uv run` for script invocations; deps are locked in `pyproject.toml`/`uv.lock`
- Use `argparse` for CLI arguments; never hardcode paths
- Use `pathlib.Path` throughout, not `os.path`
- Check HTTP responses explicitly; `transformers` model downloads can fail silently on bad networks
- Verify converted model output matches PyTorch model on a sample input before saving

---

## Conventions

- Swift package, not an Xcode project at the root
- `.mlpackage` and `.mlmodelc` are not checked in; `scripts/convert_model.py` produces them locally
- Fixtures live in `Tests/Fixtures/` and are checked in
- No training code in this repo
- Do not duplicate logic between Python and Swift — Python is reference-only; Swift is the product

## Environment Variables

| Var | Used by |
|---|---|
| `LLMLINGUA_MODEL_PATH` | `CompressorTests`, `compare-cli` |
| `LLMLINGUA_VOCAB_PATH` | `CompressorTests`, `compare-cli` |

## Adding Fixtures

```sh
cd scripts
uv run python3 reference_compress.py --context '["your text"]' --rate 0.5 \
    > ../Tests/Fixtures/fixture_006.json

# or batch via compare-cli:
swift run CompareCLI generate --input-file inputs.txt --rate 0.5 \
    --output-dir Tests/Fixtures/
```
