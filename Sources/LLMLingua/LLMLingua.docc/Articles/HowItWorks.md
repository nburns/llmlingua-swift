# How It Works

A walkthrough of the LLMLingua-2 compression pipeline as implemented in Swift.

## Overview

LLMLingua-2 is a **token classification** model — not a generative one. An
encoder-only BERT reads your text and outputs a keep-probability for each token.
Tokens above a threshold are kept; the rest are dropped. The result is a shorter
string with the same essential content.

This is the same family of task as named-entity recognition or part-of-speech
tagging. There's no decoding step, no beam search, and no KV cache.

## The pipeline

### 1. Tokenization

Input text is tokenized using BERT WordPiece. Long words split into subword pieces:

```
"running" → ["run", "##ning"]
"tokenization" → ["token", "##ization"]
```

The `##` prefix marks a continuation — it won't start a new word group in step 3.

### 2. Chunking

BERT has a fixed 512-token window. Sequences longer than 510 tokens (512 minus
`[CLS]` and `[SEP]`) are split into overlapping chunks. The split point walks
backward from position 510 to find the last sentence boundary token (`.` or `\n`)
to avoid breaking mid-sentence.

### 3. Model inference

Each chunk is padded to exactly 512 tokens:

```
[CLS]  word₁  word₂  ...  wordₙ  [SEP]  [PAD]  [PAD]  ...
```

The model outputs logits of shape `[512, 2]` — one `[drop_logit, keep_logit]` pair
per token position. A binary softmax converts these to a keep-probability.

### 4. Word-level aggregation

Subword tokens are grouped back into words using the `##` prefix as a boundary
marker. The keep-probability for a word is the mean of its subword probabilities.

Words in `forceTokens` or containing digits (when `forceReserveDigit` is set) have
their probability overridden to `1.0` before aggregation.

### 5. Threshold selection

A single threshold is computed across **all** words from all input segments:

1. Each word's probability is repeated `max(1, word.count / 4)` times to
   approximate the tiktoken weighting used by the Python reference.
2. These expanded probabilities are sorted.
3. The threshold is the value at the `q`-th percentile, where
   `q = min(100, Int(100 × (1 − rate)) + 1)`.

Words whose probability exceeds the threshold are kept.

### 6. Reconstruction

Kept subword tokens are joined back into text using the tokenizer's
`convertTokensToString` method, which strips `##` prefixes and inserts spaces.
Chunks concatenate with no separator; context segments join with `"\n\n"`.

## What the model learned

The model was trained on MeetingBank — meeting transcripts where GPT-4 produced
compressed versions. The binary labels (keep/drop) were aligned back to the
original tokens. As a result, the model learned what information *GPT-4 considered
dispensable* in dense informational text.

It generalizes well to other domains (documentation, articles, retrieved passages)
but is not optimized for code, math, or structured data. Use higher `rate` values
or `forceReserveDigit` when numbers and identifiers matter.

## What it doesn't do

- It does not rewrite or paraphrase — output is always a subset of input tokens.
- It does not guarantee grammaticality — output is for LLM consumption, not human reading.
- It does not handle multi-word `forceTokens` phrases (single-word only in this implementation).
- It does not use a coarse-to-fine context filter (the Python reference has this as an optional mode; it's not implemented here).
