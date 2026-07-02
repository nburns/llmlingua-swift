# TODO

## Known approximations / future improvements

- **Tiktoken token counting** — threshold weighting uses `max(1, word.utf8.count / 4)` instead of real GPT-3.5-turbo tiktoken counts. Bundling tiktoken in Swift requires either a Rust-via-C-FFI bridge or a network-dependent vocab fetch (see `aespinilla/Tiktoken`), neither of which is suitable for on-device use. The approximation is within test tolerance. If fixtures start failing, consider a small bundled BPE table or tightening the estimate.

- **Ratio tolerance is 15%, not 10%** — Swift counts BERT tokens for the `ratio` field; the Python fixture counts tiktoken tokens. The same kept words produce different ratios across tokenizers, especially on text with numbers or abbreviations. If a real-world use case needs a tiktoken-accurate ratio, consider word-count (whitespace split) as a tokenizer-agnostic denominator.

- **word_probs in fixtures are binary (0.0/1.0)** — the `llmlingua` Python public API only returns keep/drop labels via `fn_labeled_original_prompt`, not the underlying softmax probabilities. Actual per-word probs would require monkey-patching `PromptCompressor.__compress`. The tests do not assert on `word_probs` values.

- **Model must be compiled before loading** — `ModelRunner.init` compiles `.mlpackage` → `.mlmodelc` on first init and caches the compiled bundle alongside the source. The cached `.mlmodelc` is not checked in (gitignored alongside `.mlpackage`). If the source model is updated, delete the cached `.mlmodelc` to force recompilation.

- **Release model before `download-model` plugin works** — `Plugins/DownloadModel/plugin.swift` and `scripts/download_model.sh` both reference `https://github.com/<owner>/llmlingua-swift/releases/download/models-v1/...`. The release must be published first. Run `.github/workflows/release-model.yml` via `workflow_dispatch` (or push a `models-v*` tag) to convert and upload the artifact, then update `defaultOwner` in `plugin.swift` and `REPO_OWNER` docs to your actual org.

- **`download-model` plugin downloads synchronously** — SPM command plugins don't have an `async` entry point, so the download uses a `DispatchSemaphore`. This is fine for a one-shot setup command but would block if used in a build tool plugin. Don't convert this to a build tool plugin without replacing the semaphore with a proper async mechanism.
