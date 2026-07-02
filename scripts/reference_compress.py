#!/usr/bin/env python3
# reference_compress.py — runs the Python LLMLingua-2 reference compressor and
# emits fixture JSON to stdout. Called by compare-cli via subprocess.

import argparse
import json
import sys

MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
WORD_SEP = "\t\t|\t\t"
LABEL_SEP = " "


def parse_word_labels(fn_labeled: str) -> list[dict]:
    """Parse fn_labeled_original_prompt into [{word, prob, kept}] dicts.

    Each entry in fn_labeled is 'word<LABEL_SEP>label' joined by WORD_SEP.
    label is 0 or 1; prob is stored as 0.0/1.0 (binary — the Python API does
    not expose raw softmax probabilities publicly).
    """
    if not fn_labeled:
        return []
    result = []
    for entry in fn_labeled.split(WORD_SEP):
        parts = entry.rsplit(LABEL_SEP, 1)
        if len(parts) != 2:
            continue
        word, label_str = parts
        try:
            label = int(label_str)
        except ValueError:
            continue
        result.append({"word": word, "prob": float(label), "kept": bool(label)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="LLMLingua-2 reference compressor")
    parser.add_argument("--context", required=True, help="JSON array of context strings")
    parser.add_argument("--rate", type=float, default=0.5, help="Compression rate")
    args = parser.parse_args()

    try:
        context: list[str] = json.loads(args.context)
    except json.JSONDecodeError as exc:
        print(f"error: --context is not valid JSON: {exc}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(context, list) or not all(isinstance(s, str) for s in context):
        print("error: --context must be a JSON array of strings", file=sys.stderr)
        sys.exit(1)

    from llmlingua import PromptCompressor  # noqa: PLC0415

    compressor = PromptCompressor(
        model_name=MODEL_NAME,
        use_llmlingua2=True,
        device_map="cpu",
    )

    result = compressor.compress_prompt(
        context,
        rate=args.rate,
        return_word_label=True,
    )

    # fn_labeled_original_prompt is a flat "word label | word label | ..." string
    # across all segments. Wrap in one outer list — tests compare the final
    # compressed string, not the per-segment structure.
    all_words = parse_word_labels(result.get("fn_labeled_original_prompt", ""))
    word_probs = [all_words]

    # ratio comes back as a string like "2.0x"
    ratio_raw = result["ratio"]
    ratio = float(ratio_raw.rstrip("x")) if isinstance(ratio_raw, str) else float(ratio_raw)

    import llmlingua  # noqa: PLC0415

    fixture = {
        "input": context,
        "rate": args.rate,
        "python_version": llmlingua.__version__,
        "tiktoken_approximation": False,
        "compressed": result["compressed_prompt"],
        "compressed_list": result.get("compressed_prompt_list", [result["compressed_prompt"]]),
        "origin_tokens": result["origin_tokens"],
        "compressed_tokens": result["compressed_tokens"],
        "ratio": ratio,
        "word_probs": word_probs,
    }

    print(json.dumps(fixture, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
