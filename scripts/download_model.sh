#!/usr/bin/env bash
set -euo pipefail

# Download a pre-converted CoreML model from a GitHub Release.
#
# Usage:
#   ./scripts/download_model.sh                     # uses defaults below
#   ./scripts/download_model.sh --output /my/dir    # custom output directory
#
# Environment overrides:
#   LLMLINGUA_MODEL_URL       Direct URL to llmlingua2-int8.mlpackage.zip
#   LLMLINGUA_MODEL_SHA256    Expected SHA256 of the zip (optional but recommended)
#   LLMLINGUA_OUTPUT_DIR      Output directory (default: ./Model)

REPO_OWNER="${REPO_OWNER:-nburns}"
REPO_NAME="${REPO_NAME:-llmlingua-swift}"
MODEL_RELEASE_TAG="${MODEL_RELEASE_TAG:-models-v1}"
ASSET_NAME="llmlingua2-int8.mlpackage.zip"

DEFAULT_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/${MODEL_RELEASE_TAG}/${ASSET_NAME}"

MODEL_URL="${LLMLINGUA_MODEL_URL:-${DEFAULT_URL}}"
EXPECTED_SHA256="${LLMLINGUA_MODEL_SHA256:-}"
OUTPUT_DIR="${LLMLINGUA_OUTPUT_DIR:-$(dirname "$0")/../Model}"

# Parse --output flag
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

OUTPUT_DIR="$(cd "$(dirname "$OUTPUT_DIR")" && pwd)/$(basename "$OUTPUT_DIR")"
ZIP_PATH="${OUTPUT_DIR}/${ASSET_NAME}"
PACKAGE_PATH="${OUTPUT_DIR}/llmlingua2.mlpackage"

if [[ -z "${REPO_OWNER}" ]]; then
    echo "Error: REPO_OWNER is not set and no LLMLINGUA_MODEL_URL override provided." >&2
    echo "Set REPO_OWNER=<your-github-username> or export LLMLINGUA_MODEL_URL=<direct-url>" >&2
    exit 1
fi

if [[ -d "${PACKAGE_PATH}" ]]; then
    echo "Model already present at ${PACKAGE_PATH}"
    exit 0
fi

mkdir -p "${OUTPUT_DIR}"

echo "Downloading model from ${MODEL_URL} ..."
curl --fail --location --progress-bar --output "${ZIP_PATH}" -- "${MODEL_URL}"

if [[ -n "${EXPECTED_SHA256}" ]]; then
    echo "Verifying checksum..."
    ACTUAL_SHA256="$(shasum -a 256 -- "${ZIP_PATH}" | awk '{print $1}')"
    if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
        echo "Checksum mismatch!" >&2
        echo "  expected: ${EXPECTED_SHA256}" >&2
        echo "  actual:   ${ACTUAL_SHA256}" >&2
        rm -f -- "${ZIP_PATH}"
        exit 1
    fi
    echo "Checksum OK"
fi

echo "Extracting..."
unzip -q "${ZIP_PATH}" -d "${OUTPUT_DIR}"
rm -f -- "${ZIP_PATH}"

if [[ ! -d "${PACKAGE_PATH}" ]]; then
    echo "Error: expected ${PACKAGE_PATH} after extraction" >&2
    exit 1
fi

echo "Model ready at ${PACKAGE_PATH}"
