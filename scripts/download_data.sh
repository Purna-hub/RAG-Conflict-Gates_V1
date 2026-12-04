#!/usr/bin/env bash
# Downloads the three source datasets at the exact commits used in the paper into data/raw and verifies every data
# file against data/checksums.sha256. No data is committed to this repository.
# A checksum mismatch stops the script: results are only guaranteed for these snapshots.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data/raw" && cd "$ROOT/data/raw"

fetch() {  # fetch <dir> <url> <commit>
  local dir=$1 url=$2 sha=$3
  if [ ! -d "$dir/.git" ]; then
    git init -q "$dir" && git -C "$dir" remote add origin "$url"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" != "$sha" ]; then
    git -C "$dir" fetch -q --depth 1 origin "$sha"
    git -C "$dir" checkout -q --detach "$sha"
  fi
  test "$(git -C "$dir" rev-parse HEAD)" = "$sha" || { echo "commit mismatch for $dir" >&2; exit 1; }
  echo "$dir @ $sha"
}

# conflictQA (Xie et al., ICLR 2024), Apache-2.0
fetch LLM-Knowledge-Conflict https://github.com/OSU-NLP-Group/LLM-Knowledge-Conflict 595e02b6fedfdb03316b763e5036da93ffb12fbf
# RGB (Chen et al., AAAI 2024), CC BY-NC-SA 4.0: non-commercial research use only
fetch RGB https://github.com/chen700564/RGB 65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615
# CONFLICTS (Cattan et al., 2025), Apache-2.0
fetch rag_conflicts https://github.com/google-research-datasets/rag_conflicts 81ba921dd684a93db41a7e9dda6b6a7c67348a88

sha256sum -c ../checksums.sha256
echo "all data files verified"
