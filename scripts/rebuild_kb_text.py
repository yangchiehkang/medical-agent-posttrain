"""
Restore upstream question/answer text into the knowledge-base metadata.

`data/kb/kb_meta.json` is published with identifiers only. The upstream text it
refers to comes from FreedomIntelligence/Huatuo26M-Lite (Apache-2.0) and was
removed from that file; this script restores it locally.

Prerequisites (run in order):

    python scripts/download_dataset.py     # -> data/raw/huatuo26m_lite_train.json
    python scripts/process_data.py         # -> data/train/train_2000.json

`process_data.py` shuffles with `random.seed(42)` before splitting, so
`source_index` is stable across runs and indexes directly into
`data/train/train_2000.json`.

Output: `data/kb/kb_meta_with_text.json`, i.e. `kb_meta.json` with `question`
and `answer` restored.

Fidelity: verified against the pre-stripping metadata for all 2,999 records.
Text is compared and restored after whitespace normalisation (`\\r`/`\\n` to
space, runs of whitespace collapsed), which is the normalisation the original
knowledge-base builder applied. Without it 2,790/2,999 records match exactly;
with it, 2,999/2,999.

Note on chunk text: an earlier `data/kb/kb_chunks.json` held the pre-chunked
strings, but the chunker that produced them is not part of this repository and
its output could not be reproduced from the code here, so that file was removed
rather than published in a form that could not be rebuilt. Use
`scripts/build_kb.py`, which builds its own chunks and FAISS index from
`data/train/train_2000.json`.
"""

import json
import re
from pathlib import Path

TRAIN_PATH = Path("data/train/train_2000.json")
KB_META_PATH = Path("data/kb/kb_meta.json")
OUTPUT_PATH = Path("data/kb/kb_meta_with_text.json")


def clean_text(text):
    """Whitespace normalisation used by the original knowledge-base builder."""
    if text is None:
        return ""
    text = str(text).replace("\r", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", text)


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"{TRAIN_PATH} not found. Run scripts/download_dataset.py and "
            "scripts/process_data.py first."
        )

    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    with open(KB_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    restored = []
    missing = 0

    for record in meta:
        source_index = record["source_index"]

        if source_index >= len(train_data):
            missing += 1
            continue

        row = train_data[source_index]
        restored.append({
            "source_index": source_index,
            "chunk_id": record["chunk_id"],
            "question": clean_text(row.get("input", "")),
            "answer": clean_text(row.get("output", "")),
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(restored, f, ensure_ascii=False, indent=2)

    print(f"restored {len(restored)}/{len(meta)} records -> {OUTPUT_PATH}")
    if missing:
        print(
            f"warning: {missing} records had a source_index outside "
            f"{TRAIN_PATH} ({len(train_data)} rows). Regenerate the split with "
            "scripts/process_data.py."
        )


if __name__ == "__main__":
    main()
