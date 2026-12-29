#!/usr/bin/env python3
"""Cut PDF documents into passages, written in the document contract her row indexes use.

One JSON line per passage: {"page_content": <text>, "metadata": {"doc_type": "passage",
"table": <name>, "rid": "<file stem>#p<page>-<n>", "document": <file name>, "page": <page>}},
read by scripts/indexing/build_row_faiss_index.py like her row documents. A passage is at most
--words words of one page (200 by default: all-mpnet-base-v2 reads 384 tokens), sharing
--overlap words with the next, line breaks kept. Only PDFs with a text layer: a scanned page
gives no passage. Needs pypdf (the `documents` extra).

Her gateway cannot search such an index (it maps each hit back to a CSV row, `api/app.py`):
a caller reads the passages themselves (`llm/passage_rows.py`).
"""
import argparse
import json
import re
from pathlib import Path


def passages(text: str, words: int = 200, overlap: int = 40) -> list[str]:
    """`text` cut into runs of at most `words` words, each sharing `overlap` words with the next."""
    if not 0 <= overlap < words:
        raise ValueError("overlap must be at least 0 and less than words")
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    step = words - overlap
    return [text[spans[i][0]:spans[min(i + words, len(spans)) - 1][1]]
            for i in range(0, max(len(spans) - overlap, 1), step) if i < len(spans)]


def prepare(folder: Path, table: str, output: Path, words: int = 200, overlap: int = 40) -> int:
    """Write the passages of every PDF in `folder` to `output`; return how many."""
    from pypdf import PdfReader

    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for path in sorted(folder.glob("*.pdf")):
            for page_number, page in enumerate(PdfReader(path).pages, start=1):
                for n, text in enumerate(passages(page.extract_text() or "", words, overlap), start=1):
                    handle.write(json.dumps({"page_content": text, "metadata": {
                        "doc_type": "passage", "table": table, "rid": f"{path.stem}#p{page_number}-{n}",
                        "document": path.name, "page": page_number}}, ensure_ascii=False) + "\n")
                    count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--table", required=True, help="metadata.table of every passage (the documents' name)")
    parser.add_argument("--documents-out", type=Path, required=True)
    parser.add_argument("--words", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=40)
    args = parser.parse_args()
    print(f"Saved {prepare(args.pdf_dir, args.table, args.documents_out, args.words, args.overlap):,} passages "
          f"to {args.documents_out}")
