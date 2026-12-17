import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
import pymupdf

from encoder import load_encoder

CHUNK_OVERLAP = 64
EMBEDDING_DIM = 384

SECTION = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|background|related work|methods?|methodology|materials and methods|experiments?|results(?: and discussion)?|discussion|limitations?|conclusions?|references)\s*:?\s*$",
    re.IGNORECASE,
)
APPENDIX = re.compile(r"^\s*(?:(?i:appendix|appendices)\b|[A-Z]\s{2,}[A-Z].{2,70}$)")


def extract_text_from_pdf(path: str) -> list:
    pages = []
    fingerprint = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    section = "Full text"
    with pymupdf.open(path) as doc:
        title = (doc.metadata or {}).get("title") or Path(path).stem

        def flush(lines, page_number, section_name):
            text = "\n".join(lines).strip()
            if text:
                pages.append(
                    {
                        "page": page_number,
                        "text": text,
                        "source": Path(path).name,
                        "title": title,
                        "section": section_name,
                        "file_sha256": fingerprint,
                    }
                )
            lines.clear()

        for i, page in enumerate(doc):
            lines = []
            for line in page.get_text("text", sort=True).splitlines():
                heading = SECTION.fullmatch(line.strip())
                appendix = APPENDIX.match(line)
                if heading or appendix:
                    flush(lines, i + 1, section)
                    section = heading[1].capitalize() if heading else "Appendix"
                else:
                    lines.append(line)
            flush(lines, i + 1, section)
    return pages


def chunk_text(page_dict: dict) -> list:
    model = load_encoder()
    text = page_dict["text"]
    offsets = model.tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )["offset_mapping"]
    limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(pair=False)
    chunks = []
    step = max(1, limit - CHUNK_OVERLAP)
    # FIX: was (len(words) - CHUNK_OVERLAP) which dropped last 64 words of every page
    for i in range(0, len(offsets), step):
        chunk_words = offsets[i : i + limit]
        if not chunk_words:
            break
        chunks.append(
            {
                "text": text[chunk_words[0][0] : chunk_words[-1][1]],
                "title": page_dict.get("title") or page_dict["source"],
                "section": page_dict.get("section", "Full text"),
                "file_sha256": page_dict.get("file_sha256", ""),
                "page": page_dict["page"],
                "source": page_dict["source"],
                "type": "pdf",
                "timestamp": "",
                "url": "",
            }
        )
        if i + limit >= len(offsets):
            break
    return chunks


def build_index(pdf_paths: list, index_path=None, meta_path=None):
    all_chunks = []
    for path in pdf_paths:
        pages = extract_text_from_pdf(path)
        for page in pages:
            all_chunks.extend(chunk_text(page))

    if index_path is None and meta_path is None:
        from storage import update

        if all_chunks:
            update(all_chunks, load_encoder, replace_pdfs=True)
        return None, all_chunks

    index = faiss.IndexFlatIP(EMBEDDING_DIM)

    if all_chunks:
        texts = [c["text"] for c in all_chunks]
        print(f"Embedding {len(texts)} chunks...")
        embeddings = load_encoder().encode(
            texts, show_progress_bar=True, normalize_embeddings=True, batch_size=32
        )
        index.add(np.array(embeddings, dtype="float32"))
        print(f"Done! {len(all_chunks)} chunks indexed.")
    else:
        return None, []

    faiss.write_index(index, index_path)
    with open(meta_path, "w") as f:
        json.dump(all_chunks, f)

    return index, all_chunks


if __name__ == "__main__":
    doc_dir = Path(__file__).parent / "docs"
    pdfs = list(doc_dir.glob("*.pdf"))
    print(f"Found {len(pdfs)} PDFs: {[p.name for p in pdfs]}")
    build_index([str(p) for p in pdfs])
