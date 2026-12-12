import fitz
import json
import numpy as np
import faiss
from encoder import load_encoder
from pathlib import Path

CHUNK_OVERLAP = 64
EMBEDDING_DIM = 384

model = load_encoder()

def extract_text_from_pdf(path: str) -> list:
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append({
                "page": i + 1,
                "text": text,
                "source": Path(path).name
            })
    return pages

def chunk_text(page_dict: dict) -> list:
    text = page_dict["text"]
    offsets = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)["offset_mapping"]
    limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(pair=False)
    chunks = []
    step = max(1, limit - CHUNK_OVERLAP)
    # FIX: was (len(words) - CHUNK_OVERLAP) which dropped last 64 words of every page
    for i in range(0, len(offsets), step):
        chunk_words = offsets[i:i+limit]
        if not chunk_words:
            break
        chunks.append({
            "text": text[chunk_words[0][0]:chunk_words[-1][1]],
            "title": page_dict["source"],
            "page": page_dict["page"],
            "source": page_dict["source"],
            "type": "pdf",
            "timestamp": "",
            "url": ""
        })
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
            update(all_chunks, load_encoder)
        return None, all_chunks

    index = faiss.IndexFlatIP(EMBEDDING_DIM)

    if all_chunks:
        texts = [c["text"] for c in all_chunks]
        print(f"Embedding {len(texts)} chunks...")
        embeddings = model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=True,
            batch_size=32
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