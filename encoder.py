from functools import lru_cache
from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download

@lru_cache(maxsize=1)
def load_encoder():
    name = "sentence-transformers/all-MiniLM-L6-v2"
    try:
        path = snapshot_download(name, local_files_only=True)
        return SentenceTransformer(path, local_files_only=True)
    except (OSError, ValueError):
        return SentenceTransformer(name)
