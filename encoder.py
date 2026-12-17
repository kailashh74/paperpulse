from functools import lru_cache
from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache(maxsize=1)
def load_encoder():
    name = "sentence-transformers/all-MiniLM-L6-v2"
    try:
        path = snapshot_download(name, revision=REVISION, local_files_only=True)
        return SentenceTransformer(path, local_files_only=True)
    except (OSError, ValueError):
        return SentenceTransformer(name, revision=REVISION)
