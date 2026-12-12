from datetime import date
from types import SimpleNamespace
import faiss
import numpy as np
from recent import recent_request, recent_results

def test_recent_rag():
    request = recent_request("very recent rag papers", date(2026,12,10))
    assert request == ("rag", "2026-12-04", "2026-12-10")
    assert recent_request("what is RAG?") is None
    docs = [
        {"text":"old RAG", "timestamp":"2026-06-01"},
        {"text":"Retrieval-augmented generation", "timestamp":"2026-12-09"},
        {"text":"unrelated topic", "timestamp":"2026-12-10"},
    ]
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1,0],[1,0],[0,1]], dtype="float32"))
    model = SimpleNamespace(encode=lambda *a, **kw: np.array([[1,0]],dtype="float32"))
    found = recent_results(SimpleNamespace(model=model,index=index,metadata=docs),request,5)
    assert [d["timestamp"] for d in found] == ["2026-12-09"]

if __name__ == "__main__":
    test_recent_rag()
    print("Date and topic filtering passed")
