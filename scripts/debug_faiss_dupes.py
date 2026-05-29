"""Check FAISS index document counts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from rag_service import RAGService
from collections import Counter

rag = RAGService()
vs = rag.vector_store
ntotal = vs.index.ntotal
print("index.ntotal:", ntotal)
print("bmc_models:", len(rag.bmc_models))

# sample all docstore entries
titles = []
for k, doc in vs.docstore._dict.items():
    titles.append(doc.metadata.get("title", "?"))

counts = Counter(titles)
print("unique titles:", len(counts))
for t, c in counts.most_common(10):
    print(f"  {c}x {t}")
