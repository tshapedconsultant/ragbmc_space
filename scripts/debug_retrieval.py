"""Debug FAISS retrieval for Bolt vs Uber queries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from rag_service import RAGService, similarity_search_unique

rag = RAGService()
queries = [
    "what is bolt business model",
    "Business Model Canvas of Bolt ride-hailing mobility delivery",
    "Business Model Canvas of Uber",
]
for q in queries:
    print("===", q)
    results = similarity_search_unique(rag.vector_store, q, k=5)
    for i, (doc, score) in enumerate(results, 1):
        title = doc.metadata.get("title", "?")
        print(f"  {i}. {title}  dist={score:.4f}")
    print()
