"""
Retrieval engine script.
Loads the FAISS index and documents mapper to query similar claims.
"""

import os
import pickle
import sys
from typing import List, Dict, Any

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    RAG_READY = True
except ImportError:
    RAG_READY = False

class KnowledgeRetrievalSystem:
    """RAG Retrieval Class for finding supporting evidence articles to verify claims."""
    
    def __init__(self, rag_dir: str = None) -> None:
        if rag_dir is None:
            rag_dir = os.path.dirname(os.path.abspath(__file__))
            
        self.documents_path = os.path.join(rag_dir, "documents.pkl")
        self.faiss_path = os.path.join(rag_dir, "index.faiss")
        
        self.documents = []
        self.index = None
        self.model = None
        
        self._load_resources()

    def _load_resources(self) -> None:
        """Loads static map pickles and structural indices."""
        try:
            if os.path.exists(self.documents_path):
                with open(self.documents_path, "rb") as f:
                    self.documents = pickle.load(f)
                print(f"Loaded {len(self.documents)} verified articles maps.")
            else:
                print("Documents pickle missing. Run rag/build_index.py first.", file=sys.stderr)
                
            if RAG_READY:
                if os.path.exists(self.faiss_path):
                    self.index = faiss.read_index(self.faiss_path)
                    self.model = SentenceTransformer("all-MiniLM-L6-v2")
                    print("FAISS Index and SentenceTransformer loaded successfully.")
                else:
                    print("FAISS index file missing.", file=sys.stderr)
            else:
                print("RAG local execution libraries (FAISS/SentenceTransformers) missing. Running keyword similarity fallback mode.", file=sys.stderr)
        except Exception as e:
            print(f"Error loading retrieval system resources: {e}", file=sys.stderr)

    def retrieve_evidence(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Executes semantic search against the index to find most relevant articles.
        Falls back to term-frequency keyword similarity if vector modules are not available.
        """
        if not self.documents:
            return []

        # Use full vector match if libraries are ready
        if RAG_READY and self.index and self.model:
            try:
                query_vector = self.model.encode([query]).astype("float32")
                distances, indices = self.index.search(query_vector, top_k)
                
                results = []
                for idx, (dist, target_idx) in enumerate(zip(distances[0], indices[0])):
                    if target_idx != -1 and target_idx < len(self.documents):
                        doc = self.documents[target_idx].copy()
                        doc["distance"] = float(dist)
                        # Metric score estimation (high overlap = lower L2 distance, convert to percent)
                        doc["similarity_score"] = float(max(0.1, min(0.99, 1.0 - (dist / 2.0))))
                        results.append(doc)
                return results
            except Exception as e:
                print(f"Vector search failed: {e}. Falling back to keyword matching.", file=sys.stderr)

        # Keyword matching fallback
        return self._keyword_search_fallback(query, top_k)

    def _keyword_search_fallback(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """A clean, term-frequency heuristic fallback for keyword search."""
        query_words = set(query.lower().split())
        matched_docs = []

        for doc in self.documents:
            doc_words = set(doc["search_text"].lower().split())
            intersection = query_words.intersection(doc_words)
            # Jaccard-like or overlap density
            score = len(intersection) / max(1, len(query_words))
            
            if score > 0:
                doc_copy = doc.copy()
                doc_copy["similarity_score"] = round(0.4 + (0.5 * score), 3)
                matched_docs.append(doc_copy)

        # Sort by similarity score descending
        matched_docs.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
        
        # If nothing matches, take the first top_k
        if not matched_docs:
            for doc in self.documents[:top_k]:
                doc_copy = doc.copy()
                doc_copy["similarity_score"] = 0.1
                matched_docs.append(doc_copy)
                
        return matched_docs[:top_k]

if __name__ == "__main__":
    retriever = KnowledgeRetrievalSystem()
    query_text = "Do vaccines contain electronic chips to monitor people?"
    print(f"Query: {query_text}")
    print("\nMatching Articles Found:")
    for doc in retriever.retrieve_evidence(query_text, top_k=2):
        print(f"- {doc['title']} (Similarity: {doc.get('similarity_score', 0):.2%})")
