"""
Script to write and build verified document embeddings structure.
Uses SentenceTransformers (all-MiniLM-L6-v2) and stores a vector database in a FAISS index.
"""

import os
import sys
import pickle
import pandas as pd
from typing import List

# Setup standard imports
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

def build_vector_index(csv_path: str, rag_dir: str) -> None:
    """
    Loads verified_news.csv, encodes text into vectors, and writes FAISS index and document mapper.
    """
    print(f"Reading verified articles registry: {csv_path}")
    if not os.path.exists(csv_path):
        print(f"File missing at: {csv_path}. Please create the verified articles dataset first.")
        return

    df = pd.read_csv(csv_path)
    if 'title' not in df.columns or 'content' not in df.columns:
        raise ValueError("Verified dataset must contain 'title' and 'content' columns.")

    # Prepare document text
    documents = []
    for idx, row in df.iterrows():
        doc_entry = {
            "id": f"v{idx + 1}",
            "title": str(row['title']),
            "content": str(row['content']),
            "search_text": f"Title: {row['title']}\nContent: {row['content']}"
        }
        documents.append(doc_entry)

    os.makedirs(rag_dir, exist_ok=True)
    documents_pkl_path = os.path.join(rag_dir, "documents.pkl")
    faiss_index_path = os.path.join(rag_dir, "index.faiss")

    with open(documents_pkl_path, "wb") as f:
        pickle.dump(documents, f)
    print(f"Saved {len(documents)} document mappings to: {documents_pkl_path}")

    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        print("\n[WARNING] sentence-transformers or faiss is not installed in current environment.")
        print("Bypassing actual vector creation. (The live web-dashboard handles real embeddings using Gemini on the server).")
        return

    # Extract sentences and encode
    print("Initiating SentenceTransformer model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    sentences = [doc["search_text"] for doc in documents]
    embeddings = model.encode(sentences, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    # Build L2 index
    dimension = embeddings.shape[1]
    print(f"Creating FAISS L2 Flat index with dimension {dimension}...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, faiss_index_path)
    print(f"Successfully generated and wrote FAISS index file: {faiss_index_path}")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    verified_csv = os.path.join(os.path.dirname(current_dir), "dataset", "verified_news.csv")
    build_vector_index(verified_csv, current_dir)
