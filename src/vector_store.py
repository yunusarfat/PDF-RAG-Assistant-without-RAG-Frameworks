# src/vector_store.py

import faiss
import numpy as np


def normalize_vectors(vectors):
    """
    Normalize vectors so that
    inner product behaves like cosine similarity.
    """

    vectors = vectors.copy()

    faiss.normalize_L2(vectors)

    return vectors


def create_index(embeddings):
    """
    Create a FAISS index using cosine similarity.
    """

    embeddings = normalize_vectors(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def save_index(index, path):
    """
    Save FAISS index to disk.
    """

    faiss.write_index(index, path)

    print(f"FAISS index saved to: {path}")


def load_index(path):
    """
    Load FAISS index from disk.
    """

    index = faiss.read_index(path)

    print(f"FAISS index loaded from: {path}")

    return index