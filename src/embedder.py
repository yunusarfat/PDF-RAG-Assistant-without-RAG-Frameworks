# src/embedder.py

from sentence_transformers import SentenceTransformer
import numpy as np

from config import EMBEDDING_MODEL


class Embedder:

    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Embedding model loaded.")

    def encode_documents(self, texts):
        """
        Convert document chunks into embeddings.
        """

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings.astype("float32")

    def encode_query(self, query):
        """
        Convert user query into an embedding.
        """

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        return embedding.astype("float32")