# src/retriever.py

import faiss

from config import TOP_K, SIMILARITY_THRESHOLD


class Retriever:

    def __init__(
        self,
        index,
        metadata,
        top_k=TOP_K,
        threshold=SIMILARITY_THRESHOLD
    ):
        self.index = index
        self.metadata = metadata
        self.top_k = top_k
        self.threshold = threshold

    def search(self, query_embedding):

        # Normalize query vector
        query_embedding = query_embedding.copy()

        faiss.normalize_L2(query_embedding)

        # Search FAISS
        scores, indices = self.index.search(
            query_embedding,
            self.top_k
        )

        results = []

        for score, index_id in zip(
            scores[0],
            indices[0]
        ):

            # FAISS can return -1 in some cases
            if index_id == -1:
                continue

            score = float(score)

            # Apply similarity threshold
            if score < self.threshold:
                continue

            chunk = self.metadata[index_id].copy()

            chunk["score"] = score

            results.append(chunk)

        return results